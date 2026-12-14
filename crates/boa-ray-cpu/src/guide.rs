//! Path guiding: where light arrives from, learned before the render, so a diffuse bounce can aim at
//! it. A room lit through a small window is the case it is for: a cosine-sampled bounce finds the
//! window once in hundreds of tries, and sampling the whole dome sends most shadow rays into walls.
//!
//! The method is Müller, Gross and Novák's practical path guiding (Computer Graphics Forum 36(4),
//! 2017), simplified: space is a hashed grid whose cells grow with the distance from the camera (as
//! the light cache's do, but coarser), not their adaptive binary tree; and each cell's directions are
//! a fixed histogram over the sphere, not their adaptive quadtree. The histogram's bins are equal in
//! solid angle (the cylindrical map: cos θ and φ, each in equal steps). It is trained by its own
//! paths, in a few rounds: the first bounce diffusely, the later ones half from the guide built so
//! far, so the rounds find the window and then send more paths through it. Each path vertex records
//! the light arriving there, by direction: from sampling each light and the dome, and from where the
//! path went next. The render then samples a diffuse bounce half from the guide, half from the BSDF,
//! weighted by both densities (one-sample MIS), so the image converges to the same result whatever the
//! guide holds. Except under V-Ray's ray clamp (`ray_max_intensity`), which cuts samples by their size,
//! so a change of sampling moves what it cuts: traced in a room lit through a window, guiding came out
//! darker with the clamp on, and within noise of unguided with it off. Under the light cache, which most
//! scenes use, it made no difference.

use std::collections::HashMap;

use boa_ray_scene::Scene;
use boa_ray_shade::luminance;
use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::light_cache::normal_bin;
use crate::{
    Bvh, Emitters, Frame, Rng, SamplerKind, camera_ray, cosine_hemisphere, dome_light, dome_pdf,
    dome_sample, light_radiance, occluded, offset, sample_light, shading_material, visible_hit,
};

/// Bins along cos θ and along φ.
const RES: usize = 16;
const BINS: usize = RES * RES;
/// A cell's width as a share of the image's width at its distance from the camera. Tuned on a room lit
/// through a window, against boa-ray's own converged image: 0.15 left less error than 0.06 or 0.3
const CELL: f32 = 0.15;
/// Training paths per pixel: more than 0.5 lowers the error, and past 2 little more for much more time
const PATHS_PER_PIXEL: u64 = 2;
/// The share of each cell's distribution spread evenly, so no direction the training missed is left
/// out: a tenth left more error than a fiftieth
const FLOOR: f32 = 0.02;
/// The smallest cell, in scene units; cells are this times a power of two.
const BASE: f32 = 1e-4;
/// A cell guides once this many samples have landed in it; fewer make a spiky histogram.
const MIN_SAMPLES: f32 = 64.0;
/// The share of a guided bounce that comes from the guide rather than the BSDF.
pub(crate) const GUIDE_SHARE: f32 = 0.5;

/// The learned distribution of arriving light, per cell.
pub(crate) struct Guide {
    cells: HashMap<u64, u32>,
    /// Per cell, `BINS` cumulative probabilities, the last 1.
    cdf: Vec<f32>,
    camera: Vec3,
    /// Cell size per unit of distance from the camera.
    size: f32,
}

/// One cell's distribution: `BINS` cumulative probabilities.
#[derive(Clone, Copy)]
pub(crate) struct Lobe<'a>(&'a [f32]);

impl Guide {
    /// The distribution at `p` on a surface facing `n`, if its cell learned one.
    pub(crate) fn at(&self, p: Vec3, n: Vec3) -> Option<Lobe<'_>> {
        let k = *self.cells.get(&cell_key(self.camera, self.size, p, n))? as usize;
        Some(Lobe(&self.cdf[k * BINS..(k + 1) * BINS]))
    }
}

impl Lobe<'_> {
    /// A world direction and its density per solid angle.
    pub(crate) fn sample(self, a: f32, b: f32) -> (Vec3, f32) {
        let bin = self.0.partition_point(|&c| c <= a).min(BINS - 1);
        let lo = if bin > 0 { self.0[bin - 1] } else { 0.0 };
        let p = self.0[bin] - lo;
        // The remainder of the bin choice places the point along cos θ
        let fz = ((a - lo) / p.max(1e-20)).clamp(0.0, 1.0);
        let (iz, iphi) = (bin / RES, bin % RES);
        let z = -1.0 + 2.0 * (iz as f32 + fz) / RES as f32;
        let phi = std::f32::consts::TAU * (iphi as f32 + b) / RES as f32 - std::f32::consts::PI;
        let r = (1.0 - z * z).max(0.0).sqrt();
        (
            Vec3::new(r * phi.cos(), r * phi.sin(), z),
            p * BINS as f32 / (4.0 * std::f32::consts::PI),
        )
    }

    /// The density of [`Lobe::sample`] choosing world direction `dir`.
    pub(crate) fn pdf(self, dir: Vec3) -> f32 {
        let bin = bin_of(dir);
        let lo = if bin > 0 { self.0[bin - 1] } else { 0.0 };
        (self.0[bin] - lo) * BINS as f32 / (4.0 * std::f32::consts::PI)
    }
}

fn bin_of(dir: Vec3) -> usize {
    let iz = (((dir.z.clamp(-1.0, 1.0) + 1.0) * 0.5 * RES as f32) as usize).min(RES - 1);
    let phi = dir.y.atan2(dir.x) + std::f32::consts::PI;
    let iphi = ((phi / std::f32::consts::TAU * RES as f32) as usize).min(RES - 1);
    iz * RES + iphi
}

fn level_of(camera: Vec3, size: f32, p: Vec3) -> i32 {
    ((size * (p - camera).length()).max(BASE) / BASE)
        .log2()
        .floor() as i32
}

/// A cell: where, and which way the surface faces (as the light cache's cells: a floor and the wall
/// beside it get their light from different halves of the sphere).
fn cell_key(camera: Vec3, size: f32, p: Vec3, n: Vec3) -> u64 {
    let level = level_of(camera, size, p);
    let i = (p / (BASE * 2f32.powi(level))).floor();
    let mut h = (level as u64 & 0xff) | ((normal_bin(n) as u64) << 8);
    for v in [i.x as i32, i.y as i32, i.z as i32] {
        h = (h ^ (v as u32 as u64))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(23);
    }
    h
}

/// A cell's samples while training: the light per bin (each sample's luminance over its density) and
/// how many samples.
struct Tally {
    bins: Vec<f32>,
    samples: f32,
}

type Tallies = HashMap<u64, Tally>;

/// Trains the scene's guide in three rounds of paths (a quarter, a quarter, a half), seeded by `seed`.
pub(crate) fn train(scene: &Scene, bvh: &Bvh, emitters: Option<&Emitters>, seed: u64) -> Guide {
    let camera = scene.camera.origin;
    let size = CELL * 2.0 * scene.camera.tan_half_fov;
    let pixels = scene.width as u64 * scene.height as u64;
    let paths = (pixels * PATHS_PER_PIXEL).clamp(16_384, 4_194_304);
    let mut guide = Guide {
        cells: HashMap::new(),
        cdf: Vec::new(),
        camera,
        size,
    };
    let mut tallies: Tallies = HashMap::new();
    let mut done = 0;
    for (round, share) in [1u64, 1, 2].into_iter().enumerate() {
        let count = paths * share / 4;
        let steer = (round > 0).then_some(&guide);
        let chunks = (rayon::current_num_threads() as u64 * 4).max(1);
        let round_tallies = (0..chunks)
            .into_par_iter()
            .map(|chunk| {
                let mut t: Tallies = HashMap::new();
                for i in (done + chunk * count / chunks)..(done + (chunk + 1) * count / chunks) {
                    let mut rng = Rng::new(
                        SamplerKind::Random,
                        i ^ 0x6A1D_E5ED ^ seed.rotate_left(17),
                        0,
                    );
                    train_path(scene, bvh, emitters, steer, camera, size, &mut rng, &mut t);
                }
                t
            })
            .reduce(HashMap::new, merge);
        tallies = merge(tallies, round_tallies);
        done += count;
        guide = finish(&tallies, camera, size);
    }
    guide
}

fn merge(mut a: Tallies, b: Tallies) -> Tallies {
    for (k, t) in b {
        match a.get_mut(&k) {
            Some(s) => {
                for (x, y) in s.bins.iter_mut().zip(&t.bins) {
                    *x += *y;
                }
                s.samples += t.samples;
            }
            None => {
                a.insert(k, t);
            }
        }
    }
    a
}

/// The guide from the tallies: each cell's histogram, `FLOOR` of it spread evenly, as cumulative
/// probabilities. Not blurred across neighbouring bins: that spread a window's light over nine bins,
/// and a 3 × 3 blur left more error in a room lit through a window.
fn finish(tallies: &Tallies, camera: Vec3, size: f32) -> Guide {
    let mut guide = Guide {
        cells: HashMap::new(),
        cdf: Vec::new(),
        camera,
        size,
    };
    for (&key, t) in tallies {
        if t.samples < MIN_SAMPLES {
            continue;
        }
        let total: f32 = t.bins.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            continue;
        }
        guide.cells.insert(key, (guide.cdf.len() / BINS) as u32);
        let mut acc = 0.0;
        for v in &t.bins {
            acc += (1.0 - FLOOR) * v / total + FLOOR / BINS as f32;
            guide.cdf.push(acc);
        }
        let last = guide.cdf.len() - 1;
        guide.cdf[last] = 1.0;
    }
    guide
}

/// One path vertex while training.
struct Vertex {
    p: Vec3,
    n: Vec3,
    /// Diffuse albedo
    albedo: Vec3,
    /// Irradiance from sampling the lights and the dome here
    direct: Vec3,
    /// Where the path went next, cos / density of that direction, and the density
    next: Vec3,
    cos_over_pdf: f32,
    pdf: f32,
    /// The dome's radiance where the path left the scene from here, MIS-weighted
    sky: Vec3,
    survive: f32,
}

/// Records one sample of arriving light at `p`: direction `dir`, light `l` over its density `pdf`.
/// A sample that found no light counts too: it says less light arrives from there. Each sample
/// counts by the cosine to the surface's normal `n`, so a cell's distribution is the light a diffuse
/// surface there receives, by direction (radiance alone sent bounces at grazing sky and left open
/// scenes noisier).
fn record(
    t: &mut Tallies,
    at: (Vec3, Vec3),
    dir: Vec3,
    value: f32,
    rng: &mut Rng,
    grid: (Vec3, f32),
) {
    let ((p, n), (camera, size)) = (at, grid);
    let value = value * dir.dot(n).max(0.0);
    let value = if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    };
    // Recorded at a point jittered within a cell around `p`: neighbouring cells share samples
    let cell = BASE * 2f32.powi(level_of(camera, size, p));
    let (a, b) = rng.next_2d();
    let jitter = (Vec3::new(a, b, rng.next()) - Vec3::splat(0.5)) * cell;
    let tally = t
        .entry(cell_key(camera, size, p + jitter, n))
        .or_insert_with(|| Tally {
            bins: vec![0.0; BINS],
            samples: 0.0,
        });
    tally.bins[bin_of(dir)] += value;
    tally.samples += 1.0;
}

/// One training path: diffuse bounces (half from `steer` where it has learned a cell), each vertex
/// sampling the lights and the dome once; then, from the last vertex back, the light that arrived
/// along each direction taken is recorded at the vertex it left.
#[allow(clippy::too_many_arguments)] // a path's scene and where it records
fn train_path(
    scene: &Scene,
    bvh: &Bvh,
    emitters: Option<&Emitters>,
    steer: Option<&Guide>,
    camera: Vec3,
    size: f32,
    rng: &mut Rng,
    t: &mut Tallies,
) {
    const DEPTH: usize = 6;
    let (u, v) = rng.next_2d();
    let mut ray = camera_ray(
        &scene.camera,
        scene.width,
        scene.height,
        u * scene.width as f32,
        v * scene.height as f32,
    );
    let mut path: Vec<Vertex> = Vec::with_capacity(DEPTH);
    for k in 0..DEPTH {
        let Some(hit) = visible_hit(scene, bvh, &ray, false) else {
            if let (Some(last), Some(dome)) = (path.last_mut(), scene.dome.as_ref())
                && dome.affects_diffuse
            {
                // Weighed against having sampled the dome directly at that vertex (balance heuristic)
                let l = dome_light(scene, dome, ray.dir);
                let w = last.pdf / (last.pdf + dome_pdf(scene, dome, ray.dir));
                last.sky = l * w;
            }
            break;
        };
        let tri = &bvh.triangle(scene, &hit);
        if scene.materials[tri.material as usize]
            .matte
            .is_some_and(|m| m.for_secondary_rays)
        {
            break;
        }
        let p = tri.v0 + tri.e1 * hit.u + tri.e2 * hit.v;
        let n = if tri.normal.dot(ray.dir) < 0.0 {
            tri.normal
        } else {
            -tri.normal
        };
        let material = shading_material(scene, tri, hit.u, hit.v, &crate::ShadeAt::default());
        let frame = Frame::from_normal(n);
        let albedo = material.diffuse_albedo(frame.to_local(-ray.dir));
        let lobe = steer.and_then(|g| g.at(p, n));
        // The density this vertex's bounce gives a direction: cosine, or half guide, half cosine
        let bounce_pdf = |dir: Vec3| {
            let cos = dir.dot(n).max(0.0) * std::f32::consts::FRAC_1_PI;
            match lobe {
                Some(l) => GUIDE_SHARE * l.pdf(dir) + (1.0 - GUIDE_SHARE) * cos,
                None => cos,
            }
        };

        // Each light once, for the light this vertex passes back; not recorded: the render samples a
        // light directly, and guiding bounces to it too only took them from elsewhere (a scene lit by
        // two rectangle lights had more error with them recorded, none without). The
        // dome is recorded: sampling it can't see that walls hide most of it.
        let mut direct = Vec3::ZERO;
        if let Some(sample) = emitters.and_then(|e| e.sample(scene, p, rng)) {
            let shadow = crate::Ray {
                origin: offset(p, n),
                dir: sample.wi,
            };
            let cos = sample.wi.dot(n);
            if cos > 0.0 && !occluded(scene, bvh, &shadow, sample.dist * (1.0 - 1e-3)) {
                direct += sample.radiance * (cos / sample.pdf);
            }
        }
        for (li, light) in scene.lights.iter().enumerate() {
            if !light.affects_diffuse {
                continue;
            }
            let (a, b) = rng.next_2d();
            let (q, ls, lt, area_pdf) = sample_light(scene, li, a, b);
            let to = q - p;
            let dist2 = to.length_squared();
            let dist = dist2.sqrt();
            let wi = to / dist;
            let cos_surface = wi.dot(n);
            let cos_light = if light.two_sided {
                wi.dot(light.normal).abs()
            } else {
                -wi.dot(light.normal)
            };
            let shadow = crate::Ray {
                origin: offset(p, n),
                dir: wi,
            };
            if light.contains(ls, lt)
                && cos_surface > 0.0
                && cos_light > 0.0
                && area_pdf > 0.0
                && !occluded(scene, bvh, &shadow, dist * (1.0 - 1e-4))
            {
                let l = light_radiance(scene, light, ls, lt) * light.spread(cos_light);
                direct += l * (cos_surface * cos_light / (area_pdf * dist2));
            }
        }
        // The dome once, weighed against the bounce reaching it
        if let Some(dome) = scene.dome.as_ref().filter(|d| d.affects_diffuse) {
            let (a, b) = rng.next_2d();
            let (wi, pdf) = dome_sample(scene, dome, a, b);
            let cos = wi.dot(n);
            if pdf > 0.0 && cos > 0.0 {
                let both = pdf + bounce_pdf(wi);
                let shadow = crate::Ray {
                    origin: offset(p, n),
                    dir: wi,
                };
                let value = if occluded(scene, bvh, &shadow, f32::INFINITY) {
                    0.0
                } else {
                    let l = dome_light(scene, dome, wi);
                    direct += l * (cos / both);
                    luminance(l) / both
                };
                record(t, (p, n), wi, value, rng, (camera, size));
            }
        }

        for light in &scene.point_lights {
            if !light.affects_diffuse {
                continue;
            }
            let Some((wi, dist, irradiance)) = light.towards_sampled(p, || rng.next_2d()) else {
                continue;
            };
            let cos = wi.dot(n);
            let t_max = if dist.is_finite() {
                dist * (1.0 - 1e-4)
            } else {
                f32::INFINITY
            };
            let shadow = crate::Ray {
                origin: offset(p, n),
                dir: wi,
            };
            if cos > 0.0 && !(light.shadows && occluded(scene, bvh, &shadow, t_max)) {
                direct += irradiance * cos;
            }
        }

        // On, half by the guide where it has learned this cell
        let (a, b) = rng.next_2d();
        let dir = match lobe {
            Some(l) if rng.next() < GUIDE_SHARE => l.sample(a, b).0,
            _ => frame.to_world(cosine_hemisphere(Vec2::new(a, b))),
        };
        let pdf = bounce_pdf(dir);
        let cos = dir.dot(n);
        path.push(Vertex {
            p,
            n,
            albedo,
            direct,
            next: dir,
            cos_over_pdf: if pdf > 0.0 { cos.max(0.0) / pdf } else { 0.0 },
            pdf,
            sky: Vec3::ZERO,
            survive: 1.0,
        });
        if cos <= 0.0 || pdf <= 0.0 {
            break;
        }
        if k >= 2 {
            let q = albedo.max_element().clamp(0.05, 0.95);
            if rng.next() >= q {
                break;
            }
            if let Some(v) = path.last_mut() {
                v.survive = 1.0 / q;
            }
        }
        ray = crate::Ray {
            origin: offset(p, n),
            dir,
        };
    }

    // From the last vertex back: the radiance leaving each vertex (diffusely) is what arrived at the
    // one before it along the direction it took
    let mut leaving: Option<Vec3> = None;
    for v in path.iter().rev() {
        let arrived = match leaving {
            Some(l) => l,
            None => v.sky,
        };
        if v.pdf > 0.0 {
            record(
                t,
                (v.p, v.n),
                v.next,
                luminance(arrived) / v.pdf,
                rng,
                (camera, size),
            );
        }
        let e = v.direct + arrived * (v.cos_over_pdf * v.survive);
        leaving = Some(v.albedo * std::f32::consts::FRAC_1_PI * e);
    }
}
