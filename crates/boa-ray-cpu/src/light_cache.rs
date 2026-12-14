//! The light cache: bounced light read from a cache instead of traced, as V-Ray's light cache
//! secondary engine does. Used wherever the scene asks
//! for it, unless `Settings::light_cache` is off.
//!
//! Before the render, paths are traced from the camera through random pixels; at each vertex the
//! irradiance arriving there is estimated (each light sampled once, then the rest of the path bounced
//! diffusely, with the next vertex's own irradiance times its diffuse albedo), and added to a cell of a
//! hashed grid in world space. A cell is `sample_size` of the image width wide at its distance from
//! the camera, as V-Ray's screen-space cells, and only takes samples whose normal points the same
//! way. A path passes through glass and part-transparent surfaces on its way, tinted by them. During
//! the render, from the first bounce on, a path's diffuse lobe reads the irradiance there
//! from the cell (blended with its neighbours) instead of sampling the lights and bouncing on; its
//! specular lobe goes on as before (`trace_from`).

use std::collections::HashMap;

use boa_ray_scene::Scene;
use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::{
    Bvh, Emitters, Frame, Media, Rng, SamplerKind, beer, camera_ray, cosine_hemisphere, dome_light,
    dome_pdf, dome_sample, hit_light, light_radiance, offset, power_heuristic, sample_light,
    shading_material, shadow_transmittance, visible_hit,
};

/// The smallest cell, in scene units; cells are this times a power of two.
const BASE: f32 = 1e-4;

/// The irradiance arriving across the scene's surfaces, in cells of a hashed grid in world space whose
/// size grows with the distance from the camera (`size` × distance). Each cell holds the sum of its
/// samples' irradiance, each light's share of it when the scene has light selects (for LightMix), and
/// how many samples landed there.
pub(crate) struct LightCache {
    cells: HashMap<u64, u32>,
    irradiance: Vec<Vec3>,
    /// `lights` entries per cell; `lights` is 0 without light selects
    per_light: Vec<Vec3>,
    samples: Vec<f32>,
    pub(crate) lights: usize,
    camera: Vec3,
    /// Cell size per unit of distance from the camera.
    size: f32,
}

/// The irradiance at `p` on the side `n` faces; each light's share of it into `lights` (as many as the cache has).
/// The caller's buffer: a vector a lookup cost every bounce of every sample an allocation.
pub(crate) fn lookup(cache: &LightCache, p: Vec3, n: Vec3, lights: &mut [Vec3]) -> Option<Vec3> {
    let size = cache.size * (p - cache.camera).length();
    let level = (size.max(BASE) / BASE).log2().floor() as i32;
    let bin = normal_bin(n);
    let cell = BASE * 2f32.powi(level);
    let f = p / cell - Vec3::splat(0.5);
    let i0 = f.floor();
    let t = f - i0;
    let (mut e, mut w) = (Vec3::ZERO, 0.0);
    lights.fill(Vec3::ZERO);
    for corner in 0..8 {
        let d = Vec3::new(
            (corner & 1) as f32,
            ((corner >> 1) & 1) as f32,
            ((corner >> 2) & 1) as f32,
        );
        let weight = (d * t + (Vec3::ONE - d) * (Vec3::ONE - t)).element_product();
        let idx = ints(i0 + d);
        let Some(&k) = cache.cells.get(&key(level, idx, bin)) else {
            continue;
        };
        let k = k as usize;
        let mean = 1.0 / cache.samples[k];
        e += cache.irradiance[k] * (mean * weight);
        for (l, acc) in lights.iter_mut().enumerate() {
            *acc += cache.per_light[k * cache.lights + l] * (mean * weight);
        }
        w += weight;
    }
    // A sparse corner of the cache is traced instead
    if w <= 0.05 {
        return None;
    }
    for acc in lights.iter_mut() {
        *acc /= w;
    }
    Some(e / w)
}

/// The width of the cache's cells at `p`.
pub(crate) fn cell_size(cache: &LightCache, p: Vec3) -> f32 {
    cache.size * (p - cache.camera).length()
}

/// Which way a normal mostly points: ±x, ±y, ±z.
pub(crate) fn normal_bin(n: Vec3) -> u8 {
    let a = n.abs();
    let axis = if a.x >= a.y && a.x >= a.z {
        0
    } else if a.y >= a.z {
        1
    } else {
        2
    };
    2 * axis + u8::from(n[axis as usize] < 0.0)
}

fn ints(v: Vec3) -> [i32; 3] {
    [v.x as i32, v.y as i32, v.z as i32]
}

fn key(level: i32, cell: [i32; 3], bin: u8) -> u64 {
    let mut h = (level as u64 & 0xff) | ((bin as u64) << 8);
    for v in cell {
        h = (h ^ (v as u32 as u64))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(23);
    }
    h
}

/// One path vertex of the cache's pre-pass.
struct Vertex {
    p: Vec3,
    n: Vec3,
    /// Irradiance from sampling the lights here, in total and per light
    direct: Vec3,
    /// What the vertex reflects diffusely of the irradiance it gets, for the vertex before it
    albedo: Vec3,
    /// What the way here from the vertex before lets through (glass, fog), for that vertex
    carry: Vec3,
    /// π × the radiance the vertex emits, in the irradiance it sends the vertex before
    emission: Vec3,
    /// The environment's irradiance when the path left the scene from here
    sky: Vec3,
    /// 1 / the Russian roulette survival probability of the step from here
    survive: f32,
}

struct Cell {
    irradiance: Vec3,
    per_light: Vec<Vec3>,
    samples: f32,
}

/// The scene's light cache, from paths seeded by `seed`; None when the scene traces every bounce.
pub(crate) fn build(
    scene: &Scene,
    bvh: &Bvh,
    emitters: Option<&Emitters>,
    seed: u64,
) -> Option<LightCache> {
    build_part(scene, bvh, emitters, seed, 0, 1)
}

/// Part `part` of `parts` of the cache: every `parts`-th of its paths. Each path is seeded by its own
/// index, so the parts [`LightCache::merge`]d are the cache [`build`] makes, whichever thread or Web
/// Worker built each part.
pub(crate) fn build_part(
    scene: &Scene,
    bvh: &Bvh,
    emitters: Option<&Emitters>,
    seed: u64,
    part: u64,
    parts: u64,
) -> Option<LightCache> {
    let settings = scene.light_cache?;
    let parts = parts.max(1);
    // Each light's share only matters to light selects
    let lights = if scene.light_selects.is_empty() {
        0
    } else {
        scene.light_count()
    };
    let pixels = scene.width as u64 * scene.height as u64;
    let paths = (settings.subdivs as u64 * settings.subdivs as u64)
        .min(pixels)
        .max(1);
    // The scene's own depth (V-Ray's default is 100): every vertex stores what its path brings back, so
    // capped at 16, a vertex 10 bounces in stored 6 bounces of light, and a closed room came out dark
    let depth = settings.depth as usize;
    let camera = scene.camera.origin;
    let size = settings.sample_size * 2.0 * scene.camera.tan_half_fov;

    // A few large chunks, each into its own map, then merged: a fold per path range made thousands of
    // maps to merge (17 s for 4M paths)
    let chunks = (rayon::current_num_threads() as u64 * 4).max(1);
    let cells: HashMap<u64, Cell> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut cells: HashMap<u64, Cell> = HashMap::new();
            for i in (chunk * paths / chunks)..((chunk + 1) * paths / chunks) {
                if i % parts != part {
                    continue;
                }
                let mut rng = Rng::new(
                    SamplerKind::Random,
                    i ^ 0x51ED_C0DE ^ seed.rotate_left(29),
                    0,
                );
                let (u, v) = rng.next_2d();
                let ray = camera_ray(
                    &scene.camera,
                    scene.width,
                    scene.height,
                    u * scene.width as f32,
                    v * scene.height as f32,
                );
                let (path, direct_l) =
                    trace_path(scene, bvh, emitters, ray, depth, lights > 0, &mut rng);
                // From the last vertex back: each vertex's irradiance is its direct light plus what the
                // next vertex reflects of its own (or the sky, where the path left)
                let mut next = Vec3::ZERO;
                let mut next_l = vec![Vec3::ZERO; lights];
                for (k, v) in path.iter().enumerate().rev() {
                    // What the bounce brought back, the sky included, is weighed by its survival: without
                    // that, a closed room's window light past the third bounce came back short by the
                    // walls' albedo (the cache a little under the traced render)
                    let bounced = match path.get(k + 1) {
                        Some(nv) => (nv.albedo * next + nv.emission) * nv.carry,
                        None => v.sky,
                    } * v.survive;
                    let e = v.direct + bounced;
                    let mut e_l = direct_l[k * lights..(k + 1) * lights].to_vec();
                    if let Some(nv) = path.get(k + 1) {
                        for (a, b) in e_l.iter_mut().zip(&next_l) {
                            *a += nv.albedo * *b * nv.carry * v.survive;
                        }
                    }
                    let distance = (v.p - camera).length();
                    let level = ((size * distance).max(BASE) / BASE).log2().floor() as i32;
                    let cell = BASE * 2f32.powi(level);
                    let idx = ints((v.p / cell).floor());
                    let c = cells
                        .entry(key(level, idx, normal_bin(v.n)))
                        .or_insert_with(|| Cell {
                            irradiance: Vec3::ZERO,
                            per_light: vec![Vec3::ZERO; lights],
                            samples: 0.0,
                        });
                    c.irradiance += e;
                    for (a, b) in c.per_light.iter_mut().zip(&e_l) {
                        *a += *b;
                    }
                    c.samples += 1.0;
                    next = e;
                    next_l = e_l;
                }
            }
            cells
        })
        .reduce(HashMap::new, |mut a, b| {
            for (k, c) in b {
                match a.get_mut(&k) {
                    Some(t) => {
                        t.irradiance += c.irradiance;
                        for (x, y) in t.per_light.iter_mut().zip(&c.per_light) {
                            *x += *y;
                        }
                        t.samples += c.samples;
                    }
                    None => {
                        a.insert(k, c);
                    }
                }
            }
            a
        });

    let mut cache = LightCache {
        cells: HashMap::new(),
        irradiance: Vec::new(),
        per_light: Vec::new(),
        samples: Vec::new(),
        lights,
        camera,
        size,
    };
    for (k, c) in cells {
        cache.add(k, c.irradiance, &c.per_light, c.samples);
    }
    Some(cache)
}

impl LightCache {
    /// Adds samples to the cell `key`, creating it if needed.
    fn add(&mut self, key: u64, irradiance: Vec3, per_light: &[Vec3], samples: f32) {
        match self.cells.get(&key) {
            Some(&k) => {
                let k = k as usize;
                self.irradiance[k] += irradiance;
                let shares = &mut self.per_light[k * self.lights..(k + 1) * self.lights];
                for (a, b) in shares.iter_mut().zip(per_light) {
                    *a += *b;
                }
                self.samples[k] += samples;
            }
            None => {
                self.cells.insert(key, self.samples.len() as u32);
                self.irradiance.push(irradiance);
                self.per_light.extend_from_slice(per_light);
                self.samples.push(samples);
            }
        }
    }

    /// Adds another part's cells (from [`build_part`] for the same scene and seed).
    pub(crate) fn merge(&mut self, other: &LightCache) {
        for (&key, &k) in &other.cells {
            let k = k as usize;
            let shares = &other.per_light[k * other.lights..(k + 1) * other.lights];
            self.add(key, other.irradiance[k], shares, other.samples[k]);
        }
    }

    /// The cache as bytes, to pass between Web Workers: a header (the lights' count, the camera, the
    /// cell scale), then per cell its key, sample count, irradiance and each light's share; all
    /// little-endian.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20 + self.samples.len() * (24 + 12 * self.lights));
        out.extend_from_slice(&(self.lights as u32).to_le_bytes());
        for v in [self.camera.x, self.camera.y, self.camera.z, self.size] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for (&key, &k) in &self.cells {
            let k = k as usize;
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&self.samples[k].to_le_bytes());
            let shares = &self.per_light[k * self.lights..(k + 1) * self.lights];
            for v in std::iter::once(&self.irradiance[k]).chain(shares) {
                for c in v.to_array() {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        out
    }

    /// Reads [`LightCache::to_bytes`]; None if the bytes aren't a whole cache.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<LightCache> {
        let f32_at = |at: usize| Some(f32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
        let vec_at = |at: usize| Some(Vec3::new(f32_at(at)?, f32_at(at + 4)?, f32_at(at + 8)?));
        let lights = u32::from_le_bytes(bytes.get(0..4)?.try_into().ok()?) as usize;
        let mut cache = LightCache {
            cells: HashMap::new(),
            irradiance: Vec::new(),
            per_light: Vec::new(),
            samples: Vec::new(),
            lights,
            camera: vec_at(4)?,
            size: f32_at(16)?,
        };
        let cell = 24 + 12 * lights;
        if !(bytes.len() - 20).is_multiple_of(cell) {
            return None;
        }
        let mut shares = Vec::with_capacity(lights);
        for at in (20..bytes.len()).step_by(cell) {
            let key = u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?);
            shares.clear();
            for l in 0..lights {
                shares.push(vec_at(at + 24 + 12 * l)?);
            }
            cache.add(key, vec_at(at + 12)?, &shares, f32_at(at + 8)?);
        }
        Some(cache)
    }
}

/// One pre-pass path: its vertices, and each vertex's direct irradiance per light (`lights` entries
/// per vertex). Rays see what secondary rays see; lights aren't hit, only sampled.
fn trace_path(
    scene: &Scene,
    bvh: &Bvh,
    emitters: Option<&Emitters>,
    mut ray: crate::Ray,
    depth: usize,
    per_light: bool,
    rng: &mut Rng,
) -> (Vec<Vertex>, Vec<Vec3>) {
    let lights = if per_light { scene.light_count() } else { 0 };
    let reflect_caustics = scene.light_cache.is_some_and(|c| c.reflect_caustics);
    let mut path: Vec<Vertex> = Vec::new();
    let mut direct_l = Vec::new();
    let mut media = Media::default();
    // What's been passed since the last vertex, and how many surfaces
    let mut carry = Vec3::ONE;
    let mut passes = 0;
    // Through glass shadow rays stop at, light is only reached by going on: a caustic. Through glass
    // they pass, the vertex's shadow rays already counted it
    let (mut through_glass, mut caustic) = (false, false);
    let mut k = 0;
    while k < depth {
        let hit = visible_hit(scene, bvh, &ray, false);
        if let Some(medium) = media.current(scene) {
            carry *= beer(medium, hit.map_or(f32::INFINITY, |h| h.t));
        }
        if caustic && let Some(last) = path.last_mut() {
            let last: &mut Vertex = last;
            let t_geom = hit.map_or(f32::INFINITY, |h| h.t);
            for light in scene.lights.iter().filter(|l| l.affects_diffuse) {
                if let Some((_, _, s, t)) = hit_light(light, &ray, t_geom) {
                    let spread = light.spread(ray.dir.dot(light.normal).abs());
                    last.sky += light_radiance(scene, light, s, t)
                        * (std::f32::consts::PI * spread)
                        * carry;
                }
            }
        }
        let Some(hit) = hit else {
            // Left the scene: the dome's light as irradiance (π × radiance for a cosine-sampled
            // direction), weighed against having sampled the dome directly at that vertex
            if let (Some(last), Some(dome)) = (path.last_mut(), scene.dome.as_ref())
                && dome.affects_diffuse
            {
                let last: &mut Vertex = last;
                let cos = ray.dir.dot(last.n).max(0.0);
                let w = if caustic {
                    1.0
                } else if through_glass {
                    0.0
                } else {
                    power_heuristic(
                        cos * std::f32::consts::FRAC_1_PI,
                        dome_pdf(scene, dome, ray.dir),
                    )
                };
                last.sky += std::f32::consts::PI * dome_light(scene, dome, ray.dir) * w * carry;
            }
            break;
        };
        let mut hit_triangle = bvh.triangle(scene, &hit);
        let named_material = hit_triangle.material;
        if !scene.materials[hit_triangle.material as usize].is_plain() {
            let flip = hit_triangle.normal.dot(ray.dir) > 0.0;
            // A ray that came through glass or off a mirror isn't a GI ray
            carry *= crate::resolve_material(
                scene,
                &mut hit_triangle,
                hit.u,
                hit.v,
                flip,
                !through_glass,
                rng,
            );
        }
        let tri = &hit_triangle;
        let surface = &scene.materials[tri.material as usize];
        if surface.matte.is_some_and(|m| m.for_secondary_rays) {
            break;
        }
        let p = tri.v0 + tri.e1 * hit.u + tri.e2 * hit.v;
        // A light isn't an object: its light is sampled, and the path goes on through it
        if surface.light.is_some() {
            if passes >= 32 {
                break;
            }
            passes += 1;
            ray.origin = offset(p, ray.dir);
            continue;
        }
        let n = if tri.normal.dot(ray.dir) < 0.0 {
            tri.normal
        } else {
            -tri.normal
        };
        let mut material = shading_material(scene, tri, hit.u, hit.v, &crate::ShadeAt::default());
        let flip = tri.normal.dot(ray.dir) > 0.0;
        material.backside = flip;
        material.prepare();
        let frame = Frame::from_normal(n);
        let wo = frame.to_local(-ray.dir);

        // On through what isn't there, and through glass, by each one's share as a chance
        if passes < 32 {
            if material.opacity != Vec3::ONE {
                let there = boa_ray_shade::luminance(material.opacity).clamp(0.0, 1.0);
                if rng.next() >= there {
                    carry *= (Vec3::ONE - material.opacity) / (1.0 - there).max(1e-4);
                    passes += 1;
                    ray.origin = offset(p, -n);
                    continue;
                }
                carry *= material.opacity / there.max(1e-4);
            }
            let share = boa_ray_shade::luminance(material.shadow_transmittance()).clamp(0.0, 1.0);
            if share > 0.0 {
                if rng.next() < share {
                    let (a, b) = rng.next_2d();
                    if let Some(s) = material.sample_through(wo, Vec2::new(a, b)) {
                        carry *= s.f * s.wi.z.abs() / share;
                        passes += 1;
                        through_glass = true;
                        caustic |= !surface.affects_shadows;
                        if s.crossed {
                            if flip {
                                media.leave(named_material);
                            } else if surface.medium.is_some() {
                                media.enter(named_material);
                            }
                        }
                        let dir = frame.to_world(s.wi);
                        ray = crate::Ray {
                            origin: offset(p, if s.wi.z < 0.0 { -n } else { n }),
                            dir,
                        };
                        continue;
                    }
                    break;
                }
                carry /= 1.0 - share;
            }
            // The light it reflects towards the vertex before: on through a reflection, by the chance
            // of the lobes other than the diffuse. This vertex then counts for nothing else
            if reflect_caustics && !path.is_empty() && share <= 0.0 {
                let chance = material.specular_share(wo);
                if chance > 0.0 {
                    if rng.next() < chance {
                        let lobe = rng.next();
                        let (a, b) = rng.next_2d();
                        let Some(s) = material.sample_specular(wo, lobe, Vec2::new(a, b)) else {
                            break;
                        };
                        carry *= s.f * s.wi.z.abs() / (s.pdf * chance);
                        passes += 1;
                        through_glass = true;
                        caustic = true;
                        ray = crate::Ray {
                            origin: offset(p, n),
                            dir: frame.to_world(s.wi),
                        };
                        continue;
                    }
                    carry /= 1.0 - chance;
                }
            }
        }
        let albedo = material.diffuse_albedo(wo);
        // What it emits, for the vertex before: weighed against that vertex sampling it directly
        let emission = match (surface.emission_gi, path.last(), emitters) {
            (false, _, _) | (_, None, _) => Vec3::ZERO,
            (true, Some(_), _) if caustic => material.emission * std::f32::consts::PI,
            (true, Some(prev), Some(e)) => {
                let cos = ray.dir.dot(prev.n).max(0.0);
                let w = power_heuristic(
                    cos * std::f32::consts::FRAC_1_PI,
                    e.pdf(
                        surface,
                        (p - prev.p).length(),
                        ray.dir.dot(tri.normal).abs(),
                    ),
                );
                material.emission * (std::f32::consts::PI * w)
            }
            (true, Some(_), None) => material.emission * std::f32::consts::PI,
        };

        // Irradiance from each light, one sample each
        let mut direct = Vec3::ZERO;
        if lights > 0 {
            direct_l.resize(direct_l.len() + lights, Vec3::ZERO);
        }
        let first_light = direct_l.len().saturating_sub(lights);
        if let Some(sample) = emitters.and_then(|e| e.sample(scene, p, rng)) {
            let cos = sample.wi.dot(n);
            let shadow = crate::Ray {
                origin: offset(p, n),
                dir: sample.wi,
            };
            if cos > 0.0
                && sample.surface.light.is_none_or(|l| l.affects_diffuse)
                && let Some(tr) =
                    shadow_transmittance(scene, bvh, &shadow, sample.dist * (1.0 - 1e-3))
            {
                let w = power_heuristic(sample.pdf, cos * std::f32::consts::FRAC_1_PI);
                let e = tr * sample.radiance * (cos * w / sample.pdf);
                direct += e;
                if let Some(l) = sample.surface.light.filter(|_| per_light) {
                    direct_l[first_light + l.index] += e;
                }
            }
        }
        for (li, light) in scene.lights.iter().enumerate() {
            let mut e = Vec3::ZERO;
            if light.affects_diffuse {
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
                if light.contains(ls, lt)
                    && cos_surface > 0.0
                    && cos_light > 0.0
                    && let Some(tr) = shadow_transmittance(
                        scene,
                        bvh,
                        &crate::Ray {
                            origin: offset(p, n),
                            dir: wi,
                        },
                        dist * (1.0 - 1e-4),
                    )
                {
                    e = tr
                        * light_radiance(scene, light, ls, lt)
                        * (light.spread(cos_light) * cos_surface * cos_light / (dist2 * area_pdf));
                }
            }
            direct += e;
            if per_light {
                direct_l[first_light + li] = e;
            }
        }
        for (pi, light) in scene.point_lights.iter().enumerate() {
            let mut e = Vec3::ZERO;
            if light.affects_diffuse
                && let Some((wi, dist, irradiance)) = light.towards_sampled(p, || rng.next_2d())
            {
                let cos_surface = wi.dot(n);
                let t_max = if dist.is_finite() {
                    dist * (1.0 - 1e-4)
                } else {
                    f32::INFINITY
                };
                let ray = crate::Ray {
                    origin: offset(p, n),
                    dir: wi,
                };
                if cos_surface > 0.0 {
                    let tr = if light.shadows {
                        shadow_transmittance(scene, bvh, &ray, t_max)
                    } else {
                        Some(Vec3::ONE)
                    };
                    if let Some(tr) = tr {
                        e = tr * irradiance * cos_surface;
                    }
                }
            }
            direct += e;
            if per_light {
                direct_l[first_light + scene.lights.len() + pi] = e;
            }
        }
        // The dome, sampled by its brightness (an HDRI's sun), weighed against reaching it by the
        // diffuse bounce: left to the bounce alone, a cell got the sky from one random direction per
        // path, and an HDRI's sun made blotches
        if let Some(dome) = scene.dome.as_ref().filter(|d| d.affects_diffuse) {
            let (a, b) = rng.next_2d();
            let (wi, pdf) = dome_sample(scene, dome, a, b);
            let cos = wi.dot(n);
            if pdf > 0.0
                && cos > 0.0
                && let Some(tr) = shadow_transmittance(
                    scene,
                    bvh,
                    &crate::Ray {
                        origin: offset(p, n),
                        dir: wi,
                    },
                    f32::INFINITY,
                )
            {
                let w = power_heuristic(pdf, cos * std::f32::consts::FRAC_1_PI);
                direct += tr * dome_light(scene, dome, wi) * (cos * w / pdf);
            }
        }
        debug_assert_eq!(direct_l.len(), (k + 1) * lights);
        path.push(Vertex {
            p,
            n,
            direct,
            albedo,
            carry,
            emission,
            sky: Vec3::ZERO,
            survive: 1.0,
        });
        // On diffusely, with Russian roulette past the third vertex by the albedo
        if k >= 3 {
            let q = albedo.max_element().clamp(0.05, 0.95);
            if rng.next() >= q {
                break;
            }
            if let Some(v) = path.last_mut() {
                v.survive = 1.0 / q;
            }
        }
        let (a, b) = rng.next_2d();
        ray = crate::Ray {
            origin: offset(p, n),
            dir: frame.to_world(cosine_hemisphere(Vec2::new(a, b))),
        };
        carry = Vec3::ONE;
        passes = 0;
        through_glass = false;
        caustic = false;
        k += 1;
    }
    (path, direct_l)
}
