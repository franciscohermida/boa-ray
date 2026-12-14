//! Sampling and evaluating the lights: rectangles and the dome.

use super::*;

/// Whether next-event estimation samples `light` from `p` by the solid angle it fills
/// ([`spherical`]) rather than by area: for an untextured rectangle closer than twice its size. There
/// it pays (a big softbox close by: less error for the time); for a small or distant light its setup
/// costs more than it saves (10% more on the Cornell box when used everywhere), and a textured light is
/// sampled by its texture instead (a photographed softbox, whose noise is the texture).
pub(crate) fn solid_angle_sampled(light: &RectLight, p: Vec3) -> bool {
    if light.disc || light.texture.is_some() {
        return false;
    }
    let centre = light.corner + 0.5 * (light.u + light.v);
    let size = light.u.length().max(light.v.length());
    (p - centre).length_squared() < 4.0 * size * size
}

/// Light `li`'s importance map, if it has a texture; all lights' maps are built on first use.
pub fn light_map(scene: &Scene, li: usize) -> Option<&LightMap> {
    scene
        .light_maps
        .get_or_init(|| {
            scene
                .lights
                .iter()
                .map(|l| build_light_map_with(scene, l, false))
                .collect()
        })
        .get(li)?
        .as_ref()
}

/// The texture's luminance over a `texture_resolution` grid, 2×2 points per cell: a thin bright tube
/// narrower than a cell still shows. Cells off a disc light weigh nothing (its samples there are
/// rejected).
pub(crate) fn build_light_map(scene: &Scene, light: &RectLight) -> Option<LightMap> {
    build_light_map_with(scene, light, true)
}

/// [`build_light_map`], with rayon or without (inside a lazy initializer, see [`prepare_with`]).
pub(crate) fn build_light_map_with(
    scene: &Scene,
    light: &RectLight,
    parallel: bool,
) -> Option<LightMap> {
    light.texture?;
    let n = light.texture_resolution.clamp(8, 128) as usize;
    let cell = |k: usize| {
        let (i, j) = ((k % n) as f32, (k / n) as f32);
        let mut sum = 0.0;
        for (di, dj) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
            let (s, t) = ((i + di) / n as f32, (j + dj) / n as f32);
            if light.contains(s, t) {
                sum += boa_ray_shade::luminance(light_radiance(scene, light, s, t)).max(0.0);
            }
        }
        sum
    };
    let weights: Vec<f32> = if parallel {
        (0..n * n).into_par_iter().map(cell).collect()
    } else {
        (0..n * n).map(cell).collect()
    };
    LightMap::new(n, n, &weights)
}

/// A point on light `li` from two uniform numbers: (point, s, t, pdf per unit area). Textured lights
/// are sampled by their importance map; a sample can then fall off a disc light, which the caller
/// rejects with [`RectLight::contains`].
pub(crate) fn sample_light(scene: &Scene, li: usize, a: f32, b: f32) -> (Vec3, f32, f32, f32) {
    let light = &scene.lights[li];
    match light_map(scene, li) {
        Some(map) => {
            let (s, t, density) = map.sample(a, b);
            let q = light.corner + light.u * s + light.v * t;
            (q, s, t, density / light.u.cross(light.v).length())
        }
        None => {
            let (q, s, t) = light.sample(a, b);
            (q, s, t, 1.0 / light.area())
        }
    }
}

/// The pdf per unit area with which [`sample_light`] picks (s, t) on light `li`.
pub(crate) fn light_area_pdf(scene: &Scene, li: usize, s: f32, t: f32) -> f32 {
    let light = &scene.lights[li];
    match light_map(scene, li) {
        Some(map) => map.density_at(s, t) / light.u.cross(light.v).length(),
        None => 1.0 / light.area(),
    }
}

/// Where a ray meets a light before `t_max`: (distance, distance² / cos at the light — times the
/// area pdf, the solid-angle pdf of sampling that point — s, t).
pub(crate) fn hit_light(light: &RectLight, ray: &Ray, t_max: f32) -> Option<(f32, f32, f32, f32)> {
    let denom = ray.dir.dot(light.normal);
    if denom >= 0.0 && !light.two_sided || denom == 0.0 {
        return None;
    }
    let t = (light.corner - ray.origin).dot(light.normal) / denom;
    if t <= 0.0 || t >= t_max {
        return None;
    }
    let d = ray.origin + ray.dir * t - light.corner;
    let (uu, vv) = (light.u.length_squared(), light.v.length_squared());
    let (a, b) = (d.dot(light.u) / uu, d.dot(light.v) / vv);
    if !light.contains(a, b) {
        return None;
    }
    Some((t, t * t / denom.abs(), a, b))
}

/// A light's radiance at (s, t) on it.
pub(crate) fn light_radiance(scene: &Scene, light: &RectLight, s: f32, t: f32) -> Vec3 {
    match light.texture {
        Some(id) => {
            let uvw = Vec3::new(s, t, 0.0);
            let uv = move |_: u32| Some(uvw);
            let shading = texture::Shading {
                uv: &uv,
                footprint: &|_| None,
                point_footprint: None,
                object_position: uvw,
                object_normal: Vec3::Z,
                world_position: light.corner + light.u * s + light.v * t,
                world_normal: light.normal,
                view: light.normal,
                barycentric: [1.0, 0.0, 0.0],
                edge_heights: [f32::INFINITY; 3],
                edge_hidden: [false; 3],
                face_id: 0,
                object_id: 0,
                camera: scene.camera.origin,
                occluded: None,
            };
            light.radiance * texture::eval(scene, id, &shading)
        }
        None => light.radiance,
    }
}

/// The part of a BSDF value a light reaches, by the lobes it affects.
pub(crate) fn lobes_for(light: &RectLight, [diffuse, specular]: [Vec3; 2]) -> Vec3 {
    let mut f = Vec3::ZERO;
    if light.affects_diffuse {
        f += diffuse;
    }
    if light.affects_specular {
        f += specular;
    }
    f
}

/// The dome's radiance arriving along world direction `dir`.
pub(crate) fn dome_radiance(scene: &Scene, dome: &boa_ray_scene::Dome, dir: Vec3) -> Vec3 {
    lookup(scene, dome, dome.color, dome.image, dir)
}

/// What the camera sees of the dome: its own background where it has one.
pub(crate) fn dome_background(scene: &Scene, dome: &boa_ray_scene::Dome, dir: Vec3) -> Vec3 {
    match &dome.background {
        Some(b) => backdrop(scene, dome, b, dir),
        None => dome_radiance(scene, dome, dir),
    }
}

/// A backdrop's radiance in direction `dir`: its colour times its image or texture.
pub(crate) fn backdrop(
    scene: &Scene,
    dome: &boa_ray_scene::Dome,
    b: &boa_ray_scene::Backdrop,
    dir: Vec3,
) -> Vec3 {
    let Some(id) = b.texture else {
        return lookup(scene, dome, b.color, b.image, dir);
    };
    let d = dome.to_dome * dir;
    let (u, v) = boa_ray_scene::Dome::uv(d);
    // Environment maps count v up from the bottom
    let uvw = Vec3::new(u, 1.0 - v, 0.0);
    let uv = move |_: u32| Some(uvw);
    let shading = texture::Shading {
        uv: &uv,
        footprint: &|_| None,
        point_footprint: None,
        object_position: d,
        object_normal: -d,
        world_position: dir,
        world_normal: -dir,
        view: -dir,
        barycentric: [1.0, 0.0, 0.0],
        edge_heights: [f32::INFINITY; 3],
        edge_hidden: [false; 3],
        face_id: 0,
        object_id: 0,
        camera: scene.camera.origin,
        occluded: None,
    };
    b.color * texture::eval(scene, id, &shading)
}

fn lookup(
    scene: &Scene,
    dome: &boa_ray_scene::Dome,
    color: Vec3,
    image: Option<usize>,
    dir: Vec3,
) -> Vec3 {
    let d = dome.to_dome * dir;
    if !dome.spherical && d.z < 0.0 {
        return Vec3::ZERO;
    }
    match image.and_then(|i| scene.images.get(i)) {
        Some(img) => {
            let (u, v) = boa_ray_scene::Dome::uv(d);
            color * dome_texel(img, u, v)
        }
        None => color,
    }
}

/// An environment image at (u, v), bilinear: around in u, clamped in v. Nearest-pixel drew a coarse image's
/// steps hard where three.js blurs them (a three.js bench: a 64-row sky's horizon a band of light with a
/// hard edge). Sampling still goes by the per-pixel tables, which only propose directions.
fn dome_texel(img: &boa_ray_scene::Image, u: f32, v: f32) -> Vec3 {
    let (w, h) = (img.width as usize, img.height as usize);
    let fx = u * w as f32 - 0.5;
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor();
    let y0 = fy as usize;
    let (tx, ty) = (fx - x0, fy - y0 as f32);
    let xa = (x0 as i64).rem_euclid(w as i64) as usize;
    let xb = (xa + 1) % w;
    let yb = (y0 + 1).min(h - 1);
    let at = |x: usize, y: usize| {
        let p = img.pixels[y * w + x];
        Vec3::new(p[0], p[1], p[2])
    };
    (at(xa, y0) * (1.0 - tx) + at(xb, y0) * tx) * (1.0 - ty) + (at(xa, yb) * (1.0 - tx) + at(xb, yb) * tx) * ty
}

/// The dome's radiance as light reaching a surface: an environment map's is capped by the scene's max
/// ray intensity, keeping its hue. Without this, a floor's light from a sky comes out too strong, the
/// more the higher the sun: the sky's blue passes 20 as it brightens.
pub(crate) fn dome_light(scene: &Scene, dome: &boa_ray_scene::Dome, dir: Vec3) -> Vec3 {
    let l = dome_radiance(scene, dome, dir);
    match scene.indirect_clamp.filter(|_| dome.environment) {
        Some(max) if l.max_element() > max => l * (max / l.max_element()),
        _ => l,
    }
}

/// Probability density (per solid angle) of [`dome_sample`] choosing world direction `dir`.
pub(crate) fn dome_pdf(scene: &Scene, dome: &boa_ray_scene::Dome, dir: Vec3) -> f32 {
    let d = dome.to_dome * dir;
    match dome.image.and_then(|i| scene.images.get(i)) {
        Some(img) if !dome.pixel_cdf.is_empty() => {
            let (w, h) = (img.width as usize, img.height as usize);
            let (u, v) = boa_ray_scene::Dome::uv(d);
            let x = ((u * w as f32) as usize).min(w - 1);
            let y = ((v * h as f32) as usize).min(h - 1);
            let row = &dome.pixel_cdf[y * w..(y + 1) * w];
            let weight = row[x] - if x > 0 { row[x - 1] } else { 0.0 };
            let total = *dome.row_cdf.last().unwrap_or(&1.0);
            let sin = (((y as f32 + 0.5) / h as f32) * std::f32::consts::PI)
                .sin()
                .max(1e-6);
            weight / total * (w * h) as f32
                / (2.0 * std::f32::consts::PI * std::f32::consts::PI * sin)
        }
        _ => 1.0 / (4.0 * std::f32::consts::PI),
    }
}

/// A world direction towards the dome, chosen in proportion to its brightness, and its density.
pub(crate) fn dome_sample(scene: &Scene, dome: &boa_ray_scene::Dome, a: f32, b: f32) -> (Vec3, f32) {
    let from_dome = dome.to_dome.inverse();
    match dome.image.and_then(|i| scene.images.get(i)) {
        Some(img) if !dome.pixel_cdf.is_empty() => {
            let (w, h) = (img.width as usize, img.height as usize);
            let total = *dome.row_cdf.last().unwrap_or(&1.0);
            // The row, then the pixel within it, by inverting the cumulative weights; the remainder
            // of each choice places the point within the pixel
            let target = a * total;
            let y = dome.row_cdf.partition_point(|&c| c <= target).min(h - 1);
            let row_start = if y > 0 { dome.row_cdf[y - 1] } else { 0.0 };
            let row = &dome.pixel_cdf[y * w..(y + 1) * w];
            let row_total = row[w - 1];
            let fy = ((target - row_start) / (row_total.max(1e-20))).clamp(0.0, 1.0);
            let t2 = b * row_total;
            let x = row.partition_point(|&c| c <= t2).min(w - 1);
            let lo = if x > 0 { row[x - 1] } else { 0.0 };
            let fx = ((t2 - lo) / (row[x] - lo).max(1e-20)).clamp(0.0, 1.0);
            let u = (x as f32 + fx) / w as f32;
            let v = (y as f32 + fy) / h as f32;
            let d = boa_ray_scene::Dome::direction(u, v);
            let dir = (from_dome * d).normalize();
            (dir, dome_pdf(scene, dome, dir))
        }
        _ => {
            // Uniform over the sphere
            let z = 1.0 - 2.0 * a;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = std::f32::consts::TAU * b;
            let d = Vec3::new(r * phi.cos(), r * phi.sin(), z);
            (
                (from_dome * d).normalize(),
                1.0 / (4.0 * std::f32::consts::PI),
            )
        }
    }
}

/// The part of a BSDF value a light reaches, by the lobes it affects.
pub(crate) fn lobes_by(
    affects_diffuse: bool,
    affects_specular: bool,
    [diffuse, specular]: [Vec3; 2],
) -> Vec3 {
    let mut f = Vec3::ZERO;
    if affects_diffuse {
        f += diffuse;
    }
    if affects_specular {
        f += specular;
    }
    f
}

/// More emissive triangles than this, and they're left to bounces finding them: a scene of a million
/// glowing leaves isn't worth a table, and most of them would be far too dim to sample.
const MAX_EMITTERS: usize = 4_000_000;

/// Every emissive triangle, for next-event estimation: one sample per shading point, chosen by power.
pub(crate) struct Emitters {
    triangles: Vec<Triangle>,
    cdf: Vec<f32>,
    total: f32,
}

/// A material's emission as a weight per unit of area. A textured one counts as 1.
fn emission_weight(surface: &boa_ray_scene::SurfaceMaterial) -> f32 {
    if surface.maps.iter().any(|m| m.slot == MapSlot::Emission) {
        1.0
    } else {
        boa_ray_shade::luminance(surface.constants.emission)
    }
}

impl Emitters {
    pub(crate) fn build(scene: &Scene) -> Option<Emitters> {
        let emissive: Vec<f32> = scene
            .materials
            .iter()
            .map(|m| {
                // One that resolves at the hit (a blend, a back side) is reached by the BSDF alone
                if m.emission_gi && m.is_plain() {
                    emission_weight(m)
                } else {
                    0.0
                }
            })
            .collect();
        if emissive.iter().all(|w| *w <= 0.0) {
            return None;
        }
        // How many triangles it would hold, before building it: past the cap it isn't built at all
        let face_material = |inst: &boa_ray_scene::Instance, k: usize| {
            scene.meshes[inst.mesh]
                .face_slots
                .get(k)
                .and_then(|&slot| inst.slot_materials.get(slot as usize))
                .copied()
                .unwrap_or(inst.material)
        };
        let mut count = 0usize;
        for inst in &scene.instances {
            for k in 0..scene.meshes[inst.mesh].triangles.len() {
                if emissive[face_material(inst, k)] > 0.0 {
                    count += 1;
                }
            }
            if count > MAX_EMITTERS {
                return None;
            }
        }
        let flips = |inst: &boa_ray_scene::Instance| inst.transform.matrix3.determinant() < 0.0;
        let (mut triangles, mut cdf) = (Vec::new(), Vec::new());
        let mut total = 0.0;
        for (index, inst) in scene.instances.iter().enumerate() {
            let mesh = &scene.meshes[inst.mesh];
            for (k, tri) in mesh.triangles.iter().enumerate() {
                let material = mesh
                    .face_slots
                    .get(k)
                    .and_then(|&slot| inst.slot_materials.get(slot as usize))
                    .copied()
                    .unwrap_or(inst.material);
                let weight = emissive[material];
                if weight <= 0.0 {
                    continue;
                }
                let [a, b, c] =
                    tri.map(|i| inst.transform.transform_point3(mesh.positions[i as usize]));
                let (e1, e2) = (b - a, c - a);
                let n = e1.cross(e2);
                let area = 0.5 * n.length();
                if area <= 0.0 {
                    continue;
                }
                if triangles.len() >= MAX_EMITTERS {
                    return None;
                }
                let normal = if flips(inst) {
                    -n.normalize()
                } else {
                    n.normalize()
                };
                total += weight * area;
                cdf.push(total);
                triangles.push(Triangle {
                    instance: index as u32,
                    v0: a,
                    e1,
                    e2,
                    normal,
                    normals: [normal; 3],
                    material: material as u32,
                    mesh: inst.mesh as u32,
                    prim: k as u32,
                });
            }
        }
        (!triangles.is_empty()).then_some(Emitters {
            triangles,
            cdf,
            total,
        })
    }

    /// The density, per solid angle from a point `dist` away, of sampling a point on a surface of this
    /// material whose normal makes cosine `cos` with the way there.
    pub(crate) fn pdf(&self, surface: &boa_ray_scene::SurfaceMaterial, dist: f32, cos: f32) -> f32 {
        if cos <= 0.0 {
            return 0.0;
        }
        emission_weight(surface) / self.total * dist * dist / cos
    }

    /// A point on an emitter as seen from `p`.
    pub(crate) fn sample<'a>(
        &self,
        scene: &'a Scene,
        p: Vec3,
        rng: &mut Rng,
    ) -> Option<EmitterSample<'a>> {
        let at = rng.next() * self.total;
        let i = self
            .cdf
            .partition_point(|&c| c <= at)
            .min(self.cdf.len() - 1);
        let tri = &self.triangles[i];
        let (a, b) = rng.next_2d();
        let root = a.sqrt();
        let (u, v) = (1.0 - root, b * root);
        let q = tri.v0 + tri.e1 * u + tri.e2 * v;
        let to = q - p;
        let dist = to.length();
        if dist <= 0.0 {
            return None;
        }
        let wi = to / dist;
        let surface = &scene.materials[tri.material as usize];
        let facing = -wi.dot(tri.normal);
        if facing <= 0.0 && !surface.emission_two_sided {
            return None;
        }
        let cos = facing.abs();
        let pdf = self.pdf(surface, dist, cos);
        if pdf <= 0.0 {
            return None;
        }
        let radiance = if surface.maps.iter().any(|m| m.slot == MapSlot::Emission) {
            shading_material(scene, tri, u, v, &ShadeAt::default()).emission
        } else {
            surface.constants.emission
        };
        Some(EmitterSample {
            wi,
            dist,
            radiance,
            pdf,
            surface,
        })
    }
}

pub(crate) struct EmitterSample<'a> {
    pub(crate) wi: Vec3,
    pub(crate) dist: f32,
    pub(crate) radiance: Vec3,
    pub(crate) pdf: f32,
    pub(crate) surface: &'a boa_ray_scene::SurfaceMaterial,
}
