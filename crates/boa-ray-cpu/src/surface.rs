//! What a ray meets: visibility, shadows, and the material at a hit with its textures evaluated.

use super::*;

pub(crate) fn camera_ray(cam: &Camera, w: u32, h: u32, px: f32, py: f32) -> Ray {
    if let Some(width) = cam.ortho_width {
        let across = 0.5 * width * (2.0 * px / w as f32 - 1.0 - 2.0 * cam.shift.x);
        let along =
            0.5 * width * (1.0 - 2.0 * py / h as f32 - 2.0 * cam.shift.y) * h as f32 / w as f32;
        return Ray {
            origin: cam.origin + cam.right * across + cam.up * along,
            dir: cam.forward,
        };
    }
    let mut sx = (2.0 * px / w as f32 - 1.0 - 2.0 * cam.shift.x) * cam.tan_half_fov;
    let mut sy =
        (1.0 - 2.0 * py / h as f32 - 2.0 * cam.shift.y) * cam.tan_half_fov * h as f32 / w as f32;
    // Tilt correction: the frame narrows along the tilt, in an approximate form
    if cam.tilt != Vec2::ZERO {
        let (x, y) = (sx, sy);
        sx = x / (1.0 + cam.tilt.y * y);
        sy = y / (1.0 + 0.4 * cam.tilt.y * y);
        sy /= 1.0 + cam.tilt.x * x;
    }
    Ray {
        origin: cam.origin,
        dir: (cam.forward + cam.right * sx + cam.up * sy).normalize(),
    }
}

/// `ray` through a thin lens: from a point on the aperture to where it meets the focus plane.
pub(crate) fn lens_ray(cam: &Camera, lens: &boa_ray_scene::Lens, ray: Ray, a: f32, b: f32) -> Ray {
    let along = ray.dir.dot(cam.forward);
    if along <= 0.0 {
        return ray;
    }
    let focus = ray.origin + ray.dir * (lens.focus_distance / along);
    let (dx, dy) = if lens.blades >= 3 {
        // A corner of the polygon's triangles, uniformly: pick the triangle, then a point in it
        let n = lens.blades as f32;
        let k = (a * n).floor().min(n - 1.0);
        let u = a * n - k;
        let step = std::f32::consts::TAU / n;
        let angle = lens.blade_rotation + k * step;
        let (s0, c0) = angle.sin_cos();
        let (s1, c1) = (angle + step).sin_cos();
        let r = u.sqrt();
        let (p, q) = (r * (1.0 - b), r * b);
        (c0 * p + c1 * q, s0 * p + s1 * q)
    } else {
        let d = boa_ray_shade::sampling::concentric_disk(Vec2::new(a, b));
        (d.x, d.y)
    };
    let origin = ray.origin + (cam.right * dx + cam.up * dy) * lens.aperture_radius;
    Ray {
        origin,
        dir: (focus - origin).normalize(),
    }
}

pub(crate) fn offset(p: Vec3, n: Vec3) -> Vec3 {
    p + n * (1e-4 * (1.0 + p.abs().max_element()))
}

/// What's known about a hit beyond where it is, for textures that ask.
#[derive(Clone, Copy, Default)]
pub(crate) struct ShadeAt<'a> {
    /// How the surface point moves one pixel right and one pixel down, where the camera sees it:
    /// bitmaps filter over it.
    pub(crate) footprint: Option<[Vec3; 2]>,
    /// Towards the viewer.
    pub(crate) view: Option<Vec3>,
    /// Whether a ray from a point along a direction meets something within a distance.
    pub(crate) occluded: Option<&'a dyn Fn(Vec3, Vec3, f32) -> bool>,
}

/// Picks which of a surface's materials this hit shows: its back, what bounced light sees, or one layer
/// of a blend. A layer is picked by its weight's brightness as a chance, so a coloured weight tints what
/// comes through: `tri.material` becomes the one picked, and the result is what to multiply the path by.
pub(crate) fn resolve_material(
    scene: &Scene,
    tri: &mut Triangle,
    u: f32,
    v: f32,
    flip: bool,
    bounced: bool,
    rng: &mut Rng,
) -> Vec3 {
    let mut tint = Vec3::ONE;
    for _ in 0..8 {
        let surface = &scene.materials[tri.material as usize];
        if flip && let Some(back) = surface.back {
            tri.material = back as u32;
            continue;
        }
        if bounced && let Some(gi) = surface.gi_material {
            tri.material = gi as u32;
            continue;
        }
        if surface.layers.is_empty() {
            break;
        }
        let count = surface.layers.len();
        let mut picked = surface.layers[count - 1].material;
        for layer in &surface.layers[..count - 1] {
            let w = match layer.weight_texture {
                Some(t) => with_shading(scene, tri, u, v, &ShadeAt::default(), |s| {
                    texture::eval(scene, t, s)
                }),
                None => layer.weight,
            }
            .clamp(Vec3::ZERO, Vec3::ONE);
            let chance = boa_ray_shade::luminance(w).clamp(0.0, 1.0);
            if rng.next() < chance {
                tint *= w / chance.max(1e-4);
                picked = layer.material;
                break;
            }
            tint *= (Vec3::ONE - w) / (1.0 - chance).max(1e-4);
        }
        tri.material = picked as u32;
    }
    tint
}

/// The material at a hit: its constants, with textured parameters evaluated at the hit's UVs.
pub(crate) fn shading_material(
    scene: &Scene,
    tri: &Triangle,
    u: f32,
    v: f32,
    at: &ShadeAt,
) -> boa_ray_shade::Material {
    let surface = &scene.materials[tri.material as usize];
    let mut m = surface.constants;
    if surface.maps.is_empty() {
        return m;
    }
    with_shading(scene, tri, u, v, at, |s| {
        for map in &surface.maps {
            let c = texture::eval(scene, map.texture, s);
            let v = c.x.clamp(0.0, 1.0);
            match map.slot {
                MapSlot::BaseColor => m.base_color = c,
                MapSlot::DiffuseRoughness => m.diffuse_roughness = v,
                MapSlot::SpecularColor => m.specular_color = c,
                MapSlot::SpecularRoughness => m.specular_roughness = v,
                MapSlot::SpecularGloss => m.specular_roughness = 1.0 - v,
                MapSlot::Metalness => m.metalness = v,
                MapSlot::Anisotropy => m.anisotropy = c.x.clamp(-1.0, 1.0),
                MapSlot::Refraction => m.refraction = c,
                MapSlot::RefractionRoughness => m.refraction_roughness = v,
                MapSlot::RefractionGloss => m.refraction_roughness = 1.0 - v,
                MapSlot::Opacity => m.opacity = Vec3::splat(v),
                MapSlot::OpacityColor => m.opacity = c.clamp(Vec3::ZERO, Vec3::ONE),
                MapSlot::Emission => m.emission = c,
                MapSlot::CoatAmount => m.coat_amount = v,
                MapSlot::CoatColor => m.coat_color = c,
                MapSlot::CoatRoughness => m.coat_roughness = v,
                MapSlot::CoatGloss => m.coat_roughness = 1.0 - v,
                MapSlot::SheenColor => m.sheen_color = c,
                MapSlot::SheenRoughness => m.sheen_roughness = v,
                MapSlot::SheenGloss => m.sheen_roughness = 1.0 - v,
                MapSlot::Translucency => m.translucency = c.clamp(Vec3::ZERO, Vec3::ONE),
                MapSlot::ThinFilmThickness => m.thin_film_thickness = c.x.max(0.0) * 1000.0,
            }
        }
    });
    m
}

/// Runs `f` with what textures see at a hit.
pub(crate) fn with_shading<R>(
    scene: &Scene,
    tri: &Triangle,
    u: f32,
    v: f32,
    at: &ShadeAt,
    f: impl FnOnce(&texture::Shading) -> R,
) -> R {
    let footprint = at.footprint;
    let mesh = &scene.meshes[tri.mesh as usize];
    let w0 = 1.0 - u - v;
    // Object space from the mesh itself: no inverse transforms needed
    let (object_position, object_normal) = match mesh.triangles.get(tri.prim as usize) {
        Some(idx) => {
            let [a, b, c] = idx.map(|i| mesh.positions[i as usize]);
            (
                a * w0 + b * u + c * v,
                (b - a).cross(c - a).normalize_or_zero(),
            )
        }
        None => (Vec3::ZERO, Vec3::Z),
    };
    let world_position = tri.v0 + tri.e1 * u + tri.e2 * v;
    let uv = |channel: u32| {
        if channel == boa_ray_scene::CHANNEL_OBJECT {
            return Some(object_position);
        }
        if channel == boa_ray_scene::CHANNEL_WORLD {
            return Some(world_position);
        }
        let ch = mesh.uv_channels.iter().find(|c| c.id == channel)?;
        let [a, b, c] = ch
            .indices
            .get(tri.prim as usize)?
            .map(|i| ch.uvw.get(i as usize).copied());
        Some(a? * (1.0 - u - v) + b? * u + c? * v)
    };
    // A step on the surface as a step in UV: its coordinates along the triangle's edges, by the
    // edges' Gram matrix, times the edges' UV changes
    let uv_footprint = |channel: u32| {
        let [dpdx, dpdy] = footprint?;
        let ch = mesh.uv_channels.iter().find(|c| c.id == channel)?;
        let [a, b, c] = ch
            .indices
            .get(tri.prim as usize)?
            .map(|i| ch.uvw.get(i as usize).copied());
        let (a, b, c) = (a?, b?, c?);
        let (g11, g12, g22) = (tri.e1.dot(tri.e1), tri.e1.dot(tri.e2), tri.e2.dot(tri.e2));
        let det = g11 * g22 - g12 * g12;
        if det.abs() < 1e-20 {
            return None;
        }
        let to_uv = |d: Vec3| {
            let (r1, r2) = (tri.e1.dot(d), tri.e2.dot(d));
            (b - a) * ((g22 * r1 - g12 * r2) / det) + (c - a) * ((g11 * r2 - g12 * r1) / det)
        };
        Some((to_uv(dpdx), to_uv(dpdy)))
    };
    let cross = tri.e1.cross(tri.e2).length();
    let s = texture::Shading {
        uv: &uv,
        footprint: &uv_footprint,
        point_footprint: footprint,
        object_position,
        object_normal,
        world_position,
        world_normal: match at.view {
            Some(v) if v.dot(tri.normal) < 0.0 => -tri.normal,
            _ => tri.normal,
        },
        view: at.view.unwrap_or(tri.normal),
        barycentric: [w0, u, v],
        edge_heights: [
            cross / (tri.e2 - tri.e1).length().max(1e-9),
            cross / tri.e2.length().max(1e-9),
            cross / tri.e1.length().max(1e-9),
        ],
        edge_hidden: [
            !mesh.edge_visible(tri.prim as usize, 1),
            !mesh.edge_visible(tri.prim as usize, 2),
            !mesh.edge_visible(tri.prim as usize, 0),
        ],
        face_id: mesh.face_slots.get(tri.prim as usize).copied().unwrap_or(0),
        object_id: tri.instance,
        camera: scene.camera.origin,
        occluded: at.occluded,
    };
    f(&s)
}

/// What reaches through to the end of a shadow ray, or None when something stops it. Most surfaces
/// stop it outright; glass that lets shadows through (V-Ray's `refract_affect_shadows`) tints it and
/// absorbs by the fog over its thickness, and a part-transparent surface lets its share through.
pub(crate) fn shadow_transmittance(
    scene: &Scene,
    bvh: &Bvh,
    ray: &Ray,
    t_max: f32,
) -> Option<Vec3> {
    let mut through = Vec3::ONE;
    // Absorption over the distance inside: a ray leaving a medium adds the distance from the start, and
    // one entering takes off the distance to where it went in
    let mut optical = Vec3::ZERO;
    let blocked = bvh.any_hit(ray, t_max, |hit| {
        let id = bvh.material_at(scene, hit.instance, hit.prim);
        let surface = &scene.materials[id as usize];
        if !surface.visibility.casts_shadows {
            return false;
        }
        if !surface.passes_shadows() {
            return true;
        }
        let tri = bvh.triangle(scene, hit);
        let mut m = shading_material(scene, &tri, hit.u, hit.v, &ShadeAt::default());
        let flip = tri.normal.dot(ray.dir) > 0.0;
        m.backside = flip;
        let glass = if surface.affects_shadows {
            m.shadow_transmittance()
        } else {
            Vec3::ZERO
        };
        let tr = Vec3::ONE - m.opacity * (Vec3::ONE - glass);
        through *= tr;
        if surface.affects_shadows
            && let Some(medium) = &surface.medium
        {
            optical += medium.absorption * if flip { hit.t } else { -hit.t };
        }
        through.max_element() <= 0.0
    });
    if blocked {
        return None;
    }
    let optical = optical.max(Vec3::ZERO);
    Some(through * Vec3::new((-optical.x).exp(), (-optical.y).exp(), (-optical.z).exp()))
}

/// The tangent an anisotropic reflection stretches along at a hit.
pub(crate) fn anisotropy_tangent(
    bvh: &Bvh,
    hit: &bvh::Hit,
    ns: Vec3,
    frame: boa_ray_scene::AnisotropyFrame,
) -> Vec3 {
    let axis = bvh.object_axis(hit, frame.axis as usize);
    let base = ns.cross(axis).normalize_or_zero();
    if frame.rotation == 0.0 || base == Vec3::ZERO {
        return base;
    }
    let (sin, cos) = (std::f32::consts::TAU * frame.rotation).sin_cos();
    base * cos - base.cross(ns) * sin
}

/// The nearest hit on a surface this kind of ray sees; surfaces it doesn't see are passed through.
/// The returned t is measured from the ray's own origin.
pub(crate) fn visible_hit(scene: &Scene, bvh: &Bvh, ray: &Ray, camera: bool) -> Option<bvh::Hit> {
    let mut walked = 0.0;
    let mut r = *ray;
    for _ in 0..16 {
        let mut hit = bvh.intersect(&r, f32::INFINITY)?;
        let v = scene.materials[bvh.material(scene, &hit) as usize].visibility;
        if if camera { v.camera } else { v.secondary } {
            hit.t += walked;
            return Some(hit);
        }
        let step = hit.t + 1e-4 * (1.0 + (r.origin + r.dir * hit.t).abs().max_element());
        walked += step;
        r.origin += r.dir * step;
    }
    None
}

/// Whether a surface that casts shadows blocks the ray before `t_max`.
pub(crate) fn occluded(scene: &Scene, bvh: &Bvh, ray: &Ray, t_max: f32) -> bool {
    occluded_except_mattes(scene, bvh, ray, t_max, false)
}

/// Whether a surface that casts shadows blocks the ray before `t_max`; with `skip_mattes`, matte
/// surfaces are let through (a shadow catcher doesn't shadow itself, as in V-Ray).
pub(crate) fn occluded_except_mattes(
    scene: &Scene,
    bvh: &Bvh,
    ray: &Ray,
    t_max: f32,
    skip_mattes: bool,
) -> bool {
    bvh.any_hit(ray, t_max, |hit| {
        let m = &scene.materials[bvh.material_at(scene, hit.instance, hit.prim) as usize];
        m.visibility.casts_shadows && !(skip_mattes && m.matte.is_some())
    })
}

/// The shading normal tilted by the surface's bump map, if it has one. The texture's intensity is the
/// height; its slope comes from forward differences in UV space, and moves the normal as a surface
/// displaced along it would (Blinn). `BUMP_SCALE` turns V-Ray's `bump_amount` into that height. Slopes
/// are taken over a fixed UV step, not over the pixel's footprint, so how far a bump moves the normals
/// depends somewhat on the texture's resolution.
pub(crate) fn bumped(scene: &Scene, tri: &Triangle, u: f32, v: f32, ns: Vec3) -> Vec3 {
    const DELTA: f32 = 1.0 / 2048.0;
    const BUMP_SCALE: f32 = 0.15;
    let surface = &scene.materials[tri.material as usize];
    let Some(bump) = surface.bump else {
        return ns;
    };
    let mesh = &scene.meshes[tri.mesh as usize];
    // A world-space normal from the texture (a MaterialX graph's): what the graph reads as the surface's
    // normal is the shading normal, in object space through the instance's transform
    if bump.world {
        let w0 = 1.0 - u - v;
        let p = tri.v0 + tri.e1 * u + tri.e2 * v;
        let object_position = mesh.triangles.get(tri.prim as usize).map_or(p, |idx| {
            let [a, b, c] = idx.map(|i| mesh.positions[i as usize]);
            a * w0 + b * u + c * v
        });
        let to_object = scene
            .instances
            .get(tri.instance as usize)
            .map_or(glam::Mat3::IDENTITY, |i| {
                glam::Mat3::from(i.transform.matrix3).transpose()
            });
        let uv = |channel: u32| {
            let c = mesh.uv_channels.iter().find(|c| c.id == channel)?;
            let [a, b, cc] = c
                .indices
                .get(tri.prim as usize)?
                .map(|i| c.uvw.get(i as usize).copied());
            Some(a? * w0 + b? * u + cc? * v)
        };
        let s = texture::Shading {
            uv: &uv,
            footprint: &|_| None,
            point_footprint: None,
            object_position,
            object_normal: (to_object * ns).normalize_or(ns),
            world_position: p,
            world_normal: ns,
            view: ns,
            barycentric: [w0, u, v],
            edge_heights: [f32::INFINITY; 3],
            edge_hidden: [false; 3],
            face_id: 0,
            object_id: tri.instance,
            camera: scene.camera.origin,
            occluded: None,
        };
        let n = texture::eval(scene, bump.texture, &s).normalize_or_zero();
        // A normal facing away from the surface would light it from behind
        return if n.dot(ns) > 0.0 { n } else { ns };
    }
    let Some(ch) = mesh.uv_channels.first() else {
        return ns;
    };
    let Some(idx) = ch.indices.get(tri.prim as usize) else {
        return ns;
    };
    let [ta, tb, tc] = idx.map(|i| ch.uvw.get(i as usize).copied().unwrap_or_default());
    let (d1, d2) = (tb - ta, tc - ta);
    let det = d1.x * d2.y - d1.y * d2.x;
    if det.abs() < 1e-12 {
        return ns;
    }
    // World-space change of position per unit of u and of v
    let dpdu = (tri.e1 * d2.y - tri.e2 * d1.y) / det;
    let dpdv = (tri.e2 * d1.x - tri.e1 * d2.x) / det;
    let w0 = 1.0 - u - v;
    let p = tri.v0 + tri.e1 * u + tri.e2 * v;
    let height = |du: f32, dv: f32| {
        let shift = Vec3::new(du, dv, 0.0);
        let uv = |channel: u32| {
            let c = mesh.uv_channels.iter().find(|c| c.id == channel)?;
            let [a, b, cc] = c
                .indices
                .get(tri.prim as usize)?
                .map(|i| c.uvw.get(i as usize).copied());
            Some(a? * w0 + b? * u + cc? * v + shift)
        };
        let s = texture::Shading {
            uv: &uv,
            footprint: &|_| None,
            point_footprint: None,
            object_position: p,
            object_normal: tri.normal,
            world_position: p,
            world_normal: tri.normal,
            view: tri.normal,
            barycentric: [w0, u, v],
            edge_heights: [f32::INFINITY; 3],
            edge_hidden: [false; 3],
            face_id: 0,
            object_id: tri.instance,
            camera: scene.camera.origin,
            occluded: None,
        };
        let c = texture::eval(scene, bump.texture, &s);
        (c.x + c.y + c.z) / 3.0
    };
    // A tangent-space normal map (V-Ray's bump_type 1): the texture holds the normal itself, in the
    // frame of the UV directions, its slopes scaled by the bump amount
    if bump.normal_map {
        let uv = |channel: u32| {
            let c = mesh.uv_channels.iter().find(|c| c.id == channel)?;
            let [a, b, cc] = c
                .indices
                .get(tri.prim as usize)?
                .map(|i| c.uvw.get(i as usize).copied());
            Some(a? * w0 + b? * u + cc? * v)
        };
        let s = texture::Shading {
            uv: &uv,
            footprint: &|_| None,
            point_footprint: None,
            object_position: p,
            object_normal: tri.normal,
            world_position: p,
            world_normal: tri.normal,
            view: tri.normal,
            barycentric: [w0, u, v],
            edge_heights: [f32::INFINITY; 3],
            edge_hidden: [false; 3],
            face_id: 0,
            object_id: tri.instance,
            camera: scene.camera.origin,
            occluded: None,
        };
        let c = texture::eval(scene, bump.texture, &s) * 2.0 - Vec3::ONE;
        let t = (dpdu - ns * ns.dot(dpdu)).normalize_or_zero();
        let b = (dpdv - ns * ns.dot(dpdv)).normalize_or_zero();
        // The normal must keep to the side of the surface it was on, whichever way the UVs turn
        // Below an amount of 1 the height eases to the surface's own too: a glass jar with a black map at a
        // tiny amount (all axes −1) otherwise had its normals tilted far over by slopes on a height of nothing,
        // frosting it
        let z = 1.0 + (c.z - 1.0) * bump.amount.clamp(0.0, 1.0);
        let n = (t * (c.x * bump.amount) + b * (c.y * bump.amount) + ns * z.max(1e-3))
            .normalize_or_zero();
        return if n == Vec3::ZERO { ns } else { n };
    }
    let k = bump.amount * BUMP_SCALE;
    // Forward differences: three lookups, not four (each runs the texture's whole chain)
    let h0 = height(0.0, 0.0);
    let hu = k * (height(DELTA, 0.0) - h0) / DELTA;
    let hv = k * (height(0.0, DELTA) - h0) / DELTA;
    // The displaced surface's tangents, from the unbumped shading frame
    let tu = dpdu - ns * ns.dot(dpdu);
    let tv = dpdv - ns * ns.dot(dpdv);
    let n = (tu + ns * hu).cross(tv + ns * hv).normalize_or_zero();
    if n == Vec3::ZERO {
        return ns;
    }
    if n.dot(ns) < 0.0 { -n } else { n }
}
