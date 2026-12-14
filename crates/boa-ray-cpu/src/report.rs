//! Debugging reports for the CLI: what a pixel sees, what blocks it, where its reflection goes.

use super::*;

/// What a camera ray through the centre of pixel (x, y) hits first, for debugging: the mesh, its
/// triangle, the material, and the UVW of every map channel there.
/// For debugging shadows: from what a camera ray through pixel (x, y) hits, the fraction of each
/// light (by name) that shadow rays find blocked, and the first mesh that blocks them.
pub fn shadow_report(scene: &Scene, x: f32, y: f32) -> Vec<(String, f32, Option<String>)> {
    let bvh = Bvh::build(scene);
    let ray = camera_ray(&scene.camera, scene.width, scene.height, x, y);
    let Some(hit) = visible_hit(scene, &bvh, &ray, true) else {
        return Vec::new();
    };
    let tri = &bvh.triangle(scene, &hit);
    let p = tri.v0 + tri.e1 * hit.u + tri.e2 * hit.v;
    let n = if tri.normal.dot(ray.dir) < 0.0 {
        tri.normal
    } else {
        -tri.normal
    };
    let mut rng = Rng::new(SamplerKind::Random, 7, 7);
    scene
        .lights
        .iter()
        .map(|light| {
            let (mut blocked, mut tested, mut by) = (0, 0, None);
            for _ in 0..256 {
                let (a, b) = rng.next_2d();
                let (q, _, _) = light.sample(a, b);
                let to = q - p;
                let dist = to.length();
                let wi = to / dist;
                if wi.dot(n) <= 0.0 {
                    continue;
                }
                tested += 1;
                let r = Ray {
                    origin: offset(p, n),
                    dir: wi,
                };
                if let Some(h) = bvh.intersect(&r, dist * (1.0 - 1e-4)) {
                    let t = &bvh.triangle(scene, &h);
                    if scene.materials[t.material as usize]
                        .visibility
                        .casts_shadows
                    {
                        blocked += 1;
                        by.get_or_insert_with(|| {
                            format!(
                                "{} (material {})",
                                scene.meshes[t.mesh as usize].name, t.material
                            )
                        });
                    }
                }
            }
            (
                light.name.clone(),
                blocked as f32 / tested.max(1) as f32,
                by,
            )
        })
        .collect()
}

/// Every surface a camera ray through pixel (x, y) passes, nearest first: (distance, mesh, triangle).
pub fn pierce(scene: &Scene, x: f32, y: f32) -> Vec<(f32, usize, usize)> {
    let bvh = Bvh::build(scene);
    let mut ray = camera_ray(&scene.camera, scene.width, scene.height, x, y);
    let mut out = Vec::new();
    let mut walked = 0.0;
    for _ in 0..16 {
        let Some(hit) = bvh.intersect(&ray, f32::INFINITY) else {
            break;
        };
        let tri = &bvh.triangle(scene, &hit);
        walked += hit.t;
        out.push((walked, tri.mesh as usize, tri.prim as usize));
        let step = hit.t + 1e-6;
        ray.origin += ray.dir * step;
        walked += 1e-6;
    }
    out
}

/// For debugging glossy reflections: at what the camera sees through (x, y), the material's roughness and
/// specular colour, where the mirror direction goes, and the mean radiance arriving along it.
pub fn reflection_report(scene: &Scene, x: f32, y: f32) -> Vec<String> {
    let prepared = prepare(scene);
    let bvh = &prepared.bvh;
    let ray = camera_ray(&scene.camera, scene.width, scene.height, x, y);
    let Some(hit) = visible_hit(scene, bvh, &ray, true) else {
        return vec!["nothing hit".into()];
    };
    let tri = &bvh.triangle(scene, &hit);
    let p = tri.v0 + tri.e1 * hit.u + tri.e2 * hit.v;
    let n = if tri.normal.dot(ray.dir) < 0.0 {
        tri.normal
    } else {
        -tri.normal
    };
    let m = shading_material(scene, tri, hit.u, hit.v, &ShadeAt::default());
    let mirror = ray.dir - n * 2.0 * ray.dir.dot(n);
    let mut out = vec![
        format!(
            "view cos {:.4}, roughness {:.4}, specular {:?}, ior {}, metalness {}",
            -ray.dir.dot(n),
            m.specular_roughness,
            m.specular_color,
            m.specular_ior,
            m.metalness
        ),
        format!("mirror direction {mirror:?}"),
    ];
    let r = Ray {
        origin: offset(p, n),
        dir: mirror,
    };
    let t_geom = visible_hit(scene, bvh, &r, false).map_or(f32::INFINITY, |h| h.t);
    for light in &scene.lights {
        if let Some((t, _, _, _)) = hit_light(light, &r, t_geom) {
            out.push(format!(
                "mirror ray passes light {} at {t:.2} (visible to camera {})",
                light.name, light.visible_to_camera
            ));
        }
    }
    match visible_hit(scene, bvh, &r, false) {
        Some(h) => {
            let t = &bvh.triangle(scene, &h);
            out.push(format!(
                "mirror ray hits mesh {} material {} at {:.2}",
                t.mesh, t.material, h.t
            ));
            let q = t.v0 + t.e1 * h.u + t.e2 * h.v;
            let qn = if t.normal.dot(mirror) < 0.0 {
                t.normal
            } else {
                -t.normal
            };
            for light in &scene.lights {
                let centre = light.corner + (light.u + light.v) * 0.5;
                let wi = (centre - q).normalize();
                let blocked = occluded(
                    scene,
                    bvh,
                    &Ray {
                        origin: offset(q, qn),
                        dir: wi,
                    },
                    (centre - q).length() * 0.999,
                );
                out.push(format!(
                    "  there, light {}: surface cos {:.3}, light cos {:.3}, two-sided {}, blocked {blocked}, affects diffuse {}",
                    light.name, wi.dot(qn), -wi.dot(light.normal), light.two_sided, light.affects_diffuse
                ));
            }
        }
        None => out.push("mirror ray hits nothing".into()),
    }
    let mut sum = Vec3::ZERO;
    for i in 0..1024 {
        let mut rng = Rng::new(SamplerKind::Random, 99, i);
        let (l, _, _) = trace_from(scene, &prepared, r, 1, 8, &mut rng, &mut [], None);
        sum += l;
    }
    out.push(format!(
        "mean radiance along the mirror ray (bounced light only) {:?}",
        sum / 1024.0
    ));
    // And with the light the surface there gets directly: a camera-like ray started past the camera
    // counts lights it reaches, so add them by tracing from depth 0 with camera visibility off
    out
}

/// What [`pick`] reports: mesh, triangle, material, and each map channel's UVW.
pub type Picked = (usize, usize, usize, Vec<(u32, Vec3)>);

pub fn pick(scene: &Scene, x: f32, y: f32) -> Option<Picked> {
    let bvh = Bvh::build(scene);
    let ray = camera_ray(&scene.camera, scene.width, scene.height, x, y);
    let hit = visible_hit(scene, &bvh, &ray, true)?;
    let tri = &bvh.triangle(scene, &hit);
    let mesh = &scene.meshes[tri.mesh as usize];
    let w0 = 1.0 - hit.u - hit.v;
    let uvs = mesh
        .uv_channels
        .iter()
        .filter_map(|ch| {
            let [a, b, c] = ch
                .indices
                .get(tri.prim as usize)?
                .map(|i| ch.uvw[i as usize]);
            Some((ch.id, a * w0 + b * hit.u + c * hit.v))
        })
        .collect();
    Some((
        tri.mesh as usize,
        tri.prim as usize,
        tri.material as usize,
        uvs,
    ))
}
