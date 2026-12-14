//! Rays per second through boa-ray's BVH and through obvhs's CWBVH on the same scene's world triangles.
//!   cargo run --release -p boa-ray-cpu --example bvh_bench -- <scene.vrscene>
use boa_ray_cpu::{Bvh, Ray};
use glam::{Vec3, Vec3A};
use obvhs::{BvhBuildParams, cwbvh::builder::build_cwbvh_from_tris, ray::RayHit, triangle::Triangle};
use rayon::prelude::*;
use std::time::{Duration, Instant};

fn main() {
    let path = std::env::args().nth(1).expect("a .vrscene");
    let vr = boa_ray_vrscene::Scene::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let scene = boa_ray_import::translate(&vr);
    let mut tris = Vec::new();
    for inst in &scene.instances {
        let mesh = &scene.meshes[inst.mesh];
        for t in &mesh.triangles {
            let [a, b, c] = t.map(|i| inst.transform.transform_point3(mesh.positions[i as usize]));
            tris.push(Triangle { v0: a.into(), v1: b.into(), v2: c.into() });
        }
    }
    println!("{} triangles in {} instances", tris.len(), scene.instances.len());

    let t = Instant::now();
    let bvh = Bvh::build(&scene);
    println!("boa-ray BVH build {:?}", t.elapsed());
    let t = Instant::now();
    let cw = build_cwbvh_from_tris(&tris, BvhBuildParams::medium_build(), &mut Duration::default());
    println!("CWBVH build {:?}", t.elapsed());

    // Rays from points on the triangles in random directions (bounces and shadow rays), and from the
    // camera's position towards random triangles (camera rays)
    let mut s = 12345u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let camera = scene.camera.origin;
    let mut rays = Vec::new();
    for i in 0..2_000_000 {
        let tri = &tris[(rnd() * tris.len() as f32) as usize % tris.len()];
        let (u, v) = (rnd(), rnd());
        let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
        let p: Vec3 = (tri.v0 + (tri.v1 - tri.v0) * u + (tri.v2 - tri.v0) * v).into();
        let (origin, dir) = if i % 2 == 0 {
            let d = Vec3::new(rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0).normalize_or(Vec3::Z);
            (p + d * 1e-4, d)
        } else {
            (camera, (p - camera).normalize())
        };
        rays.push(Ray { origin, dir });
    }

    let t = Instant::now();
    let ours: Vec<Option<f32>> = rays.par_iter().map(|r| bvh.intersect(r, f32::INFINITY).map(|h| h.t)).collect();
    let a = t.elapsed();
    let t = Instant::now();
    let theirs: Vec<Option<f32>> = rays
        .par_iter()
        .map(|r| {
            let ray = obvhs::ray::Ray::new_inf(Vec3A::from(r.origin), Vec3A::from(r.dir));
            let mut hit = RayHit::none();
            cw.ray_traverse(ray, &mut hit, |ray, id| tris[cw.primitive_indices[id] as usize].intersect(ray))
                .then_some(hit.t)
        })
        .collect();
    let b = t.elapsed();
    let agree = ours
        .iter()
        .zip(&theirs)
        .filter(|(a, b)| match (a, b) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-3 * x.max(1.0),
            (None, None) => true,
            _ => false,
        })
        .count();
    let n = rays.len() as f64;
    println!("boa-ray  {:.1} M rays/s", n / a.as_secs_f64() / 1e6);
    println!("CWBVH {:.1} M rays/s", n / b.as_secs_f64() / 1e6);
    println!("same nearest hit for {:.2}% of rays", agree as f64 / n * 100.0);
}
