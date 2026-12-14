//! Generates the GGX directional albedo table in src/albedo.rs (run on demand, not in CI):
//!   cargo test -p boa-ray-shade --test albedo_table -- --ignored --nocapture

use boa_ray_shade::Vec2;
use boa_ray_shade::microfacet::Ggx;

const N: usize = 32;

#[test]
#[ignore]
fn print_albedo_table() {
    println!("pub const SIZE: usize = {N};");
    println!("/// E[roughness index][cos θ index], both sampled at (i + 0.5) / {N}.");
    println!("pub const TABLE: [[f32; SIZE]; SIZE] = [");
    for ri in 0..N {
        let roughness = (ri as f32 + 0.5) / N as f32;
        let ggx = Ggx::new(roughness * roughness);
        let row: Vec<String> = (0..N)
            .map(|ci| {
                let mu = (ci as f32 + 0.5) / N as f32;
                let wo = boa_ray_shade::Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
                // Visible-normal sampling: E = mean of G2/G1(wo) over reflected samples, Fresnel = 1
                let samples = 4096;
                let mut sum = 0.0f64;
                for s in 0..samples {
                    let u = Vec2::new(
                        ((s as f32) + 0.5) / samples as f32,
                        (s as f32 * 0.618_034) % 1.0,
                    );
                    let h = ggx.sample_visible_normal(wo, u);
                    let wi = -wo + 2.0 * wo.dot(h) * h;
                    if wi.z > 0.0 {
                        sum += (ggx.g1(wi)) as f64;
                    }
                }
                format!("{:.4}", sum / samples as f64)
            })
            .collect();
        println!("    [{}],", row.join(", "));
    }
    println!("];");
}
