//! Turning uniform random numbers into directions.

use core::f32::consts::PI;

use glam::{Vec2, Vec3};

#[allow(unused_imports)] // builds with std (tests, and glam with std through obvhs) have f32::sqrt
use crate::FloatExt;

/// Cosine-weighted direction on the +Z hemisphere (Malley's method via a concentric disk).
pub fn cosine_hemisphere(u: Vec2) -> Vec3 {
    let d = concentric_disk(u);
    let z = (1.0 - d.length_squared()).max(0.0).sqrt();
    Vec3::new(d.x, d.y, z)
}

/// A direction uniform over the upper hemisphere (density 1 / 2π).
pub fn uniform_hemisphere(u: Vec2) -> Vec3 {
    let z = u.x;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * core::f32::consts::PI * u.y;
    Vec3::new(r * libm::cosf(phi), r * libm::sinf(phi), z.max(1e-6))
}

pub fn cosine_hemisphere_pdf(cos_theta: f32) -> f32 {
    cos_theta.max(0.0) / PI
}

/// Shirley and Chiu's area-preserving map from the square to the unit disk.
pub fn concentric_disk(u: Vec2) -> Vec2 {
    let o = u * 2.0 - Vec2::ONE;
    if o.x == 0.0 && o.y == 0.0 {
        return Vec2::ZERO;
    }
    let (r, theta) = if o.x.abs() > o.y.abs() {
        (o.x, PI / 4.0 * (o.y / o.x))
    } else {
        (o.y, PI / 2.0 - PI / 4.0 * (o.x / o.y))
    };
    Vec2::new(r * libm::cosf(theta), r * libm::sinf(theta))
}

/// The power heuristic (β = 2) for multiple importance sampling, written as 1 / (1 + (b/a)²) so
/// near-mirror densities (10¹⁰ and up) don't overflow when squared.
pub fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    if pdf_a <= 0.0 || pdf_a.is_nan() {
        return 0.0;
    }
    if pdf_b <= 0.0 || pdf_b.is_nan() {
        return 1.0;
    }
    let r = pdf_b / pdf_a;
    1.0 / (1.0 + r * r)
}
