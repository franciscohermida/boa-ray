//! VRayMtl's sheen: Estevez and Kulla's "Production Friendly Microfacet Sheen BRDF" (2017) with a fixed
//! conductor Fresnel, and a table of its directional albedo to dim the diffuse by. Ported from Chaos's
//! MIT-licensed reference (github.com/ChaosGroup/vraymtl_glsl, `sheenBRDF`, `sheenAlbedoLUT`).

use core::f32::consts::PI;

use glam::Vec3;

const SHEEN_N: f32 = 2.9114;
const SHEEN_K: f32 = 3.0893;
const SIZE: usize = 16;

/// The sheen's directional albedo by roughness (rows) and cos θ (columns).
#[rustfmt::skip]
pub const ALBEDO: [f32; SIZE * SIZE] = [
    0.64503, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
    0.44977, 0.26630, 0.18104, 0.12713, 0.08979, 0.06302, 0.04360, 0.02954, 0.01947, 0.01245, 0.00762, 0.00438, 0.00229, 0.00103, 0.00035, 0.00005,
    0.38310, 0.26927, 0.20305, 0.15812, 0.12440, 0.09790, 0.07660, 0.05932, 0.04531, 0.03419, 0.02527, 0.01810, 0.01234, 0.00780, 0.00429, 0.00170,
    0.36921, 0.27749, 0.21857, 0.17769, 0.14612, 0.12046, 0.09902, 0.08085, 0.06543, 0.05263, 0.04182, 0.03255, 0.02453, 0.01759, 0.01161, 0.00650,
    0.37188, 0.28926, 0.23348, 0.19442, 0.16387, 0.13861, 0.11709, 0.09843, 0.08221, 0.06847, 0.05657, 0.04605, 0.03662, 0.02811, 0.02040, 0.01344,
    0.38180, 0.30284, 0.24825, 0.20989, 0.17968, 0.15446, 0.13273, 0.11365, 0.09683, 0.08242, 0.06979, 0.05843, 0.04806, 0.03849, 0.02961, 0.02137,
    0.39514, 0.31710, 0.26267, 0.22437, 0.19410, 0.16870, 0.14666, 0.12715, 0.10981, 0.09488, 0.08168, 0.06971, 0.05867, 0.04836, 0.03868, 0.02957,
    0.40983, 0.33122, 0.27639, 0.23780, 0.20725, 0.18153, 0.15912, 0.13919, 0.12140, 0.10601, 0.09236, 0.07993, 0.06839, 0.05755, 0.04731, 0.03762,
    0.42452, 0.34459, 0.28906, 0.25001, 0.21907, 0.19299, 0.17020, 0.14987, 0.13168, 0.11592, 0.10191, 0.08911, 0.07719, 0.06598, 0.05535, 0.04527,
    0.43822, 0.35667, 0.30038, 0.26082, 0.22948, 0.20304, 0.17990, 0.15923, 0.14070, 0.12464, 0.11035, 0.09727, 0.08509, 0.07361, 0.06272, 0.05239,
    0.45014, 0.36703, 0.31005, 0.27004, 0.23836, 0.21161, 0.18820, 0.16726, 0.14848, 0.13220, 0.11771, 0.10444, 0.09208, 0.08043, 0.06937, 0.05890,
    0.45964, 0.37532, 0.31783, 0.27751, 0.24559, 0.21866, 0.19507, 0.17397, 0.15503, 0.13861, 0.12400, 0.11064, 0.09818, 0.08643, 0.07530, 0.06476,
    0.46621, 0.38123, 0.32352, 0.28309, 0.25111, 0.22412, 0.20048, 0.17933, 0.16034, 0.14389, 0.12926, 0.11587, 0.10340, 0.09164, 0.08050, 0.06997,
    0.46947, 0.38454, 0.32698, 0.28669, 0.25484, 0.22796, 0.20442, 0.18335, 0.16443, 0.14805, 0.13348, 0.12016, 0.10775, 0.09606, 0.08499, 0.07452,
    0.46915, 0.38511, 0.32810, 0.28824, 0.25674, 0.23016, 0.20687, 0.18602, 0.16730, 0.15109, 0.13670, 0.12353, 0.11127, 0.09971, 0.08876, 0.07842,
    0.46510, 0.38285, 0.32683, 0.28769, 0.25679, 0.23070, 0.20784, 0.18736, 0.16896, 0.15304, 0.13891, 0.12599, 0.11395, 0.10260, 0.09184, 0.08168,
];

/// 1 − the average albedo, by roughness: what the diffuse's dimming is normalised by.
pub const ONE_MINUS_AVERAGE: [f32; SIZE] = [
    1.00000, 0.97841, 0.96276, 0.94874, 0.93569, 0.92349, 0.91217, 0.90178, 0.89235, 0.88392,
    0.87652, 0.87017, 0.86488, 0.86065, 0.85749, 0.85538,
];

fn conductor_fresnel(cos: f32) -> f32 {
    let c2 = cos * cos;
    let n2k2 = SHEEN_N * SHEEN_N + SHEEN_K * SHEEN_K;
    let nc2 = 2.0 * SHEEN_N * cos;
    let rsa = n2k2 + c2;
    let rpa = n2k2 * c2 + 1.0;
    0.5 * ((rsa - nc2) / (rsa + nc2) + (rpa - nc2) / (rpa + nc2))
}

fn fit(a: f32, b: f32, c: f32, d: f32, e: f32, x: f32) -> f32 {
    a / (1.0 + b * libm::powf(x, c)) + d * x + e
}

fn l(x: f32, roughness: f32) -> f32 {
    let t = (1.0 - roughness) * (1.0 - roughness);
    t * fit(25.3245, 3.32435, 0.16801, -1.27393, -4.85967, x)
        + (1.0 - t) * fit(21.5473, 3.82987, 0.19823, -1.97760, -4.32054, x)
}

fn lambda(cos: f32, roughness: f32) -> f32 {
    if cos < 0.5 {
        libm::expf(l(cos, roughness))
    } else {
        libm::expf(2.0 * l(0.5, roughness) - l(1.0 - cos, roughness))
    }
}

fn shadowing(cos_o: f32, cos_i: f32, roughness: f32) -> f32 {
    let c1 = 1.0 - cos_i;
    let (c2, c4) = (c1 * c1, c1 * c1 * c1 * c1);
    let c8 = c4 * c4;
    let _ = c2;
    let lambda_i = libm::powf(lambda(cos_i, roughness), 1.0 + 2.0 * c8);
    1.0 / (1.0 + lambda(cos_o, roughness) + lambda_i)
}

/// The sheen BRDF (without its colour), for local directions above the surface.
pub fn brdf(wo: Vec3, wi: Vec3, roughness: f32) -> f32 {
    if wo.z <= 1e-6 || wi.z <= 1e-6 {
        return 0.0;
    }
    let r = roughness.clamp(1e-3, 1.0);
    let h = (wo + wi).normalize();
    let sin2 = (1.0 - h.z * h.z).clamp(0.0, 1.0);
    let inv = 1.0 / r;
    let d = (2.0 + inv) * libm::powf(sin2, 0.5 * inv) / (2.0 * PI);
    d * shadowing(wo.z, wi.z, r) * conductor_fresnel(wo.dot(h).clamp(0.0, 1.0))
        / (4.0 * wo.z * wi.z)
}

/// The sheen's albedo at incidence cosine `cos`.
pub fn directional_albedo(cos: f32, roughness: f32) -> f32 {
    let x = cos.clamp(0.0, 1.0) * (SIZE - 1) as f32;
    let y = roughness.clamp(0.0, 1.0) * (SIZE - 1) as f32;
    let (ix, iy) = (x as usize, y as usize);
    let (ix2, iy2) = ((ix + 1).min(SIZE - 1), (iy + 1).min(SIZE - 1));
    let (fx, fy) = (x - ix as f32, y - iy as f32);
    let at = |r: usize, c: usize| ALBEDO[r * SIZE + c];
    let v1 = at(iy, ix) * (1.0 - fx) + at(iy, ix2) * fx;
    let v2 = at(iy2, ix) * (1.0 - fx) + at(iy2, ix2) * fx;
    (v1 * (1.0 - fy) + v2 * fy).clamp(0.0, 1.0)
}

/// How the sheen dims the diffuse towards the light (the view's dimming is in the lobe's weight).
pub fn light_dim(color: Vec3, cos: f32, roughness: f32) -> Vec3 {
    let y = roughness.clamp(0.0, 1.0) * (SIZE - 1) as f32;
    let iy = y as usize;
    let iy2 = (iy + 1).min(SIZE - 1);
    let f = y - iy as f32;
    let average = ONE_MINUS_AVERAGE[iy] * (1.0 - f) + ONE_MINUS_AVERAGE[iy2] * f;
    (Vec3::ONE - color * directional_albedo(cos, roughness)) / average
}
