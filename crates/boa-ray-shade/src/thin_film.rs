//! VRayMtl's thin film: the Airy reflectance of Belcour and Barla, "A Practical Extension to Microfacet
//! Theory for the Modeling of Varying Iridescence" (2017), replacing Fresnel on the reflection. Ported
//! from Chaos's MIT-licensed reference (github.com/ChaosGroup/vraymtl_glsl, `getFresnelAiry`).

use core::f32::consts::PI;

use glam::Vec3;

#[allow(unused_imports)]
use crate::FloatExt;

fn sqr(x: f32) -> f32 {
    x * x
}

/// Polarised Fresnel amplitude and phase at a dielectric boundary, (s, p) each.
fn dielectric(cos: f32, n1: f32, n2: f32) -> ([f32; 2], [f32; 2]) {
    let eta2 = sqr(n1 / n2);
    let st2 = 1.0 - cos * cos;
    if eta2 * st2 >= 1.0 {
        let s = if cos.abs() > 1e-6 {
            (st2 - 1.0 / eta2).max(0.0).sqrt() / cos
        } else {
            1e6
        };
        return (
            [1.0, 1.0],
            [2.0 * libm::atanf(-eta2 * s), 2.0 * libm::atanf(-s)],
        );
    }
    let cos_t = (1.0 - eta2 * st2).sqrt();
    let rs = (n2 * cos - n1 * cos_t) / (n2 * cos + n1 * cos_t);
    let rp = (n1 * cos - n2 * cos_t) / (n1 * cos + n2 * cos_t);
    (
        [rs * rs, rp * rp],
        [
            if rs < 0.0 { PI } else { 0.0 },
            if rp < 0.0 { PI } else { 0.0 },
        ],
    )
}

/// The same at a boundary with a conductor of extinction² `k2`.
fn conductor(cos: f32, n1: f32, n2: f32, k2: f32) -> ([f32; 2], [f32; 2]) {
    if k2 < 1e-12 {
        return dielectric(cos, n1, n2);
    }
    let k = k2.sqrt();
    let (n1s, n2s) = (n1 * n1, n2 * n2);
    let a = n2s * (1.0 - k2) - n1s * (1.0 - cos * cos);
    let b = (a * a + sqr(2.0 * n2s * k2)).sqrt();
    let u = ((a + b) * 0.5).max(0.0).sqrt();
    let v = ((b - a) * 0.5).max(0.0).sqrt();
    let (us, vs) = (u * u, v * v);
    let c = n1 * cos;
    let fy = (sqr(c - u) + vs) / (sqr(c + u) + vs);
    let phi_y = libm::atan2f(2.0 * v * c, us + vs - c * c) + PI;
    let d = n2s * cos;
    let e = d * (1.0 - k2);
    let g = n1 * u;
    let h = 2.0 * n2s * k * cos;
    let i = n1 * v;
    let fx = (sqr(e - g) + sqr(h - i)) / (sqr(e + g) + sqr(h + i));
    let phi_x = libm::atan2f(
        2.0 * n1 * i * (2.0 * k * u - (1.0 - k2) * v),
        sqr(i * (1.0 + k2)) - n1s * (us + vs),
    );
    ([fx, fy], [phi_x, phi_y])
}

/// The XYZ sensitivity curves in Fourier space, at optical path difference `opd` and phase `shift`.
fn sensitivity(opd: f32, shift: Vec3) -> Vec3 {
    let phase = 2.0 * PI * opd;
    let val = Vec3::new(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = Vec3::new(1.6810e6, 1.7953e6, 2.2084e6);
    let var = Vec3::new(4.3278e9, 9.3046e9, 6.6121e9);
    let term = |val: f32, pos: f32, var: f32, shift: f32| {
        val * (2.0 * PI * var).sqrt()
            * libm::cosf(pos * phase + shift)
            * libm::expf(-var * phase * phase)
    };
    let mut xyz = Vec3::new(
        term(val.x, pos.x, var.x, shift.x),
        term(val.y, pos.y, var.y, shift.y),
        term(val.z, pos.z, var.z, shift.z),
    );
    xyz.x += term(9.7470e-14, 2.2399e6, 4.5282e9, shift.x);
    xyz / 1.0685e-7
}

fn spectral(r12: f32, rs: Vec3, t121: f32, r123: Vec3, d: f32, phi2: Vec3) -> Vec3 {
    let mut r = Vec3::splat(r12) + rs;
    let mut cm = rs - Vec3::splat(t121);
    for m in 1..=2 {
        cm *= r123;
        r += cm * (sensitivity(m as f32 * d, phi2 * m as f32) * 2.0);
    }
    r
}

/// Airy reflectance at incidence cosine `cos`, over a base of index `ior` and extinction² `k2`, through a
/// film `thickness` nanometres thick of index `film_ior`.
pub fn airy(cos: f32, ior: Vec3, k2: Vec3, thickness: f32, film_ior: f32) -> Vec3 {
    if cos < 1e-6 {
        return Vec3::ZERO;
    }
    if ior.x <= 1e-6 || film_ior <= 1e-6 {
        return Vec3::ONE;
    }
    let (eta1, eta2) = (1.0f32, film_ior);
    let sin2 = sqr(eta1 / eta2) * (1.0 - cos * cos);
    if sin2 >= 1.0 {
        return Vec3::ONE;
    }
    // In metres: the sensitivity curves' positions are in inverse metres
    let cos2 = (1.0 - sin2).sqrt();
    let d = 2.0 * eta2 * (thickness * 1e-9) * cos2;
    let (r12, phi12) = dielectric(cos, eta1, eta2);
    let t121 = [1.0 - r12[0], 1.0 - r12[1]];
    let phi21 = [PI - phi12[0], PI - phi12[1]];
    let (rx, px) = conductor(cos2, eta2, ior.x, k2.x);
    let (ry, py) = conductor(cos2, eta2, ior.y, k2.y);
    let (rz, pz) = conductor(cos2, eta2, ior.z, k2.z);
    let (r23s, r23p) = (
        Vec3::new(rx[0], ry[0], rz[0]),
        Vec3::new(rx[1], ry[1], rz[1]),
    );
    let (p23s, p23p) = (
        Vec3::new(px[0], py[0], pz[0]),
        Vec3::new(px[1], py[1], pz[1]),
    );
    let phi2s = Vec3::splat(phi21[0]) + p23s;
    let phi2p = Vec3::splat(phi21[1]) + p23p;
    let r123s = r23s * r12[0];
    let r123p = r23p * r12[1];
    let root = |v: Vec3| {
        Vec3::new(
            v.x.max(0.0).sqrt(),
            v.y.max(0.0).sqrt(),
            v.z.max(0.0).sqrt(),
        )
    };
    let rss = r23s * sqr(t121[0]) / (Vec3::ONE - r123s).max(Vec3::splat(1e-6));
    let rsp = r23p * sqr(t121[1]) / (Vec3::ONE - r123p).max(Vec3::splat(1e-6));
    let r = (spectral(r12[0], rss, t121[0], root(r123s), d, phi2s)
        + spectral(r12[1], rsp, t121[1], root(r123p), d, phi2p))
        * 0.5;
    // XYZ to the renderer's RGB
    Vec3::new(
        2.370673 * r.x - 0.900039 * r.y - 0.470634 * r.z,
        -0.513883 * r.x + 1.425302 * r.y + 0.088581 * r.z,
        0.005298 * r.x - 0.014695 * r.y + 1.009397 * r.z,
    )
    .clamp(Vec3::ZERO, Vec3::ONE)
}
