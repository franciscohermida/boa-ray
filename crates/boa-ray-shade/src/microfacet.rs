//! The GGX (Trowbridge-Reitz) microfacet distribution with height-correlated Smith masking, and
//! the exact dielectric Fresnel term. Directions are local: +Z is the normal.

use core::f32::consts::PI;

use glam::{Vec2, Vec3};

#[allow(unused_imports)] // builds with std (tests, and glam with std through obvhs) have f32::sqrt
use crate::FloatExt;

/// GGX with roughness α (α = perceptual roughness², as OpenPBR and V-Ray's GGX use it), possibly
/// stretched along the frame's x.
#[derive(Clone, Copy, Debug)]
pub struct Ggx {
    pub alpha: f32,
    pub alpha_y: f32,
}

/// V-Ray's generalised GGX: a distribution with a tail set by `gamma` (2 is GGX). From Burley's
/// "Physically-Based Shading at Disney", with the shadowing Chaos publishes in vraymtl_glsl: exact at whole
/// gammas and a cubic spline through them between.
#[derive(Clone, Copy, Debug)]
pub struct Gtr {
    pub alpha: f32,
    pub gamma: f32,
}

impl Gtr {
    pub fn d(&self, cos: f32) -> f32 {
        let a2 = (self.alpha * self.alpha).min(0.999);
        let c2 = cos * cos;
        if (self.gamma - 1.0).abs() < 1e-3 {
            let div = PI * libm::logf(a2) * (1.0 + (a2 - 1.0) * c2);
            return if div < (a2 - 1.0) * 1e-6 {
                (a2 - 1.0) / div
            } else {
                0.0
            };
        }
        let divisor = PI
            * (1.0 - libm::powf(a2, 1.0 - self.gamma))
            * libm::powf(1.0 + (a2 - 1.0) * c2, self.gamma);
        let dividend = (self.gamma - 1.0) * (a2 - 1.0);
        if divisor.abs() > dividend.abs() * 1e-6 {
            dividend / divisor
        } else {
            0.0
        }
    }

    /// A microfacet normal, by the distribution (and cos θ · D is its density).
    pub fn sample_normal(&self, u: Vec2) -> Vec3 {
        let a2 = (self.alpha * self.alpha).min(0.999);
        let c2 = if (self.gamma - 1.0).abs() < 1e-3 {
            (1.0 - libm::powf(a2, 1.0 - u.x)) / (1.0 - a2)
        } else {
            let inner = libm::powf(a2, 1.0 - self.gamma) * (1.0 - u.x) + u.x;
            (1.0 - libm::powf(inner, 1.0 / (1.0 - self.gamma))) / (1.0 - a2)
        };
        let c2 = c2.clamp(0.0, 1.0);
        let s = (1.0 - c2).sqrt();
        let phi = 2.0 * PI * u.y;
        Vec3::new(s * libm::cosf(phi), s * libm::sinf(phi), c2.sqrt())
    }

    pub fn g1(&self, v: Vec3) -> f32 {
        if v.z <= 1e-3 {
            return 0.0;
        }
        if v.z >= 1.0 - 1e-6 {
            return 1.0;
        }
        let cot = v.z / (1.0 - v.z * v.z).sqrt();
        let k: [f32; 5] = core::array::from_fn(|i| gtr_shadowing(i, self.alpha, cot));
        let g = self.gamma;
        let near = |w: f32| (g - w).abs() <= 1e-2;
        let res = if g <= 0.01 {
            k[0]
        } else if near(1.0) {
            k[1]
        } else if near(2.0) {
            k[2]
        } else if near(3.0) {
            k[3]
        } else if g >= 4.0 - 1e-2 {
            k[4]
        } else {
            let mut f = [
                k[2] - 2.0 * k[1] + k[0],
                k[3] - 2.0 * k[2] + k[1],
                k[4] - 2.0 * k[3] + k[2],
            ];
            f[1] -= 0.25 * f[0];
            f[2] -= 0.266_666_67 * f[1];
            f[2] *= 0.267_857_14;
            f[1] = (f[1] - f[2]) * 0.266_666_67;
            f[0] = (f[0] - f[1]) * 0.25;
            let i = (g as usize).min(3);
            let mi = if i > 0 { f[i - 1] } else { 0.0 };
            let mi1 = if i < 3 { f[i] } else { 0.0 };
            let (a, b, c, d) = (
                mi1 - mi,
                3.0 * mi,
                (k[i + 1] - k[i]) - (2.0 * mi + mi1),
                k[i],
            );
            let x = g - i as f32;
            ((a * x + b) * x + c) * x + d
        };
        res.clamp(0.0, 1.0)
    }
}

/// The shadowing of a view at cotangent `cot`, for a whole gamma.
fn gtr_shadowing(gamma: usize, alpha: f32, cot: f32) -> f32 {
    let c2 = cot * cot;
    let a2 = (alpha * alpha).min(0.999);
    match gamma {
        0 => 2.0 / (1.0 + (1.0 + 1.0 / c2).sqrt()),
        1 => {
            let (a, b) = ((c2 + a2).sqrt(), (c2 + 1.0).sqrt());
            cot * libm::logf(a2) / (a - b + cot * libm::logf(a2 * (cot + b) / (cot + a)))
        }
        2 => 2.0 / (1.0 + (1.0 + (alpha / cot) * (alpha / cot)).sqrt()),
        3 => {
            let (a, b) = ((c2 + a2).sqrt(), a2 + 1.0);
            4.0 * cot * a * b / (2.0 * cot * b * (cot + a) + a2 * (3.0 * a2 + 1.0))
        }
        _ => {
            let a4 = a2 * a2;
            let a = 8.0 * (a4 + a2 + 1.0);
            let b = (c2 + a2).sqrt();
            let b3 = b * (c2 + a2);
            2.0 * cot * a * b3
                / (a * cot * (b3 + cot * c2)
                    + 3.0
                        * a2
                        * (4.0 * c2 * (2.0 * a4 + a2 + 1.0) + a2 * (5.0 * a4 + 2.0 * a2 + 1.0)))
        }
    }
}

impl Ggx {
    pub fn new(alpha: f32) -> Ggx {
        // Very small α is a mirror numerically; keep it finite and let the sampler handle it
        let alpha = alpha.max(1e-4);
        Ggx {
            alpha,
            alpha_y: alpha,
        }
    }

    /// V-Ray's anisotropy, −1 to 1: stretches by A = 1/(1 − v) for v > 0 and A = 1 + v below, as α·A
    /// across and α/A along, keeping the geometric mean α (vraymtl_glsl's `getGTRAnisotropy`).
    pub fn anisotropic(alpha: f32, anisotropy: f32) -> Ggx {
        let v = anisotropy.clamp(-0.99, 0.99);
        if v == 0.0 {
            return Ggx::new(alpha);
        }
        let a = if v > 0.0 { 1.0 / (1.0 - v) } else { 1.0 + v };
        let alpha = alpha.max(1e-4);
        Ggx {
            alpha: alpha * a,
            alpha_y: alpha / a,
        }
    }

    /// Normal distribution D(h).
    pub fn d(&self, h: Vec3) -> f32 {
        let (ax, ay) = (self.alpha, self.alpha_y);
        let a2 = ax * ay;
        // cos²·α² + sin², with sin² from h's own x and y: the usual cos²·(α² − 1) + 1 rounds to 0 in
        // f32 for a mirror (α² = 1e-8 vanishes next to 1) where h is the normal, making D infinite and
        // 3% of a smooth floor's samples NaN. A pixel drops such a sample; in the browser's passes of
        // one sample that left the pixel black for the pass, colour and denoiser guides alike
        let denom = h.z * h.z * a2 + h.x * h.x * (ay / ax) + h.y * h.y * (ax / ay);
        a2 / (PI * denom * denom).max(f32::MIN_POSITIVE)
    }

    fn lambda(&self, v: Vec3) -> f32 {
        let c2 = v.z * v.z;
        if c2 <= 0.0 {
            return 0.0;
        }
        let a2_tan2 =
            (v.x * v.x * self.alpha * self.alpha + v.y * v.y * self.alpha_y * self.alpha_y) / c2;
        0.5 * (-1.0 + (1.0 + a2_tan2).sqrt())
    }

    /// Smith G1 for one direction.
    pub fn g1(&self, v: Vec3) -> f32 {
        1.0 / (1.0 + self.lambda(v))
    }

    /// Height-correlated Smith G2 for a pair of directions.
    pub fn g2(&self, wo: Vec3, wi: Vec3) -> f32 {
        1.0 / (1.0 + self.lambda(wo) + self.lambda(wi))
    }

    /// Samples a visible normal (Heitz 2018, "Sampling the GGX Distribution of Visible Normals").
    pub fn sample_visible_normal(&self, wo: Vec3, u: Vec2) -> Vec3 {
        let vh = Vec3::new(self.alpha * wo.x, self.alpha_y * wo.y, wo.z).normalize();
        let len2 = vh.x * vh.x + vh.y * vh.y;
        let t1 = if len2 > 0.0 {
            Vec3::new(-vh.y, vh.x, 0.0) / len2.sqrt()
        } else {
            Vec3::X
        };
        let t2 = vh.cross(t1);
        let r = u.x.sqrt();
        let phi = 2.0 * PI * u.y;
        let p1 = r * libm::cosf(phi);
        let s = 0.5 * (1.0 + vh.z);
        let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * libm::sinf(phi);
        let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
        Vec3::new(self.alpha * nh.x, self.alpha_y * nh.y, nh.z.max(1e-6)).normalize()
    }

    /// Density of `sample_visible_normal` turned into a reflected direction: D_v(h) / (4 wo·h), where
    /// D_v(h) = G1(wo) (wo·h) D(h) / wo.z, so wo·h cancels. Computed apart, wo·h came from the half
    /// vector of a grazing view and a mirror (wo.z 3e-5 on the material grid's smooth spheres), whose
    /// rounding made it 0 or below: the pdf fell to 6e-6 where it is 2e11, and one sample weighed 1e15.
    /// For a reflection, wo·h = |wo + wi| / 2 is never negative, so nothing is lost by cancelling it.
    pub fn reflection_pdf(&self, wo: Vec3, h: Vec3) -> f32 {
        if wo.z <= 0.0 {
            return 0.0;
        }
        self.g1(wo) * self.d(h) / (4.0 * wo.z)
    }
}

/// Exact Fresnel reflectance of an unpolarised wave at a dielectric boundary (η = n_t / n_i).
pub fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let cos_i = cos_i.clamp(-1.0, 1.0);
    let (cos_i, eta) = if cos_i < 0.0 {
        (-cos_i, 1.0 / eta)
    } else {
        (cos_i, eta)
    };
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    let rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    0.5 * (rs * rs + rp * rp)
}

/// Exact Fresnel reflectance of a conductor with complex IOR n + ik (k given squared), per channel.
pub fn fresnel_conductor(cos_i: f32, n: Vec3, k2: Vec3) -> Vec3 {
    let c = cos_i.clamp(0.0, 1.0);
    let c2 = c * c;
    let s2 = 1.0 - c2;
    let s4 = s2 * s2;
    let per = |n: f32, k2: f32| {
        let t0 = n * n - k2 - s2;
        let a2b2 = (t0 * t0 + 4.0 * n * n * k2).max(0.0).sqrt();
        let a = (0.5 * (a2b2 + t0)).max(0.0).sqrt();
        let rs = (a2b2 - 2.0 * a * c + c2) / (a2b2 + 2.0 * a * c + c2).max(1e-12);
        let rp = rs * (c2 * a2b2 - 2.0 * a * c * s2 + s4)
            / (c2 * a2b2 + 2.0 * a * c * s2 + s4).max(1e-12);
        (0.5 * (rs + rp)).clamp(0.0, 1.0)
    };
    Vec3::new(per(n.x, k2.x), per(n.y, k2.y), per(n.z, k2.z))
}

/// Gulbrandsen's "Artist Friendly Metallic Fresnel" (JCGT 2014): a complex IOR from a reflectivity
/// `r` (the colour at normal incidence) and an edge tint `g`. Returns (n, k²). Ported from Chaos's
/// MIT-licensed VRayMtl reference (github.com/ChaosGroup/vraymtl_glsl, `getOleNK2`): this is how
/// VRayMtl's metalness turns its diffuse and reflect colours into a metal.
pub fn gulbrandsen_nk2(r: Vec3, g: Vec3) -> (Vec3, Vec3) {
    let r = r.clamp(Vec3::ZERO, Vec3::splat(0.9999));
    let r_sqrt = Vec3::new(r.x.sqrt(), r.y.sqrt(), r.z.sqrt());
    let n_min = (Vec3::ONE - r) / (Vec3::ONE + r);
    let n_max = (Vec3::ONE + r_sqrt) / (Vec3::ONE - r_sqrt);
    let n = n_max + (n_min - n_max) * g;
    let k2 = ((n + Vec3::ONE) * (n + Vec3::ONE) * r - (n - Vec3::ONE) * (n - Vec3::ONE))
        / (Vec3::ONE - r);
    (n, k2.max(Vec3::ZERO))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mirror's D stays finite where h is the normal: the textbook form rounded its denominator to
    /// 0 in f32, and 3% of a smooth floor's samples came out NaN.
    #[test]
    fn mirror_distribution_is_finite() {
        let ggx = Ggx::new(0.0);
        let a2 = ggx.alpha * ggx.alpha;
        let peak = ggx.d(Vec3::Z);
        assert!(peak.is_finite());
        assert!((peak * PI * a2 - 1.0).abs() < 1e-3, "{peak}");
        let wo = Vec3::new(0.3, 0.1, 0.95).normalize();
        let wi = Vec3::new(-wo.x, -wo.y, wo.z);
        assert!(ggx.reflection_pdf(wo, (wo + wi).normalize()).is_finite());
    }

    /// A mirror seen at a grazing angle: the sample's weight f·cos/pdf is G1(wi), at most 1. With
    /// wo·h computed apart in the pdf, this sample (logged on the material grid) weighed 2e15.
    #[test]
    fn grazing_mirror_sample_weight_is_bounded() {
        let ggx = Ggx::new(0.0);
        let wo = Vec3::new(0.27525896, -0.9613701, 0.00003233552);
        let wi = Vec3::new(-0.275259, 0.9613701, 0.00018802959);
        let h = (wo + wi).normalize();
        let f = ggx.d(h) * ggx.g1(wo) * ggx.g1(wi) / (4.0 * wo.z * wi.z);
        let weight = f * wi.z / ggx.reflection_pdf(wo, h);
        assert!(weight.is_finite() && weight <= 1.0 + 1e-3, "{weight}");
    }
}
