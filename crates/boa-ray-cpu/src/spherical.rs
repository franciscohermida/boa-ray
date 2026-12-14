//! Sampling a rectangle light by the solid angle it fills as seen from a point (Ureña, Fajardo and
//! King, "An Area-Preserving Parametrization for Spherical Rectangles", EGSR 2013; PBRT-v4's
//! SphericalRectangle). Uniform over the light's area, a big light close to the point is sampled
//! unevenly: its near part, where 1/distance² is large, gets as few samples as its far part. A product shot's
//! softboxes are big and close to the products.

use glam::Vec3;

/// Outside this range (steradians) a rectangle is sampled by area, as PBRT-v4 does: below it the angles
/// cancel to noise even in double precision (a light seen nearly edge-on), above it the warp is too
/// steep near the poles for single-precision sampling.
const SOLID_ANGLE_RANGE: std::ops::Range<f64> = 3e-4..6.22;

/// A rectangle as seen from a point, ready to sample.
pub(crate) struct SphericalRect {
    origin: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
    z0: f32,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    b0: f32,
    b1: f32,
    k: f32,
    /// The solid angle, in steradians.
    pub solid_angle: f32,
}

impl SphericalRect {
    /// The rectangle `corner + s·u + t·v` (s, t in 0..1) seen from `origin`; None when it's too small
    /// or edge-on for the parametrization to be reliable (area sampling then).
    pub(crate) fn new(corner: Vec3, u: Vec3, v: Vec3, origin: Vec3) -> Option<SphericalRect> {
        let (exl, eyl) = (u.length(), v.length());
        let x = u / exl;
        let y = v / eyl;
        let mut z = x.cross(y);
        let d = corner - origin;
        let mut z0 = d.dot(z);
        if z0 > 0.0 {
            z = -z;
            z0 = -z0;
        }
        if z0.abs() < 1e-7 {
            return None;
        }
        let (x0, y0) = (d.dot(x), d.dot(y));
        let (x1, y1) = (x0 + exl, y0 + eyl);
        // The solid angle is a difference of angles near π each, so it is worked out in double
        // precision: in single, a light filling 1e-3 sr came out several times too large
        let (dx0, dx1, dy0, dy1, dz0) = (x0 as f64, x1 as f64, y0 as f64, y1 as f64, z0 as f64);
        let (v00, v01, v10, v11) = (
            [dx0, dy0, dz0],
            [dx0, dy1, dz0],
            [dx1, dy0, dz0],
            [dx1, dy1, dz0],
        );
        let (n0, n1, n2, n3) = (
            unit_cross(v00, v10),
            unit_cross(v10, v11),
            unit_cross(v11, v01),
            unit_cross(v01, v00),
        );
        let angle = |a: [f64; 3], b: [f64; 3]| {
            (-(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
                .clamp(-1.0, 1.0)
                .acos()
        };
        let (g0, g1, g2, g3) = (angle(n0, n1), angle(n1, n2), angle(n2, n3), angle(n3, n0));
        let k = std::f64::consts::TAU - g2 - g3;
        let solid_angle = g0 + g1 - k;
        if !(solid_angle.is_finite() && SOLID_ANGLE_RANGE.contains(&solid_angle)) {
            return None;
        }
        Some(SphericalRect {
            origin,
            x,
            y,
            z,
            z0,
            x0,
            x1,
            y0,
            y1,
            b0: n0[2] as f32,
            b1: n2[2] as f32,
            k: k as f32,
            solid_angle: solid_angle as f32,
        })
    }

    /// A point on the rectangle from two uniform numbers, uniform in solid angle (pdf 1 / solid_angle).
    pub(crate) fn sample(&self, a: f32, b: f32) -> Vec3 {
        let au = a * self.solid_angle + self.k;
        let fu = (au.cos() * self.b0 - self.b1) / au.sin();
        let cu = (1.0 / (fu * fu + self.b0 * self.b0).sqrt())
            .copysign(fu)
            .clamp(-1.0, 1.0);
        let xu = (-(cu * self.z0) / (1.0 - cu * cu).max(1e-12).sqrt()).clamp(self.x0, self.x1);
        let d = (xu * xu + self.z0 * self.z0).sqrt();
        let h0 = self.y0 / (d * d + self.y0 * self.y0).sqrt();
        let h1 = self.y1 / (d * d + self.y1 * self.y1).sqrt();
        let hv = h0 + b * (h1 - h0);
        let hv2 = hv * hv;
        let yv = if hv2 < 1.0 - 1e-6 {
            (hv * d / (1.0 - hv2).sqrt()).clamp(self.y0, self.y1)
        } else {
            self.y1
        };
        self.origin + self.x * xu + self.y * yv + self.z * self.z0
    }
}

/// a × b, normalised, in double precision (the workspace's glam has no f64 types).
fn unit_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    [c[0] / l, c[1] / l, c[2] / l]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A centred a × b rectangle at distance d fills 4·asin(ab / √((a² + 4d²)(b² + 4d²))) sr. In single
    /// precision the small ones came out several times too large.
    #[test]
    fn solid_angle_matches_closed_form() {
        for (side, d) in [(1.0f32, 0.5f32), (1.0, 3.0), (0.05, 2.0), (0.02, 1.5)] {
            let corner = Vec3::new(-side / 2.0, -side / 2.0, -d);
            let (u, v) = (Vec3::X * side, Vec3::Y * side);
            let (a, d) = (side as f64, d as f64);
            let exact = 4.0 * (a * a / (a * a + 4.0 * d * d)).asin();
            match SphericalRect::new(corner, u, v, Vec3::ZERO) {
                Some(sr) => {
                    let err = (sr.solid_angle as f64 - exact).abs() / exact;
                    assert!(
                        err < 1e-3,
                        "side {side}, distance {d}: {} sr against {exact}",
                        sr.solid_angle
                    );
                }
                None => assert!(
                    exact < 3e-4,
                    "side {side}, distance {d}: {exact} sr fell back to area"
                ),
            }
        }
    }
}
