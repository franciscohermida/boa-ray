//! V-Ray's sun and sky (`SunLight`, `TexSky`), from Preetham, Shirley and Smits, "A Practical Analytic
//! Model for Daylight" (SIGGRAPH 1999), the model V-Ray's own documentation names, plus the CIE skies.
//! PRG Clear Sky is the Prague sky model ([`crate::prague`]), from its dataset; Hošek–Wilkie is rendered
//! with Preetham's, reported.
//!
//! Luminance is in cd/m² (illuminance in lux); `SettingsUnitsInfo.photometric_scale` turns it into image
//! units, as with lights in lumens.

use std::f32::consts::{FRAC_PI_2, PI};

use glam::Vec3;

/// The sky's parameters, directions in the scene's axes with +Z up.
#[derive(Clone, Debug)]
pub struct Sky {
    /// Towards the sun, unit.
    pub sun: Vec3,
    pub turbidity: f32,
    pub model: SkyModel,
    /// Horizontal illuminance of the CIE skies, in lux.
    pub horizontal_lux: f32,
    /// What the ground reflects, below the horizon.
    pub ground_albedo: Vec3,
    /// The Prague model, loaded for this sky's visibility, when the model is PRG.
    pub prague: Option<std::sync::Arc<crate::prague::Prague>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkyModel {
    Preetham,
    CieClear,
    CieOvercast,
    /// V-Ray's PRG Clear Sky (`sky_model` 4 and 5).
    Prague,
}

/// CIE XYZ to linear RGB (Rec.709 primaries).
fn xyz_to_rgb([x, y, z]: [f64; 3]) -> Vec3 {
    let (x, y, z) = (x as f32, y as f32, z as f32);
    Vec3::new(
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    )
    .max(Vec3::ZERO)
}

/// xyY to linear RGB (Rec.709 primaries, as V-Ray's legacy working space).
fn xyy_to_rgb(x: f32, y: f32, luminance: f32) -> Vec3 {
    let y = y.max(1e-4);
    let big_x = x / y * luminance;
    let big_z = (1.0 - x - y) / y * luminance;
    Vec3::new(
        3.2406 * big_x - 1.5372 * luminance - 0.4986 * big_z,
        -0.9689 * big_x + 1.8758 * luminance + 0.0415 * big_z,
        0.0557 * big_x - 0.2040 * luminance + 1.0570 * big_z,
    )
    .max(Vec3::ZERO)
}

/// Perez's distribution, at view angle θ from the zenith and γ from the sun.
fn perez(theta_cos: f32, gamma: f32, c: [f32; 5]) -> f32 {
    let [a, b, cc, d, e] = c;
    let cos_gamma = gamma.cos();
    (1.0 + a * (b / theta_cos.max(0.01)).exp())
        * (1.0 + cc * (d * gamma).exp() + e * cos_gamma * cos_gamma)
}

impl Sky {
    fn sun_zenith(&self) -> f32 {
        self.sun.z.clamp(-1.0, 1.0).acos()
    }

    /// Luminance and chromaticity of the Preetham sky in direction `d` (above the horizon).
    fn preetham(&self, d: Vec3) -> Vec3 {
        let t = self.turbidity;
        let ts = self.sun_zenith().min(FRAC_PI_2);
        let chi = (4.0 / 9.0 - t / 120.0) * (PI - 2.0 * ts);
        // In kcd/m²
        let y_zenith = ((4.0453 * t - 4.9710) * chi.tan() - 0.2155 * t + 2.4192).max(0.0) * 1000.0;
        let (t2, ts2, ts3) = (t * t, ts * ts, ts * ts * ts);
        let x_zenith = t2 * (0.00166 * ts3 - 0.00375 * ts2 + 0.00209 * ts)
            + t * (-0.02903 * ts3 + 0.06377 * ts2 - 0.03202 * ts + 0.00394)
            + (0.11693 * ts3 - 0.21196 * ts2 + 0.06052 * ts + 0.25886);
        let y_chroma_zenith = t2 * (0.00275 * ts3 - 0.00610 * ts2 + 0.00317 * ts)
            + t * (-0.04214 * ts3 + 0.08970 * ts2 - 0.04153 * ts + 0.00516)
            + (0.15346 * ts3 - 0.26756 * ts2 + 0.06670 * ts + 0.26688);
        let cy = [
            0.1787 * t - 1.4630,
            -0.3554 * t + 0.4275,
            -0.0227 * t + 5.3251,
            0.1206 * t - 2.5771,
            -0.0670 * t + 0.3703,
        ];
        let cx = [
            -0.0193 * t - 0.2592,
            -0.0665 * t + 0.0008,
            -0.0004 * t + 0.2125,
            -0.0641 * t - 0.8989,
            -0.0033 * t + 0.0452,
        ];
        let cyc = [
            -0.0167 * t - 0.2608,
            -0.0950 * t + 0.0092,
            -0.0079 * t + 0.2102,
            -0.0441 * t - 1.6537,
            -0.0109 * t + 0.0529,
        ];
        let gamma = d.dot(self.sun).clamp(-1.0, 1.0).acos();
        let at =
            |c: [f32; 5], zenith: f32| zenith * perez(d.z, gamma, c) / perez(1.0, ts, c).max(1e-6);
        xyy_to_rgb(at(cx, x_zenith), at(cyc, y_chroma_zenith), at(cy, y_zenith)) * SKY_SCALE
    }

    /// The Prague model's sky in direction `d`, in cd/m² per channel.
    fn prague(&self, d: Vec3) -> Vec3 {
        let Some(m) = self.prague.as_deref() else {
            return Vec3::ZERO;
        };
        let p = crate::prague::Prague::params(
            [d.x as f64, d.y as f64, d.z as f64],
            [self.sun.x as f64, self.sun.y as f64, self.sun.z as f64],
            self.visibility() as f64,
            self.albedo() as f64,
        );
        xyz_to_rgb(m.sky_xyz(&p)) * PRAGUE_SKY_SCALE
    }

    /// The meteorological range in km the turbidity stands for: 120 / turbidity, so 40 km at
    /// turbidity 3 and 20 at 6 (not Koschmieder's reading of turbidity, 112 km at 3).
    pub fn visibility(&self) -> f32 {
        120.0 / self.turbidity.max(0.5)
    }

    fn albedo(&self) -> f32 {
        ((self.ground_albedo.x + self.ground_albedo.y + self.ground_albedo.z) / 3.0).clamp(0.0, 1.0)
    }

    /// The CIE skies: overcast by Moon and Spencer, clear by the CIE's formula, both white, scaled to
    /// the horizontal illuminance.
    fn cie(&self, d: Vec3) -> Vec3 {
        let e = self.horizontal_lux;
        let l = match self.model {
            SkyModel::CieOvercast => 9.0 * e / (7.0 * PI) * (1.0 + 2.0 * d.z) / 3.0,
            _ => {
                let ts = self.sun_zenith();
                let gamma = d.dot(self.sun).clamp(-1.0, 1.0).acos();
                let shape = |cos_theta: f32, g: f32| {
                    (0.91 + 10.0 * (-3.0 * g).exp() + 0.45 * g.cos() * g.cos())
                        * (1.0 - (-0.32 / cos_theta.max(0.01)).exp())
                };
                // The zenith's share of the horizontal illuminance, by a coarse integral over the sky
                let mut sum = 0.0;
                for i in 0..32 {
                    for j in 0..64 {
                        let theta = (i as f32 + 0.5) / 32.0 * FRAC_PI_2;
                        let phi = (j as f32 + 0.5) / 64.0 * std::f32::consts::TAU;
                        let v = Vec3::new(
                            theta.sin() * phi.cos(),
                            theta.sin() * phi.sin(),
                            theta.cos(),
                        );
                        let g = v.dot(self.sun).clamp(-1.0, 1.0).acos();
                        sum += shape(v.z, g) * v.z * theta.sin();
                    }
                }
                let area = (FRAC_PI_2 / 32.0) * (std::f32::consts::TAU / 64.0);
                let z = shape(1.0, ts);
                let lz = e * z / (sum * area).max(1e-6);
                lz * shape(d.z, gamma) / z.max(1e-6)
            }
        };
        Vec3::splat(l)
    }

    /// What the ground below the horizon shows: lit by the sun and the sky above it, reflecting evenly.
    /// An integral over the sky, so a caller drawing many directions works it out once.
    pub fn ground(&self) -> Vec3 {
        self.ground_albedo * (self.horizontal_lux_of_sky() + self.sun_lux_on_ground()) / PI
    }

    /// Radiance of the sky in direction `d`, in cd/m² per channel.
    pub fn radiance(&self, d: Vec3) -> Vec3 {
        if d.z <= 0.0 {
            return self.ground();
        }
        match self.model {
            SkyModel::Preetham => self.preetham(d),
            SkyModel::Prague => self.prague(d),
            _ => self.cie(d),
        }
    }

    fn sun_lux_on_ground(&self) -> Vec3 {
        if self.model == SkyModel::CieOvercast {
            return Vec3::ZERO;
        }
        self.sun_illuminance() * self.sun.z.max(0.0)
    }

    /// What the sky alone gives a horizontal surface, in lux, by a coarse integral.
    fn horizontal_lux_of_sky(&self) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for i in 0..16 {
            for j in 0..32 {
                let theta = (i as f32 + 0.5) / 16.0 * FRAC_PI_2;
                let phi = (j as f32 + 0.5) / 32.0 * std::f32::consts::TAU;
                let v = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                );
                let l = match self.model {
                    SkyModel::Preetham => self.preetham(v),
                    SkyModel::Prague => self.prague(v),
                    _ => self.cie(v),
                };
                sum += l * (v.z * theta.sin());
            }
        }
        sum * ((FRAC_PI_2 / 16.0) * (std::f32::consts::TAU / 32.0))
    }

    /// The sun's illuminance on a surface facing it, in lux per channel: above the atmosphere, then
    /// through it by a clear-air and a haze term per unit of air mass, the haze growing with turbidity as
    /// in Preetham's Appendix, with numbers per channel for elevations 15 to 70 and turbidity 2 to 6.
    pub fn sun_illuminance(&self) -> Vec3 {
        if self.sun.z <= -0.02 {
            return Vec3::ZERO;
        }
        if let (SkyModel::Prague, Some(m)) = (self.model, self.prague.as_deref()) {
            let s = [self.sun.x as f64, self.sun.y as f64, self.sun.z as f64];
            let p = crate::prague::Prague::params(
                s,
                s,
                (self.visibility() * PRAGUE_SUN_VISIBILITY) as f64,
                self.albedo() as f64,
            );
            let disc = 2.0 * std::f64::consts::PI * (1.0 - crate::prague::SUN_RADIUS.cos());
            return xyz_to_rgb(m.sun_xyz(&p)) * (disc as f32 * PRAGUE_SUN_SCALE);
        }
        // Kasten and Young's air mass
        let zenith_deg = self.sun_zenith().to_degrees().min(93.0);
        let mass = 1.0
            / (zenith_deg.to_radians().cos().max(0.0)
                + 0.50572 * (96.07995 - zenith_deg).powf(-1.6364));
        let beta = 0.04608 * self.turbidity - 0.04586;
        let depth = CLEAR_AIR + HAZE * beta;
        SUN_ABOVE
            * Vec3::new(
                (-depth.x * mass).exp(),
                (-depth.y * mass).exp(),
                (-depth.z * mass).exp(),
            )
    }
}

/// The sun above the atmosphere, in lux per channel.
const SUN_ABOVE: Vec3 = Vec3::new(139_260.0, 124_800.0, 120_960.0);
/// Optical depth per unit of air mass in clean air, and per unit of Ångström's β in haze.
const CLEAR_AIR: Vec3 = Vec3::new(0.0745, 0.134, 0.258);
const HAZE: Vec3 = Vec3::new(1.76, 2.13, 2.90);

/// The Preetham sky's scale on the model's own luminance, in the same colours.
const SKY_SCALE: f32 = 0.86;

/// The PRG sky's scale on the model's own luminance. The sun: as the model gives it, through a
/// clearer atmosphere than the sky's (`PRAGUE_SUN_VISIBILITY`).
const PRAGUE_SKY_SCALE: f32 = 0.98;
const PRAGUE_SUN_SCALE: f32 = 1.0;
/// The PRG sun is dimmed as by 1.15 times the sky's visibility, the same in every channel.
const PRAGUE_SUN_VISIBILITY: f32 = 1.15;

/// The angular radius of the sun's disc, in radians, at V-Ray's `size_multiplier` 1.
pub const SUN_RADIUS: f32 = 0.004_65;
