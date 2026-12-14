// Ported from PragueSkyModel.cpp, Copyright 2022 Charles University, SPDX-License-Identifier: Apache-2.0.
// Changes: Rust, the radiance and transmittance only, the solar table's visible part, XYZ output.

//! V-Ray's PRG Clear Sky: the Prague sky model (Wilkie et al., "A fitted radiance and attenuation model
//! for realistic atmospheres", SIGGRAPH 2021; Vévoda et al., "A Wide Spectral Range Sky Radiance Model",
//! CGF 2022), ported from Charles University's C++ implementation (Apache-2.0,
//! github.com/PetrVevoda/pragueskymodel). It reconstructs spectral sky radiance from a fitted dataset;
//! this reads the dataset's radiance and transmittance (not its polarisation) and evaluates them for an
//! observer on the ground, integrated against the CIE 1931 matching functions into XYZ.
//!
//! The dataset is a file of its own, [`DATASET`] (108 MB, Zenodo record 19140728), not in the repo: a
//! scene finds it as it finds any file it names, beside the scene or in boa-ray's data folder.

use std::f64::consts::PI;

/// The dataset for an observer on the ground: visibilities 20 to 131.8 km, every albedo and elevation.
pub const DATASET: &str = "PragueSkyModelDatasetGround.dat";

const PLANET_RADIUS: f64 = 6_378_000.0;
const SAFETY_ALTITUDE: f64 = 50.0;
/// The longest distance to the atmosphere's edge in the transmittance model.
const DIST_TO_EDGE: f64 = 1_571_524.413_613;
const ATMOSPHERE_WIDTH: f64 = 100_000.0;
/// The sun's angular radius (0.2667°).
pub const SUN_RADIUS: f64 = 0.004_654_793;

/// What the angles and the configuration come to for one direction.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// From the zenith.
    theta: f64,
    /// From the sun.
    gamma: f64,
    /// From the shadow plane's normal, for suns below the horizon.
    shadow: f64,
    /// From the zenith, corrected for the observer's altitude.
    zero: f64,
    /// The sun's elevation.
    elevation: f64,
    altitude: f64,
    /// Meteorological range in km.
    visibility: f64,
    albedo: f64,
}

#[derive(Clone, Copy, Debug)]
struct Lerp {
    index: usize,
    factor: f64,
}

/// Where `value` falls between two of `breaks` (clamped to them).
fn lerp_at(value: f64, breaks: &[f64]) -> Lerp {
    let clamped = value.clamp(breaks[0], breaks[breaks.len() - 1]);
    let next = 1 + breaks[1..].partition_point(|&b| b <= clamped);
    if next == breaks.len() {
        Lerp {
            index: next - 1,
            factor: 0.0,
        }
    } else {
        Lerp {
            index: next - 1,
            factor: (clamped - breaks[next - 1]) / (breaks[next] - breaks[next - 1]),
        }
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    (1.0 - t) * a + t * b
}

fn half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x3ff) as f64;
    sign * match exponent {
        0 => mantissa * 2f64.powi(-24),
        31 => f64::INFINITY,
        e => (1.0 + mantissa / 1024.0) * 2f64.powi(e - 15),
    }
}

/// Little-endian values one after another.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize, what: &str) -> Result<&[u8], String> {
        let b = self
            .bytes
            .get(self.at..self.at + n)
            .ok_or_else(|| format!("the sky dataset ends before its {what}"))?;
        self.at += n;
        Ok(b)
    }
    fn int(&mut self, what: &str) -> Result<usize, String> {
        let v = i32::from_le_bytes(self.take(4, what)?.try_into().unwrap());
        usize::try_from(v).map_err(|_| format!("the sky dataset's {what} is negative"))
    }
    fn double(&mut self, what: &str) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8, what)?.try_into().unwrap()))
    }
    fn doubles(&mut self, n: usize, what: &str) -> Result<Vec<f64>, String> {
        (0..n).map(|_| self.double(what)).collect()
    }
    fn float(&mut self, what: &str) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }
    fn half(&mut self, what: &str) -> Result<f64, String> {
        Ok(half(u16::from_le_bytes(
            self.take(2, what)?.try_into().unwrap(),
        )))
    }
    /// A count and that many doubles.
    fn list(&mut self, what: &str) -> Result<Vec<f64>, String> {
        let n = self.int(what)?;
        if n < 1 {
            return Err(format!("the sky dataset has no {what}"));
        }
        self.doubles(n, what)
    }
}

/// The model, loaded for the visibilities around one.
pub struct Prague {
    channels: usize,
    channel_start: f64,
    channel_width: f64,
    visibilities: Vec<f64>,
    albedos: Vec<f64>,
    altitudes: Vec<f64>,
    elevations: Vec<f64>,
    rank: usize,
    sun_breaks: Vec<f64>,
    zenith_breaks: Vec<f64>,
    emph_breaks: Vec<f64>,
    /// Per configuration: `rank` × (sun then zenith coefficients), then the emphasis coefficients.
    radiance: Vec<f32>,
    a_dim: usize,
    d_dim: usize,
    rank_trans: usize,
    altitudes_trans: Vec<f64>,
    visibilities_trans: Vec<f64>,
    trans_u: Vec<f32>,
    trans_v: Vec<f32>,
    /// Each channel's integral of the CIE matching functions, × 683 lm/W.
    cmf: Vec<[f64; 3]>,
}

impl std::fmt::Debug for Prague {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Prague sky model ({} channels, visibilities {:?})",
            self.channels, self.visibilities
        )
    }
}

impl Prague {
    /// Reads the dataset, keeping the radiance of the one or two visibilities around `visibility` (km).
    pub fn parse(bytes: &[u8], visibility: f64) -> Result<Prague, String> {
        let mut r = Reader { bytes, at: 0 };
        let all = r.list("visibilities")?;
        // The two visibilities around the one asked for, or the nearest end
        let (skipped, visibilities) = if all.len() <= 1 || visibility <= all[0] {
            (0, vec![all[0]])
        } else if visibility >= all[all.len() - 1] {
            (all.len() - 1, vec![all[all.len() - 1]])
        } else {
            let i = all.partition_point(|&v| v <= visibility);
            (i - 1, vec![all[i - 1], all[i]])
        };
        let albedos = r.list("albedos")?;
        let altitudes = r.list("altitudes")?;
        let elevations = r.list("elevations")?;
        let channels = r.int("channels")?;
        let channel_start = r.double("channel start")?;
        let channel_width = r.double("channel width")?;
        let rank = r.int("rank")?;
        let sun_breaks = r.list("sun breaks")?;
        let zenith_breaks = r.list("zenith breaks")?;
        let emph_breaks = r.list("emphasis breaks")?;
        let per_visibility = channels * elevations.len() * altitudes.len() * albedos.len();
        let config_bytes =
            ((sun_breaks.len() + zenith_breaks.len()) * 2 + 8) * rank + emph_breaks.len() * 2;
        let single = (sun_breaks.len() + zenith_breaks.len()) * rank + emph_breaks.len();
        r.take(config_bytes * per_visibility * skipped, "radiance")?;
        let configs = per_visibility * visibilities.len();
        let mut radiance = Vec::with_capacity(single * configs);
        for _ in 0..configs {
            for _ in 0..rank {
                for _ in 0..sun_breaks.len() {
                    radiance.push(r.half("sun coefficients")? as f32);
                }
                let scale = r.double("zenith scale")?;
                for _ in 0..zenith_breaks.len() {
                    radiance.push((r.half("zenith coefficients")? / scale) as f32);
                }
            }
            for _ in 0..emph_breaks.len() {
                radiance.push(r.half("emphasis coefficients")? as f32);
            }
        }
        r.take(
            config_bytes * per_visibility * (all.len() - skipped - visibilities.len()),
            "radiance",
        )?;

        let d_dim = r.int("transmittance distances")?;
        let a_dim = r.int("transmittance altitudes")?;
        let visibilities_count = r.int("transmittance visibilities")?;
        let altitudes_count = r.int("transmittance altitude count")?;
        let rank_trans = r.int("transmittance rank")?;
        let altitudes_trans = (0..altitudes_count)
            .map(|_| r.float("transmittance altitudes").map(f64::from))
            .collect::<Result<Vec<_>, _>>()?;
        let visibilities_trans = (0..visibilities_count)
            .map(|_| r.float("transmittance visibilities").map(f64::from))
            .collect::<Result<Vec<_>, _>>()?;
        let floats = |r: &mut Reader, n: usize| -> Result<Vec<f32>, String> {
            (0..n).map(|_| r.float("transmittance")).collect()
        };
        let trans_u = floats(&mut r, d_dim * a_dim * rank_trans * altitudes_count)?;
        let trans_v = floats(
            &mut r,
            visibilities_count * rank_trans * channels * altitudes_count,
        )?;

        let cmf = (0..channels)
            .map(|c| {
                let from = channel_start + c as f64 * channel_width;
                let mut sum = [0.0; 3];
                let steps = (channel_width.ceil() as usize).max(1);
                for k in 0..steps {
                    let nm = from + (k as f64 + 0.5) * channel_width / steps as f64;
                    let m = cie(nm);
                    for (s, v) in sum.iter_mut().zip(m) {
                        *s += 683.0 * v * channel_width / steps as f64;
                    }
                }
                sum
            })
            .collect();
        Ok(Prague {
            channels,
            channel_start,
            channel_width,
            visibilities,
            albedos,
            altitudes,
            elevations,
            rank,
            sun_breaks,
            zenith_breaks,
            emph_breaks,
            radiance,
            a_dim,
            d_dim,
            rank_trans,
            altitudes_trans,
            visibilities_trans,
            trans_u,
            trans_v,
            cmf,
        })
    }

    /// The angles for looking along `view` from the ground (+Z up) with the sun towards `sun`.
    pub fn params(view: [f64; 3], sun: [f64; 3], visibility: f64, albedo: f64) -> Params {
        let norm = |v: [f64; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (view, sun) = (norm(view), norm(sun));
        // The observer stands SAFETY_ALTITUDE above the ground, at the top of the planet
        let distance = PLANET_RADIUS + SAFETY_ALTITUDE;
        let elevation = 0.5 * PI - sun[2].clamp(-1.0, 1.0).acos();
        let correction = (distance * distance - PLANET_RADIUS * PLANET_RADIUS).sqrt() / distance;
        // The view as seen from the corrected origin, `correction` below the observer
        let corrected = norm([view[0], view[1], view[2] + correction]);
        let azimuth = sun[1].atan2(sun[0]);
        let shadow_angle = elevation + 0.5 * PI;
        let shadow = [
            shadow_angle.cos() * azimuth.cos(),
            shadow_angle.cos() * azimuth.sin(),
            shadow_angle.sin(),
        ];
        Params {
            theta: view[2].clamp(-1.0, 1.0).acos(),
            gamma: dot(view, sun).clamp(-1.0, 1.0).acos(),
            shadow: dot(corrected, shadow).clamp(-1.0, 1.0).acos(),
            zero: corrected[2].clamp(-1.0, 1.0).acos(),
            elevation,
            altitude: SAFETY_ALTITUDE,
            visibility,
            albedo,
        }
    }

    fn channel(&self, c: usize, p: &Params) -> f64 {
        let gamma = lerp_at(p.gamma, &self.sun_breaks);
        let alpha = lerp_at(
            if p.elevation < 0.0 { p.shadow } else { p.zero },
            &self.zenith_breaks,
        );
        let zero = lerp_at(p.zero, &self.emph_breaks);
        let vis = lerp_at(p.visibility, &self.visibilities);
        let alb = lerp_at(p.albedo, &self.albedos);
        let alt = lerp_at(p.altitude, &self.altitudes);
        let ele = lerp_at(p.elevation.to_degrees(), &self.elevations);
        let single =
            (self.sun_breaks.len() + self.zenith_breaks.len()) * self.rank + self.emph_breaks.len();
        let stride = self.sun_breaks.len() + self.zenith_breaks.len();
        let reconstruct = |offset: usize| {
            let coefs = &self.radiance[offset..offset + single];
            let pl = |at: usize, l: Lerp| {
                let (a, b) = (
                    coefs[at + l.index] as f64,
                    coefs[(at + l.index + 1).min(single - 1)] as f64,
                );
                (b - a) * l.factor + a
            };
            let mut sum = 0.0;
            for r in 0..self.rank {
                sum += pl(r * stride, gamma) * pl(r * stride + self.sun_breaks.len(), alpha);
            }
            (sum * pl(self.rank * stride, zero)).max(0.0)
        };
        let config = |v: usize, a: usize, h: usize, e: usize| {
            let (ne, nh, na) = (
                self.elevations.len(),
                self.altitudes.len(),
                self.albedos.len(),
            );
            single * (c + self.channels * (e + ne * (h + nh * (a + na * v))))
        };
        let clamp = |i: usize, n: usize| i.min(n - 1);
        // Visibility, albedo, altitude and elevation in turn, each between its two neighbours
        let at_elevation = |v: usize, a: usize, h: usize| {
            let low = reconstruct(config(v, a, h, ele.index));
            if ele.factor < 1e-6 {
                return low;
            }
            lerp(
                low,
                reconstruct(config(v, a, h, clamp(ele.index + 1, self.elevations.len()))),
                ele.factor,
            )
        };
        let at_altitude = |v: usize, a: usize| {
            let low = at_elevation(v, a, alt.index);
            if alt.factor < 1e-6 {
                return low;
            }
            lerp(
                low,
                at_elevation(v, a, clamp(alt.index + 1, self.altitudes.len())),
                alt.factor,
            )
        };
        let at_albedo = |v: usize| {
            let low = at_altitude(v, alb.index);
            if alb.factor < 1e-6 {
                return low;
            }
            lerp(
                low,
                at_altitude(v, clamp(alb.index + 1, self.albedos.len())),
                alb.factor,
            )
        };
        let low = at_albedo(vis.index);
        if vis.factor < 1e-6 {
            return low;
        }
        lerp(
            low,
            at_albedo(clamp(vis.index + 1, self.visibilities.len())),
            vis.factor,
        )
    }

    /// The sky's radiance (the sun's disc left out) in direction `p`, as CIE XYZ in cd/m².
    pub fn sky_xyz(&self, p: &Params) -> [f64; 3] {
        let mut xyz = [0.0; 3];
        for (c, m) in self.cmf.iter().enumerate() {
            if m[0] + m[1] + m[2] <= 0.0 {
                continue;
            }
            let l = self.channel(c, p);
            for (s, w) in xyz.iter_mut().zip(m) {
                *s += l * w;
            }
        }
        xyz
    }

    /// The sun's disc radiance as seen through the atmosphere in direction `p` (towards the sun), as CIE
    /// XYZ in cd/m².
    pub fn sun_xyz(&self, p: &Params) -> [f64; 3] {
        let mut xyz = [0.0; 3];
        for (k, &l) in SUN_RADIANCE.iter().enumerate() {
            let nm = SUN_FROM + k as f64 + 0.5;
            let c = ((nm - self.channel_start) / self.channel_width).floor();
            if c < 0.0 || c as usize >= self.channels {
                continue;
            }
            let tau = self.transmittance(p, c as usize);
            for (s, w) in xyz.iter_mut().zip(cie(nm)) {
                *s += 683.0 * l * tau * w;
            }
        }
        xyz
    }

    /// Transmittance from the observer out of the atmosphere along `p`, in channel `c`.
    fn transmittance(&self, p: &Params, c: usize) -> f64 {
        let vis = lerp_at(p.visibility, &self.visibilities_trans);
        let alt = lerp_at(p.altitude, &self.altitudes_trans);
        let (a, d) = self.trans_params(p.theta, p.altitude);
        let at_visibility = |v: usize| {
            let low = self.reconstruct_trans(v, alt.index, a, d, c);
            if alt.factor > 0.0 {
                let high = self.reconstruct_trans(
                    v,
                    (alt.index + 1).min(self.altitudes_trans.len() - 1),
                    a,
                    d,
                    c,
                );
                lerp(low, high, alt.factor)
            } else {
                low
            }
        };
        let mut t = at_visibility(vis.index);
        if vis.factor > 0.0 {
            t = lerp(
                t,
                at_visibility((vis.index + 1).min(self.visibilities_trans.len() - 1)),
                vis.factor,
            );
        }
        // Stored as its square root
        t * t
    }

    fn reconstruct_trans(&self, v: usize, h: usize, a: Lerp, d: Lerp, c: usize) -> f64 {
        let coefs = ((v * self.altitudes_trans.len() + h) * self.channels + c) * self.rank_trans;
        let mut t = [0.0; 4];
        let mut k = 0;
        for ai in a.index..=a.index + 1 {
            if ai >= self.a_dim {
                continue;
            }
            for di in d.index..=d.index + 1 {
                if di >= self.d_dim {
                    continue;
                }
                let base = h * self.a_dim * self.d_dim * self.rank_trans
                    + (di * self.a_dim + ai) * self.rank_trans;
                for i in 0..self.rank_trans {
                    t[k] += self.trans_u[base + i] as f64 * self.trans_v[coefs + i] as f64;
                }
                k += 1;
            }
        }
        if d.factor > 0.0 {
            t[0] = lerp(t[0], t[1], d.factor);
            t[1] = lerp(t[2], t[3], d.factor);
        }
        t[0] = t[0].max(0.0);
        if a.factor > 0.0 {
            t[1] = t[1].max(0.0);
            t[0] = lerp(t[0], t[1], a.factor);
        }
        t[0]
    }

    /// The transmittance model's [altitude, distance] position for a ray at `theta` from the zenith,
    /// leaving the atmosphere (or reaching the ground).
    fn trans_params(&self, theta: f64, altitude: f64) -> (Lerp, Lerp) {
        let (dx, dy) = (theta.sin(), theta.cos());
        let y = PLANET_RADIUS + altitude;
        let edge = PLANET_RADIUS + ATMOSPHERE_WIDTH;
        let hit = |radius: f64| {
            let qa = dx * dx + dy * dy;
            let qb = 2.0 * y * dy;
            let qc = y * y - radius * radius;
            let disc = qb * qb - 4.0 * qa * qc;
            if disc <= 0.0 {
                return -1.0;
            }
            let disc = disc.sqrt();
            let (d1, d2) = ((-qb + disc) / (2.0 * qa), (-qb - disc) / (2.0 * qa));
            if d1 > 0.0 && d2 > 0.0 {
                d1.min(d2)
            } else {
                d1.max(d2)
            }
        };
        let dist = if altitude < 0.3 {
            if theta <= 0.5 * PI { hit(edge) } else { 0.0 }
        } else {
            let g = hit(PLANET_RADIUS);
            if g < 0.0 { hit(edge) } else { g }
        };
        let (ix, iy) = (dx * dist, dy * dist + y);
        let r = (ix * ix + iy * iy).sqrt();
        let a =
            ((r - PLANET_RADIUS).clamp(0.0, ATMOSPHERE_WIDTH) / ATMOSPHERE_WIDTH).powf(1.0 / 3.0);
        let d = ((iy / r).clamp(-1.0, 1.0).acos() * PLANET_RADIUS / DIST_TO_EDGE)
            .sqrt()
            .sqrt()
            .min(1.0);
        let param = |value: f64, n: usize, power: i32| {
            let index = ((value * n as f64) as usize).min(n - 1);
            let factor = if index < n - 1 {
                let (lo, hi) = (index as f64 / n as f64, (index + 1) as f64 / n as f64);
                ((value.powi(power) - lo.powi(power)) / (hi.powi(power) - lo.powi(power)))
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };
            Lerp { index, factor }
        };
        (param(a, self.a_dim, 3), param(d, self.d_dim, 4))
    }
}

/// CIE 1931 matching functions by Wyman, Sloan and Shirley's multi-lobe fit (JCGT 2(2), 2013).
fn cie(nm: f64) -> [f64; 3] {
    let lobe = |mean: f64, below: f64, above: f64| {
        let t = (nm - mean) / if nm < mean { below } else { above };
        (-0.5 * t * t).exp()
    };
    [
        1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7)
            - 0.065 * lobe(501.1, 20.4, 26.2),
        0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1),
        1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8),
    ]
}

/// The sun's radiance above the atmosphere in W/(m²·sr·nm), per nanometre from SUN_FROM: the model's
/// own table, its visible part.
const SUN_FROM: f64 = 360.0;
#[rustfmt::skip]
const SUN_RADIANCE: [f64; 471] = [
    15923.50, 16134.80, 16574.50, 16509.0, 16336.50, 16146.60, 15965.10, 15798.60, 15899.80, 16125.40,
    15854.30, 15986.70, 15739.70, 15319.10, 15121.50, 15220.20, 15041.20, 14917.70, 14487.80, 14011.0,
    14165.70, 14189.50, 14540.70, 14797.50, 14641.50, 14761.60, 15153.70, 14791.80, 14907.60, 15667.40,
    16313.50, 16917.0, 17570.50, 18758.10, 20250.60, 21048.10, 21626.10, 22811.60, 23577.20, 23982.60,
    24062.10, 23917.90, 23914.10, 23923.20, 24052.60, 24228.60, 24360.80, 24629.60, 24774.80, 24648.30,
    24666.50, 24938.60, 24926.30, 24693.10, 24613.50, 24631.70, 24569.80, 24391.50, 24245.70, 24084.40,
    23713.70, 22985.40, 22766.60, 22818.90, 22834.30, 22737.90, 22791.60, 23086.30, 23377.70, 23461.0,
    23935.50, 24661.70, 25086.90, 25520.10, 25824.30, 26198.0, 26350.20, 26375.40, 26731.20, 27250.40,
    27616.0, 28145.30, 28405.90, 28406.80, 28466.20, 28521.50, 28783.80, 29025.10, 29082.60, 29081.30,
    29043.10, 28918.90, 28871.60, 29049.0, 29152.50, 29163.20, 29143.40, 28962.70, 28847.90, 28854.0,
    28808.70, 28624.10, 28544.20, 28461.40, 28411.10, 28478.0, 28469.80, 28513.30, 28586.50, 28628.60,
    28751.50, 28948.90, 29051.0, 29049.60, 29061.70, 28945.70, 28672.80, 28241.50, 27903.20, 27737.0,
    27590.90, 27505.60, 27270.20, 27076.20, 26929.10, 27018.20, 27206.80, 27677.20, 27939.90, 27923.90,
    27899.20, 27725.40, 27608.40, 27599.40, 27614.60, 27432.40, 27460.40, 27392.40, 27272.0, 27299.10,
    27266.80, 27386.50, 27595.90, 27586.90, 27504.80, 27480.60, 27329.80, 26968.40, 26676.30, 26344.70,
    26182.50, 26026.30, 25900.30, 25842.90, 25885.40, 25986.50, 26034.50, 26063.50, 26216.90, 26511.40,
    26672.70, 26828.50, 26901.80, 26861.50, 26865.40, 26774.20, 26855.80, 27087.10, 27181.30, 27183.10,
    27059.80, 26834.90, 26724.30, 26759.60, 26725.90, 26724.60, 26634.50, 26618.50, 26560.10, 26518.70,
    26595.30, 26703.20, 26712.70, 26733.90, 26744.30, 26764.40, 26753.20, 26692.70, 26682.70, 26588.10,
    26478.0, 26433.70, 26380.70, 26372.90, 26343.30, 26274.70, 26162.30, 26160.50, 26210.0, 26251.20,
    26297.90, 26228.90, 26222.30, 26269.70, 26295.60, 26317.90, 26357.50, 26376.10, 26342.40, 26303.50,
    26276.70, 26349.20, 26390.0, 26371.60, 26346.70, 26327.60, 26274.20, 26247.30, 26228.70, 26152.10,
    25910.30, 25833.20, 25746.50, 25654.30, 25562.0, 25458.80, 25438.0, 25399.10, 25324.30, 25350.0,
    25514.0, 25464.90, 25398.50, 25295.20, 25270.20, 25268.40, 25240.60, 25184.90, 25149.60, 25123.90,
    25080.30, 25027.90, 25012.30, 24977.90, 24852.60, 24756.40, 24663.50, 24483.60, 24398.60, 24362.60,
    24325.10, 24341.70, 24288.70, 24284.20, 24257.30, 24178.80, 24097.60, 24175.60, 24175.70, 24139.70,
    24088.10, 23983.20, 23902.70, 23822.40, 23796.20, 23796.90, 23814.50, 23765.50, 23703.0, 23642.0,
    23592.60, 23552.0, 23514.60, 23473.50, 23431.0, 23389.30, 23340.0, 23275.10, 23187.30, 23069.50,
    22967.0, 22925.30, 22908.90, 22882.50, 22825.0, 22715.40, 22535.50, 22267.10, 22029.40, 21941.60,
    21919.50, 21878.80, 21825.60, 21766.0, 21728.90, 21743.20, 21827.10, 21998.70, 22159.40, 22210.0,
    22187.20, 22127.20, 22056.20, 22000.20, 21945.90, 21880.20, 21817.10, 21770.30, 21724.30, 21663.20,
    21603.30, 21560.40, 21519.80, 21466.20, 21401.60, 21327.70, 21254.20, 21190.70, 21133.60, 21079.30,
    21024.0, 20963.70, 20905.50, 20856.60, 20816.60, 20785.20, 20746.70, 20685.30, 20617.80, 20561.10,
    20500.40, 20421.20, 20333.40, 20247.0, 20175.30, 20131.40, 20103.20, 20078.50, 20046.80, 19997.20,
    19952.90, 19937.20, 19930.80, 19914.40, 19880.80, 19823.0, 19753.80, 19685.90, 19615.30, 19537.50,
    19456.80, 19377.60, 19309.40, 19261.90, 19228.0, 19200.50, 19179.50, 19164.80, 19153.10, 19140.60,
    19129.20, 19120.60, 19104.50, 19070.60, 19023.90, 18969.30, 18911.40, 18855.0, 18798.60, 18740.80,
    18672.70, 18585.20, 18501.0, 18442.40, 18397.50, 18353.90, 18313.20, 18276.80, 18248.30, 18231.20,
    18224.0, 18225.40, 18220.10, 18192.60, 18155.10, 18119.80, 18081.60, 18035.60, 17987.40, 17942.80,
    17901.70, 17864.20, 17831.10, 17802.90, 17771.50, 17728.60, 17669.70, 17590.10, 17509.50, 17447.40,
    17396.0, 17347.40, 17300.30, 17253.20, 17206.10, 17159.0, 17127.60, 17127.60, 17133.60, 17120.40,
    17097.20, 17073.30, 17043.70, 17003.40, 16966.30, 16946.30, 16930.90, 16907.70, 16882.70, 16862.0,
    16837.80, 16802.10, 16759.20, 16713.60, 16661.80, 16600.80, 16542.60, 16499.40, 16458.70, 16408.0,
    16360.60, 16329.50, 16307.40, 16286.70, 16264.90, 16239.60, 16207.80, 16166.80, 16118.20, 16064.0,
    16011.20, 15966.90, 15931.90, 15906.90, 15889.10, 15875.50, 15861.20, 15841.30, 15813.10, 15774.20,
    15728.80, 15681.40, 15630.0, 15572.90, 15516.50, 15467.20, 15423.0, 15381.60, 15354.40, 15353.0,
    15357.30, 15347.30, 15320.20, 15273.10, 15222.0, 15183.10, 15149.60, 15114.60, 15076.80, 15034.60,
    14992.90,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the dataset: BOA_RAY_PRAGUE=<path to PragueSkyModelDatasetGround.dat>"]
    fn probe() {
        let path = std::env::var("BOA_RAY_PRAGUE").unwrap();
        let bytes = std::fs::read(path).unwrap();
        let m = Prague::parse(&bytes, 112.0).unwrap();
        println!(
            "channels {} from {} by {}; vis {:?}; albedos {:?}; elevations {}..{}; rank {}",
            m.channels,
            m.channel_start,
            m.channel_width,
            m.visibilities,
            m.albedos,
            m.elevations[0],
            m.elevations[m.elevations.len() - 1],
            m.rank
        );
        for elevation in [15.0f64, 35.0, 60.0] {
            let e = elevation.to_radians();
            let sun = [0.0, e.cos(), e.sin()];
            let zenith = m.sky_xyz(&Prague::params([0.0, 0.0, 1.0], sun, 112.0, 0.2));
            let horizon = m.sky_xyz(&Prague::params([0.0, -1.0, 0.05], sun, 112.0, 0.2));
            let disc = m.sun_xyz(&Prague::params(sun, sun, 112.0, 0.2));
            let solid = 2.0 * PI * (1.0 - SUN_RADIUS.cos());
            println!(
                "elevation {elevation}: zenith Y {:.0} cd/m², away horizon Y {:.0}, sun {:.0} lux (xyz {:.3} {:.3})",
                zenith[1],
                horizon[1],
                disc[1] * solid,
                disc[0] / (disc[0] + disc[1] + disc[2]),
                disc[1] / (disc[0] + disc[1] + disc[2])
            );
        }
    }
}
