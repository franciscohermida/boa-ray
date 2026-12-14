//! MaterialX graphs at a shading point, by MaterialX 1.39.4's standard library semantics. Ported from MuTracer
//! 0.4's evaluator (`materialGraph/numeric.ts`, `noise.ts`, `evaluate.ts`; MIT, Yi Shen), whose noise is adapted
//! from MaterialX's `libraries/stdlib/genglsl/lib/mx_noise.glsl` (Apache-2.0; OSL noise, BSD-3-Clause, Sony
//! Pictures Imageworks et al.). The noise keeps their integer hashing and float32 rounding, so patterns match
//! other renderers that follow MaterialX's reference.

use std::cell::RefCell;

use boa_ray_scene::{
    Scene, Wrap,
    mtlx::{MxGraph, MxInput, MxOp, MxSelect},
};
use glam::Vec3;

use crate::texture::{self, Shading};

/// A value of 1 to 4 components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct V {
    pub v: [f32; 4],
    pub w: u8,
}

impl V {
    fn of(v: &[f32]) -> V {
        let mut out = [0.0; 4];
        out[..v.len()].copy_from_slice(v);
        V {
            v: out,
            w: v.len() as u8,
        }
    }
    fn splat(x: f32) -> V {
        V { v: [x; 4], w: 1 }
    }
    /// Component `i`, repeating the value's own components as MaterialX broadcasts a float.
    fn at(self, i: usize) -> f32 {
        self.v[i % self.w.max(1) as usize]
    }
    fn x(self) -> f32 {
        self.v[0]
    }
    fn map(self, f: impl Fn(f32) -> f32) -> V {
        let mut out = self;
        for k in 0..self.w as usize {
            out.v[k] = f(self.v[k]);
        }
        out
    }
    pub(crate) fn rgb(self) -> Vec3 {
        Vec3::new(self.at(0), self.at(1), self.at(2))
    }
}

/// Component-wise, the wider of the two setting the width.
fn zip(a: V, b: V, f: impl Fn(f32, f32) -> f32) -> V {
    let w = a.w.max(b.w);
    let mut out = V { v: [0.0; 4], w };
    for i in 0..w as usize {
        out.v[i] = f(a.at(i), b.at(i));
    }
    out
}

fn normalize(a: V) -> V {
    let len = (0..a.w as usize)
        .map(|i| a.v[i] * a.v[i])
        .sum::<f32>()
        .sqrt();
    a.map(|x| x / len)
}

fn round_even(x: f32) -> f32 {
    let n = x.floor();
    if x - n == 0.5 {
        if n % 2.0 == 0.0 { n } else { n + 1.0 }
    } else {
        (x + 0.5).floor()
    }
}

// ------------------------------------------------------------------------------------------------- noise

fn noise_hash(p: &[i32]) -> u32 {
    let seed = 0xdead_beefu32
        .wrapping_add((p.len() as u32) << 2)
        .wrapping_add(13);
    let get = |i: usize| p.get(i).copied().unwrap_or(0) as u32;
    let (mut a, mut b, mut c) = (
        seed.wrapping_add(get(0)),
        seed.wrapping_add(get(1)),
        seed.wrapping_add(get(2)),
    );
    if p.len() > 3 {
        a = a.wrapping_sub(c) ^ c.rotate_left(4);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(6);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(8);
        b = b.wrapping_add(a);
        a = a.wrapping_sub(c) ^ c.rotate_left(16);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(19);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(4);
        b = b.wrapping_add(a);
        a = a.wrapping_add(get(3));
        b = b.wrapping_add(get(4));
    }
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}

fn floors(p: &[f32]) -> Vec<i32> {
    p.iter().map(|x| x.floor() as i32).collect()
}

fn cell(p: &[f32]) -> f32 {
    (noise_hash(&floors(p)) as f64 / 0xffff_ffffu32 as f64) as f32
}

fn cell_vector(p: &[f32]) -> [f32; 3] {
    std::array::from_fn(|i| {
        let mut q = p.to_vec();
        q.push(i as f32);
        cell(&q)
    })
}

fn gradient(hash: u32, p: &[f32]) -> f32 {
    let two = p.len() == 2;
    let h = hash & if two { 7 } else { 15 };
    let u = p[if h < if two { 4 } else { 8 } { 0 } else { 1 }];
    let v = if two {
        2.0 * p[if h < 4 { 1 } else { 0 }]
    } else if h < 4 {
        p[1]
    } else if h == 12 || h == 14 {
        p[0]
    } else {
        p[2]
    };
    (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
}

fn perlin(p: &[f32], channel: i32) -> f32 {
    let base = floors(p);
    let f: Vec<f32> = p.iter().zip(&base).map(|(x, b)| x - *b as f32).collect();
    let n = p.len();
    let mut values: Vec<f32> = (0..1usize << n)
        .map(|corner| {
            let at: Vec<i32> = (0..n)
                .map(|i| base[i] + ((corner >> i) & 1) as i32)
                .collect();
            let mut h = noise_hash(&at);
            if channel >= 0 {
                h = (h >> (8 * channel)) & 255;
            }
            let local: Vec<f32> = (0..n).map(|i| f[i] - ((corner >> i) & 1) as f32).collect();
            gradient(h, &local)
        })
        .collect();
    // Each axis in turn halves the corners
    for (axis, t) in f.iter().enumerate() {
        let t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let half = values.len() >> 1;
        let _ = axis;
        for i in 0..half {
            values[i] = values[i * 2] * (1.0 - t) + values[i * 2 + 1] * t;
        }
        values.truncate(half);
    }
    values[0] * if n == 2 { 0.6616 } else { 0.982 }
}

fn shifted(p: &[f32], by: [f32; 3]) -> Vec<f32> {
    p.iter().enumerate().map(|(i, x)| x + by[i]).collect()
}

fn noise(p: &[f32], n: usize, fractal: bool) -> Vec<f32> {
    if n == 1 {
        return vec![perlin(p, -1)];
    }
    if n == 2 && fractal {
        return vec![perlin(p, -1), perlin(&shifted(p, [19.0, 193.0, 17.0]), -1)];
    }
    let mut out: Vec<f32> = (0..n.min(3)).map(|i| perlin(p, i as i32)).collect();
    if n == 4 {
        let by = if fractal {
            [19.0, 193.0, 17.0]
        } else {
            [19.0, 73.0, 29.0]
        };
        out.push(perlin(&shifted(p, by), -1));
    }
    out
}

/// MaterialX's noise nodes. `a` holds the node's inputs after its position, in `MxOp::ports` order.
fn eval_noise(op: MxOp, p: &[f32], n: usize, a: &[V]) -> V {
    use MxOp::*;
    match op {
        CellNoise2d | CellNoise3d => V::splat(cell(p)),
        WorleyNoise2d | WorleyNoise3d => {
            let (jitter, style) = (a[0].x(), a[1].x());
            let base = floors(p);
            let local: Vec<f32> = p.iter().zip(&base).map(|(x, b)| x - *b as f32).collect();
            let mut nearest = vec![1e6f32; n];
            let mut minpos = vec![0.0f32; p.len()];
            let zs = if p.len() == 3 { -1..=1 } else { 0..=0 };
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in zs.clone() {
                        let off = [x, y, z];
                        let corner: Vec<f32> =
                            (0..p.len()).map(|i| (base[i] + off[i]) as f32).collect();
                        let cv = cell_vector(&corner);
                        let cp: Vec<f32> = (0..p.len())
                            .map(|i| off[i] as f32 + (cv[i] - 0.5) * jitter + 0.5 - local[i])
                            .collect();
                        let d: f32 = cp.iter().map(|c| c * c).sum();
                        if d < nearest[0] {
                            minpos = cp;
                        }
                        for i in 0..n {
                            if d < nearest[i] {
                                nearest.insert(i, d);
                                nearest.pop();
                                break;
                            }
                        }
                    }
                }
            }
            if style == 1.0 {
                let pos: Vec<f32> = p.iter().zip(&minpos).map(|(x, m)| x + m).collect();
                return if n == 1 {
                    V::splat(cell(&pos))
                } else {
                    V::of(&cell_vector(&pos)[..n.min(3)])
                };
            }
            V::of(&nearest.iter().map(|d| d.sqrt()).collect::<Vec<_>>())
        }
        _ => {
            let fractal = op == Fractal3d;
            let (amplitude, octaves, lacunarity, diminish, pivot) = if fractal {
                (a[0], a[1].x() as i32, a[2].x(), a[3].x(), 0.0)
            } else {
                (a[0], 1, 1.0, 1.0, a[1].x())
            };
            let mut result = vec![0.0f32; n];
            let mut gain = 1.0f32;
            let mut position = p.to_vec();
            for octave in 0..octaves.max(0) {
                let mut value = noise(&position, n, fractal);
                if fractal && (n == 2 || n == 4) {
                    let scale = lacunarity.powi(octave);
                    let s: Vec<f32> = p
                        .iter()
                        .enumerate()
                        .map(|(i, x)| (x + [19.0, 193.0, 17.0][i]) * scale)
                        .collect();
                    value[n - 1] = perlin(&s, -1);
                }
                for (r, v) in result.iter_mut().zip(&value) {
                    *r += gain * v;
                }
                if fractal {
                    gain *= diminish;
                    for x in &mut position {
                        *x *= lacunarity;
                    }
                }
            }
            V::of(
                &result
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x * amplitude.at(i) + pivot)
                    .collect::<Vec<_>>(),
            )
        }
    }
}

// ------------------------------------------------------------------------------------------------ nodes

fn rgb_to_hsv(v: V) -> V {
    let (r, g, b) = (v.at(0), v.at(1), v.at(2));
    let high = r.max(g).max(b);
    let low = r.min(g).min(b);
    let delta = high - low;
    let s = if high > 0.0 { delta / high } else { 0.0 };
    let mut out = v;
    out.v[..3].copy_from_slice(&[0.0, s, high]);
    if s <= 0.0 {
        return out;
    }
    let h = if high == r {
        (g - b) / delta
    } else if high == g {
        2.0 + (b - r) / delta
    } else {
        4.0 + (r - g) / delta
    } / 6.0;
    out.v[0] = if h < 0.0 { h + 1.0 } else { h };
    out
}

fn hsv_to_rgb(v: V) -> V {
    let (h, s, val) = (v.at(0), v.at(1), v.at(2));
    let mut out = v;
    if s < 0.0001 {
        out.v[..3].copy_from_slice(&[val; 3]);
        return out;
    }
    let hue = h - h.floor();
    for (k, offset) in [0.0f32, 4.0, 2.0].into_iter().enumerate() {
        let wave = ((hue * 6.0 + offset) % 6.0 - 3.0).abs() - 1.0;
        out.v[k] = val * (1.0 - s + s * wave.clamp(0.0, 1.0));
    }
    out
}

/// What the graph's geometry inputs read at the point.
struct Geometry<'a> {
    s: &'a Shading<'a>,
}

impl Geometry<'_> {
    fn texcoord(&self, index: usize) -> V {
        let uv = (self.s.uv)(index as u32 + 1)
            .or_else(|| (self.s.uv)(index as u32))
            .unwrap_or(Vec3::ZERO);
        V::of(&[uv.x, uv.y])
    }
}

fn eval_node(
    scene: &Scene,
    g: &Geometry,
    op: MxOp,
    width: u8,
    a: &[V],
    images: &[Option<usize>],
) -> V {
    use MxOp::*;
    let v = a.first().copied().unwrap_or(V::splat(0.0));
    let deg = |x: f32| x * std::f32::consts::PI / 180.0;
    let space = |x: V| x.x() == 1.0;
    match op {
        Constant | Pass => v,
        Convert => {
            if v.w == 1 {
                V {
                    v: [v.x(); 4],
                    w: width,
                }
            } else {
                let mut out = V {
                    v: [0.0, 0.0, 0.0, 1.0],
                    w: width,
                };
                for i in 0..(width.min(v.w)) as usize {
                    out.v[i] = v.v[i];
                }
                out
            }
        }
        Abs => v.map(f32::abs),
        Floor => v.map(f32::floor),
        Ceil => v.map(f32::ceil),
        Round => v.map(round_even),
        Sign => v.map(|x| {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }),
        Sqrt => v.map(f32::sqrt),
        Exp => v.map(f32::exp),
        Ln => v.map(f32::ln),
        Sin => v.map(f32::sin),
        Cos => v.map(f32::cos),
        Tan => v.map(f32::tan),
        Asin => v.map(f32::asin),
        Acos => v.map(f32::acos),
        Normalize => normalize(v),
        Magnitude => V::splat(
            (0..v.w as usize)
                .map(|i| v.v[i] * v.v[i])
                .sum::<f32>()
                .sqrt(),
        ),
        Add => zip(a[0], a[1], |x, y| x + y),
        Subtract => zip(a[0], a[1], |x, y| x - y),
        Multiply => zip(a[0], a[1], |x, y| x * y),
        Divide => zip(a[0], a[1], |x, y| x / y),
        Modulo => zip(a[0], a[1], |x, y| x - y * (x / y).floor()),
        Power => zip(a[0], a[1], f32::powf),
        Min => zip(a[0], a[1], f32::min),
        Max => zip(a[0], a[1], f32::max),
        DotProduct => {
            let p = zip(a[0], a[1], |x, y| x * y);
            V::splat((0..p.w as usize).map(|i| p.v[i]).sum())
        }
        CrossProduct => {
            let (x, y) = (a[0], a[1]);
            V::of(&[
                x.at(1) * y.at(2) - x.at(2) * y.at(1),
                x.at(2) * y.at(0) - x.at(0) * y.at(2),
                x.at(0) * y.at(1) - x.at(1) * y.at(0),
            ])
        }
        Atan2 => zip(a[0], a[1], f32::atan2),
        Mix => {
            let (bg, fg, mix) = (a[0], a[1], a[2]);
            let d = zip(zip(fg, bg, |x, y| x - y), mix, |x, y| x * y);
            zip(d, bg, |x, y| x + y)
        }
        Clamp => zip(zip(v, a[1], f32::max), a[2], f32::min),
        Smoothstep => {
            let mut out = v;
            for i in 0..v.w as usize {
                let (x, low, high) = (v.v[i], a[1].at(i), a[2].at(i));
                out.v[i] = if x >= high {
                    1.0
                } else if x <= low {
                    0.0
                } else {
                    let t = (x - low) / (high - low);
                    t * t * (3.0 - 2.0 * t)
                };
            }
            out
        }
        Remap | Range => {
            let mut r = zip(
                zip(v, a[1], |x, y| x - y),
                zip(a[2], a[1], |x, y| x - y),
                |x, y| x / y,
            );
            if op == Range {
                r = zip(r, a[5], |x, y| x.signum() * x.abs().powf(1.0 / y));
            }
            r = zip(
                zip(r, zip(a[4], a[3], |x, y| x - y), |x, y| x * y),
                a[3],
                |x, y| x + y,
            );
            if op == Range && a[6].x() != 0.0 {
                r = zip(zip(r, a[3], f32::max), a[4], f32::min);
            }
            r
        }
        Invert => zip(a[1], v, |x, y| x - y),
        Contrast => zip(
            zip(zip(v, a[2], |x, y| x - y), a[1], |x, y| x * y),
            a[2],
            |x, y| x + y,
        ),
        Luminance => {
            let l = (0..3).map(|i| v.at(i) * a[1].at(i)).sum::<f32>();
            let mut out = V {
                v: [l; 4],
                w: v.w.max(3),
            };
            if v.w == 4 {
                out.v[3] = v.v[3];
            }
            out
        }
        Combine => {
            // each input's components in turn: combine2 makes a color4 of a color3 and a float
            let mut out = V {
                v: [0.0; 4],
                w: width,
            };
            let parts = a.iter().flat_map(|x| x.v.into_iter().take(x.w.max(1) as usize));
            for (o, x) in out.v.iter_mut().zip(parts).take(width as usize) {
                *o = x;
            }
            out
        }
        Extract => V::splat(v.at(a[1].x() as usize)),
        IfGreater => {
            if a[0].x() > a[1].x() {
                a[2]
            } else {
                a[3]
            }
        }
        IfGreaterEq => {
            if a[0].x() >= a[1].x() {
                a[2]
            } else {
                a[3]
            }
        }
        IfEqual => {
            if a[0].x() == a[1].x() {
                a[2]
            } else {
                a[3]
            }
        }
        Burn | Dodge | Screen | Overlay | Difference | Plus | Minus => {
            let mix = a[2].x();
            zip(a[0], a[1], |fg, bg| {
                if op == Burn && fg.abs() < 1e-8 || op == Dodge && (1.0 - fg).abs() < 1e-8 {
                    return 0.0;
                }
                let blend = match op {
                    Burn => 1.0 - (1.0 - bg) / fg,
                    Dodge => bg / (1.0 - fg),
                    Screen => 1.0 - (1.0 - fg) * (1.0 - bg),
                    Overlay => {
                        if bg >= 0.5 {
                            1.0 - 2.0 * (1.0 - fg) * (1.0 - bg)
                        } else {
                            2.0 * fg * bg
                        }
                    }
                    Difference => (bg - fg).abs(),
                    Plus => bg + fg,
                    _ => bg - fg,
                };
                blend * mix + bg * (1.0 - mix)
            })
        }
        SplitLr => {
            if a[0].at(0) >= a[1].x() {
                a[3]
            } else {
                a[2]
            }
        }
        SplitTb => {
            if a[0].at(1) >= a[1].x() {
                a[3]
            } else {
                a[2]
            }
        }
        RampLr | RampTb | Ramp4 => {
            let (x, y) = (a[0].at(0).clamp(0.0, 1.0), a[0].at(1).clamp(0.0, 1.0));
            let mix = |b: V, f: V, t: f32| zip(b, f, |b, f| b * (1.0 - t) + f * t);
            match op {
                RampLr => mix(a[1], a[2], x),
                RampTb => mix(a[1], a[2], y),
                _ => mix(mix(a[1], a[2], x), mix(a[3], a[4], x), y),
            }
        }
        Place2d => {
            let (pivot, scale, angle, offset) = (a[1], a[2], deg(a[3].x()), a[4]);
            // as rotate2d turns it (MaterialX's NG_place2d is built of rotate2d)
            let rotate = |p: V| {
                let (s, c) = angle.sin_cos();
                V::of(&[c * p.at(0) + s * p.at(1), -s * p.at(0) + c * p.at(1)])
            };
            let uv = zip(a[0], pivot, |x, y| x - y);
            let uv = if a[5].x() == 0.0 {
                zip(rotate(zip(uv, scale, |x, y| x / y)), offset, |x, y| x - y)
            } else {
                zip(rotate(zip(uv, offset, |x, y| x - y)), scale, |x, y| x / y)
            };
            zip(uv, pivot, |x, y| x + y)
        }
        Rotate2d => {
            let t = deg(a[1].x());
            V::of(&[
                t.cos() * v.at(0) + t.sin() * v.at(1),
                -t.sin() * v.at(0) + t.cos() * v.at(1),
            ])
        }
        Rotate3d => {
            let axis = normalize(a[2]);
            let t = deg(a[1].x());
            let (cs, sn) = (t.cos(), t.sin());
            let dot = (0..3).map(|i| v.at(i) * axis.at(i)).sum::<f32>();
            let cross = [
                axis.at(1) * v.at(2) - axis.at(2) * v.at(1),
                axis.at(2) * v.at(0) - axis.at(0) * v.at(2),
                axis.at(0) * v.at(1) - axis.at(1) * v.at(0),
            ];
            V::of(&std::array::from_fn::<f32, 3, _>(|i| {
                v.at(i) * cs - cross[i] * sn + axis.at(i) * dot * (1.0 - cs)
            }))
        }
        RgbToHsv => rgb_to_hsv(v),
        HsvToRgb => hsv_to_rgb(v),
        HsvAdjust => {
            let mut hsv = rgb_to_hsv(v);
            hsv.v[0] += a[1].at(0);
            hsv.v[1] *= a[1].at(1);
            hsv.v[2] *= a[1].at(2);
            hsv_to_rgb(hsv)
        }
        // Between object and world space, by the instance's transform; any other pair of spaces passes
        TransformPoint | TransformVector | TransformNormal => {
            let (from, to) = (a[1].x(), a[2].x());
            let m = scene
                .instances
                .get(g.s.object_id as usize)
                .map(|i| i.transform);
            let p = Vec3::new(v.at(0), v.at(1), v.at(2));
            let out = match (m, from, to) {
                (Some(m), 0.0, 1.0) => match op {
                    TransformPoint => m.transform_point3(p),
                    TransformVector => m.transform_vector3(p),
                    _ => glam::Mat3::from(m.matrix3).inverse().transpose() * p,
                },
                (Some(m), 1.0, 0.0) => match op {
                    TransformPoint => m.inverse().transform_point3(p),
                    TransformVector => m.inverse().transform_vector3(p),
                    _ => glam::Mat3::from(m.matrix3).transpose() * p,
                },
                _ => p,
            };
            let out = V::of(&out.to_array());
            if op == TransformNormal {
                normalize(out)
            } else {
                out
            }
        }
        Noise2d | Noise3d | Fractal3d | CellNoise2d | CellNoise3d | WorleyNoise2d
        | WorleyNoise3d => {
            let two = matches!(op, Noise2d | CellNoise2d | WorleyNoise2d);
            let p: Vec<f32> = (0..if two { 2 } else { 3 }).map(|i| v.at(i)).collect();
            eval_noise(op, &p, width as usize, &a[1..])
        }
        Image => {
            let uv = a[2];
            match images
                .first()
                .copied()
                .flatten()
                .and_then(|i| scene.images.get(i))
            {
                Some(img) => {
                    let modes = [a.get(3), a.get(4)].map(|m| m.map_or(2.0, |m| m.x()));
                    let t = [uv.at(0), uv.at(1)];
                    if (0..2).any(|i| modes[i] == 0.0 && !(0.0..=1.0).contains(&t[i])) {
                        return a[1];
                    }
                    // MaterialX's mirror repeats the image then its mirror image over 0..2; Max's over 0..1
                    let wrap = modes.map(|m| match m {
                        1.0 => Wrap::Clamp,
                        3.0 => Wrap::Mirror,
                        _ => Wrap::Repeat,
                    });
                    let at = |i: usize| if modes[i] == 3.0 { t[i] * 0.5 } else { t[i] };
                    let c = texture::sample_image(img, Vec3::new(at(0), at(1), 0.0), wrap);
                    V {
                        v: c.to_array(),
                        w: width,
                    }
                }
                None => a[1],
            }
        }
        Texcoord => g.texcoord(v.x() as usize),
        Position => {
            let p = if space(v) {
                g.s.world_position
            } else {
                g.s.object_position
            };
            V::of(&p.to_array())
        }
        Normal => {
            let n = if space(v) {
                g.s.world_normal
            } else {
                g.s.object_normal
            };
            V::of(&n.to_array())
        }
        // No tangent frame in the shading context yet: MaterialX's defaults
        Tangent => V::of(&[1.0, 0.0, 0.0]),
        Bitangent => V::of(&[0.0, 1.0, 0.0]),
        NormalMap => {
            let d = if (0..3).all(|i| v.at(i) == 0.0) {
                V::of(&[0.0, 0.0, 1.0])
            } else {
                v.map(|x| x * 2.0 - 1.0)
            };
            let scale = [a[1].at(0), a[1].at(1)];
            let (n, t, b) = (a[2], a[3], a[4]);
            normalize(V::of(&std::array::from_fn::<f32, 3, _>(|i| {
                t.at(i) * d.at(0) * scale[0] + b.at(i) * d.at(1) * scale[1] + n.at(i) * d.at(2)
            })))
        }
    }
}

fn select(v: V, s: MxSelect) -> V {
    match s {
        MxSelect::All => v,
        MxSelect::Component(i) => V::splat(v.at(i as usize)),
        MxSelect::Rgb => V {
            v: v.v,
            w: v.w.min(3),
        },
    }
}

/// The values of every node of a graph at a point.
fn eval_graph(scene: &Scene, graph: &MxGraph, s: &Shading) -> Vec<V> {
    let g = Geometry { s };
    let mut values: Vec<V> = Vec::with_capacity(graph.nodes.len());
    let mut args: Vec<V> = Vec::with_capacity(8);
    let mut images: Vec<Option<usize>> = Vec::with_capacity(1);
    for node in &graph.nodes {
        args.clear();
        images.clear();
        for input in &node.inputs {
            args.push(match *input {
                MxInput::Value(v, w) => V { v, w },
                MxInput::Node { node, select: sel } => select(values[node as usize], sel),
                MxInput::Image(i) => {
                    images.push(Some(i));
                    V::splat(0.0)
                }
            });
        }
        // A geometry node's input is its index or space; its default comes from the shading point
        let value = match node.op {
            MxOp::Normal | MxOp::Position | MxOp::Tangent | MxOp::Bitangent | MxOp::Texcoord
                if args.is_empty() =>
            {
                eval_node(scene, &g, node.op, node.width, &[V::splat(0.0)], &images)
            }
            _ => eval_node(scene, &g, node.op, node.width, &args, &images),
        };
        values.push(value);
    }
    values
}

thread_local! {
    /// The last graph evaluated on this thread: a material's several textured parameters read the same graph
    /// at the same point, and evaluate it once.
    static LAST: RefCell<Option<(Key, Vec<V>)>> = const { RefCell::new(None) };
}

type Key = (usize, usize, [u32; 3], [u32; 3], [u32; 2]);

/// The value of one node of a graph at a point, as a texture reads it.
pub(crate) fn eval(scene: &Scene, graph: usize, node: u32, sel: MxSelect, s: &Shading) -> Vec3 {
    let Some(g) = scene.graphs.get(graph) else {
        return Vec3::ZERO;
    };
    let uv = (s.uv)(1).unwrap_or(Vec3::ZERO);
    // The bump's shading normal and the material's face normal differ at the same point: both are in the key
    // the scene's address too: a thread renders one scene after another
    let key: Key = (
        std::ptr::from_ref(scene) as usize,
        graph,
        s.world_position.to_array().map(f32::to_bits),
        s.world_normal.to_array().map(f32::to_bits),
        [uv.x.to_bits(), uv.y.to_bits()],
    );
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        if last.as_ref().is_none_or(|(k, _)| *k != key) {
            *last = Some((key, eval_graph(scene, g, s)));
        }
        let values = &last.as_ref().expect("just set").1;
        values
            .get(node as usize)
            .map_or(Vec3::ZERO, |v| select(*v, sel).rgb())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_follows_materialx() {
        // The hash of MaterialX's mx_noise.glsl (Bob Jenkins' lookup3 final mix) on known corners: the values
        // from mx_hash_int written out again in TypeScript from the GLSL, apart from this port
        assert_eq!(noise_hash(&[0, 0]), 3695015161);
        assert_eq!(noise_hash(&[1, 0]), 1267069554);
        assert_eq!(noise_hash(&[3, -2]), 733486916);
        assert_eq!(noise_hash(&[1, 2, 3]), 3100736010);
        assert_eq!(noise_hash(&[-5, 7, 11]), 3598653298);
        // Perlin noise is zero at lattice points and bounded
        assert_eq!(perlin(&[3.0, 5.0], -1), 0.0);
        for i in 0..200 {
            let p = [i as f32 * 0.37, i as f32 * 0.11, i as f32 * 0.23];
            assert!(perlin(&p, -1).abs() <= 1.0);
            let c = cell(&p);
            assert!((0.0..=1.0).contains(&c));
        }
    }
}
