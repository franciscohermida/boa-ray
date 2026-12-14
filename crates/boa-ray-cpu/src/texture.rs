//! Texture graph evaluation at a shading point.
//!
//! Images are looked up bilinearly, or, where the camera sees them and the bitmap asks for filtering
//! (every V-Ray bitmap by default), trilinearly from a mip-map at the level of the pixel's footprint.

use boa_ray_scene::{
    BlendMode, CompositeLayer, Image, MipLevel, MipMap, Scene, Space, Texture, TextureFilter, Wrap,
};
use glam::Vec3;
use rayon::prelude::*;

/// The mip level a footprint picks is its width in texels times the bitmap's blur times this.
/// Used for V-Ray's sharp mip-map (filter_type 5, blur 1). Sized by the footprint's longer side; the
/// geometric mean of its sides at 1.2 would do as well, also on grazing surfaces.
const SHARPNESS: f32 = 0.8;

/// What a texture sees at a shading point.
#[derive(Clone, Copy)]
pub struct Shading<'a> {
    /// The UVW of a map channel at the point, if the mesh has it.
    pub uv: &'a dyn Fn(u32) -> Option<Vec3>,
    /// How a UV channel changes across the pixel: its change one pixel right and one pixel down,
    /// where the camera sees the point; None elsewhere (no filtering).
    pub footprint: &'a dyn Fn(u32) -> Option<(Vec3, Vec3)>,
    /// How the surface point moves one pixel right and one down in the world, where the camera sees it.
    pub point_footprint: Option<[Vec3; 2]>,
    pub object_position: Vec3,
    pub object_normal: Vec3,
    pub world_position: Vec3,
    pub world_normal: Vec3,
    /// Towards the viewer; the normal when nothing is looking.
    pub view: Vec3,
    /// How far the point is across the triangle from each edge, the one opposite each corner: its
    /// barycentric coordinate and the triangle's height over that edge.
    pub barycentric: [f32; 3],
    pub edge_heights: [f32; 3],
    /// Whether the edge opposite each corner is only a polygon's diagonal.
    pub edge_hidden: [bool; 3],
    /// The triangle's material ID, and a number standing for the object.
    pub face_id: u32,
    pub object_id: u32,
    pub camera: Vec3,
    /// Whether a ray from the point along a direction meets something within a distance.
    pub occluded: Option<&'a dyn Fn(Vec3, Vec3, f32) -> bool>,
}

thread_local! {
    /// Random numbers for what textures sample themselves (dirt).
    static TEXTURE_RNG: std::cell::Cell<u32> = const { std::cell::Cell::new(0x9E37_79B9) };
}

/// Starts the texture's numbers for a sample, so that a render repeats whichever thread takes it.
pub(crate) fn seed_textures(seed: u32) {
    TEXTURE_RNG.with(|r| r.set(seed | 1));
}

fn texture_random() -> f32 {
    TEXTURE_RNG.with(|r| {
        let mut x = r.get();
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        r.set(x);
        x as f32 / u32::MAX as f32
    })
}

/// A number from 0 to 1 for a tile and which of its draws this is.
fn tile_random(seed: u32, x: i32, y: i32, draw: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(0x8DA6_B343)
        .wrapping_add((y as u32).wrapping_mul(0xD816_3841))
        .wrapping_add(seed.wrapping_mul(0xCB1A_B31F))
        .wrapping_add(draw.wrapping_mul(0x9E37_79B1));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h as f32 / u32::MAX as f32
}

/// A bitmap whose tiles are each placed at random: the tile the point is in, blended near an edge with what
/// the neighbour across it would show there.
fn randomized(r: &boa_ray_scene::TileRandom, at: Vec3, look: impl Fn(Vec3) -> Vec3) -> Vec3 {
    let (tx, ty) = (at.x.floor() as i32, at.y.floor() as i32);
    let (fx, fy) = (at.x - at.x.floor(), at.y - at.y.floor());
    // Each axis: this tile, and the near neighbour with its share
    let axis = |f: f32| {
        let (near, side) = if f < 0.5 { (f, -1) } else { (1.0 - f, 1) };
        let share = if r.blend > 0.0 && near < r.blend {
            0.5 * (1.0 - near / r.blend)
        } else {
            0.0
        };
        (share, side)
    };
    let (sx, dx) = axis(fx);
    let (sy, dy) = axis(fy);
    let in_tile = |x: i32, y: i32| {
        let draw = |k: u32, range: [f32; 2]| {
            range[0] + (range[1] - range[0]) * tile_random(r.seed, x, y, k)
        };
        let angle = draw(0, r.rotation);
        let (su, sv) = (draw(1, r.scale_u).max(1e-3), draw(2, r.scale_v).max(1e-3));
        let (ou, ov) = (draw(3, r.offset_u), draw(4, r.offset_v));
        // About the tile's own centre, wherever the point lies from it
        let (mut qx, mut qy) = (at.x - x as f32 - 0.5, at.y - y as f32 - 0.5);
        if r.flip_u && tile_random(r.seed, x, y, 5) < 0.5 {
            qx = -qx;
        }
        if r.flip_v && tile_random(r.seed, x, y, 6) < 0.5 {
            qy = -qy;
        }
        let (sin, cos) = angle.sin_cos();
        let (rx, ry) = (cos * qx - sin * qy, sin * qx + cos * qy);
        look(Vec3::new(0.5 + rx / su + ou, 0.5 + ry / sv + ov, at.z))
    };
    let mut c = in_tile(tx, ty) * ((1.0 - sx) * (1.0 - sy));
    if sx > 0.0 {
        c += in_tile(tx + dx, ty) * (sx * (1.0 - sy));
    }
    if sy > 0.0 {
        c += in_tile(tx, ty + dy) * ((1.0 - sx) * sy);
    }
    if sx > 0.0 && sy > 0.0 {
        c += in_tile(tx + dx, ty + dy) * (sx * sy);
    }
    c
}

/// Classic Perlin gradient noise, with unit gradients: mostly within ±0.7.
fn perlin(p: Vec3) -> f32 {
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let lattice = |x: i32, y: i32, z: i32, d: Vec3| {
        let mut h = (x as u32)
            .wrapping_mul(0x8DA6_B343)
            .wrapping_add((y as u32).wrapping_mul(0xD816_3841))
            .wrapping_add((z as u32).wrapping_mul(0xCB1A_B31F));
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        let (u, v) = match h & 3 {
            0 => (d.x, d.y),
            1 => (d.y, d.z),
            2 => (d.z, d.x),
            _ => (d.x, d.z),
        };
        std::f32::consts::FRAC_1_SQRT_2
            * ((if h & 4 == 0 { u } else { -u }) + (if h & 8 == 0 { v } else { -v }))
    };
    let i = p.floor();
    let d = p - i;
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let (u, v, w) = (fade(d.x), fade(d.y), fade(d.z));
    let lerp = |t: f32, a: f32, b: f32| a + t * (b - a);
    lerp(
        w,
        lerp(
            v,
            lerp(u, lattice(x, y, z, d), lattice(x + 1, y, z, d - Vec3::X)),
            lerp(
                u,
                lattice(x, y + 1, z, d - Vec3::Y),
                lattice(x + 1, y + 1, z, d - Vec3::X - Vec3::Y),
            ),
        ),
        lerp(
            v,
            lerp(
                u,
                lattice(x, y, z + 1, d - Vec3::Z),
                lattice(x + 1, y, z + 1, d - Vec3::X - Vec3::Z),
            ),
            lerp(
                u,
                lattice(x, y + 1, z + 1, d - Vec3::Y - Vec3::Z),
                lattice(x + 1, y + 1, z + 1, d - Vec3::ONE),
            ),
        ),
    )
}

fn dielectric_fresnel(cos: f32, ior: f32) -> f32 {
    boa_ray_shade::microfacet::fresnel_dielectric(cos, ior)
}

/// Evaluates texture `id` at a shading point.
pub fn eval(scene: &Scene, id: usize, s: &Shading) -> Vec3 {
    match &scene.textures[id] {
        Texture::Constant(c) => *c,
        Texture::Checker {
            channel,
            transform,
            a,
            b,
        } => match (s.uv)(*channel) {
            Some(uvw) => {
                let at = transform.transform_point3(uvw) * 2.0;
                // The share of the footprint on `a`'s squares (Inigo Quilez's filtered checker), since
                // V-Ray filters this edge where the camera sees it
                let t = match (s.footprint)(*channel) {
                    Some((dx, dy)) => {
                        let (dx, dy) = (
                            transform.transform_vector3(dx) * 2.0,
                            transform.transform_vector3(dy) * 2.0,
                        );
                        let wave = |p: f32, w: f32| {
                            if w < 1e-6 {
                                return if p.floor().rem_euclid(2.0) == 0.0 {
                                    1.0
                                } else {
                                    -1.0
                                };
                            }
                            let tri = |x: f32| (x * 0.5 - (x * 0.5).floor() - 0.5).abs();
                            2.0 * (tri(p - 0.5 * w) - tri(p + 0.5 * w)) / w
                        };
                        let i = wave(at.x, dx.x.abs() + dy.x.abs())
                            * wave(at.y, dx.y.abs() + dy.y.abs());
                        0.5 - 0.5 * i
                    }
                    None => {
                        let odd = (at.x.floor() as i64 + at.y.floor() as i64).rem_euclid(2) != 0;
                        if odd { 1.0 } else { 0.0 }
                    }
                };
                if t >= 1.0 {
                    eval(scene, *a, s)
                } else if t <= 0.0 {
                    eval(scene, *b, s)
                } else {
                    let (x, y) = (eval(scene, *a, s), eval(scene, *b, s));
                    y + (x - y) * t
                }
            }
            None => Vec3::ZERO,
        },
        Texture::Multiply { a, b } => eval(scene, *a, s) * eval(scene, *b, s),
        Texture::Channel { input, channel } => Vec3::splat(eval(scene, *input, s)[*channel]),
        Texture::Graph {
            graph,
            node,
            select,
        } => crate::mtlx::eval(scene, *graph, *node, *select, s),
        Texture::Gradient {
            channel,
            transform,
            colors,
            middle,
            radial,
        } => match (s.uv)(*channel) {
            Some(uvw) => {
                let p = transform.transform_point3(uvw);
                let t = if *radial {
                    1.0 - ((p.x - 0.5).powi(2) + (p.y - 0.5).powi(2)).sqrt() * 2.0
                } else {
                    p.y
                }
                .clamp(0.0, 1.0);
                let m = middle.clamp(1e-4, 1.0 - 1e-4);
                if t < m {
                    let (a, b) = (eval(scene, colors[2], s), eval(scene, colors[1], s));
                    a + (b - a) * (t / m)
                } else {
                    let (a, b) = (eval(scene, colors[1], s), eval(scene, colors[0], s));
                    a + (b - a) * ((t - m) / (1.0 - m))
                }
            }
            None => Vec3::ZERO,
        },
        Texture::NormalFlip {
            input,
            flip_red,
            flip_green,
            swap,
        } => {
            let c = eval(scene, *input, s);
            let (r, g) = if *swap { (c.y, c.x) } else { (c.x, c.y) };
            Vec3::new(
                if *flip_red { 1.0 - r } else { r },
                if *flip_green { 1.0 - g } else { g },
                c.z,
            )
        }
        Texture::Falloff { a, b, kind } => {
            let c = s.view.dot(s.world_normal).clamp(-1.0, 1.0);
            let t = match kind {
                boa_ray_scene::FalloffKind::TowardsAway => 0.5 * (1.0 - c),
                boa_ray_scene::FalloffKind::PerpendicularParallel => 1.0 - c.abs(),
                boa_ray_scene::FalloffKind::Fresnel { ior } => dielectric_fresnel(c.abs(), *ior),
                boa_ray_scene::FalloffKind::Distance { near, far } => {
                    let d = (s.world_position - s.camera).length();
                    ((d - near) / (far - near).max(1e-6)).clamp(0.0, 1.0)
                }
            };
            let (x, y) = (eval(scene, *a, s), eval(scene, *b, s));
            x + (y - x) * t
        }
        Texture::Dirt {
            white,
            black,
            radius,
            falloff,
            invert_normal,
        } => {
            let mut occluded = 0.0;
            if let Some(hits) = s.occluded {
                let n = if *invert_normal {
                    -s.world_normal
                } else {
                    s.world_normal
                };
                let frame = boa_ray_shade::Frame::from_normal(n);
                const RAYS: u32 = 2;
                for _ in 0..RAYS {
                    let d = boa_ray_shade::sampling::cosine_hemisphere(boa_ray_shade::Vec2::new(
                        texture_random(),
                        texture_random(),
                    ));
                    if hits(s.world_position, frame.to_world(d), *radius) {
                        occluded += 1.0 / RAYS as f32;
                    }
                }
            }
            let t = if *falloff > 0.0 {
                f32::powf(occluded, 1.0 / (1.0 + *falloff))
            } else {
                occluded
            };
            let (w, b) = (eval(scene, *white, s), eval(scene, *black, s));
            w + (b - w) * t
        }
        Texture::Edges {
            edge,
            background,
            width,
            hidden,
        } => {
            let near = (0..3)
                .filter(|&i| *hidden || !s.edge_hidden[i])
                .map(|i| s.barycentric[i] * s.edge_heights[i])
                .fold(f32::INFINITY, f32::min);
            eval(scene, if near <= *width { *edge } else { *background }, s)
        }
        Texture::MultiSub {
            ids,
            textures,
            default,
            by_object,
        } => {
            if *by_object && !textures.is_empty() {
                let h = s.object_id.wrapping_mul(0x9E37_79B1) >> 7;
                return eval(scene, textures[h as usize % textures.len()], s);
            }
            let chosen = ids.iter().position(|&i| i == s.face_id as i32);
            eval(
                scene,
                chosen
                    .and_then(|k| textures.get(k).copied())
                    .unwrap_or(*default),
                s,
            )
        }
        Texture::Noise {
            a,
            b,
            channel,
            transform,
            size,
            levels,
            low,
            high,
            phase,
        } => match (s.uv)(*channel) {
            Some(uvw) => {
                let mut p = transform.transform_point3(uvw) / size.max(1e-6) + Vec3::splat(*phase);
                let (mut sum, mut amp, mut left) = (0.0, 1.0, levels.max(1.0));
                while left > 0.0 {
                    sum += perlin(p) * amp * left.min(1.0);
                    p *= 2.0;
                    amp *= 0.5;
                    left -= 1.0;
                }
                let v = (0.5 * (sum + 1.0)).clamp(0.0, 1.0);
                let t = ((v - low) / (high - low).max(1e-6)).clamp(0.0, 1.0);
                let (x, y) = (eval(scene, *a, s), eval(scene, *b, s));
                x + (y - x) * t
            }
            None => Vec3::ZERO,
        },
        Texture::Compose { a, b, operator } => {
            use boa_ray_scene::ComposeOperator as Op;
            let (x, y) = (eval(scene, *a, s), eval(scene, *b, s));
            match operator {
                Op::Add => x + y,
                Op::Subtract => x - y,
                Op::Multiply => x * y,
                Op::Divide => x / y.max(Vec3::splat(1e-6)),
                Op::Minimum => x.min(y),
                Op::Maximum => x.max(y),
            }
        }
        Texture::Adjust {
            input,
            invert,
            multiplier,
            offset,
        } => {
            let c = eval(scene, *input, s);
            let c = if *invert { Vec3::ONE - c } else { c };
            c * *multiplier + *offset
        }
        Texture::Mix { a, b, amount } => {
            let (a, b) = (eval(scene, *a, s), eval(scene, *b, s));
            a + (b - a) * *amount
        }
        Texture::Bitmap {
            image,
            channel,
            transform,
            wrap,
            crop,
            multiplier,
            filter,
            randomize,
        } => match (s.uv)(*channel) {
            Some(uvw) => {
                let img = &scene.images[*image];
                let at = transform.transform_point3(uvw);
                let lod = match (filter, (s.footprint)(*channel)) {
                    (TextureFilter::Mip { blur }, Some((dx, dy))) => level_of_detail(
                        img,
                        transform.transform_vector3(dx),
                        transform.transform_vector3(dy),
                        *wrap,
                        *crop,
                        *blur,
                    ),
                    _ => 0.0,
                };
                let look = |at: Vec3| {
                    if lod <= 0.0 {
                        sample(img, at, *wrap, *crop)
                    } else {
                        trilinear(scene, *image, at, *wrap, *crop, lod)
                    }
                };
                let c = match randomize {
                    Some(r) => randomized(r, at, look),
                    None => look(at),
                };
                c * *multiplier
            }
            None => Vec3::ZERO,
        },
        Texture::UserColor { name, default } => scene
            .instances
            .get(s.object_id as usize)
            .and_then(|i| i.attributes.iter().find(|(n, _)| n == name))
            .map_or(*default, |(_, c)| *c),
        Texture::Intensity(t) => {
            let c = eval(scene, *t, s);
            Vec3::splat((c.x + c.y + c.z) / 3.0)
        }
        Texture::Clamp(t) => eval(scene, *t, s).clamp(Vec3::ZERO, Vec3::ONE),
        Texture::Curve {
            input,
            points,
            table,
        } => {
            let c = eval(scene, *input, s);
            Vec3::new(
                curve(points, table, c.x),
                curve(points, table, c.y),
                curve(points, table, c.z),
            )
        }
        Texture::Output {
            input,
            color_mult,
            color_offset,
            invert,
            output_mult,
            clamp,
        } => {
            let mut c = eval(scene, *input, s) * *color_mult + *color_offset;
            if *invert {
                c = Vec3::ONE - c;
            }
            c *= *output_mult;
            if *clamp {
                c = c.clamp(Vec3::ZERO, Vec3::ONE);
            }
            c
        }
        Texture::ColorCorrect {
            input,
            hue_shift,
            saturation,
            tint,
            tint_strength,
            brightness,
            contrast,
        } => {
            let mut c = eval(scene, *input, s);
            if *hue_shift != 0.0 || *tint_strength != 0.0 {
                let [mut h, sat, v] = to_hsv(c);
                h = (h + hue_shift / 360.0).rem_euclid(1.0);
                if *tint_strength != 0.0 {
                    let [th, _, _] = to_hsv(*tint);
                    let d = (th - h + 0.5).rem_euclid(1.0) - 0.5;
                    h = (h + d * tint_strength).rem_euclid(1.0);
                }
                c = from_hsv([h, sat, v]);
            }
            if *saturation != 0.0 {
                c = saturate_hsl(c, *saturation);
            }
            (c - Vec3::splat(0.5)) * *contrast + Vec3::splat(0.5 + brightness)
        }
        Texture::Composite { layers } => composite(scene, layers, s),
        Texture::Triplanar {
            textures,
            size,
            blend,
            space,
        } => {
            let (p, n) = match space {
                Space::Object => (s.object_position, s.object_normal),
                Space::World => (s.world_position, s.world_normal),
            };
            // Weights from the normal: only the dominant axis at blend 0, softer towards 1
            let a = n.abs();
            let floor = a.max_element() * (1.0 - blend.clamp(0.0, 1.0));
            let w = (a - Vec3::splat(floor)).max(Vec3::ZERO) + Vec3::splat(1e-6);
            let w = w / (w.x + w.y + w.z);
            let q = p / size.max(1e-6);
            // The footprint in the same coordinates, so a bitmap filters here as anywhere (a surface's
            // noise left unfiltered read as grain on a glass jar)
            let print = s.point_footprint.map(|[a, b]| {
                let into = |d: Vec3| match space {
                    Space::World => d,
                    Space::Object => scene
                        .instances
                        .get(s.object_id as usize)
                        .map_or(d, |i| i.transform.inverse().transform_vector3(d)),
                } / size.max(1e-6);
                (into(a), into(b))
            });
            let mut out = Vec3::ZERO;
            for (axis, (u, v)) in [(q.y, q.z), (q.x, q.z), (q.x, q.y)].into_iter().enumerate() {
                if w[axis] < 1e-4 {
                    continue;
                }
                let projected = Vec3::new(u, v, 0.0);
                let uv = move |_: u32| Some(projected);
                let onto = move |d: Vec3| match axis {
                    0 => Vec3::new(d.y, d.z, 0.0),
                    1 => Vec3::new(d.x, d.z, 0.0),
                    _ => Vec3::new(d.x, d.y, 0.0),
                };
                let footprint = move |_: u32| print.map(|(a, b)| (onto(a), onto(b)));
                let child = Shading {
                    uv: &uv,
                    footprint: &footprint,
                    ..*s
                };
                out += eval(scene, textures[axis], &child) * w[axis];
            }
            out
        }
    }
}

/// Bottom layer first; each layer is blended over the result so far, weighted by mask × opacity.
fn composite(scene: &Scene, layers: &[CompositeLayer], s: &Shading) -> Vec3 {
    let mut acc = Vec3::ZERO;
    for layer in layers {
        let weight = layer.opacity
            * layer.mask.map_or(1.0, |m| {
                let c = eval(scene, m, s);
                (c.x + c.y + c.z) / 3.0
            });
        if weight <= 0.0 {
            continue;
        }
        let fg = eval(scene, layer.texture, s);
        let mixed = Vec3::new(
            blend(layer.mode, acc.x, fg.x),
            blend(layer.mode, acc.y, fg.y),
            blend(layer.mode, acc.z, fg.z),
        );
        acc += (mixed - acc) * weight;
    }
    acc
}

/// One channel of a blend mode in floating point, without the frame buffer's 8-bit clamping.
fn blend(mode: BlendMode, b: f32, f: f32) -> f32 {
    match mode {
        BlendMode::Normal => f,
        BlendMode::Average => 0.5 * (b + f),
        BlendMode::Add | BlendMode::LinearDodge => b + f,
        BlendMode::Subtract => b - f,
        BlendMode::Darken => b.min(f),
        BlendMode::Multiply => b * f,
        BlendMode::ColorBurn => {
            if f > 0.0 {
                1.0 - (1.0 - b) / f
            } else {
                0.0
            }
        }
        BlendMode::LinearBurn => b + f - 1.0,
        BlendMode::Lighten => b.max(f),
        BlendMode::Screen => 1.0 - (1.0 - b) * (1.0 - f),
        BlendMode::ColorDodge => {
            if f < 1.0 {
                b / (1.0 - f)
            } else {
                1.0
            }
        }
        BlendMode::Spotlight => 2.0 * b * f,
        BlendMode::SpotlightBlend => b * f + b,
        BlendMode::Overlay => {
            if b < 0.5 {
                2.0 * b * f
            } else {
                1.0 - 2.0 * (1.0 - b) * (1.0 - f)
            }
        }
        BlendMode::SoftLight => {
            if f < 0.5 {
                b - (1.0 - 2.0 * f) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 {
                    ((16.0 * b - 12.0) * b + 4.0) * b
                } else {
                    b.sqrt()
                };
                b + (2.0 * f - 1.0) * (d - b)
            }
        }
        BlendMode::HardLight => blend(BlendMode::Overlay, f, b),
        BlendMode::PinLight => {
            if f < 0.5 {
                b.min(2.0 * f)
            } else {
                b.max(2.0 * f - 1.0)
            }
        }
        BlendMode::HardMix => {
            if b + f >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
        BlendMode::Difference => (b - f).abs(),
        BlendMode::Exclusion => b + f - 2.0 * b * f,
    }
}

/// Evaluates a curve at x: the Bézier segment spanning x, solved for its parameter by bisection.
/// Outside its points the curve holds its end values.
/// A curve through its lookup table, linearly between entries; the end values outside it.
fn curve(points: &[[f32; 6]], table: &[f32], x: f32) -> f32 {
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return x;
    };
    if table.len() < 2 || x <= first[0] {
        return if table.len() < 2 {
            boa_ray_scene::bezier_curve(points, x)
        } else {
            first[1]
        };
    }
    if x >= last[0] {
        return last[1];
    }
    let f = (x - first[0]) / (last[0] - first[0]) * (table.len() - 1) as f32;
    let i = (f as usize).min(table.len() - 2);
    let t = f - i as f32;
    table[i] + (table[i + 1] - table[i]) * t
}

/// 3ds Max Color Correction's saturation: HSL saturation scaled by 1 + `amount`, lightness kept, so
/// each channel moves towards (max + min) / 2. HSV, which moves channels towards the max, leaves dark
/// colours lighter than 3ds Max does.
fn saturate_hsl(c: Vec3, amount: f32) -> Vec3 {
    let (max, min) = (c.max_element(), c.min_element());
    let l = 0.5 * (max + min);
    let chroma = max - min;
    if chroma <= 0.0 {
        return c;
    }
    let s = chroma / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6);
    let k = ((s * (1.0 + amount)).clamp(0.0, 1.0) / s).max(0.0);
    Vec3::splat(l) + (c - Vec3::splat(l)) * k
}

fn to_hsv(c: Vec3) -> [f32; 3] {
    let max = c.max_element();
    let d = max - c.min_element();
    let h = if d <= 0.0 {
        0.0
    } else if max == c.x {
        ((c.y - c.z) / d).rem_euclid(6.0) / 6.0
    } else if max == c.y {
        ((c.z - c.x) / d + 2.0) / 6.0
    } else {
        ((c.x - c.y) / d + 4.0) / 6.0
    };
    let s = if max > 0.0 { d / max } else { 0.0 };
    [h, s, max]
}

fn from_hsv([h, s, v]: [f32; 3]) -> Vec3 {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let k = |n: f32| {
        let k = (n + h6) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Vec3::new(k(5.0), k(3.0), k(1.0))
}

/// Where a coordinate lands in 0..1 under a wrap mode.
fn wrapped(t: f32, wrap: Wrap) -> f32 {
    match wrap {
        Wrap::Repeat => t - t.floor(),
        Wrap::Clamp => t.clamp(0.0, 1.0),
        Wrap::Mirror => {
            // period 1: the image over 0..0.5, mirrored over 0.5..1
            let x = (2.0 * t).rem_euclid(2.0);
            1.0 - (x - 1.0).abs()
        }
    }
}

/// The mip level for a footprint: log2 of its longer side in texels, times the bitmap's blur.
fn level_of_detail(
    img: &Image,
    dx: Vec3,
    dy: Vec3,
    wrap: [Wrap; 2],
    crop: Option<[f32; 4]>,
    blur: f32,
) -> f32 {
    // Texels per unit of UV on each axis, after cropping and mirroring
    let [cw, ch] = crop.map_or([1.0, 1.0], |[_, _, w, h]| [w, h]);
    let mirror = |w: Wrap| if w == Wrap::Mirror { 2.0 } else { 1.0 };
    let su = img.width as f32 * cw * mirror(wrap[0]);
    let sv = img.height as f32 * ch * mirror(wrap[1]);
    let texels = |d: Vec3| (d.x * su).hypot(d.y * sv);
    let width = texels(dx).max(texels(dy)) * blur * SHARPNESS;
    if width.is_finite() && width > 1.0 {
        width.log2()
    } else {
        0.0
    }
}

/// Every image's mip-map (empty for an image no filtered bitmap shows), built on first use if
/// [`prepare_mip_maps`] hasn't: then without rayon, since this can run inside a render job.
fn mip_maps(scene: &Scene) -> &[MipMap] {
    scene.mip_maps.get_or_init(|| {
        let wanted = filtered_images(scene);
        (0..scene.images.len())
            .map(|i| build_mip_map(&scene.images[i], wanted[i]))
            .collect()
    })
}

/// Builds the mip-maps before a render, on every core (see `prepare_with`).
pub(crate) fn prepare_mip_maps(scene: &Scene) {
    let wanted = filtered_images(scene);
    if !wanted.iter().any(|&w| w) {
        return;
    }
    scene.mip_maps.get_or_init(|| {
        (0..scene.images.len())
            .into_par_iter()
            .map(|i| build_mip_map(&scene.images[i], wanted[i]))
            .collect()
    });
}

/// Which images a filtered bitmap shows: only those get a mip-map (a third more memory each; dome and
/// light images aren't looked up through one).
fn filtered_images(scene: &Scene) -> Vec<bool> {
    let mut wanted = vec![false; scene.images.len()];
    for t in &scene.textures {
        if let Texture::Bitmap {
            image,
            filter: TextureFilter::Mip { .. },
            ..
        } = t
            && let Some(w) = wanted.get_mut(*image)
        {
            *w = true;
        }
    }
    wanted
}

/// An image's mip-map levels below the image itself, halving to 1×1, as the CPU filters with them: for the GPU
/// backend, which filters the same way.
pub fn mip_levels(img: &Image) -> Vec<boa_ray_scene::MipLevel> {
    build_mip_map(img, true).levels
}

fn build_mip_map(img: &Image, wanted: bool) -> MipMap {
    let mut levels: Vec<MipLevel> = Vec::new();
    if !wanted {
        return MipMap { levels };
    }
    let (mut w, mut h) = (img.width as usize, img.height as usize);
    while w > 1 || h > 1 {
        let src: &[[f32; 4]] = levels.last().map_or(&img.pixels, |l| &l.pixels);
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        // Each new texel averages exactly the part of the level above it covers: an odd size spreads
        // its last row or column over its neighbours instead of dropping it
        let across = resample_rows(src, w, h, nw);
        let pixels = resample_columns(&across, nw, h, nh);
        levels.push(MipLevel {
            width: nw as u32,
            height: nh as u32,
            pixels,
        });
        (w, h) = (nw, nh);
    }
    MipMap { levels }
}

/// The source's coverage of each of `n` equal parts of `0..len`: (texel, weight) pairs per part, the
/// weights of a part summing to 1.
fn coverage(len: usize, n: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = len as f32 / n as f32;
    (0..n)
        .map(|k| {
            let (a, b) = (k as f32 * scale, (k + 1) as f32 * scale);
            let mut parts = Vec::new();
            let mut i = a.floor() as usize;
            while (i as f32) < b && i < len {
                let overlap = (b.min(i as f32 + 1.0) - a.max(i as f32)).max(0.0);
                if overlap > 0.0 {
                    parts.push((i, overlap / scale));
                }
                i += 1;
            }
            parts
        })
        .collect()
}

fn resample_rows(src: &[[f32; 4]], w: usize, h: usize, nw: usize) -> Vec<[f32; 4]> {
    let cover = coverage(w, nw);
    let mut out = Vec::with_capacity(nw * h);
    for y in 0..h {
        for parts in &cover {
            let mut sum = [0.0f32; 4];
            for &(x, wt) in parts {
                let p = src[y * w + x];
                for k in 0..4 {
                    sum[k] += p[k] * wt;
                }
            }
            out.push(sum);
        }
    }
    out
}

fn resample_columns(src: &[[f32; 4]], w: usize, h: usize, nh: usize) -> Vec<[f32; 4]> {
    let cover = coverage(h, nh);
    let mut out = Vec::with_capacity(w * nh);
    for parts in &cover {
        for x in 0..w {
            let mut sum = [0.0f32; 4];
            for &(y, wt) in parts {
                let p = src[y * w + x];
                for k in 0..4 {
                    sum[k] += p[k] * wt;
                }
            }
            out.push(sum);
        }
    }
    out
}

/// Bilinear lookups on the two mip levels around `lod`, blended.
fn trilinear(
    scene: &Scene,
    image: usize,
    uvw: Vec3,
    wrap: [Wrap; 2],
    crop: Option<[f32; 4]>,
    lod: f32,
) -> Vec3 {
    let img = &scene.images[image];
    let levels = &mip_maps(scene)[image].levels;
    let at = |k: usize| {
        if k == 0 {
            sample(img, uvw, wrap, crop)
        } else {
            let l = &levels[(k - 1).min(levels.len().saturating_sub(1))];
            sample_pixels(l.width, l.height, &l.pixels, uvw, wrap, crop)
        }
    };
    if levels.is_empty() {
        return at(0);
    }
    let lod = lod.min(levels.len() as f32);
    let k = lod.floor() as usize;
    let t = lod - k as f32;
    if t <= 0.0 {
        at(k)
    } else {
        at(k).lerp(at(k + 1), t)
    }
}

/// An image's colour at `uvw` (v up from the bottom), bilinear, for MaterialX's image nodes.
pub(crate) fn sample_image(img: &Image, uvw: Vec3, wrap: [Wrap; 2]) -> glam::Vec4 {
    sample_rgba(img.width, img.height, &img.pixels, uvw, wrap, None)
}

/// Bilinear lookup. UV (0, 0) is the image's bottom-left corner, as in 3ds Max.
fn sample(img: &Image, uvw: Vec3, wrap: [Wrap; 2], crop: Option<[f32; 4]>) -> Vec3 {
    sample_pixels(img.width, img.height, &img.pixels, uvw, wrap, crop)
}

fn sample_pixels(
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
    uvw: Vec3,
    wrap: [Wrap; 2],
    crop: Option<[f32; 4]>,
) -> Vec3 {
    sample_rgba(width, height, pixels, uvw, wrap, crop).truncate()
}

/// [`sample_pixels`] with the alpha.
fn sample_rgba(
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
    uvw: Vec3,
    wrap: [Wrap; 2],
    crop: Option<[f32; 4]>,
) -> glam::Vec4 {
    let (w, h) = (width as i64, height as i64);
    // A plain repeating map wraps its pixels too (no seam); otherwise coordinates are folded into
    // 0..1 first, cropped, and the lookup clamps at the edges
    let seamless = crop.is_none() && wrap == [Wrap::Repeat; 2];
    let (u, v) = if seamless {
        (uvw.x, uvw.y)
    } else {
        let (mut u, mut v) = (wrapped(uvw.x, wrap[0]), wrapped(uvw.y, wrap[1]));
        if let Some([cu, cv, cw, ch]) = crop {
            u = cu + u * cw;
            v = (1.0 - cv - ch) + v * ch;
        }
        (u, v)
    };
    let x = u * w as f32 - 0.5;
    let y = (1.0 - v) * h as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |xi: i64, yi: i64| {
        let (xi, yi) = if seamless {
            (xi.rem_euclid(w), yi.rem_euclid(h))
        } else {
            (xi.clamp(0, w - 1), yi.clamp(0, h - 1))
        };
        glam::Vec4::from(pixels[(yi * w + xi) as usize])
    };
    let (x0, y0) = (x0 as i64, y0 as i64);
    let top = at(x0, y0).lerp(at(x0 + 1, y0), fx);
    let bottom = at(x0, y0 + 1).lerp(at(x0 + 1, y0 + 1), fx);
    top.lerp(bottom, fy)
}
