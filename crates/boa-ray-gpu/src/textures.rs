//! Textures on the GPU: each material map's texture tree compiled into a postfix program the kernel runs with
//! a small value stack (WGSL has no recursion), and the images it reads packed as half-float RGBA. A port of
//! boa-ray-cpu's `texture::eval` for the nodes listed in `compile`; every child is worked out, where the CPU works out
//! only the one it needs (a checker's other colour), which costs time and nothing else.

use std::collections::HashMap;

use boa_ray_scene::{MapSlot, Scene, Texture, Wrap};

// Where a map's value goes (the kernel's `apply_maps`). 7 and 8 are a bump's height and a normal map (the kernel's
// `bumped`), 9 and 10 opacity.
pub(crate) const BUMP_HEIGHT: u32 = 7;
pub(crate) const BUMP_NORMAL: u32 = 8;

pub(crate) fn slot_code(slot: MapSlot) -> Option<u32> {
    Some(match slot {
        MapSlot::BaseColor => 0,
        MapSlot::DiffuseRoughness => 1,
        MapSlot::SpecularColor => 2,
        MapSlot::SpecularRoughness => 3,
        MapSlot::SpecularGloss => 4,
        MapSlot::Metalness => 5,
        MapSlot::Emission => 6,
        MapSlot::Opacity => 9,
        MapSlot::OpacityColor => 10,
        MapSlot::Refraction => 11,
        MapSlot::RefractionRoughness => 12,
        MapSlot::RefractionGloss => 13,
        MapSlot::Anisotropy => 14,
        MapSlot::CoatAmount => 15,
        MapSlot::CoatColor => 16,
        MapSlot::CoatRoughness => 17,
        MapSlot::CoatGloss => 18,
        MapSlot::SheenColor => 19,
        MapSlot::SheenRoughness => 20,
        MapSlot::SheenGloss => 21,
        MapSlot::ThinFilmThickness => 22,
        _ => return None,
    })
}

// The kernel's opcodes (`run_map`)
const CONST: u32 = 0;
const BITMAP: u32 = 1;
const CHANNEL: u32 = 2;
const MUL: u32 = 3;
const MIX: u32 = 4;
const CLAMP: u32 = 5;
const INTENSITY: u32 = 6;
const CHECKER: u32 = 7;
const FALLOFF: u32 = 8;
const NOISE: u32 = 9;
const COMPOSE: u32 = 10;
const ADJUST: u32 = 11;
const NORMAL_FLIP: u32 = 12;
const OUTPUT: u32 = 13;
const COLOR_CORRECT: u32 = 14;
const LAYER: u32 = 15;
const GRADIENT: u32 = 16;
const CURVE: u32 = 17;
const EDGES: u32 = 18;
const DIRT: u32 = 19;
const MULTI_SUB: u32 = 20;
const TRIPLANAR_BEGIN: u32 = 21;
const TRIPLANAR_AXIS: u32 = 22;
const TRIPLANAR_ADD: u32 = 23;
const TRIPLANAR_END: u32 = 24;

/// Opcodes beyond the bitmap and its arithmetic: the kernel compiles their code only for a scene that has one
/// (its `F_PROCEDURAL`).
pub(crate) const FIRST_PROCEDURAL: u32 = CHECKER;

/// Deepest a program's value stack may get (the kernel's array is this long).
pub(crate) const STACK: usize = 8;

/// Where coordinates come from (the kernel's `tex_coords`): a mesh's UV channel, the object's space, the world's.
const FROM_UV: u32 = 0;
const FROM_OBJECT: u32 = 1;
const FROM_WORLD: u32 = 2;

fn source(channel: u32) -> u32 {
    match channel {
        boa_ray_scene::CHANNEL_OBJECT => FROM_OBJECT,
        boa_ray_scene::CHANNEL_WORLD => FROM_WORLD,
        _ => FROM_UV,
    }
}

/// The deepest the value stack gets running the tree's program: each child's value waits on the stack while the
/// ones after it are worked out.
pub(crate) fn stack_need(scene: &Scene, t: usize) -> usize {
    let after = |children: &[usize]| {
        children
            .iter()
            .enumerate()
            .map(|(k, &c)| stack_need(scene, c) + k)
            .max()
            .unwrap_or(1)
    };
    match scene.textures.get(t) {
        Some(
            Texture::Channel { input, .. }
            | Texture::Adjust { input, .. }
            | Texture::NormalFlip { input, .. }
            | Texture::Output { input, .. }
            | Texture::ColorCorrect { input, .. }
            | Texture::Curve { input, .. },
        ) => stack_need(scene, *input),
        Some(Texture::Intensity(i) | Texture::Clamp(i)) => stack_need(scene, *i),
        Some(
            Texture::Multiply { a, b }
            | Texture::Mix { a, b, .. }
            | Texture::Checker { a, b, .. }
            | Texture::Falloff { a, b, .. }
            | Texture::Noise { a, b, .. }
            | Texture::Compose { a, b, .. },
        ) => after(&[*a, *b]),
        Some(Texture::Edges { edge, background, .. }) => after(&[*edge, *background]),
        Some(Texture::Dirt { white, black, .. }) => after(&[*white, *black]),
        Some(Texture::Gradient { colors, .. }) => after(colors),
        Some(Texture::MultiSub { textures, default, .. }) => {
            let mut all = textures.clone();
            all.push(*default);
            after(&all)
        }
        // What's added up so far under each projection's value
        Some(Texture::Triplanar { textures, .. }) => {
            1 + textures.iter().map(|&c| stack_need(scene, c)).max().unwrap_or(1)
        }
        // What's composited so far under each layer, its colour, then its mask
        Some(Texture::Composite { layers }) => layers
            .iter()
            .map(|l| (1 + stack_need(scene, l.texture)).max(2 + l.mask.map_or(1, |m| stack_need(scene, m))))
            .max()
            .unwrap_or(1),
        _ => 1,
    }
}

#[derive(Default)]
pub(crate) struct Programs {
    /// (slot, first op, ops, 0) per map, each material's maps together.
    pub maps: Vec<[u32; 4]>,
    /// (opcode, a, b, c).
    pub ops: Vec<[u32; 4]>,
    pub params: Vec<[f32; 4]>,
    /// The scene's images the programs read, in the order the kernel numbers them.
    pub images: Vec<usize>,
    /// Whether each image is read through a filtered (mip-mapped) bitmap somewhere.
    pub filtered: Vec<bool>,
    image_slots: HashMap<usize, u32>,
    /// Per material: its first map and how many.
    pub material_maps: Vec<[u32; 2]>,
    /// The programs use a procedural node, object space, dirt, a triplanar projection.
    pub procedural: bool,
    pub object_space: bool,
    pub dirt: bool,
    pub triplanar: bool,
    /// Compiling a triplanar projection's children: their coordinates and footprint are the projection's.
    projected: bool,
    /// Per rectangle light: its texture's program (first op, ops; 0 ops without one).
    pub lights: Vec<[u32; 2]>,
}

fn wrap_code(w: Wrap) -> u32 {
    match w {
        Wrap::Repeat => 0,
        Wrap::Clamp => 1,
        Wrap::Mirror => 2,
    }
}

/// The UV channel a texture tree reads, if any; an error names a node the kernel lacks.
pub(crate) fn channel_of(scene: &Scene, t: usize, depth: usize) -> Result<Option<u32>, String> {
    if depth > STACK {
        return Err("a texture nested too deep".into());
    }
    let all = |own: Option<u32>, children: &[usize]| -> Result<Option<u32>, String> {
        let mut found = own;
        for &c in children {
            if let Some(x) = channel_of(scene, c, depth + 1)? {
                if found.is_some_and(|f| f != x) {
                    return Err("textures on two UV channels".into());
                }
                found = Some(x);
            }
        }
        Ok(found)
    };
    // A node's own coordinates: a mesh's channel, or the object's or the world's position
    let own = |channel: u32| -> Result<Option<u32>, String> {
        match channel {
            boa_ray_scene::CHANNEL_OBJECT | boa_ray_scene::CHANNEL_WORLD => Ok(None),
            boa_ray_scene::CHANNEL_ENVIRONMENT => Err("a texture mapped by the environment".into()),
            c => Ok(Some(c)),
        }
    };
    match scene.textures.get(t) {
        Some(Texture::Constant(_)) => Ok(None),
        Some(Texture::Bitmap { channel, .. }) => own(*channel),
        Some(Texture::Channel { input, .. }) => channel_of(scene, *input, depth + 1),
        Some(Texture::Intensity(i) | Texture::Clamp(i)) => channel_of(scene, *i, depth + 1),
        Some(
            Texture::Adjust { input, .. }
            | Texture::NormalFlip { input, .. }
            | Texture::Output { input, .. }
            | Texture::ColorCorrect { input, .. },
        ) => channel_of(scene, *input, depth + 1),
        Some(Texture::Curve { input, table, .. }) => {
            if table.len() < 2 {
                return Err("a curve without its table".into());
            }
            channel_of(scene, *input, depth + 1)
        }
        Some(
            Texture::Multiply { a, b }
            | Texture::Mix { a, b, .. }
            | Texture::Falloff { a, b, .. }
            | Texture::Compose { a, b, .. },
        ) => all(None, &[*a, *b]),
        Some(Texture::Checker { channel, a, b, .. } | Texture::Noise { channel, a, b, .. }) => {
            all(own(*channel)?, &[*a, *b])
        }
        Some(Texture::Gradient {
            channel, colors, ..
        }) => all(own(*channel)?, colors),
        Some(Texture::Edges { edge, background, .. }) => all(None, &[*edge, *background]),
        Some(Texture::Dirt { white, black, .. }) => all(None, &[*white, *black]),
        Some(Texture::MultiSub {
            textures, default, ..
        }) => {
            if textures.len() + 1 > STACK {
                return Err("a multi/sub texture of more than 7".into());
            }
            let mut children = textures.clone();
            children.push(*default);
            all(None, &children)
        }
        Some(Texture::Composite { layers }) => {
            let children: Vec<usize> = layers
                .iter()
                .flat_map(|l| std::iter::once(l.texture).chain(l.mask))
                .collect();
            all(None, &children)
        }
        // Its children see the projection's coordinates, whatever channel they name
        Some(Texture::Triplanar { textures, .. }) => {
            for &c in textures {
                if contains_triplanar(scene, c, 0) {
                    return Err("a triplanar texture inside another".into());
                }
                channel_of(scene, c, depth + 1)?;
            }
            Ok(None)
        }
        Some(other) => Err(format!("a {} texture", kind(other))),
        None => Err("a missing texture".into()),
    }
}

/// Whether a light's texture can be read on the GPU: nothing in it asks about a triangle (dirt, edges, multi/sub) or
/// projects (a triplanar projection: the light's (s, t) already overrides every channel).
pub(crate) fn light_texture_ok(scene: &Scene, t: usize, depth: usize) -> bool {
    if depth > STACK {
        return false;
    }
    let ok = |cs: &[usize]| cs.iter().all(|&c| light_texture_ok(scene, c, depth + 1));
    match scene.textures.get(t) {
        Some(Texture::Dirt { .. } | Texture::Edges { .. } | Texture::MultiSub { .. } | Texture::Triplanar { .. }) => false,
        Some(
            Texture::Channel { input, .. }
            | Texture::Adjust { input, .. }
            | Texture::NormalFlip { input, .. }
            | Texture::Output { input, .. }
            | Texture::ColorCorrect { input, .. }
            | Texture::Curve { input, .. },
        ) => ok(&[*input]),
        Some(Texture::Intensity(i) | Texture::Clamp(i)) => ok(&[*i]),
        Some(
            Texture::Multiply { a, b }
            | Texture::Mix { a, b, .. }
            | Texture::Checker { a, b, .. }
            | Texture::Falloff { a, b, .. }
            | Texture::Noise { a, b, .. }
            | Texture::Compose { a, b, .. },
        ) => ok(&[*a, *b]),
        Some(Texture::Gradient { colors, .. }) => ok(colors),
        Some(Texture::Composite { layers }) => layers
            .iter()
            .all(|l| ok(&[l.texture]) && l.mask.is_none_or(|m| ok(&[m]))),
        _ => true,
    }
}

/// Whether a tree holds a triplanar projection (the kernel's projection state isn't nested).
fn contains_triplanar(scene: &Scene, t: usize, depth: usize) -> bool {
    if depth > STACK {
        return false;
    }
    let any = |cs: &[usize]| cs.iter().any(|&c| contains_triplanar(scene, c, depth + 1));
    match scene.textures.get(t) {
        Some(Texture::Triplanar { .. }) => true,
        Some(
            Texture::Channel { input, .. }
            | Texture::Adjust { input, .. }
            | Texture::NormalFlip { input, .. }
            | Texture::Output { input, .. }
            | Texture::ColorCorrect { input, .. }
            | Texture::Curve { input, .. },
        ) => any(&[*input]),
        Some(Texture::Intensity(i) | Texture::Clamp(i)) => any(&[*i]),
        Some(
            Texture::Multiply { a, b }
            | Texture::Mix { a, b, .. }
            | Texture::Checker { a, b, .. }
            | Texture::Falloff { a, b, .. }
            | Texture::Noise { a, b, .. }
            | Texture::Compose { a, b, .. },
        ) => any(&[*a, *b]),
        Some(Texture::Edges { edge, background, .. }) => any(&[*edge, *background]),
        Some(Texture::Dirt { white, black, .. }) => any(&[*white, *black]),
        Some(Texture::Gradient { colors, .. }) => any(colors),
        Some(Texture::MultiSub { textures, default, .. }) => any(textures) || any(&[*default]),
        Some(Texture::Composite { layers }) => layers
            .iter()
            .any(|l| any(&[l.texture]) || l.mask.is_some_and(|m| any(&[m]))),
        _ => false,
    }
}

fn kind(t: &Texture) -> &'static str {
    match t {
        Texture::Graph { .. } => "MaterialX",
        Texture::UserColor { .. } => "user colour",
        _ => "kind of",
    }
}

/// The hue of a colour, as boa-ray-cpu's `to_hsv` has it.
fn hue(c: glam::Vec3) -> f32 {
    let max = c.max_element();
    let d = max - c.min_element();
    if d <= 0.0 {
        0.0
    } else if max == c.x {
        ((c.y - c.z) / d).rem_euclid(6.0) / 6.0
    } else if max == c.y {
        ((c.z - c.x) / d + 2.0) / 6.0
    } else {
        ((c.x - c.y) / d + 4.0) / 6.0
    }
}

impl Programs {
    /// Compiles every material's maps (the scene's materials, in order). Call only for scenes [`crate::unsupported`]
    /// lets through.
    pub(crate) fn build(scene: &Scene) -> Programs {
        let mut p = Programs::default();
        for s in &scene.materials {
            let first = p.maps.len() as u32;
            for map in &s.maps {
                let (Some(slot), Ok(_)) = (slot_code(map.slot), channel_of(scene, map.texture, 0)) else {
                    continue;
                };
                let start = p.ops.len() as u32;
                p.compile(scene, map.texture);
                p.maps.push([slot, start, p.ops.len() as u32 - start, 0]);
            }
            // The bump, as one more map: its amount in the fourth field
            if let Some(b) = s.bump.filter(|b| !b.world)
                && channel_of(scene, b.texture, 0).is_ok()
            {
                let start = p.ops.len() as u32;
                p.compile(scene, b.texture);
                let slot = if b.normal_map { BUMP_NORMAL } else { BUMP_HEIGHT };
                p.maps.push([slot, start, p.ops.len() as u32 - start, b.amount.to_bits()]);
            }
            p.material_maps.push([first, p.maps.len() as u32 - first]);
        }
        // The rectangle lights' textures, read at (s, t, 0) across the light
        for l in &scene.lights {
            let program = match l.texture {
                Some(t) if channel_of(scene, t, 0).is_ok() && light_texture_ok(scene, t, 0) => {
                    let start = p.ops.len() as u32;
                    p.compile(scene, t);
                    [start, p.ops.len() as u32 - start]
                }
                _ => [0, 0],
            };
            p.lights.push(program);
        }
        p.procedural |= p.ops.iter().any(|o| o[0] >= FIRST_PROCEDURAL);
        p
    }

    fn param(&mut self, v: [f32; 4]) -> u32 {
        self.params.push(v);
        self.params.len() as u32 - 1
    }

    /// A transform's rows, three params; the first's index.
    fn rows(&mut self, transform: &glam::Affine3A) -> u32 {
        let m = transform.matrix3;
        let tr = transform.translation;
        let at = self.param([m.x_axis.x, m.y_axis.x, m.z_axis.x, tr.x]);
        self.param([m.x_axis.y, m.y_axis.y, m.z_axis.y, tr.y]);
        self.param([m.x_axis.z, m.y_axis.z, m.z_axis.z, tr.z]);
        at
    }

    /// A node's coordinates, noting what the kernel then needs: the point (`set_texture_point`, under F_PROCEDURAL)
    /// for object or world space, and the placements' transforms for object space.
    fn uses(&mut self, channel: u32) -> u32 {
        let src = source(channel);
        if src != FROM_UV {
            self.procedural = true;
        }
        if src == FROM_OBJECT {
            self.object_space = true;
        }
        src
    }

    fn compile(&mut self, scene: &Scene, t: usize) {
        match &scene.textures[t] {
            Texture::Constant(c) => {
                let at = self.param([c.x, c.y, c.z, 0.0]);
                self.ops.push([CONST, at, 0, 0]);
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
            } => {
                let next = self.images.len() as u32;
                let slot = *self.image_slots.entry(*image).or_insert(next);
                if slot == next {
                    self.images.push(*image);
                    self.filtered.push(false);
                }
                let src = self.uses(*channel);
                // Only a mesh's UV channel has a footprint to filter over (boa-ray-cpu's `uv_footprint`), or a projection
                let blur = match filter {
                    boa_ray_scene::TextureFilter::Mip { blur } if src == FROM_UV || self.projected => {
                        self.filtered[slot as usize] = true;
                        *blur
                    }
                    _ => 0.0,
                };
                let at = self.rows(transform);
                // the blur in the fourth: 0 is unfiltered
                self.param([multiplier.x, multiplier.y, multiplier.z, blur]);
                self.param(crop.unwrap_or([0.0, 0.0, 1.0, 1.0]));
                // Each tile placed at random (the kernel's `randomized`): four more params
                if let Some(r) = randomize {
                    self.param([f32::from_bits(r.seed), r.blend, r.flip_u as u32 as f32, r.flip_v as u32 as f32]);
                    self.param([r.offset_u[0], r.offset_u[1], r.offset_v[0], r.offset_v[1]]);
                    self.param([r.rotation[0], r.rotation[1], r.scale_u[0], r.scale_u[1]]);
                    self.param([r.scale_v[0], r.scale_v[1], 0.0, 0.0]);
                    self.procedural = true;
                }
                let flags = wrap_code(wrap[0])
                    | (wrap_code(wrap[1]) << 2)
                    | ((crop.is_some() as u32) << 4)
                    | (src << 5)
                    | ((randomize.is_some() as u32) << 7);
                self.ops.push([BITMAP, slot, at, flags]);
            }
            Texture::Channel { input, channel } => {
                self.compile(scene, *input);
                self.ops.push([CHANNEL, *channel as u32, 0, 0]);
            }
            Texture::Multiply { a, b } => {
                self.compile(scene, *a);
                self.compile(scene, *b);
                self.ops.push([MUL, 0, 0, 0]);
            }
            Texture::Mix { a, b, amount } => {
                self.compile(scene, *a);
                self.compile(scene, *b);
                let at = self.param([*amount, 0.0, 0.0, 0.0]);
                self.ops.push([MIX, at, 0, 0]);
            }
            Texture::Clamp(i) => {
                self.compile(scene, *i);
                self.ops.push([CLAMP, 0, 0, 0]);
            }
            Texture::Intensity(i) => {
                self.compile(scene, *i);
                self.ops.push([INTENSITY, 0, 0, 0]);
            }
            Texture::Checker {
                channel,
                transform,
                a,
                b,
            } => {
                self.compile(scene, *a);
                self.compile(scene, *b);
                let src = self.uses(*channel);
                let at = self.rows(transform);
                self.ops.push([CHECKER, at, src, 0]);
            }
            Texture::Falloff { a, b, kind } => {
                self.compile(scene, *a);
                self.compile(scene, *b);
                let (code, x, y) = match kind {
                    boa_ray_scene::FalloffKind::TowardsAway => (0, 0.0, 0.0),
                    boa_ray_scene::FalloffKind::PerpendicularParallel => (1, 0.0, 0.0),
                    boa_ray_scene::FalloffKind::Fresnel { ior } => (2, *ior, 0.0),
                    boa_ray_scene::FalloffKind::Distance { near, far } => (3, *near, *far),
                };
                let at = self.param([x, y, 0.0, 0.0]);
                self.ops.push([FALLOFF, at, code, 0]);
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
            } => {
                self.compile(scene, *a);
                self.compile(scene, *b);
                let src = self.uses(*channel);
                let at = self.rows(transform);
                self.param([*size, *levels, *low, *high]);
                self.param([*phase, 0.0, 0.0, 0.0]);
                self.ops.push([NOISE, at, src, 0]);
            }
            Texture::Compose { a, b, operator } => {
                self.compile(scene, *a);
                self.compile(scene, *b);
                self.ops.push([COMPOSE, *operator as u32, 0, 0]);
            }
            Texture::Adjust {
                input,
                invert,
                multiplier,
                offset,
            } => {
                self.compile(scene, *input);
                let at = self.param([multiplier.x, multiplier.y, multiplier.z, *invert as u32 as f32]);
                self.param([offset.x, offset.y, offset.z, 0.0]);
                self.ops.push([ADJUST, at, 0, 0]);
            }
            Texture::NormalFlip {
                input,
                flip_red,
                flip_green,
                swap,
            } => {
                self.compile(scene, *input);
                let flags = *flip_red as u32 | ((*flip_green as u32) << 1) | ((*swap as u32) << 2);
                self.ops.push([NORMAL_FLIP, flags, 0, 0]);
            }
            Texture::Output {
                input,
                color_mult,
                color_offset,
                invert,
                output_mult,
                clamp,
            } => {
                self.compile(scene, *input);
                let at = self.param([color_mult.x, color_mult.y, color_mult.z, *invert as u32 as f32]);
                self.param([color_offset.x, color_offset.y, color_offset.z, *clamp as u32 as f32]);
                self.param([output_mult.x, output_mult.y, output_mult.z, 0.0]);
                self.ops.push([OUTPUT, at, 0, 0]);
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
                self.compile(scene, *input);
                let at = self.param([*hue_shift, *saturation, *tint_strength, *brightness]);
                self.param([hue(*tint), *contrast, 0.0, 0.0]);
                self.ops.push([COLOR_CORRECT, at, 0, 0]);
            }
            Texture::Composite { layers } => {
                let at = self.param([0.0; 4]);
                self.ops.push([CONST, at, 0, 0]);
                for l in layers {
                    self.compile(scene, l.texture);
                    match l.mask {
                        Some(m) => self.compile(scene, m),
                        None => {
                            let one = self.param([1.0, 1.0, 1.0, 0.0]);
                            self.ops.push([CONST, one, 0, 0]);
                        }
                    }
                    let at = self.param([l.opacity, 0.0, 0.0, 0.0]);
                    self.ops.push([LAYER, l.mode as u32, at, 0]);
                }
            }
            Texture::Gradient {
                channel,
                transform,
                colors,
                middle,
                radial,
            } => {
                for &c in colors {
                    self.compile(scene, c);
                }
                let src = self.uses(*channel);
                let at = self.rows(transform);
                self.param([*middle, *radial as u32 as f32, 0.0, 0.0]);
                self.ops.push([GRADIENT, at, src, 0]);
            }
            Texture::Curve {
                input,
                points,
                table,
            } => {
                self.compile(scene, *input);
                let (first, last) = (points[0], points[points.len() - 1]);
                let at = self.param([first[0], last[0], table.len() as f32, first[1]]);
                self.param([last[1], 0.0, 0.0, 0.0]);
                for chunk in table.chunks(4) {
                    let mut v = [0.0; 4];
                    v[..chunk.len()].copy_from_slice(chunk);
                    self.param(v);
                }
                self.ops.push([CURVE, at, 0, 0]);
            }
            Texture::Edges {
                edge,
                background,
                width,
                hidden,
            } => {
                self.compile(scene, *edge);
                self.compile(scene, *background);
                let at = self.param([*width, 0.0, 0.0, 0.0]);
                self.ops.push([EDGES, at, *hidden as u32, 0]);
            }
            Texture::Dirt {
                white,
                black,
                radius,
                falloff,
                invert_normal,
            } => {
                self.compile(scene, *white);
                self.compile(scene, *black);
                let at = self.param([*radius, *falloff, *invert_normal as u32 as f32, 0.0]);
                self.ops.push([DIRT, at, 0, 0]);
                self.dirt = true;
            }
            Texture::MultiSub {
                ids,
                textures,
                default,
                by_object,
            } => {
                for &c in textures {
                    self.compile(scene, c);
                }
                self.compile(scene, *default);
                // The IDs as bits, four to a param
                let at = self.params.len() as u32;
                for chunk in ids.chunks(4) {
                    let mut v = [0.0; 4];
                    for (k, id) in chunk.iter().enumerate() {
                        v[k] = f32::from_bits(*id as u32);
                    }
                    self.param(v);
                }
                let n = textures.len() as u32 | ((ids.len().min(textures.len()) as u32) << 8);
                self.ops.push([MULTI_SUB, n, at, *by_object as u32]);
            }
            Texture::Triplanar {
                textures,
                size,
                blend,
                space,
            } => {
                let object = *space == boa_ray_scene::Space::Object;
                if object {
                    self.object_space = true;
                }
                self.triplanar = true;
                let at = self.param([*size, *blend, object as u32 as f32, 0.0]);
                self.ops.push([TRIPLANAR_BEGIN, at, 0, 0]);
                for (axis, &c) in textures.iter().enumerate() {
                    self.ops.push([TRIPLANAR_AXIS, axis as u32, 0, 0]);
                    self.projected = true;
                    self.compile(scene, c);
                    self.projected = false;
                    self.ops.push([TRIPLANAR_ADD, axis as u32, 0, 0]);
                }
                self.ops.push([TRIPLANAR_END, 0, 0, 0]);
            }
            _ => unreachable!("channel_of refuses it"),
        }
    }

    /// The images' pixels as half-float RGBA (two u32 a pixel), and their headers: one per image, (first pixel, width,
    /// height, its mip levels' first header | their count << 24), then the mip levels' own (first pixel, width,
    /// height, 0), after all the images'. A filtered image's levels are the CPU's (`boa_ray_cpu::mip_levels`).
    pub(crate) fn texels(&self, scene: &Scene) -> (Vec<[u32; 2]>, Vec<[u32; 4]>) {
        let mut texels = Vec::new();
        let mut headers = Vec::new();
        let mut levels_headers = Vec::new();
        // Clamped to half's range: a brighter texel would become infinite, and its samples be dropped
        let h = |v: f32| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits() as u32;
        let pack = |p: &[f32; 4]| [h(p[0]) | (h(p[1]) << 16), h(p[2]) | (h(p[3]) << 16)];
        let first_level = self.images.len() as u32;
        for (k, &i) in self.images.iter().enumerate() {
            let img = &scene.images[i];
            let start = texels.len() as u32;
            texels.extend(img.pixels.iter().map(pack));
            let levels = if self.filtered[k] { boa_ray_cpu::mip_levels(img) } else { Vec::new() };
            let at = first_level + levels_headers.len() as u32;
            for l in &levels {
                levels_headers.push([texels.len() as u32, l.width, l.height, 0]);
                texels.extend(l.pixels.iter().map(pack));
            }
            headers.push([start, img.width, img.height, at | ((levels.len() as u32) << 24)]);
        }
        headers.extend(levels_headers);
        (texels, headers)
    }
}
