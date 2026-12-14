//! Render elements: the images beside the beauty, in V-Ray's conventions, from what a render gathered.

use crate::{Image, Part};
use boa_ray_scene::{CryptomatteBy, ElementKind, RenderElement, Scene};

/// How a Cryptomatte file names its hash and how its IDs became floats, for the file's header.
pub const CRYPTOMATTE_HASH: &str = "MurmurHash3_32";
pub const CRYPTOMATTE_CONVERSION: &str = "uint32_to_float32";

/// The channels an element is written as, named as V-Ray names its render elements: `<name>.R`, `.G`, `.B`,
/// or `<name>.Y` when it's one value.
pub fn element_channels(scene: &Scene, img: &Image, e: &RenderElement) -> Vec<(String, Vec<f32>)> {
    let part = |p: Part| colour(&e.name, &img.parts[p as usize]);
    match e.kind {
        ElementKind::Lighting => part(Part::Lighting),
        ElementKind::GlobalIllumination => part(Part::Gi),
        ElementKind::Reflection => part(Part::Reflection),
        ElementKind::Specular => part(Part::Specular),
        ElementKind::Refraction => part(Part::Refraction),
        ElementKind::SelfIllumination => part(Part::SelfIllumination),
        ElementKind::Background => part(Part::Background),
        ElementKind::Caustics => colour(&e.name, &vec![[0.0; 3]; img.rgba.len()]),
        ElementKind::RawLighting => colour(&e.name, &raw(&img.parts[Part::Lighting as usize], img)),
        ElementKind::RawGlobalIllumination => {
            colour(&e.name, &raw(&img.parts[Part::Gi as usize], img))
        }
        ElementKind::DiffuseFilter => colour(&e.name, &img.diffuse_filter),
        ElementKind::ReflectionFilter => colour(&e.name, &img.reflection_filter),
        ElementKind::RefractionFilter => colour(&e.name, &img.refraction_filter),
        ElementKind::ZDepth {
            black,
            white,
            clamp,
            invert,
        } => {
            let map = |z: f32| {
                let t = (z - black) / (white - black);
                let t = if clamp { t.clamp(0.0, 1.0) } else { t };
                if invert { 1.0 - t } else { t }
            };
            let beyond = if clamp { map(f32::MAX) } else { 0.0 };
            single(
                &e.name,
                img.depth.iter().map(|&[z, covered, _]| {
                    if covered > 1e-4 {
                        map(z / covered) * covered + beyond * (1.0 - covered)
                    } else {
                        beyond
                    }
                }),
            )
        }
        ElementKind::Normals => colour(&e.name, &with_background(img, &img.smooth_normal)),
        ElementKind::BumpNormals => colour(&e.name, &with_background(img, &img.bump_normal)),
        ElementKind::RenderId => single(
            &e.name,
            // V-Ray numbers nodes from the last, and what's behind them is -1
            img.hit
                .iter()
                .map(|h| h.map_or(-1.0, |(i, _)| (scene.instances.len() - i as usize) as f32)),
        ),
        ElementKind::ObjectId => single(
            &e.name,
            img.hit
                .iter()
                .map(|h| h.map_or(0.0, |(i, _)| scene.instances[i as usize].object_id as f32)),
        ),
        ElementKind::MaterialId => single(
            &e.name,
            img.hit
                .iter()
                .map(|h| h.map_or(0.0, |(_, m)| scene.materials[m as usize].material_id as f32)),
        ),
        ElementKind::Velocity { max, clamp } => {
            let v: Vec<[f32; 3]> = img
                .velocity
                .iter()
                .map(|p| {
                    p.map(|c| {
                        if clamp {
                            (c / max.max(1e-6)).clamp(-1.0, 1.0)
                        } else {
                            c
                        }
                    })
                })
                .collect();
            colour(&e.name, &v)
        }
        ElementKind::ExtraTexture { slot } => colour(&e.name, &img.extra[slot]),
        ElementKind::Cryptomatte { by, levels } => cryptomatte(scene, img, &e.name, by, levels),
    }
}

fn colour(name: &str, plane: &[[f32; 3]]) -> Vec<(String, Vec<f32>)> {
    ["R", "G", "B"]
        .iter()
        .enumerate()
        .map(|(k, s)| (format!("{name}.{s}"), plane.iter().map(|p| p[k]).collect()))
        .collect()
}

fn single(name: &str, values: impl Iterator<Item = f32>) -> Vec<(String, Vec<f32>)> {
    vec![(format!("{name}.Y"), values.collect())]
}

/// A part before the diffuse colour dims it.
fn raw(part: &[[f32; 3]], img: &Image) -> Vec<[f32; 3]> {
    part.iter()
        .zip(&img.diffuse_filter)
        .map(|(p, f)| std::array::from_fn(|k| if f[k] > 1e-4 { p[k] / f[k] } else { 0.0 }))
        .collect()
}

/// Normals, where what has no surface looks straight back.
fn with_background(img: &Image, plane: &[[f32; 3]]) -> Vec<[f32; 3]> {
    plane
        .iter()
        .zip(&img.depth)
        .map(|(n, d)| [n[0], n[1], n[2] + (1.0 - d[1]).max(0.0)])
        .collect()
}

/// Cryptomatte's hash of a name: MurmurHash3_x86_32, seed 0.
pub fn cryptomatte_hash(name: &str) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let bytes = name.as_bytes();
    let mut h = 0u32;
    let (chunks, tail) = bytes.as_chunks::<4>();
    for c in chunks {
        let k = u32::from_le_bytes([c[0], c[1], c[2], c[3]])
            .wrapping_mul(C1)
            .rotate_left(15)
            .wrapping_mul(C2);
        h = (h ^ k)
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xe654_6b64);
    }

    if !tail.is_empty() {
        let mut k = 0u32;
        for (i, b) in tail.iter().enumerate() {
            k |= (*b as u32) << (8 * i);
        }
        h ^= k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
    }
    h ^= bytes.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// A hash as the float a Cryptomatte image stores: never a denormal, infinity or NaN.
fn cryptomatte_float(hash: u32) -> f32 {
    let exponent = (hash >> 23) & 0xff;
    f32::from_bits(if exponent == 0 || exponent == 255 {
        hash ^ (1 << 23)
    } else {
        hash
    })
}

/// The name an instance or material goes by.
fn name_of(scene: &Scene, by: CryptomatteBy, instance: usize, material: usize) -> &str {
    let node = &scene.instances[instance];
    match by {
        CryptomatteBy::Node => node.scene_names.first().unwrap_or(&node.name),
        CryptomatteBy::NodePath => node.scene_names.get(1).unwrap_or(&node.name),
        // The layer's name, without the path V-Ray writes it under
        CryptomatteBy::Layer => node.scene_names.get(2).map_or(node.name.as_str(), |l| {
            l.strip_prefix("layer/").unwrap_or(l)
        }),
        // The node's own material, a Multi/Sub's name and not its faces' sub-materials, as V-Ray
        CryptomatteBy::Material if !node.material_name.is_empty() => &node.material_name,
        CryptomatteBy::Material => &scene.materials[material].name,
    }
}

/// Every name an element can show and its hash, for the file's manifest.
pub fn cryptomatte_names(scene: &Scene, by: CryptomatteBy) -> Vec<(String, u32)> {
    let mut names: Vec<(String, u32)> = (0..scene.instances.len())
        .map(|i| {
            let n = name_of(scene, by, i, scene.instances[i].material).to_string();
            let h = cryptomatte_float(cryptomatte_hash(&n)).to_bits();
            (n, h)
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Layers `<name>00`, `<name>01` and on, each with two (ID, coverage) pairs, the most covered first.
fn cryptomatte(
    scene: &Scene,
    img: &Image,
    name: &str,
    by: CryptomatteBy,
    levels: u32,
) -> Vec<(String, Vec<f32>)> {
    let levels = levels as usize;
    let n = img.coverage.len();
    let mut pairs = vec![0.0f32; n * levels * 2];
    let mut merged: Vec<(f32, f32)> = Vec::new();
    for (i, seen) in img.coverage.iter().enumerate() {
        merged.clear();
        for &(instance, material, c) in seen {
            let id = cryptomatte_float(cryptomatte_hash(name_of(
                scene,
                by,
                instance as usize,
                material as usize,
            )));
            match merged.iter_mut().find(|m| m.0.to_bits() == id.to_bits()) {
                Some(m) => m.1 += c,
                None => merged.push((id, c)),
            }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, &(id, c)) in merged.iter().take(levels).enumerate() {
            pairs[(i * levels + k) * 2] = id;
            pairs[(i * levels + k) * 2 + 1] = c;
        }
    }
    let mut out = Vec::new();
    for layer in 0..levels.div_ceil(2) {
        for (k, s) in ["R", "G", "B", "A"].iter().enumerate() {
            let at = layer * 4 + k;
            let values = if at < levels * 2 {
                (0..n).map(|i| pairs[i * levels * 2 + at]).collect()
            } else {
                vec![0.0; n]
            };
            out.push((format!("{name}{layer:02}.{s}"), values));
        }
    }
    out
}
