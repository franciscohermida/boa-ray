//! boa-ray's GPU backend: the path tracer as a WGSL compute shader on wgpu (Vulkan, DX12 and Metal natively,
//! WebGPU in the browser). It reads the same translated [`Scene`] as the CPU backend, so V-Ray's scenes reach
//! both through one translation, and it is checked against the CPU's images, which stay the reference.
//!
//! It takes the part of boa-ray that is ported so far ([`unsupported`] lists what a scene uses beyond it) and
//! renders the beauty, with the albedo and normal guides the denoiser takes.

use bytemuck::{Pod, Zeroable};
use boa_ray_scene::Scene;
use glam::Vec3;
use obvhs::{
    BvhBuildParams, bvh2::reinsertion::ReinsertionOptimizer, cwbvh::bvh2_to_cwbvh::bvh2_to_cwbvh,
    ploc::PlocBuilder, triangle::Triangle,
};
use wgpu::util::DeviceExt;

mod textures;
use textures::Programs;

/// Why a scene can't be rendered on the GPU yet: one line per cause the kernel lacks, with how many materials, objects
/// or lights have it ("a MaterialX texture (47 materials)"), naming the one when there is one. A person reads the
/// cause; [`unsupported_details`] says which.
pub fn unsupported(scene: &Scene) -> Vec<String> {
    unsupported_by_cause(scene)
        .into_iter()
        .map(|(cause, kind, subjects)| match (kind, subjects.as_slice()) {
            (None, _) => cause,
            (Some(_), [one]) => format!("{cause} ({one})"),
            (Some(kind), many) => format!("{cause} ({} {kind}s)", many.len()),
        })
        .collect()
}

/// Every subject with what it lacks, one line each ("mesh_299_node's material: a MaterialX texture"): for debugging.
pub fn unsupported_details(scene: &Scene) -> Vec<String> {
    unsupported_by_cause(scene)
        .into_iter()
        .flat_map(|(cause, _, subjects)| {
            if subjects.is_empty() {
                vec![cause]
            } else {
                subjects.into_iter().map(|s| format!("{s}: {cause}")).collect()
            }
        })
        .collect()
}

/// The causes in the order first met, each with the kind of thing that has it (None for the scene's own) and which.
fn unsupported_by_cause(scene: &Scene) -> Vec<(String, Option<&'static str>, Vec<String>)> {
    let mut out: Vec<(String, Option<&'static str>, Vec<String>)> = Vec::new();
    // A cause, and the material, object or light that has it (none for the scene's own)
    let mut add = |kind: Option<&'static str>, subject: &str, cause: String| {
        let at = match out.iter().position(|(c, _, _)| *c == cause) {
            Some(at) => at,
            None => {
                out.push((cause, kind, Vec::new()));
                out.len() - 1
            }
        };
        if kind.is_some() && !out[at].2.iter().any(|x| x == subject) {
            out[at].2.push(subject.to_string());
        }
    };
    const MATERIAL: Option<&str> = Some("material");
    const OBJECT: Option<&str> = Some("object");
    const LIGHT: Option<&str> = Some("light");
    let used: std::collections::BTreeSet<usize> = scene
        .instances
        .iter()
        .flat_map(|i| std::iter::once(i.material).chain(i.slot_materials.iter().copied()))
        .collect();
    // A material without a name of its own is named by the first object showing it
    let mut shown_by: std::collections::HashMap<usize, &str> = std::collections::HashMap::new();
    for inst in &scene.instances {
        for &m in std::iter::once(&inst.material).chain(&inst.slot_materials) {
            shown_by.entry(m).or_insert(inst.name.as_str());
        }
    }
    for &i in &used {
        let Some(s) = scene.materials.get(i) else {
            continue;
        };
        let m = &s.constants;
        let name = if s.name.is_empty() {
            format!("{}'s material", shown_by.get(&i).copied().unwrap_or("an object"))
        } else {
            s.name.clone()
        };
        for map in &s.maps {
            if textures::slot_code(map.slot).is_none() {
                add(MATERIAL, &name, format!("a {:?} map", map.slot));
            }
            if let Err(e) = textures::channel_of(scene, map.texture, 0) {
                add(MATERIAL, &name, e);
            } else if textures::stack_need(scene, map.texture) > textures::STACK {
                add(MATERIAL, &name, "a texture nested too deep".into());
            }
        }
        if let Some(b) = s.bump {
            if b.world {
                add(MATERIAL, &name, "a normal from a MaterialX graph".into());
            } else if let Err(e) = textures::channel_of(scene, b.texture, 0) {
                add(MATERIAL, &name, format!("bump: {e}"));
            } else if textures::stack_need(scene, b.texture) > textures::STACK {
                add(MATERIAL, &name, "a bump texture nested too deep".into());
            }
        }
        if s.matte.is_some() {
            add(MATERIAL, &name, "matte".into());
        }
        if s.medium.is_some_and(|m| m.scattering.max_element() > 0.0) {
            add(MATERIAL, &name, "fog that scatters".into());
        }
        if !s.is_plain() {
            add(MATERIAL, &name, "a blend, two-sided or override material".into());
        }
        if m.abbe > 0.0 && (m.refraction.max_element() > 0.0 || s.maps.iter().any(|m| m.slot == boa_ray_scene::MapSlot::Refraction)) {
            add(MATERIAL, &name, "dispersion".into());
        }
        if m.translucency.max_element() > 0.0 {
            add(MATERIAL, &name, "translucency".into());
        }
        if m.reflection_model != boa_ray_shade::ReflectionModel::Ggx {
            add(MATERIAL, &name, "a reflection model other than GGX".into());
        }
    }
    // A mesh's textures read one UV channel, and the mesh has it
    for inst in &scene.instances {
        let Some(mesh) = scene.meshes.get(inst.mesh) else {
            continue;
        };
        let bumped = std::iter::once(&inst.material)
            .chain(&inst.slot_materials)
            .any(|&m| scene.materials.get(m).is_some_and(|s| s.bump.is_some()));
        match mesh_channel(scene, inst) {
            // The CPU's bump takes its frame from the mesh's first UV channel; the GPU keeps one channel a mesh
            Ok(Some(ch)) if bumped && mesh.uv_channels.first().is_some_and(|c| c.id != ch) => {
                add(OBJECT, &inst.name, format!("textures and bump on UV channel {ch}, not the mesh's first"));
            }
            Err(e) => add(OBJECT, &inst.name, e),
            _ => {}
        }
    }
    for l in &scene.point_lights {
        if matches!(l.kind, boa_ray_scene::PointKind::Ies { .. }) {
            add(LIGHT, &l.name, "an IES light".into());
        }
    }
    for l in &scene.lights {
        if let Some(t) = l.texture {
            if let Err(e) = textures::channel_of(scene, t, 0) {
                add(LIGHT, &l.name, e);
            } else if !textures::light_texture_ok(scene, t, 0) {
                add(LIGHT, &l.name, "a light texture with dirt, edges, multi/sub or triplanar".into());
            } else if textures::stack_need(scene, t) > textures::STACK {
                add(LIGHT, &l.name, "a light texture nested too deep".into());
            }
        }
    }
    if let Some(d) = &scene.dome
        && (d.background.is_some() || d.reflection.is_some())
    {
        add(None, "", "an environment's own background or reflection map".into());
    }
    let c = &scene.camera;
    if c.ortho_width.is_some() || c.tilt != glam::Vec2::ZERO || c.end.is_some() {
        add(None, "", "an orthographic, tilted or moving camera".into());
    }
    if c.lens.is_some_and(|l| l.blades >= 3) {
        add(None, "", "a bladed aperture".into());
    }
    if scene.motion_blur {
        add(None, "", "motion blur".into());
    }
    if scene.sample_clamp.is_some() {
        add(None, "", "sub-pixel clamping".into());
    }
    out
}

/// The one UV channel the textures on an instance's materials read, if any.
fn mesh_channel(scene: &Scene, inst: &boa_ray_scene::Instance) -> Result<Option<u32>, String> {
    let mut found = None;
    for &m in std::iter::once(&inst.material).chain(&inst.slot_materials) {
        let Some(s) = scene.materials.get(m) else {
            continue;
        };
        let bump = s.bump.filter(|b| !b.world).map(|b| b.texture);
        for t in s.maps.iter().map(|m| m.texture).chain(bump) {
            if let Some(ch) = textures::channel_of(scene, t, 0)? {
                if found.is_some_and(|f| f != ch) {
                    return Err("textures on two UV channels".into());
                }
                found = Some(ch);
            }
        }
    }
    Ok(found)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    width: u32,
    height: u32,
    seed: u32,
    max_depth: u32,
    light_count: u32,
    has_dome: u32,
    flags: u32,
    _pad0: u32,
    origin: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    lens: [f32; 4],
    misc: [f32; 4],
    dome_color: [f32; 4],
    dome_x: [f32; 4],
    dome_y: [f32; 4],
    dome_z: [f32; 4],
    dome_ix: [f32; 4],
    dome_iy: [f32; 4],
    dome_iz: [f32; 4],
    dome_flags: [u32; 4],
    // Where the data buffer's parts start, in 16-byte units: maps, ops, params, image headers
    data: [u32; 4],
    // The point lights in the data buffer: where they start, how many
    points: [u32; 4],
    // The dome's image in the texel buffer, in u32s: its pixels (4 f32 each), its row and pixel sampling tables,
    // and its width | height << 16 (0 without an image)
    dome_image: [u32; 4],
    // The emissive triangles in the data buffer: where they start, how many, their total power (f32 bits)
    emitters: [u32; 4],
    // The placements' records in the data buffer (eight vec4 each: to the world, to the object, their mesh's tree and
    // materials, which placement): where they start, how many
    objects: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTri {
    v0: [f32; 4],
    e1: [f32; 4],
    e2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTriInfo {
    material: u32,
    flags: u32,
    _a: u32,
    _b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuNormals {
    n: [[f32; 4]; 4],
    /// The corners' UVW on the channel the triangle's textures read.
    uv: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMaterial {
    base: [f32; 4],
    specular: [f32; 4],
    params: [f32; 4],
    emission: [f32; 4],
    opacity: [f32; 4],
    multiple: [f32; 4],
    // reflect depth, refract depth, refraction flags (REFR_*), 1 when anisotropy follows the object's axis
    depths: [u32; 4],
    // first map, maps
    maps: [u32; 4],
    // rgb refraction, refraction roughness
    refraction: [f32; 4],
    // rgb absorption of the medium inside, refraction ior
    medium: [f32; 4],
    // rgb exit colour past the refract depth, anisotropy's rotation (turns)
    exit: [f32; 4],
    // rgb coat colour, coat amount
    coat: [f32; 4],
    // coat roughness, coat ior, coat darkening, sheen weight
    coat2: [f32; 4],
    // rgb sheen colour, sheen roughness
    sheen: [f32; 4],
    // thin film thickness (nm), its ior, its weight; anisotropy
    film: [f32; 4],
    // alpha contribution, unused
    extra: [f32; 4],
}

// Refraction flags (GpuMaterial::depths[2])
const REFR_THIN: u32 = 1;
const REFR_BACK: u32 = 2;
const REFR_SHADOWS: u32 = 4;
const REFR_MEDIUM: u32 = 8;
const REFR_EXIT: u32 = 16;
const REFR_ALPHA: u32 = 32;
const REFR_AFFECTS: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuRect {
    corner: [f32; 4],
    u: [f32; 4],
    v: [f32; 4],
    normal: [f32; 4],
    radiance: [f32; 4],
    flags: [u32; 4],
    // A directional light's exponent and strength; 1 / the bounding rectangle's area
    spread: [f32; 4],
    // A disc (bit 0) | its importance map's size << 8; its texture's program (first op, ops); the map's first word
    shape: [u32; 4],
}

const VIS_CAMERA: u32 = 1;
const VIS_SECONDARY: u32 = 2;
const CASTS_SHADOWS: u32 = 4;
const EMISSION_GI: u32 = 8;
const EMISSION_TWO_SIDED: u32 = 16;
const PASSES_SHADOWS: u32 = 32;
const IS_LIGHT: u32 = 64;
const LIGHT_NO_DIFFUSE: u32 = 128;
const LIGHT_NO_SPECULAR: u32 = 256;
const NO_UV: u32 = 512;
const TRI_MIRRORED: u32 = 1024;

/// More emissive triangles than this and none is sampled, bounces finding them (boa-ray-cpu's `MAX_EMITTERS`).
const MAX_EMITTERS: usize = 4_000_000;

/// What a material's emission weighs per unit of area as a light (boa-ray-cpu's `emission_weight`): 0 where it isn't
/// sampled (no GI from it), 1 for a textured one.
fn emitter_weight(s: &boa_ray_scene::SurfaceMaterial) -> f32 {
    if !s.emission_gi || !s.is_plain() {
        0.0
    } else if s.maps.iter().any(|m| m.slot == boa_ray_scene::MapSlot::Emission) {
        1.0
    } else {
        boa_ray_shade::luminance(s.constants.emission)
    }
}

// The kernel's FEATURES bits: what the scene uses, so the pipeline is compiled without the rest
const F_POINTS: u32 = 1;
const F_DOME_IMAGE: u32 = 2;
const F_MAPS: u32 = 4;
const F_BUMP: u32 = 8;
const F_OPACITY: u32 = 16;
const F_PASSING: u32 = 32;
const F_REFRACTION: u32 = 64;
const F_MEDIA: u32 = 128;
const F_COAT: u32 = 256;
const F_SHEEN: u32 = 512;
const F_FILM: u32 = 1024;
const F_ANISO: u32 = 2048;
const F_EMITTERS: u32 = 4096;
const F_EMISSION_MAPS: u32 = 8192;
const F_LIGHTS: u32 = 16384;
const F_PROCEDURAL: u32 = 32768;
const F_OBJECT_SPACE: u32 = 65536;
const F_DIRT: u32 = 131072;
const F_TRIPLANAR: u32 = 262144;
const F_LIGHT_TEXTURES: u32 = 524288;
const F_ALPHA: u32 = 1048576;
const F_INSTANCES: u32 = 2097152;

/// What of the kernel a scene needs (`FEATURES` in kernel.wgsl). Code for a feature costs every ray registers
/// whether the scene uses it or not, so the pipeline leaves out what it doesn't.
fn features(scene: &Scene, up: &Upload) -> u32 {
    let mut f = up.texture_features;
    let mut add = |on: bool, bit: u32| {
        if on {
            f |= bit;
        }
    };
    add(!scene.point_lights.is_empty(), F_POINTS);
    add(up.dome_image[3] != 0, F_DOME_IMAGE);
    add(scene.materials.iter().any(|s| s.passes_shadows()), F_PASSING);
    add(up.emitters[1] > 0, F_EMITTERS);
    for s in &scene.materials {
        let m = &s.constants;
        let mapped = |slots: &[boa_ray_scene::MapSlot]| s.maps.iter().any(|map| slots.contains(&map.slot));
        use boa_ray_scene::MapSlot as S;
        add(!s.maps.is_empty(), F_MAPS);
        add(s.bump.is_some(), F_BUMP);
        add(m.opacity != Vec3::ONE || mapped(&[S::Opacity, S::OpacityColor]), F_OPACITY);
        add(m.refraction.max_element() > 0.0 || mapped(&[S::Refraction]), F_REFRACTION);
        add(s.medium.is_some(), F_MEDIA);
        add(m.coat_amount > 0.0 || mapped(&[S::CoatAmount]), F_COAT);
        add(m.sheen_color.max_element() > 0.0 || mapped(&[S::SheenColor]), F_SHEEN);
        add(m.thin_film_thickness > 0.0 || mapped(&[S::ThinFilmThickness]), F_FILM);
        add(m.anisotropy != 0.0 || mapped(&[S::Anisotropy]), F_ANISO);
        add(emitter_weight(s) > 0.0 && mapped(&[S::Emission]), F_EMISSION_MAPS);
        add(s.light.is_some(), F_LIGHTS);
        add(s.alpha_contribution != 1.0 || s.refraction_in_alpha, F_ALPHA);
    }
    f
}

fn v4(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}

/// The scene as the kernel reads it: compressed wide BVHs (obvhs), one over the placements, one per mesh placed more
/// than once and one for the meshes placed once (in world space); their triangles, materials and lights.
struct Upload {
    nodes: Vec<u8>,
    tris: Vec<GpuTri>,
    info: Vec<GpuTriInfo>,
    normals: Vec<GpuNormals>,
    materials: Vec<GpuMaterial>,
    lights: Vec<GpuRect>,
    /// The energy table, then the texture programs and image headers (see `FrameUniform::data`).
    data: Vec<[u32; 4]>,
    data_at: [u32; 4],
    points_at: [u32; 4],
    dome_image: [u32; 4],
    emitters: [u32; 4],
    objects: [u32; 4],
    /// The texture programs' FEATURES bits (procedural nodes, object space, dirt).
    texture_features: u32,
    // The walk stack its trees could need (`STACK`)
    stack_need: u32,
    texels: Vec<[u32; 2]>,
}

/// What every ray needs to know of a material (it was per triangle before placements shared their meshes): who sees it,
/// whether it casts and passes shadows, how it emits, whether it is a light's geometry.
fn surface_flags(s: &boa_ray_scene::SurfaceMaterial) -> u32 {
    (s.visibility.camera as u32 * VIS_CAMERA)
        | (s.visibility.secondary as u32 * VIS_SECONDARY)
        | (s.visibility.casts_shadows as u32 * CASTS_SHADOWS)
        | (s.emission_gi as u32 * EMISSION_GI)
        | (s.emission_two_sided as u32 * EMISSION_TWO_SIDED)
        | (s.passes_shadows() as u32 * PASSES_SHADOWS)
        | s.light.map_or(0, |l| {
            IS_LIGHT | (!l.affects_diffuse as u32 * LIGHT_NO_DIFFUSE) | (!l.affects_specular as u32 * LIGHT_NO_SPECULAR)
        })
}

/// What the kernel needs to know of a material's refraction beyond its values.
fn refraction_flags(s: &boa_ray_scene::SurfaceMaterial) -> u32 {
    let m = &s.constants;
    let refracts = m.refraction.max_element() > 0.0
        || s.maps.iter().any(|m| m.slot == boa_ray_scene::MapSlot::Refraction);
    let mut f = 0;
    if m.thin_walled {
        f |= REFR_THIN;
    }
    if m.reflect_on_back {
        f |= REFR_BACK;
    }
    // Shadow rays pass it, tinted (boa-ray-scene's `passes_shadows`)
    if s.affects_shadows && refracts {
        f |= REFR_SHADOWS;
    }
    if s.medium.is_some() {
        f |= REFR_MEDIUM;
    }
    if s.refract_exit.is_some() {
        f |= REFR_EXIT;
    }
    if s.refraction_in_alpha {
        f |= REFR_ALPHA;
    }
    if s.affects_shadows {
        f |= REFR_AFFECTS;
    }
    f
}

/// A compressed wide BVH over primitives, obvhs's medium build step by step: its helper reads the clock, which panics in
/// the browser.
fn cwbvh<T: obvhs::Boundable>(prims: &[T]) -> obvhs::cwbvh::CwBvh {
    let params = BvhBuildParams::medium_build();
    let mut bvh2 = PlocBuilder::with_capacity(prims.len()).build(
        params.ploc_search_distance,
        prims,
        (0..prims.len() as u32).collect(),
        params.sort_precision,
        params.search_depth_threshold,
    );
    ReinsertionOptimizer::default().run(&mut bvh2, params.reinsertion_batch_ratio, None);
    bvh2_to_cwbvh(&bvh2, params.max_prims_per_leaf.clamp(1, 3), true, false)
}

/// The kernel's walk stack (`STACK` in kernel.wgsl): past it a walk would drop what it had left to visit, so a scene
/// whose trees could need more is refused.
const STACK: u32 = 48;

/// How deep a compressed wide BVH goes from node 0: a walk keeps at most one stack entry a level, and one more for a
/// leaf's triangles.
fn tree_depth(nodes: &[obvhs::cwbvh::node::CwBvhNode]) -> u32 {
    fn at(nodes: &[obvhs::cwbvh::node::CwBvhNode], i: usize) -> u32 {
        let n = &nodes[i];
        1 + (0..n.imask.count_ones() as usize)
            .map(|c| at(nodes, n.child_base_idx as usize + c))
            .max()
            .unwrap_or(0)
    }
    if nodes.is_empty() { 0 } else { at(nodes, 0) }
}

/// The placements the GPU draws, each with its mesh tree's key: its mesh and the UV channel its textures read (each
/// key's triangles are built once, in its own tree or, placed once, in the flat tree).
fn placement_keys(scene: &Scene) -> Vec<(usize, (usize, Option<u32>))> {
    scene
        .instances
        .iter()
        .enumerate()
        .filter(|(_, inst)| {
            scene.meshes.get(inst.mesh).is_some()
                && glam::Mat3::from(inst.transform.matrix3).determinant().abs() >= 1e-30
        })
        .map(|(p, inst)| (p, (inst.mesh, mesh_channel(scene, inst).ok().flatten())))
        .collect()
}

/// The words of a placement record (eight vec4, the kernel's `placement`).
const PLACEMENT_WORDS: usize = 8;

/// Where a placement's material table says "none": its own material.
const NO_SLOT: u32 = u32::MAX;

/// A placement record's table length word for the flat tree (the kernel's `FLAT`).
const FLAT_RECORD: u32 = 0x4000_0000;

/// `placed`'s placement for the flat tree: the meshes placed once, in world space.
const FLAT: usize = usize::MAX;

// One tree per mesh (and the UV channel its textures read), in the mesh's own space, and one over the placements:
// every placement's triangles in world space took a bench of 20,000 copies of one knot to 41 million triangles
struct Blas {
    // Its root node, its depth, its bounds in its own space
    root: u32,
    depth: u32,
    bounds: obvhs::aabb::Aabb,
    // The kernel's triangle index of each of its source triangles (first leaf holding it), for the emitters
    first: Vec<u32>,
    // Each source triangle's area in object space is no use (placements scale): its corners, for the emitters
    source: Vec<[Vec3; 3]>,
    // Each source triangle's material slot
    slots: Vec<u32>,
    // The flat tree's: each source triangle's placement (its corners already in world space, its slot its material)
    owner: Option<Vec<usize>>,
}

/// A tree over triangles appended to the kernel's arrays, in the tree's own order (a split triangle appears once per leaf).
fn push_tree(
    prims: &[Triangle],
    extra: &[(GpuTriInfo, GpuNormals, usize)],
    owner: Option<Vec<usize>>,
    blas_nodes: &mut Vec<obvhs::cwbvh::node::CwBvhNode>,
    tris: &mut Vec<GpuTri>,
    info: &mut Vec<GpuTriInfo>,
    normals: &mut Vec<GpuNormals>,
) -> Blas {
    let bvh = cwbvh(prims);
    let depth = tree_depth(&bvh.nodes);
    let (node_at, tri_at) = (blas_nodes.len() as u32, tris.len() as u32);
    for mut n in bvh.nodes.iter().copied() {
        n.child_base_idx += node_at;
        n.primitive_base_idx += tri_at;
        blas_nodes.push(n);
    }
    let mut first = vec![u32::MAX; prims.len()];
    for (at, &i) in bvh.primitive_indices.iter().enumerate() {
        let t = &prims[i as usize];
        let (a, b, c): (Vec3, Vec3, Vec3) = (t.v0.into(), t.v1.into(), t.v2.into());
        tris.push(GpuTri {
            v0: v4(a, 0.0),
            e1: v4(b - a, 0.0),
            e2: v4(c - a, 0.0),
        });
        info.push(extra[i as usize].0);
        normals.push(extra[i as usize].1);
        if first[i as usize] == u32::MAX {
            first[i as usize] = tri_at + at as u32;
        }
    }
    let mut bounds = obvhs::aabb::Aabb::empty();
    for t in prims {
        bounds.extend(t.v0).extend(t.v1).extend(t.v2);
    }
    Blas {
        root: node_at,
        depth,
        bounds,
        source: prims.iter().map(|t| [t.v0.into(), t.v1.into(), t.v2.into()]).collect(),
        slots: extra.iter().map(|e| e.0.material).collect(),
        first,
        owner,
    }
}

fn upload(scene: &Scene) -> Upload {
    // A placement's material for a slot of its mesh (boa-ray-scene's own rule: the slot's, else the placement's)
    let material_of = |p: usize, slot: u32| -> usize {
        let inst = &scene.instances[p];
        (slot != NO_SLOT)
            .then(|| inst.slot_materials.get(slot as usize).copied())
            .flatten()
            .unwrap_or(inst.material)
    };
    let mut blas_of: std::collections::HashMap<(usize, Option<u32>), usize> = std::collections::HashMap::new();
    let mut blases: Vec<Blas> = Vec::new();
    let mut blas_nodes: Vec<obvhs::cwbvh::node::CwBvhNode> = Vec::new();
    let mut tris = Vec::new();
    let mut info = Vec::new();
    let mut normals = Vec::new();
    // A mesh's triangles in its own space, each kept one's corners, record and normals, and its index in the mesh
    let mesh_tris = |mesh: &boa_ray_scene::Mesh, wanted: Option<u32>| {
        let uv_channel = wanted.and_then(|ch| mesh.uv_channels.iter().find(|c| c.id == ch));
        let mut prims: Vec<Triangle> = Vec::new();
        let mut extra: Vec<(GpuTriInfo, GpuNormals, usize)> = Vec::new();
        for (k, t) in mesh.triangles.iter().enumerate() {
            let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
            let ng = (b - a).cross(c - a).normalize_or_zero();
            if ng == Vec3::ZERO {
                continue;
            }
            // A corner's normal in the mesh's space, w 1; w 0 where it has none (the geometric one stands in)
            let corner = |j: usize| match mesh
                .normal_indices
                .get(k)
                .and_then(|idx| mesh.normals.get(idx[j] as usize))
                .filter(|n| **n != Vec3::ZERO)
            {
                Some(n) => v4(*n, 1.0),
                None => [0.0; 4],
            };
            prims.push(Triangle {
                v0: a.into(),
                v1: b.into(),
                v2: c.into(),
            });
            extra.push((
                GpuTriInfo {
                    // The material slot: the placement's table turns it into a material
                    material: mesh.face_slots.get(k).copied().unwrap_or(NO_SLOT),
                    // Its textures' channel missing here: they read 0, as on the CPU
                    flags: (wanted.is_some() && uv_channel.and_then(|c| c.indices.get(k)).is_none()) as u32
                        * NO_UV,
                    // The edges a polygon hides, opposite each corner (boa-ray-cpu's `edge_hidden`), and its
                    // material ID
                    _a: (!mesh.edge_visible(k, 1) as u32)
                        | ((!mesh.edge_visible(k, 2) as u32) << 1)
                        | ((!mesh.edge_visible(k, 0) as u32) << 2)
                        | (mesh.face_slots.get(k).copied().unwrap_or(0) << 3),
                    _b: 0,
                },
                GpuNormals {
                    n: [corner(0), corner(1), corner(2), v4(ng, 0.0)],
                    uv: match uv_channel.and_then(|c| c.indices.get(k).map(|idx| (c, idx))) {
                        Some((c, idx)) => idx.map(|i| v4(c.uvw.get(i as usize).copied().unwrap_or(Vec3::ZERO), 0.0)),
                        None => [[0.0; 4]; 3],
                    },
                },
                k,
            ));
        }
        (prims, extra)
    };
    // The placements kept, each with its tree's key; a key placed once goes into the flat tree
    let kept = placement_keys(scene);
    let mut uses: std::collections::HashMap<(usize, Option<u32>), usize> = std::collections::HashMap::new();
    for (_, key) in &kept {
        *uses.entry(*key).or_default() += 1;
    }
    let mut placed: Vec<(usize, usize)> = Vec::new();
    let (mut flat_prims, mut flat_extra, mut flat_owner) = (Vec::new(), Vec::new(), Vec::new());
    for &(p, key) in &kept {
        let inst = &scene.instances[p];
        let mesh = &scene.meshes[inst.mesh];
        if uses[&key] == 1 {
            // In world space: positions placed, corner normals through the normal matrix (the kernel normalises)
            let (prims, extra) = mesh_tris(mesh, key.1);
            let t = inst.transform;
            let nm = glam::Mat3::from(t.matrix3).inverse().transpose();
            let mirrored = glam::Mat3::from(t.matrix3).determinant() < 0.0;
            for (tri, (mut ti, mut n, k)) in prims.into_iter().zip(extra) {
                let [a, b, c] = [tri.v0, tri.v1, tri.v2].map(|v| t.transform_point3(Vec3::from(v)));
                // Its material resolved here (one placement), its mirroring its own, its placement for the rest
                let m = material_of(p, ti.material);
                ti.material = m as u32;
                ti.flags |= (mirrored as u32 * TRI_MIRRORED) | surface_flags(&scene.materials[m]);
                ti._b = p as u32;
                for j in 0..3 {
                    if n.n[j][3] > 0.5 {
                        n.n[j] = v4(nm * Vec3::new(n.n[j][0], n.n[j][1], n.n[j][2]), 1.0);
                    }
                }
                // The geometric normal in the world, turned as the CPU turns a mirrored placement's (the kernel's
                // `world_ng`)
                let ng = (b - a).cross(c - a).normalize_or_zero();
                n.n[3] = v4(if mirrored { -ng } else { ng }, 0.0);
                flat_prims.push(Triangle {
                    v0: a.into(),
                    v1: b.into(),
                    v2: c.into(),
                });
                flat_extra.push((ti, n, k));
                flat_owner.push(p);
            }
            continue;
        }
        let b = match blas_of.get(&key) {
            Some(&b) => b,
            None => {
                let (prims, extra) = mesh_tris(mesh, key.1);
                if prims.is_empty() {
                    continue;
                }
                blases.push(push_tree(&prims, &extra, None, &mut blas_nodes, &mut tris, &mut info, &mut normals));
                blas_of.insert(key, blases.len() - 1);
                blases.len() - 1
            }
        };
        placed.push((p, b));
    }
    let mut flat_range = 0..0;
    if !flat_prims.is_empty() {
        let at = info.len();
        blases.push(push_tree(
            &flat_prims,
            &flat_extra,
            Some(flat_owner),
            &mut blas_nodes,
            &mut tris,
            &mut info,
            &mut normals,
        ));
        flat_range = at..info.len();
        placed.push((FLAT, blases.len() - 1));
    }
    // The placements' tree, its nodes first: the kernel starts at node 0
    let boxes: Vec<obvhs::aabb::Aabb> = placed
        .iter()
        .map(|&(p, b)| {
            let (lo, hi) = (blases[b].bounds.min, blases[b].bounds.max);
            if p == FLAT {
                return blases[b].bounds;
            }
            let t = &scene.instances[p].transform;
            let mut world = obvhs::aabb::Aabb::empty();
            for k in 0..8 {
                let corner = Vec3::new(
                    if k & 1 == 0 { lo.x } else { hi.x },
                    if k & 2 == 0 { lo.y } else { hi.y },
                    if k & 4 == 0 { lo.z } else { hi.z },
                );
                world.extend(t.transform_point3(corner).into());
            }
            world
        })
        .collect();
    let (top_nodes, top_order) = if boxes.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let top = cwbvh(&boxes);
        (top.nodes, top.primitive_indices)
    };
    let top_len = top_nodes.len() as u32;
    // The deepest walk: through the placements' tree, three entries at its leaf (what's left there and the mark back
    // to the world), then the deepest mesh tree, and one for a leaf's triangles
    let deepest = blases.iter().map(|b| b.depth).max().unwrap_or(0);
    let stack_need = if placed.len() == 1 && placed[0].0 == FLAT {
        deepest + 1
    } else {
        tree_depth(&top_nodes) + 3 + deepest + 1
    };
    let mut nodes = top_nodes;
    for mut n in blas_nodes {
        n.child_base_idx += top_len;
        nodes.push(n);
    }
    // The placement records: the top tree's leaves in its order (a leaf's primitive is its record), then the
    // placements in the flat tree, which only their triangles name
    let mut records: Vec<[u32; 4]> = Vec::with_capacity((top_order.len() + 1) * PLACEMENT_WORDS);
    let mut tables: Vec<u32> = Vec::new();
    let mut table_of: std::collections::HashMap<Vec<u32>, u32> = std::collections::HashMap::new();
    let mut record_of = vec![u32::MAX; placed.len()];
    let rows = |a: glam::Affine3A| {
        let (m, t) = (a.matrix3, a.translation);
        (0..3).map(move |r| [m.x_axis[r], m.y_axis[r], m.z_axis[r], t[r]].map(f32::to_bits))
    };
    let mut push_record = |records: &mut Vec<[u32; 4]>, p: usize, root: u32| {
        let inst = &scene.instances[p];
        let to_world = inst.transform;
        records.extend(rows(to_world));
        records.extend(rows(to_world.inverse()));
        // The material table: slot k's material (the placement's own past the table), shared by placements alike
        let table: Vec<u32> = inst.slot_materials.iter().map(|&m| m as u32).collect();
        let next = tables.len() as u32;
        let at = *table_of.entry(table.clone()).or_insert_with(|| {
            tables.extend(&table);
            next
        });
        let mirrored = glam::Mat3::from(to_world.matrix3).determinant() < 0.0;
        records.push([root, inst.material as u32, at, table.len() as u32 | ((mirrored as u32) << 31)]);
        records.push([p as u32, 0, 0, 0]);
    };
    for (r, &i) in top_order.iter().enumerate() {
        let (p, b) = placed[i as usize];
        if record_of[i as usize] == u32::MAX {
            record_of[i as usize] = r as u32;
        }
        if p == FLAT {
            records.extend(rows(glam::Affine3A::IDENTITY));
            records.extend(rows(glam::Affine3A::IDENTITY));
            records.push([top_len + blases[b].root, 0, 0, FLAT_RECORD]);
            records.push([u32::MAX, 0, 0, 0]);
        } else {
            push_record(&mut records, p, top_len + blases[b].root);
        }
    }
    // The flat tree's triangles name their own placement's record
    let mut flat_record: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for k in flat_range {
        let p = info[k]._b;
        let r = *flat_record.entry(p).or_insert_with(|| {
            let r = (records.len() / PLACEMENT_WORDS) as u32;
            push_record(&mut records, p as usize, 0);
            r
        });
        info[k]._b = r;
    }
    let programs = Programs::build(scene);
    let materials = scene
        .materials
        .iter()
        .zip(&programs.material_maps)
        .map(|(s, maps)| {
            let mut m = s.constants;
            m.backside = false;
            m.prepare();
            let multiple = m.metal_multiple.unwrap_or(Vec3::ZERO);
            GpuMaterial {
                base: v4(m.base_color, m.diffuse_roughness),
                specular: v4(m.specular_color, m.specular_roughness),
                params: [
                    m.specular_ior,
                    m.metalness,
                    m.specular_weight,
                    (m.layering == boa_ray_shade::Layering::OpenPbr) as u32 as f32,
                ],
                emission: v4(m.emission, m.energy_compensation as u32 as f32),
                opacity: v4(m.opacity, emitter_weight(s)),
                multiple: v4(multiple, 0.0),
                depths: [
                    s.reflect_depth,
                    s.refract_depth,
                    refraction_flags(s),
                    s.anisotropy.map_or(0, |a| (a.axis as u32).min(2) + 1),
                ],
                maps: [maps[0], maps[1], surface_flags(s), 0],
                refraction: v4(m.refraction, m.refraction_roughness),
                medium: v4(
                    s.medium.map_or(Vec3::ZERO, |md| md.absorption),
                    m.refraction_ior,
                ),
                exit: v4(
                    s.refract_exit.unwrap_or(Vec3::ZERO),
                    s.anisotropy.map_or(0.0, |a| a.rotation),
                ),
                coat: v4(m.coat_color, m.coat_amount),
                coat2: [m.coat_roughness, m.coat_ior, m.coat_darkening, m.sheen_weight],
                sheen: v4(m.sheen_color, m.sheen_roughness),
                film: [
                    m.thin_film_thickness,
                    m.thin_film_ior,
                    m.thin_film_weight,
                    m.anisotropy,
                ],
                extra: [s.alpha_contribution, 0.0, 0.0, 0.0],
            }
        })
        .collect();
    let mut lights: Vec<GpuRect> = scene
        .lights
        .iter()
        .zip(&programs.lights)
        .map(|(l, program)| GpuRect {
            corner: v4(l.corner, 0.0),
            u: v4(l.u, 0.0),
            v: v4(l.v, 0.0),
            normal: v4(l.normal, 1.0 / l.area().max(1e-20)),
            radiance: v4(l.radiance, 0.0),
            flags: [
                l.two_sided as u32,
                l.visible_to_camera as u32,
                l.affects_diffuse as u32,
                l.affects_specular as u32,
            ],
            spread: [
                l.directional.map_or(0.0, |d| d.exponent),
                l.directional.map_or(0.0, |d| d.strength),
                0.0,
                1.0 / l.u.cross(l.v).length().max(1e-20),
            ],
            shape: [l.disc as u32, program[0], program[1], 0],
        })
        .collect();
    // The data buffer: the energy table, then the maps, their ops and params, and the image headers
    let (mut texels, headers) = programs.texels(scene);
    // The dome's image after the bitmaps' texels, in full f32 (an HDRI's sun passes half's range), with the CPU's
    // sampling tables (`Dome::tables`)
    let mut dome_image = [0u32; 4];
    if let Some(d) = &scene.dome
        && let Some(img) = d.image.and_then(|i| scene.images.get(i))
        && !d.pixel_cdf.is_empty()
    {
        let mut words: Vec<u32> = Vec::new();
        let base = (texels.len() * 2) as u32;
        words.extend(img.pixels.iter().flat_map(|p| p.map(f32::to_bits)));
        let rows_at = base + words.len() as u32;
        words.extend(d.row_cdf.iter().map(|v| v.to_bits()));
        let cdf_at = base + words.len() as u32;
        words.extend(d.pixel_cdf.iter().map(|v| v.to_bits()));
        if words.len() % 2 == 1 {
            words.push(0);
        }
        texels.extend(words.as_chunks::<2>().0.iter().copied());
        dome_image = [base, rows_at, cdf_at, img.width | (img.height << 16)];
    }
    let mut data: Vec<[u32; 4]> = boa_ray_shade::albedo::TABLE
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<f32>>()
        .chunks(4)
        .map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits()])
        .collect();
    // The sheen's albedo table and its averages after it (the kernel's SHEEN_TABLE)
    debug_assert_eq!(data.len() * 4, 1024);
    let sheen: Vec<f32> = boa_ray_shade::sheen::ALBEDO
        .iter()
        .chain(&boa_ray_shade::sheen::ONE_MINUS_AVERAGE)
        .copied()
        .collect();
    data.extend(sheen.chunks(4).map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits()]));
    let maps_at = data.len() as u32;
    data.extend(&programs.maps);
    let ops_at = data.len() as u32;
    data.extend(&programs.ops);
    let params_at = data.len() as u32;
    data.extend(programs.params.iter().map(|p| p.map(f32::to_bits)));
    let images_at = data.len() as u32;
    data.extend(&headers);
    // The emissive triangles, chosen by power for one light sample a hit (boa-ray-cpu's `Emitters`): each its
    // placement's record, the triangle in the kernel's arrays and the running total of emission × area
    let mut emitters = [0u32; 4];
    let weights: Vec<f32> = scene.materials.iter().map(emitter_weight).collect();
    // Source triangle k's material: the flat tree's own, else its slot's through the placement
    let material_at = |bl: &Blas, p: usize, k: usize| -> usize {
        if bl.owner.is_some() { bl.slots[k] as usize } else { material_of(p, bl.slots[k]) }
    };
    let count: usize = placed
        .iter()
        .map(|&(p, b)| {
            let bl = &blases[b];
            (0..bl.slots.len()).filter(|&k| weights[material_at(bl, p, k)] > 0.0).count()
        })
        .sum();
    if count > 0 && count <= MAX_EMITTERS {
        let start = data.len() as u32;
        let mut total = 0.0f32;
        for (i, &(p, b)) in placed.iter().enumerate() {
            // The flat tree's corners are already in the world
            let t = if p == FLAT { glam::Affine3A::IDENTITY } else { scene.instances[p].transform };
            for k in 0..blases[b].slots.len() {
                let w = weights[material_at(&blases[b], p, k)];
                if w <= 0.0 || blases[b].first[k] == u32::MAX {
                    continue;
                }
                let [a, bb, c] = blases[b].source[k].map(|v| t.transform_point3(v));
                let area = 0.5 * (bb - a).cross(c - a).length();
                if area <= 0.0 {
                    continue;
                }
                total += w * area;
                // The placement's record, the triangle in the kernel's arrays, the running total
                data.push([record_of[i], blases[b].first[k], total.to_bits(), 0]);
            }
        }
        let n = data.len() as u32 - start;
        if n > 0 {
            emitters = [start, n, total.to_bits(), 0];
        }
    }
    // A textured light's importance map, the CPU's own (`boa_ray_cpu::light_map`): rows' table, each row's cells' table,
    // the cells' densities, as words
    for (li, light) in lights.iter_mut().enumerate() {
        if light.shape[2] == 0 {
            continue;
        }
        let Some(map) = boa_ray_cpu::light_map(scene, li).filter(|m| m.width == m.height) else {
            continue;
        };
        let words: Vec<u32> = map
            .row_cdf
            .iter()
            .chain(&map.cell_cdf)
            .chain(&map.density)
            .map(|v| v.to_bits())
            .collect();
        light.shape[0] |= (map.width as u32) << 8;
        light.shape[3] = data.len() as u32 * 4;
        data.extend(words.chunks(4).map(|c| {
            let mut v = [0u32; 4];
            v[..c.len()].copy_from_slice(c);
            v
        }));
    }
    let light_textures = lights.iter().any(|l| l.shape[2] > 0);
    // The material tables (as words), then the placement records, each its table's first word patched in
    let tables_word = data.len() as u32 * 4;
    data.extend(tables.chunks(4).map(|c| {
        let mut v = [0u32; 4];
        v[..c.len()].copy_from_slice(c);
        v
    }));
    // No mesh placed twice: the kernel walks the flat tree alone, from its root (record 0, the top tree's one leaf)
    let single = placed.len() == 1 && placed[0].0 == FLAT;
    let objects = [
        data.len() as u32,
        (records.len() / PLACEMENT_WORDS) as u32,
        if single { top_len + blases[placed[0].1].root } else { 0 },
        0,
    ];
    for (k, mut r) in records.into_iter().enumerate() {
        if k % PLACEMENT_WORDS == 6 {
            r[2] += tables_word;
        }
        data.push(r);
    }
    let texture_features = (programs.procedural as u32 * F_PROCEDURAL)
        | (programs.object_space as u32 * F_OBJECT_SPACE)
        | (programs.dirt as u32 * F_DIRT)
        | (programs.triplanar as u32 * F_TRIPLANAR)
        | (light_textures as u32 * F_LIGHT_TEXTURES)
        | (!single as u32 * F_INSTANCES);
    // The rectangle lights, eight vec4 each (the kernel's `rect_light`): their own buffer made nine, one past what
    // WebGPU promises every adapter
    let lights_at = data.len() as u32;
    data.extend_from_slice(bytemuck::cast_slice::<GpuRect, [u32; 4]>(&lights));
    // The omni, spot and directional lights, five vec4 each (the kernel's `point_light`)
    let points_at = data.len() as u32;
    let mut points = 0u32;
    for l in &scene.point_lights {
        let f = |v: [f32; 4]| v.map(f32::to_bits);
        let (kind, at, axis, cos_inner, cos_outer, smooth) = match l.kind {
            boa_ray_scene::PointKind::Omni { position } => (0, position, Vec3::Z, 1.0, 0.0, false),
            boa_ray_scene::PointKind::Spot { position, axis, cos_inner, cos_outer, smooth } => {
                (1, position, axis, cos_inner, cos_outer, smooth)
            }
            boa_ray_scene::PointKind::Directional { direction } => (2, direction, Vec3::Z, 1.0, 0.0, false),
            boa_ray_scene::PointKind::Ies { .. } => continue,
        };
        data.push(f(v4(at, 0.0)));
        data.push(f(v4(axis, cos_inner)));
        data.push(f([cos_outer, smooth as u32 as f32, l.decay, l.meters]));
        data.push(f(v4(l.intensity, l.angular_radius)));
        data.push([kind, l.affects_diffuse as u32, l.affects_specular as u32, l.shadows as u32]);
        points += 1;
    }
    Upload {
        data,
        data_at: [maps_at, ops_at, params_at, images_at],
        points_at: [points_at, points, lights_at, 0],
        dome_image,
        emitters,
        objects,
        texture_features,
        stack_need,
        texels,
        nodes: bytemuck::cast_slice(&nodes).to_vec(),
        tris,
        info,
        normals,
        materials,
        lights,
    }
}

/// What a GPU render took.
pub struct Stats {
    pub adapter: String,
    pub build_seconds: f64,
    pub render_seconds: f64,
}

/// Wall-clock time where the platform has one: `std::time::Instant` panics in the browser.
mod clock {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn now() -> Option<std::time::Instant> {
        Some(std::time::Instant::now())
    }
    #[cfg(target_arch = "wasm32")]
    pub fn now() -> Option<()> {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn since(t: Option<std::time::Instant>) -> f64 {
        t.map_or(0.0, |t| t.elapsed().as_secs_f64())
    }
    #[cfg(target_arch = "wasm32")]
    pub fn since(_: Option<()>) -> f64 {
        0.0
    }
}

/// A one-shot channel for wgpu's buffer mapping, which reports through a callback: awaited in the browser,
/// where the callback comes from the page's event loop, and polled for natively.
/// The mapping's outcome once known, and who waits for it.
type MapState =
    std::sync::Arc<std::sync::Mutex<(Option<Result<(), String>>, Option<std::task::Waker>)>>;

struct Mapped {
    state: MapState,
}

impl std::future::Future for Mapped {
    type Output = Result<(), String>;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let mut s = self.state.lock().expect("not poisoned");
        match s.0.take() {
            Some(r) => std::task::Poll::Ready(r),
            None => {
                s.1 = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        }
    }
}

/// A scene on the GPU, ready for passes: one sample per pixel each, added to the frame's sums until
/// [`GpuRenderer::reset`] (a camera move) starts them again.
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    /// The scene's buffers in binding order (1 to 7), kept to bind again at another resolution.
    scene_buffers: Vec<wgpu::Buffer>,
    /// The frame's sums in three planes: RGBA, then albedo with the samples kept, then normal.
    accum: wgpu::Buffer,
    texels: wgpu::Buffer,
    frame: FrameUniform,
    seed: u32,
    passes: u32,
    exposure: Vec3,
    filter: boa_ray_scene::PixelFilter,
    pub adapter: String,
    pub build_seconds: f64,
}

impl GpuRenderer {
    /// The scene uploaded to the first high-performance adapter. Fails when no adapter is found or the scene
    /// is [`unsupported`].
    pub async fn new(scene: &Scene, max_depth: u32, seed: u32) -> Result<GpuRenderer, String> {
        let missing = unsupported(scene);
        if !missing.is_empty() {
            // The causes on the first line; which materials, objects and lights have them after it, one a line
            return Err(format!(
                "the GPU kernel doesn't do these yet: {}
{}",
                missing.join("; "),
                unsupported_details(scene).join("
")
            ));
        }
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("boa-ray"),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                    max_buffer_size: limits.max_buffer_size,
                    max_storage_buffers_per_shader_stage: limits
                        .max_storage_buffers_per_shader_stage
                        .max(8),
                    ..wgpu::Limits::downlevel_defaults()
                },
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no GPU device: {e}"))?;

        // Each tree's triangles once, as the upload builds them (placements share them), checked before building:
        // building past the page's memory ends the page's wasm
        let mut seen = std::collections::HashSet::new();
        let triangles: u64 = placement_keys(scene)
            .into_iter()
            .filter(|(_, key)| seen.insert(*key))
            .map(|(_, (mesh, _))| scene.meshes[mesh].triangles.len() as u64)
            .sum();
        let most = device
            .limits()
            .max_storage_buffer_binding_size
            .min(device.limits().max_buffer_size);
        if triangles * 112 > most {
            return Err(format!(
                "the scene's {} million triangles are more than the GPU binds at once ({} MB)",
                triangles / 1_000_000,
                most >> 20
            ));
        }
        // About 600 bytes a triangle while the trees are built: past a third of a 32-bit page's memory, the CPU
        const HOST_BYTES: u64 = 600;
        if cfg!(target_arch = "wasm32") && triangles * HOST_BYTES > 1_400_000_000 {
            return Err(format!(
                "the scene's {} million triangles need more memory than the page has",
                triangles / 1_000_000
            ));
        }
        let start = clock::now();
        let up = upload(scene);
        let build_seconds = clock::since(start);
        let (w, h) = (scene.width, scene.height);
        let pixels = (w * h) as usize;
        // What the device can hold, checked first: past it, creation fails with a validation error the page only
        // logs (and natively wgpu panics on)
        let limits = device.limits();
        let fits = |label: &str, bytes: u64| -> Result<(), String> {
            let most = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
            if bytes > most {
                return Err(format!(
                    "the scene's {label} ({} MB) is more than the GPU binds at once ({} MB)",
                    bytes >> 20,
                    most >> 20
                ));
            }
            Ok(())
        };
        fits("geometry", up.nodes.len().max((up.tris.len() * 48).max(up.normals.len() * 112)) as u64)?;
        fits("textures", (up.texels.len() * 8) as u64)?;
        fits("tables", (up.data.len() * 16) as u64)?;
        fits("frame", (pixels * 48) as u64)?;
        if up.stack_need > STACK {
            return Err(format!(
                "the scene's trees are too deep for the GPU's walk ({} levels with its placements', {STACK} at most)",
                up.stack_need
            ));
        }
        // Everything below is created inside error scopes: what the device refuses fails here, with its
        // message, rather than rendering black
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let storage = |label: &str, bytes: &[u8]| {
            // An empty buffer can't be bound; give it one zeroed element, as large as the largest record (a
            // material, 128 bytes): a scene without rectangle lights failed on a 64-byte placeholder
            let data: Vec<u8> = if bytes.is_empty() {
                vec![0; 256]
            } else {
                bytes.to_vec()
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &data,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let nodes = storage("nodes", &up.nodes);
        let tris = storage("tris", bytemuck::cast_slice(&up.tris));
        let info_buf = storage("tri info", bytemuck::cast_slice(&up.info));
        let normals = storage("normals", bytemuck::cast_slice(&up.normals));
        let materials = storage("materials", bytemuck::cast_slice(&up.materials));
        let data = storage("data", bytemuck::cast_slice(&up.data));
        let texels = storage("texels", bytemuck::cast_slice(&up.texels));
        let accum = frame_buffer(&device, pixels);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("boa-ray kernel"),
            source: wgpu::ShaderSource::Wgsl(include_str!("kernel.wgsl").into()),
        });
        // The compiler's own messages, with where they are, when the kernel doesn't compile
        let compiled = module.get_compilation_info().await;
        let errors: Vec<String> = compiled
            .messages
            .iter()
            .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
            .map(|m| match &m.location {
                Some(at) => format!("kernel.wgsl:{}:{}: {}", at.line_number, at.line_position, m.message),
                None => m.message.clone(),
            })
            .collect();
        if !errors.is_empty() {
            return Err(format!("boa-ray's kernel doesn't compile here: {}", errors.join("; ")));
        }
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("boa-ray"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("FEATURES", features(scene, &up) as f64)],
                ..Default::default()
            },
            cache: None,
        });
        let scene_buffers = vec![nodes, tris, info_buf, normals, materials, data];
        let bind = bind_group(&device, &pipeline, &uniform, &scene_buffers, &accum, &texels);
        // Popped innermost first
        if let Some(e) = memory.pop().await {
            return Err(format!("the GPU is out of memory for the scene: {e:?}"));
        }
        if let Some(e) = validation.pop().await {
            return Err(format!("the GPU refused boa-ray's scene or kernel: {e:?}"));
        }
        let mut renderer = GpuRenderer {
            device,
            queue,
            pipeline,
            bind,
            uniform,
            scene_buffers,
            accum,
            texels,
            frame: FrameUniform::zeroed(),
            seed,
            passes: 0,
            exposure: scene.exposure,
            filter: scene.filter,
            adapter: format!("{} ({:?})", info.name, info.backend),
            build_seconds,
        };
        renderer.frame = frame_uniform(scene, max_depth, up.lights.len() as u32);
        renderer.frame.data = up.data_at;
        renderer.frame.points = up.points_at;
        renderer.frame.emitters = up.emitters;
        renderer.frame.objects = up.objects;
        renderer.frame.dome_image = up.dome_image;
        Ok(renderer)
    }

    pub fn width(&self) -> u32 {
        self.frame.width
    }

    pub fn height(&self) -> u32 {
        self.frame.height
    }

    /// Passes added since the last reset.
    pub fn passes(&self) -> u32 {
        self.passes
    }

    /// Moves the camera (a scene's [`boa_ray_scene::Camera`]) and starts the frame again.
    pub fn set_camera(&mut self, camera: &boa_ray_scene::Camera) {
        set_camera(&mut self.frame, camera);
        self.reset();
    }

    /// Renders at another size, the frame the same (the horizontal field of view is kept), from the start. Fails,
    /// keeping the size it had, when the GPU can't hold a frame that large.
    pub fn set_resolution(&mut self, width: u32, height: u32) -> Result<(), String> {
        let (w, h) = (width.max(1), height.max(1));
        if (w, h) == (self.frame.width, self.frame.height) {
            self.reset();
            return Ok(());
        }
        let limits = self.device.limits();
        let most = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        if (w as u64) * (h as u64) * 48 > most {
            return Err(format!("a {w}x{h} frame is more than the GPU binds at once"));
        }
        self.frame.width = w;
        self.frame.height = h;
        let accum = frame_buffer(&self.device, (w * h) as usize);
        self.bind = bind_group(
            &self.device,
            &self.pipeline,
            &self.uniform,
            &self.scene_buffers,
            &accum,
            &self.texels,
        );
        self.accum = accum;
        self.passes = 0;
        Ok(())
    }

    /// Starts the frame's sums again.
    pub fn reset(&mut self) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.accum, 0, None);
        self.queue.submit([encoder.finish()]);
        self.passes = 0;
    }

    /// Queues `n` passes, one sample per pixel each, a few to a submission. Returns once they're queued;
    /// [`GpuRenderer::read`] waits for them. Each pass is one dispatch over the frame: a driver's watchdog times each,
    /// so a very heavy pass at a large resolution could still pass its limit (about 2 s on Windows).
    pub fn render(&mut self, n: u32) {
        let (w, h) = (self.frame.width, self.frame.height);
        let mut done = 0;
        while done < n {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let k = 4.min(n - done);
            for _ in 0..k {
                self.frame.seed = self.seed.wrapping_mul(0x9E37_79B9).wrapping_add(self.passes);
                let staging = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("frame staging"),
                    contents: bytemuck::bytes_of(&self.frame),
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
                encoder.copy_buffer_to_buffer(
                    &staging,
                    0,
                    &self.uniform,
                    0,
                    std::mem::size_of::<FrameUniform>() as u64,
                );
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                drop(pass);
                self.passes += 1;
            }
            self.queue.submit([encoder.finish()]);
            done += k;
        }
    }

    /// The first `size` bytes of `buffer`.
    async fn read_buffer(&self, buffer: &wgpu::Buffer, size: u64) -> Result<Vec<f32>, String> {
        self.read_buffer_at(buffer, 0, size).await
    }

    /// `size` bytes of `buffer` from `offset`.
    async fn read_buffer_at(&self, buffer: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<f32>, String> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read back"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let state: MapState = std::sync::Arc::new(std::sync::Mutex::new((None, None)));
        let sender = state.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r: Result<(), wgpu::BufferAsyncError>| {
                let mut s = sender.lock().expect("not poisoned");
                s.0 = Some(r.map_err(|e| e.to_string()));
                let waker: Option<std::task::Waker> = s.1.take();
                drop(s);
                if let Some(w) = waker {
                    w.wake();
                }
            });
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        Mapped { state }.await?;
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| e.to_string())?;
        Ok(bytemuck::cast_slice(&view).to_vec())
    }

    /// The frame so far as linear RGBA (exposure applied, straight alpha), averaged over the samples each
    /// pixel kept and through the scene's pixel filter: a third of what [`GpuRenderer::read`] moves.
    pub async fn read_rgba(&self) -> Result<Vec<[f32; 4]>, String> {
        let plane = (self.frame.width * self.frame.height) as u64 * 16;
        let sums = self.read_buffer(&self.accum, plane).await?;
        let (w, h) = (self.frame.width as usize, self.frame.height as usize);
        let e = self.exposure;
        // The kept-sample count of each pixel is in the guides; the passes stand for it here (a dropped
        // sample is rare: a numerical failure)
        let n = self.passes.max(1) as f32;
        let mut rgba: Vec<[f32; 4]> = sums
            .as_chunks::<4>()
            .0
            .iter()
            .map(|s| [s[0] / n * e.x, s[1] / n * e.y, s[2] / n * e.z, s[3] / n])
            .collect();
        boa_ray_cpu::PixelKernel::new(self.filter).apply(w, h, &mut rgba);
        Ok(rgba)
    }

    /// The frame so far: linear RGBA (exposure applied, straight alpha, through the scene's pixel filter) and the
    /// denoiser's albedo and normal guides (unfiltered), each averaged over the samples each pixel kept.
    pub async fn read(&self) -> Result<Frame, String> {
        let (w, h) = (self.frame.width as usize, self.frame.height as usize);
        let pixels = w * h;
        let all = self.read_buffer(&self.accum, self.accum.size()).await?;
        let (sums, guide_sums) = all.split_at(pixels * 4);
        let e = self.exposure;
        let mut rgba = Vec::with_capacity(pixels);
        let mut albedo = Vec::with_capacity(pixels);
        let mut normal = Vec::with_capacity(pixels);
        // The albedo plane holds each pixel's kept samples in its fourth float; the normal plane follows it
        let (albedo_sums, normal_sums) = guide_sums.split_at(pixels * 4);
        for p in 0..pixels {
            let n = albedo_sums[p * 4 + 3].max(1.0);
            let s = &sums[p * 4..p * 4 + 4];
            rgba.push([s[0] / n * e.x, s[1] / n * e.y, s[2] / n * e.z, s[3] / n]);
            let a = &albedo_sums[p * 4..p * 4 + 3];
            albedo.push([a[0] / n, a[1] / n, a[2] / n]);
            let m = &normal_sums[p * 4..p * 4 + 3];
            normal.push([m[0] / n, m[1] / n, m[2] / n]);
        }
        // The scene's filter over the colour; the denoiser's guides stay sharp, as the CPU keeps them
        boa_ray_cpu::PixelKernel::new(self.filter).apply(w, h, &mut rgba);
        Ok(Frame {
            rgba,
            albedo,
            normal,
        })
    }

    /// The denoiser's guides alone (albedo, normal), from their two planes: reading the whole frame for them moved and
    /// filtered the colour a second time.
    pub async fn read_guides(&self) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>), String> {
        let pixels = (self.frame.width * self.frame.height) as usize;
        let plane = (pixels * 16) as u64;
        let guides = self.read_buffer_at(&self.accum, plane, plane * 2).await?;
        let (albedo_sums, normal_sums) = guides.split_at(pixels * 4);
        let mut albedo = Vec::with_capacity(pixels);
        let mut normal = Vec::with_capacity(pixels);
        for p in 0..pixels {
            let n = albedo_sums[p * 4 + 3].max(1.0);
            let a = &albedo_sums[p * 4..p * 4 + 3];
            albedo.push([a[0] / n, a[1] / n, a[2] / n]);
            let m = &normal_sums[p * 4..p * 4 + 3];
            normal.push([m[0] / n, m[1] / n, m[2] / n]);
        }
        Ok((albedo, normal))
    }
}

/// The frame's sums: three planes of a vec4 per pixel (RGBA; albedo and samples kept; normal).
fn frame_buffer(device: &wgpu::Device, pixels: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("accum"),
        size: (pixels.max(1) * 16 * 3) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    uniform: &wgpu::Buffer,
    scene: &[wgpu::Buffer],
    accum: &wgpu::Buffer,
    texels: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: uniform.as_entire_binding(),
    }];
    for (i, b) in scene.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: i as u32 + 1,
            resource: b.as_entire_binding(),
        });
    }
    entries.push(wgpu::BindGroupEntry {
        binding: 7,
        resource: accum.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 8,
        resource: texels.as_entire_binding(),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("boa-ray"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// A frame read back from the GPU.
pub struct Frame {
    pub rgba: Vec<[f32; 4]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
}

fn set_camera(frame: &mut FrameUniform, cam: &boa_ray_scene::Camera) {
    let lens = cam
        .lens
        .map_or([0.0, 1.0], |l| [l.aperture_radius, l.focus_distance]);
    frame.origin = v4(cam.origin, 0.0);
    frame.right = v4(cam.right, 0.0);
    frame.up = v4(cam.up, 0.0);
    frame.forward = v4(cam.forward, cam.tan_half_fov);
    frame.lens = [cam.shift.x, cam.shift.y, lens[0], lens[1]];
    frame.misc[0] = cam.vignetting;
}

fn frame_uniform(scene: &Scene, max_depth: u32, light_count: u32) -> FrameUniform {
    let dome = scene.dome.as_ref();
    // The kernel reads the dome's matrices by rows: world to dome, and back (its inverse, a dome helper may be scaled)
    let to_dome = dome.map_or(glam::Mat3::IDENTITY, |d| d.to_dome);
    let rows = to_dome.transpose();
    let back = to_dome.inverse().transpose();
    let mut frame = FrameUniform {
        width: scene.width,
        height: scene.height,
        seed: 0,
        max_depth,
        light_count,
        has_dome: dome.is_some() as u32,
        // bit 0: the dome is V-Ray's environment, whose light the max ray intensity caps
        flags: dome.is_some_and(|d| d.environment) as u32,
        _pad0: 0,
        origin: [0.0; 4],
        right: [0.0; 4],
        up: [0.0; 4],
        forward: [0.0; 4],
        lens: [0.0; 4],
        misc: [0.0, scene.indirect_clamp.unwrap_or(0.0), 0.0, 0.0],
        dome_color: dome.map_or([0.0; 4], |d| v4(d.color, d.spherical as u32 as f32)),
        dome_x: v4(rows.x_axis, 0.0),
        dome_y: v4(rows.y_axis, 0.0),
        dome_z: v4(rows.z_axis, 0.0),
        dome_ix: v4(back.x_axis, 0.0),
        dome_iy: v4(back.y_axis, 0.0),
        dome_iz: v4(back.z_axis, 0.0),
        dome_flags: dome.map_or([0; 4], |d| {
            [
                d.visible_to_camera as u32,
                d.in_alpha as u32,
                d.affects_diffuse as u32,
                d.affects_specular as u32,
            ]
        }),
        data: [0; 4],
        points: [0; 4],
        dome_image: [0; 4],
        emitters: [0; 4],
        objects: [0; 4],
    };
    set_camera(&mut frame, &scene.camera);
    frame
}

/// Renders `scene` at `samples` per pixel on the GPU and waits for it, into the CPU backend's
/// [`boa_ray_cpu::Image`] (the beauty, alpha and the denoiser's guides; the other planes empty). Fails when no
/// GPU adapter is found or the scene is [`unsupported`].
#[cfg(not(target_arch = "wasm32"))]
pub fn render(
    scene: &Scene,
    samples: u32,
    max_depth: u32,
    seed: u32,
) -> Result<(boa_ray_cpu::Image, Stats), String> {
    pollster::block_on(async {
        let mut r = GpuRenderer::new(scene, max_depth, seed).await?;
        let start = clock::now();
        r.render(samples);
        let f = r.read().await?;
        let render_seconds = clock::since(start);
        let pixels = (scene.width * scene.height) as usize;
        let zero3 = vec![[0.0f32; 3]; pixels];
        let image = boa_ray_cpu::Image {
            width: scene.width,
            height: scene.height,
            rgba: f.rgba,
            light_rgb: Vec::new(),
            diffuse_filter: zero3.clone(),
            albedo: f.albedo,
            normal: f.normal,
            parts: std::array::from_fn(|_| zero3.clone()),
            depth: Vec::new(),
            smooth_normal: Vec::new(),
            bump_normal: Vec::new(),
            reflection_filter: Vec::new(),
            refraction_filter: Vec::new(),
            velocity: Vec::new(),
            extra: std::array::from_fn(|_| Vec::new()),
            hit: vec![None; pixels],
            coverage: Vec::new(),
            mean_samples: samples as f64,
            seconds: render_seconds + r.build_seconds,
            threads: 0,
        };
        Ok((
            image,
            Stats {
                adapter: r.adapter.clone(),
                build_seconds: r.build_seconds,
                render_seconds,
            },
        ))
    })
}
