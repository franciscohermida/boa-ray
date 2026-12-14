// boa-ray's path tracer on the GPU: one invocation traces one sample of one pixel and adds it to the frame's
// accumulation. A port of boa-ray-cpu's `trace_from` (crates/boa-ray-cpu/src/integrator.rs) and boa-ray-shade's
// `Material` (crates/boa-ray-shade/src/material.rs) for the scenes `unsupported()` in lib.rs lets through; where
// this file and those differ, those are right. The CWBVH traversal follows Tray Racing's
// (github.com/DGriffin91/tray_racing, MIT or Apache-2.0), itself after Jan van Bergen's GPU-Raytracer.

const PI: f32 = 3.14159265358979;
// The largest f32, written exactly (the browser's compiler refuses a decimal that rounds past it)
const F32_MAX: f32 = 0x1.fffffep+127f;
const MAX_PASSES: u32 = 50u;

// What the scene uses, set when the pipeline is made (FEATURE_* bits): code for what it doesn't use folds away. Each
// feature's code cost every scene its registers whether used or not (the Cornell box took 1.9 times as long a
// sample once the material had coat, sheen, film and glass)
override FEATURES: u32 = 0xffffffffu;
const F_POINTS: u32 = 1u;
const F_DOME_IMAGE: u32 = 2u;
const F_MAPS: u32 = 4u;
const F_BUMP: u32 = 8u;
const F_OPACITY: u32 = 16u;
const F_PASSING: u32 = 32u;
const F_REFRACTION: u32 = 64u;
const F_MEDIA: u32 = 128u;
const F_COAT: u32 = 256u;
const F_SHEEN: u32 = 512u;
const F_FILM: u32 = 1024u;
const F_ANISO: u32 = 2048u;
const F_EMITTERS: u32 = 4096u;
const F_EMISSION_MAPS: u32 = 8192u;
const F_LIGHTS: u32 = 16384u;
const F_PROCEDURAL: u32 = 32768u;
const F_OBJECT_SPACE: u32 = 65536u;
const F_DIRT: u32 = 131072u;
const F_TRIPLANAR: u32 = 262144u;
const F_LIGHT_TEXTURES: u32 = 524288u;
const F_ALPHA: u32 = 1048576u;
// A mesh placed more than once: the walk goes through the placements' tree (without it the flat tree is walked alone,
// in the world, and the two-level walk's code costs no registers)
const F_INSTANCES: u32 = 2097152u;

fn has(feature: u32) -> bool {
    return (FEATURES & feature) != 0u;
}

struct Frame {
    width: u32,
    height: u32,
    seed: u32,
    max_depth: u32,
    light_count: u32,
    has_dome: u32,
    flags: u32,
    _pad0: u32,
    // camera
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // forward.w = tan of half the horizontal field of view
    forward: vec4<f32>,
    // shift.xy (frame widths and heights, V-Ray's sign), aperture radius, focus distance
    lens: vec4<f32>,
    // vignetting, indirect clamp (0: none), unused, unused
    misc: vec4<f32>,
    // dome: colour × intensity (w: spherical), the world-to-dome rows
    dome_color: vec4<f32>,
    dome_x: vec4<f32>,
    dome_y: vec4<f32>,
    dome_z: vec4<f32>,
    // the dome's frame back to the world, by rows (the inverse of the rows above: a dome helper may be scaled)
    dome_ix: vec4<f32>,
    dome_iy: vec4<f32>,
    dome_iz: vec4<f32>,
    // dome flags: x visible to the camera, y in alpha, z affects diffuse, w affects specular
    dome_flags: vec4<u32>,
    // where the data buffer's maps, ops, params and image headers start
    data_at: vec4<u32>,
    // the point lights in the data buffer: where they start, how many; where the rectangle lights start
    points: vec4<u32>,
    // the dome's image in the texel buffer, in u32s: pixels (4 f32 each), row table, pixel table, width | height << 16
    dome_image: vec4<u32>,
    // the emissive triangles in the data buffer (each its placement's record, its triangle and the running total of
    // power): where they start, how many, the total (f32 bits)
    emitters: vec4<u32>,
    // the placement records in the data buffer (eight vec4 each, `placement`): where they start, how many, the flat
    // tree's root when no mesh is placed twice (no F_INSTANCES)
    objects: vec4<u32>,
}

struct Tri {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
}

// Per triangle in its tree's order: its material slot (the flat tree's: its material), flags (NO_UV; the flat tree's
// also its material's surface flags and TRI_MIRRORED), the edges a polygon hides (bits 0 to 2, opposite each corner) |
// its material ID << 3, and in the flat tree its own placement's record
struct TriInfo {
    material: u32,
    flags: u32,
    _a: u32,
    _b: u32,
}

// Shading normals at the corners (w 1 where the corner has one) and the geometric normal: in the mesh's space for a
// mesh placed more than once, in the world for the flat tree (its geometric normal there turned for mirroring)
struct TriNormals {
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    ng: vec4<f32>,
    // the corners' UVW on the channel the triangle's textures read
    uv0: vec4<f32>,
    uv1: vec4<f32>,
    uv2: vec4<f32>,
}

struct Material {
    // rgb, diffuse roughness
    base: vec4<f32>,
    // rgb, specular roughness
    specular: vec4<f32>,
    // specular ior, metalness, specular weight, layering (0 VRayMtl, 1 OpenPBR)
    params: vec4<f32>,
    // rgb emission, energy compensation (1 on)
    emission: vec4<f32>,
    // rgb opacity, its emission's weight as a light (boa-ray-cpu's `emission_weight`; 0: not sampled)
    opacity: vec4<f32>,
    // a metal's multiple scattering share (rgb), worked out on the host
    multiple: vec4<f32>,
    // reflect depth, refract depth, refraction flags (REFR_*), the object axis anisotropy follows + 1 (0: none)
    depths: vec4<u32>,
    // first map, maps, surface flags (VIS_*, CASTS_SHADOWS, ...), unused
    maps: vec4<u32>,
    // rgb refraction, refraction roughness
    refraction: vec4<f32>,
    // rgb absorption of the medium inside, refraction ior
    medium: vec4<f32>,
    // rgb exit colour past the refract depth (REFR_EXIT), anisotropy's rotation (turns)
    exit: vec4<f32>,
    // rgb coat colour, coat amount
    coat: vec4<f32>,
    // coat roughness, coat ior, coat darkening (OpenPBR), sheen weight (OpenPBR's fuzz)
    coat2: vec4<f32>,
    // rgb sheen colour, sheen roughness
    sheen: vec4<f32>,
    // thin film thickness (nm), its ior, its weight; anisotropy
    film: vec4<f32>,
    // what it leaves in alpha (V-Ray's alpha contribution: 1 covers, 0 or below shows the background), unused
    extra: vec4<f32>,
}

// Refraction flags (Material.depths.z)
const REFR_THIN: u32 = 1u;
const REFR_BACK: u32 = 2u;
const REFR_SHADOWS: u32 = 4u;
const REFR_MEDIUM: u32 = 8u;
const REFR_EXIT: u32 = 16u;
// What the camera sees through it shows in alpha (V-Ray's `refract_affect_alpha`)
const REFR_ALPHA: u32 = 32u;
// V-Ray's `refract_affect_shadows` as set, refracting or not (its fog absorbs in shadows)
const REFR_AFFECTS: u32 = 64u;
// Below this roughness a refraction is perfectly smooth (boa-ray-shade's SMOOTH_REFRACTION)
const SMOOTH_REFRACTION: f32 = 0.01;

struct RectLight {
    corner: vec4<f32>,
    u: vec4<f32>,
    v: vec4<f32>,
    // normal; w: 1 / area
    normal: vec4<f32>,
    radiance: vec4<f32>,
    // x two-sided, y visible to the camera, z affects diffuse, w affects specular
    flags: vec4<u32>,
    // a directional light's exponent and strength (0: plain); 1 / the bounding rectangle's area
    spread: vec4<f32>,
    // a disc (bit 0) | its importance map's size << 8 (0: none); its texture's program (first op, ops: 0 none);
    // the map in the data buffer (in words: row table, cell table, density)
    shape: vec4<u32>,
}

// Surface flags
const VIS_CAMERA: u32 = 1u;
const VIS_SECONDARY: u32 = 2u;
const CASTS_SHADOWS: u32 = 4u;
const EMISSION_GI: u32 = 8u;
const EMISSION_TWO_SIDED: u32 = 16u;
// Its material lets shadow rays through, all or in part (boa-ray-scene's `passes_shadows`)
const PASSES_SHADOWS: u32 = 32u;
// The geometry of a mesh or sphere light (a light, not an object), and the lobes its light leaves alone
const IS_LIGHT: u32 = 64u;
const LIGHT_NO_DIFFUSE: u32 = 128u;
const LIGHT_NO_SPECULAR: u32 = 256u;
// The mesh lacks the UV channel its textures read: they read nothing there (0), as on the CPU
const NO_UV: u32 = 512u;
// A triangle of the flat tree whose placement mirrors (an instanced one's record says so)
const TRI_MIRRORED: u32 = 1024u;


@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> nodes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> tri_info: array<TriInfo>;
@group(0) @binding(4) var<storage, read> tri_normals: array<TriNormals>;
@group(0) @binding(5) var<storage, read> materials: array<Material>;
// The energy table (1024 floats), then the texture maps, their ops and params, the image headers, the lights and the
// other tables. Eight storage buffers in all, WebGPU's guaranteed least: the rectangle lights had one of their own
@group(0) @binding(6) var<storage, read> data: array<vec4<u32>>;
// Three planes: rgb radiance and alpha; the albedo guide and the samples kept; the normal guide
@group(0) @binding(7) var<storage, read_write> accum: array<vec4<f32>>;
// The images' pixels, half-float RGBA
@group(0) @binding(8) var<storage, read> texels: array<vec2<u32>>;

// Rectangle light i, eight vec4 in the data buffer from frame.points.z
fn rect_light(i: u32) -> RectLight {
    let a = frame.points.z + i * 8u;
    return RectLight(
        bitcast<vec4<f32>>(data[a]),
        bitcast<vec4<f32>>(data[a + 1u]),
        bitcast<vec4<f32>>(data[a + 2u]),
        bitcast<vec4<f32>>(data[a + 3u]),
        bitcast<vec4<f32>>(data[a + 4u]),
        data[a + 5u],
        bitcast<vec4<f32>>(data[a + 6u]),
        data[a + 7u],
    );
}

// ------------------------------------------------------------------------------------------- random numbers

var<private> rng_state: u32;

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// PCG: the state steps by the LCG and the output is its permutation, so two pixels' streams never merge
fn rnd() -> f32 {
    rng_state = rng_state * 747796405u + 2891336453u;
    let word = ((rng_state >> ((rng_state >> 28u) + 4u)) ^ rng_state) * 277803737u;
    return f32(((word >> 22u) ^ word) >> 8u) * (1.0 / 16777216.0);
}

// ------------------------------------------------------------------------------------------- traversal

struct Ray {
    origin: vec3<f32>,
    dir: vec3<f32>,
}

struct Hit {
    t: f32,
    u: f32,
    v: f32,
    prim: u32,
    // the placement record the triangle was met through
    inst: u32,
    found: bool,
}

fn extract_byte(x: u32, b: u32) -> u32 {
    return (x >> (b * 8u)) & 0xffu;
}

fn octant_inv4(dir: vec3<f32>) -> u32 {
    return select(0x04040404u, 0u, dir.x < 0.0) | select(0x02020202u, 0u, dir.y < 0.0) | select(0x01010101u, 0u, dir.z < 0.0);
}

fn node_intersect(ray: Ray, oct_inv4: u32, t_max: f32, n: u32) -> u32 {
    let d0 = nodes[n * 5u];
    let d1 = nodes[n * 5u + 1u];
    let d2 = nodes[n * 5u + 2u];
    let d3 = nodes[n * 5u + 3u];
    let d4 = nodes[n * 5u + 4u];
    let p = bitcast<vec3<f32>>(d0.xyz);
    let e = vec3<u32>(extract_byte(d0.w, 0u), extract_byte(d0.w, 1u), extract_byte(d0.w, 2u));
    let scale = vec3<f32>(bitcast<f32>(e.x << 23u), bitcast<f32>(e.y << 23u), bitcast<f32>(e.z << 23u)) / ray.dir;
    let base = (p - ray.origin) / ray.dir;
    var hit_mask = 0u;
    for (var i = 0u; i < 2u; i++) {
        let meta4 = select(d1.w, d1.z, i == 0u);
        let is_inner4 = (meta4 & (meta4 << 1u)) & 0x10101010u;
        let inner_mask4 = (is_inner4 >> 4u) * 0xffu;
        let bit_index4 = (meta4 ^ (oct_inv4 & inner_mask4)) & 0x1f1f1f1fu;
        let child_bits4 = (meta4 >> 5u) & 0x07070707u;
        let q_lo_x = select(d2.y, d2.x, i == 0u);
        let q_hi_x = select(d2.w, d2.z, i == 0u);
        let q_lo_y = select(d3.y, d3.x, i == 0u);
        let q_hi_y = select(d3.w, d3.z, i == 0u);
        let q_lo_z = select(d4.y, d4.x, i == 0u);
        let q_hi_z = select(d4.w, d4.z, i == 0u);
        let x_min = select(q_lo_x, q_hi_x, ray.dir.x < 0.0);
        let x_max = select(q_hi_x, q_lo_x, ray.dir.x < 0.0);
        let y_min = select(q_lo_y, q_hi_y, ray.dir.y < 0.0);
        let y_max = select(q_hi_y, q_lo_y, ray.dir.y < 0.0);
        let z_min = select(q_lo_z, q_hi_z, ray.dir.z < 0.0);
        let z_max = select(q_hi_z, q_lo_z, ray.dir.z < 0.0);
        for (var j = 0u; j < 4u; j++) {
            let tmin3 = vec3<f32>(f32(extract_byte(x_min, j)), f32(extract_byte(y_min, j)), f32(extract_byte(z_min, j))) * scale + base;
            let tmax3 = vec3<f32>(f32(extract_byte(x_max, j)), f32(extract_byte(y_max, j)), f32(extract_byte(z_max, j))) * scale + base;
            let tmin = max(max(tmin3.x, tmin3.y), max(tmin3.z, 0.0));
            let tmax = min(min(tmax3.x, tmax3.y), min(tmax3.z, t_max));
            if (tmin <= tmax) {
                hit_mask |= extract_byte(child_bits4, j) << extract_byte(bit_index4, j);
            }
        }
    }
    return hit_mask;
}

// Möller–Trumbore, as boa-ray-cpu's `intersect_triangle`: (t, u, v) with u, v the second and third corners' weights
fn intersect_tri(ray: Ray, i: u32, t_max: f32, out_t: ptr<function, f32>, out_uv: ptr<function, vec2<f32>>) -> bool {
    let tri = tris[i];
    let p = cross(ray.dir, tri.e2.xyz);
    let det = dot(tri.e1.xyz, p);
    if (det == 0.0) {
        return false;
    }
    let inv = 1.0 / det;
    let s = ray.origin - tri.v0.xyz;
    let u = dot(s, p) * inv;
    if (u < 0.0 || u > 1.0) {
        return false;
    }
    let q = cross(s, tri.e1.xyz);
    let v = dot(ray.dir, q) * inv;
    if (v < 0.0 || u + v > 1.0) {
        return false;
    }
    let dist = dot(tri.e2.xyz, q) * inv;
    if (dist > 0.0 && dist < t_max) {
        *out_t = dist;
        *out_uv = vec2<f32>(u, v);
        return true;
    }
    return false;
}

// The walk's stack: the placements' tree and a mesh's tree under it share it
const STACK: u32 = 48u;
// On the stack below a placement's mesh tree: back to the world when its walk ends
const BACK_TO_WORLD: u32 = 0xffffffffu;
// No placement: the walk is in the placements' tree
const NO_PLACEMENT: u32 = 0xffffffffu;

// Traversal modes: the nearest surface; any opaque shadow caster (the first found ends it); the nearest shadow
// caster that lets light through. Materials are evaluated outside: in the loop their code cost every ray its
// registers (the GPU took 2.5 times as long a sample until it moved out)
const NEAREST: u32 = 0u;
const ANY_OPAQUE: u32 = 1u;
const NEAREST_PASSING: u32 = 2u;
// Any surface at all, seen or not, shadowing or not (dirt's occlusion)
const ANY_AT_ALL: u32 = 3u;

// A placement (eight vec4 in the data buffer from frame.objects.x, in the placements' tree's leaf order): to the world
// and back by rows (each a linear row and the translation's), its mesh tree's root and materials, which placement
struct Placement {
    o0: vec4<f32>,
    o1: vec4<f32>,
    o2: vec4<f32>,
    w0: vec4<f32>,
    w1: vec4<f32>,
    w2: vec4<f32>,
    // its mesh tree's root node, its own material, its material table's first word, the table's length | mirrored << 31
    info: vec4<u32>,
    // which placement of the scene's (boa-ray-cpu's object id)
    which: u32,
}

fn placement(r: u32) -> Placement {
    let a = frame.objects.x + r * 8u;
    var p: Placement;
    p.o0 = bitcast<vec4<f32>>(data[a]);
    p.o1 = bitcast<vec4<f32>>(data[a + 1u]);
    p.o2 = bitcast<vec4<f32>>(data[a + 2u]);
    p.w0 = bitcast<vec4<f32>>(data[a + 3u]);
    p.w1 = bitcast<vec4<f32>>(data[a + 4u]);
    p.w2 = bitcast<vec4<f32>>(data[a + 5u]);
    p.info = data[a + 6u];
    p.which = data[a + 7u].x;
    return p;
}

fn data_word(i: u32) -> u32 {
    return data[i >> 2u][i & 3u];
}

// In a record's table length: the record is the meshes placed once, in world space, one tree (a placement's own tree
// overlapping the others', a floor's under everything, took a scene's rays through two trees). Each triangle's
// material is its own (no slot), mirroring is its TRI_MIRRORED, and _b is its own placement's record
const FLAT: u32 = 0x40000000u;
const TABLE_LEN: u32 = 0x3fffffffu;

// The record a triangle's material, object space and object id come from: its placement's, under the flat record
fn attr_of(r: u32, prim: u32) -> u32 {
    if (!has(F_INSTANCES)) {
        return tri_info[prim]._b;
    }
    let w = data[frame.objects.x + r * 8u + 6u].w;
    return select(r, tri_info[prim]._b, (w & FLAT) != 0u);
}

// A placement's material for a slot of its mesh: the table's, else its own (boa-ray-scene's rule)
fn slot_material(info: vec4<u32>, slot: u32) -> u32 {
    if ((info.w & FLAT) != 0u) {
        return slot;
    }
    if (slot < (info.w & TABLE_LEN)) {
        return data_word(info.z + slot);
    }
    return info.y;
}

fn to_world_point(p: Placement, v: vec3<f32>) -> vec3<f32> {
    let q = vec4<f32>(v, 1.0);
    return vec3<f32>(dot(p.o0, q), dot(p.o1, q), dot(p.o2, q));
}

fn to_world_vector(p: Placement, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(p.o0.xyz, v), dot(p.o1.xyz, v), dot(p.o2.xyz, v));
}

fn to_object_point(p: Placement, v: vec3<f32>) -> vec3<f32> {
    let q = vec4<f32>(v, 1.0);
    return vec3<f32>(dot(p.w0, q), dot(p.w1, q), dot(p.w2, q));
}

fn to_object_vector(p: Placement, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(p.w0.xyz, v), dot(p.w1.xyz, v), dot(p.w2.xyz, v));
}

// A normal to the world: by the inverse's transpose, the sum of the inverse's rows each times a component
fn normal_to_world(p: Placement, n: vec3<f32>) -> vec3<f32> {
    return p.w0.xyz * n.x + p.w1.xyz * n.y + p.w2.xyz * n.z;
}

// Triangle `prim` of placement `r` in the world: its corner and edges (boa-ray-cpu's `Bvh::triangle`)
fn world_tri(r: u32, prim: u32) -> Tri {
    if (!has(F_INSTANCES)) {
        return tris[prim];
    }
    let p = placement(r);
    let t = tris[prim];
    var w: Tri;
    w.v0 = vec4<f32>(to_world_point(p, t.v0.xyz), 0.0);
    w.e1 = vec4<f32>(to_world_vector(p, t.e1.xyz), 0.0);
    w.e2 = vec4<f32>(to_world_vector(p, t.e2.xyz), 0.0);
    return w;
}

// Its geometric normal in the world, turned for a mirrored placement as the CPU turns it
fn world_ng(r: u32, prim: u32) -> vec3<f32> {
    if (!has(F_INSTANCES)) {
        return tri_normals[prim].ng.xyz;
    }
    let w = world_tri(r, prim);
    let c = cross(w.e1.xyz, w.e2.xyz);
    let n = select(vec3<f32>(0.0), normalize(c), dot(c, c) > 0.0);
    var mirrored = (tri_info[prim].flags & TRI_MIRRORED) != 0u;
    if (has(F_INSTANCES)) {
        mirrored = mirrored != ((data[frame.objects.x + r * 8u + 6u].w >> 31u) != 0u);
    }
    return select(n, -n, mirrored);
}

// Its corners' shading normals in the world (each through the normal matrix, then normalised; the geometric normal
// where a corner has none), its geometric normal, its UVW; the anisotropy's object axis in the normals' w
fn world_normals(r: u32, prim: u32) -> TriNormals {
    let t = tri_normals[prim];
    let ng = world_ng(r, prim);
    var o: TriNormals;
    var n0 = t.n0.xyz;
    var n1 = t.n1.xyz;
    var n2 = t.n2.xyz;
    if (has(F_INSTANCES)) {
        let p = placement(r);
        n0 = normal_to_world(p, n0);
        n1 = normal_to_world(p, n1);
        n2 = normal_to_world(p, n2);
    }
    let c0 = select(ng, normalize(n0), t.n0.w > 0.5 && dot(n0, n0) > 0.0);
    let c1 = select(ng, normalize(n1), t.n1.w > 0.5 && dot(n1, n1) > 0.0);
    let c2 = select(ng, normalize(n2), t.n2.w > 0.5 && dot(n2, n2) > 0.0);
    // The material's anisotropy frame axis (x, y or z of the placement), when it has one
    let axis_of = materials[tri_material(r, prim)].depths.w;
    var axis = vec3<f32>(0.0, 0.0, 1.0);
    if (axis_of > 0u) {
        let k = axis_of - 1u;
        let a = placement(attr_of(r, prim));
        let column = vec3<f32>(a.o0[k], a.o1[k], a.o2[k]);
        axis = select(axis, normalize(column), dot(column, column) > 0.0);
    }
    o.n0 = vec4<f32>(c0, axis.x);
    o.n1 = vec4<f32>(c1, axis.y);
    o.n2 = vec4<f32>(c2, axis.z);
    o.ng = vec4<f32>(ng, 0.0);
    o.uv0 = t.uv0;
    o.uv1 = t.uv1;
    o.uv2 = t.uv2;
    return o;
}

fn tri_material(r: u32, prim: u32) -> u32 {
    if (!has(F_INSTANCES)) {
        return tri_info[prim].material;
    }
    return slot_material(data[frame.objects.x + r * 8u + 6u], tri_info[prim].material);
}

// The material's surface flags, and the triangle's own (its UV channel missing)
fn tri_flags(r: u32, prim: u32) -> u32 {
    if (!has(F_INSTANCES)) {
        return tri_info[prim].flags & ~TRI_MIRRORED;
    }
    return materials[tri_material(r, prim)].maps.z | (tri_info[prim].flags & NO_UV);
}

// The triangle's own record with its material and flags resolved through placement r
fn placed_info(r: u32, prim: u32) -> TriInfo {
    var i = tri_info[prim];
    i.material = tri_material(r, prim);
    i.flags = tri_flags(r, prim);
    return i;
}

// Whether (a.x, a.y) comes before (b.x, b.y): placement, then triangle
fn key_before(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// The placements' tree, and at a placement's leaf its mesh's tree in the mesh's own space (the ray taken there, its
// t unchanged: the direction isn't normalised). NEAREST_PASSING takes the nearest after (t_after, key_after) in the
// order of (t, placement, triangle): the shadow walk counts each see-through surface once, two at the same distance
// included (boa-ray-cpu's any-hit counts every one)
fn traverse(ray_in: Ray, t_max_in: f32, mode: u32, t_after: f32, key_after: vec2<u32>) -> Hit {
    var world = ray_in;
    world.dir = select(world.dir, vec3<f32>(1e-20), world.dir == vec3<f32>(0.0));
    var ray = world;
    var stack: array<vec2<u32>, STACK>;
    var sp = 0u;
    var oct = octant_inv4(ray.dir);
    var inside = NO_PLACEMENT;
    var inside_info = vec4<u32>(0u);
    var current = vec2<u32>(0u, 0x80000000u);
    if (!has(F_INSTANCES)) {
        inside = 0u;
        current = vec2<u32>(frame.objects.z, 0x80000000u);
    }
    var best: Hit;
    best.t = t_max_in;
    best.found = false;
    best.inst = NO_PLACEMENT;
    loop {
        var tri_group: vec2<u32>;
        if ((current.y & 0xff000000u) != 0u) {
            let hits_imask = current.y;
            let child_offset = firstLeadingBit(hits_imask);
            let child_base = current.x;
            current.y &= ~(1u << child_offset);
            if ((current.y & 0xff000000u) != 0u) {
                stack[sp] = current;
                sp += 1u;
            }
            let slot = (child_offset - 24u) ^ (oct & 0xffu);
            let relative = countOneBits(hits_imask & ~(0xffffffffu << slot));
            let child = child_base + relative;
            let hitmask = node_intersect(ray, oct, best.t, child);
            let imask = extract_byte(nodes[child * 5u].w, 3u);
            current.x = nodes[child * 5u + 1u].x;
            tri_group.x = nodes[child * 5u + 1u].y;
            current.y = (hitmask & 0xff000000u) | imask;
            tri_group.y = hitmask & 0x00ffffffu;
        } else {
            tri_group = current;
            current = vec2<u32>(0u, 0u);
        }
        loop {
            if (tri_group.y == 0u) {
                break;
            }
            let local = firstLeadingBit(tri_group.y);
            tri_group.y &= ~(1u << local);
            let i = tri_group.x + local;
            // Nested, not joined by &&: that form took the instanced walk 2.4 times as long
            if (has(F_INSTANCES)) {
                if (inside == NO_PLACEMENT) {
                    // A placement: what's left here waits on the stack, under a mark to come back to the world, and its
                    // mesh's tree is walked with the ray in the mesh's space
                    if ((current.y & 0xff000000u) != 0u) {
                        stack[sp] = current;
                        sp += 1u;
                    }
                    if (tri_group.y != 0u) {
                        stack[sp] = tri_group;
                        sp += 1u;
                    }
                    stack[sp] = vec2<u32>(BACK_TO_WORLD, 0u);
                    sp += 1u;
                    let p = placement(i);
                    inside = i;
                    inside_info = p.info;
                    ray.origin = to_object_point(p, world.origin);
                    ray.dir = to_object_vector(p, world.dir);
                    ray.dir = select(ray.dir, vec3<f32>(1e-20), ray.dir == vec3<f32>(0.0));
                    oct = octant_inv4(ray.dir);
                    current = vec2<u32>(p.info.x, 0x80000000u);
                    tri_group = vec2<u32>(0u, 0u);
                    break;
                }
            }
            var t: f32;
            var uv: vec2<f32>;
            // Walking in order, a hit at the nearest's own distance may still come first (a lower triangle)
            let bound = select(best.t, bitcast<f32>(bitcast<u32>(best.t) + 1u), mode == NEAREST_PASSING && best.t < F32_MAX);
            if (intersect_tri(ray, i, bound, &t, &uv)) {
                let key = vec2<u32>(inside, i);
                if (mode == NEAREST_PASSING) {
                    let later = t > t_after || (t == t_after && key_before(key_after, key));
                    let first = !best.found || t < best.t || (t == best.t && key_before(key, vec2<u32>(best.inst, best.prim)));
                    if (!later || !first) {
                        continue;
                    }
                }
                if (mode == ANY_AT_ALL) {
                    best.found = true;
                    best.t = t;
                    return best;
                }
                if (mode != NEAREST) {
                    var flags = tri_info[i].flags;
                    if (has(F_INSTANCES)) {
                        flags = materials[slot_material(inside_info, tri_info[i].material)].maps.z;
                    }
                    let passing = (flags & PASSES_SHADOWS) != 0u;
                    if ((flags & CASTS_SHADOWS) == 0u || passing != (mode == NEAREST_PASSING)) {
                        continue;
                    }
                    if (mode == ANY_OPAQUE) {
                        best.found = true;
                        best.t = t;
                        return best;
                    }
                }
                best.t = t;
                best.u = uv.x;
                best.v = uv.y;
                best.prim = i;
                best.inst = inside;
                best.found = true;
            }
        }
        if ((current.y & 0xff000000u) == 0u) {
            // The next group on the stack; a mark brings the walk back to the world, from the placement just finished (one
            // at most: what lies under it is the placements' tree's). Straight-line without instances, as before them: the
            // world ray and the placement aren't kept through the walk
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            current = stack[sp];
            if (has(F_INSTANCES)) {
                if (current.x == BACK_TO_WORLD) {
                    ray = world;
                    oct = octant_inv4(ray.dir);
                    inside = NO_PLACEMENT;
                    if (sp == 0u) {
                        break;
                    }
                    sp -= 1u;
                    current = stack[sp];
                }
            }
        }
    }
    return best;
}

fn offset_point(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let a = abs(p);
    return p + n * (1e-4 * (1.0 + max(max(a.x, a.y), a.z)));
}

// The nearest surface this kind of ray sees; surfaces it doesn't see are passed through (boa-ray-cpu's `visible_hit`)
fn visible_hit(ray_in: Ray, camera: bool) -> Hit {
    var r = ray_in;
    var walked = 0.0;
    for (var k = 0; k < 16; k++) {
        var h = traverse(r, F32_MAX, NEAREST, -1.0, vec2<u32>(0u));
        if (!h.found) {
            return h;
        }
        let flags = tri_flags(h.inst, h.prim);
        let seen = select((flags & VIS_SECONDARY) != 0u, (flags & VIS_CAMERA) != 0u, camera);
        if (seen) {
            h.t += walked;
            return h;
        }
        let q = r.origin + r.dir * h.t;
        let a = abs(q);
        let step = h.t + 1e-4 * (1.0 + max(max(a.x, a.y), a.z));
        walked += step;
        r.origin += r.dir * step;
    }
    var miss: Hit;
    miss.found = false;
    return miss;
}

// What reaches the end of a shadow ray (0 when something blocks it)
// (boa-ray-cpu's `shadow_transmittance`): any opaque caster stops it; then each caster that lets light through, nearest
// first, passes its share: a part-transparent surface what isn't there, glass that lets shadows through its
// refraction seen head on and the fog over its thickness
// (one walk of the tree written once, its mode changing: each call site is a copy of the walk)
fn shadow(ray: Ray, t_max: f32) -> vec3<f32> {
    var through = vec3<f32>(1.0);
    // Absorption over the distance inside: a ray leaving a medium adds the distance from the start, one entering
    // takes off the distance to where it went in
    var optical = vec3<f32>(0.0);
    var mode = ANY_OPAQUE;
    var last_t = -1.0;
    var last_key = vec2<u32>(0u);
    for (var k = 0; k < 257; k++) {
        let h = traverse(ray, t_max, mode, last_t, last_key);
        if (mode == ANY_OPAQUE) {
            if (h.found) {
                return vec3<f32>(0.0);
            }
            if (!has(F_PASSING)) {
                return through;
            }
            mode = NEAREST_PASSING;
            continue;
        }
        if (!h.found) {
            break;
        }
        let material = tri_material(h.inst, h.prim);
        let flags = materials[material].depths.z;
        let flip = dot(world_ng(h.inst, h.prim), ray.dir) > 0.0;
        // Glass needs the whole material for its weight; a cut-out only its opacity
        maps_only = select(MAPS_OPACITY, MAPS_ALL, (flags & REFR_SHADOWS) != 0u);
        let sm = material_at(material, h.inst, h.prim, h.u, h.v, flip);
        maps_only = MAPS_ALL;
        let o = sm.opacity;
        var glass = vec3<f32>(0.0);
        if ((flags & REFR_SHADOWS) != 0u) {
            glass = weights(sm, vec3<f32>(0.0, 0.0, 1.0)).refraction;
        }
        // The fog over its thickness wherever the material lets shadows through, refracting or not (boa-ray-cpu's
        // `shadow_transmittance`)
        if ((flags & REFR_AFFECTS) != 0u && (flags & REFR_MEDIUM) != 0u) {
            optical += materials[material].medium.xyz * select(-h.t, h.t, flip);
        }
        through *= vec3<f32>(1.0) - o * (vec3<f32>(1.0) - glass);
        if (max3(through) <= 0.0) {
            return vec3<f32>(0.0);
        }
        last_t = h.t;
        last_key = vec2<u32>(h.inst, h.prim);
    }
    return through * exp(-max(optical, vec3<f32>(0.0)));
}

// ------------------------------------------------------------------------------------------- frames and sampling

struct Basis {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
}

fn basis(n: vec3<f32>) -> Basis {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    var f: Basis;
    f.t = vec3<f32>(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    f.b = vec3<f32>(b, sign + n.y * n.y * a, -n.y);
    f.n = n;
    return f;
}

fn to_local(f: Basis, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, f.t), dot(v, f.b), dot(v, f.n));
}

fn to_world(f: Basis, v: vec3<f32>) -> vec3<f32> {
    return f.t * v.x + f.b * v.y + f.n * v.z;
}

fn concentric_disk(u: vec2<f32>) -> vec2<f32> {
    let o = u * 2.0 - vec2<f32>(1.0);
    if (o.x == 0.0 && o.y == 0.0) {
        return vec2<f32>(0.0);
    }
    var r: f32;
    var theta: f32;
    if (abs(o.x) > abs(o.y)) {
        r = o.x;
        theta = PI / 4.0 * (o.y / o.x);
    } else {
        r = o.y;
        theta = PI / 2.0 - PI / 4.0 * (o.x / o.y);
    }
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn cosine_hemisphere(u: vec2<f32>) -> vec3<f32> {
    let d = concentric_disk(u);
    return vec3<f32>(d.x, d.y, sqrt(max(1.0 - dot(d, d), 0.0)));
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    if (!(a > 0.0)) {
        return 0.0;
    }
    if (!(b > 0.0)) {
        return 1.0;
    }
    let r = b / a;
    return 1.0 / (1.0 + r * r);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn max3(v: vec3<f32>) -> f32 {
    return max(max(v.x, v.y), v.z);
}

// ------------------------------------------------------------------------------------------- the material

fn table(i: u32) -> f32 {
    return bitcast<f32>(data[i >> 2u][i & 3u]);
}

fn albedo_e(roughness: f32, cos_theta: f32) -> f32 {
    let n = 32.0;
    let xr = clamp(clamp(roughness, 0.0, 1.0) * n - 0.5, 0.0, n - 1.0);
    let xc = clamp(clamp(cos_theta, 0.0, 1.0) * n - 0.5, 0.0, n - 1.0);
    let r = min(u32(xr), 30u);
    let c = min(u32(xc), 30u);
    let fr = xr - f32(r);
    let fc = xc - f32(c);
    let row0 = table(r * 32u + c) * (1.0 - fc) + table(r * 32u + c + 1u) * fc;
    let row1 = table((r + 1u) * 32u + c) * (1.0 - fc) + table((r + 1u) * 32u + c + 1u) * fc;
    return row0 * (1.0 - fr) + row1 * fr;
}

fn fresnel_dielectric(cos_in: f32, eta_in: f32) -> f32 {
    var c = clamp(cos_in, -1.0, 1.0);
    var eta = eta_in;
    if (c < 0.0) {
        c = -c;
        eta = 1.0 / eta;
    }
    let sin2_t = (1.0 - c * c) / (eta * eta);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(1.0 - sin2_t);
    let rs = (c - eta * cos_t) / (c + eta * cos_t);
    let rp = (eta * c - cos_t) / (eta * c + cos_t);
    return 0.5 * (rs * rs + rp * rp);
}

fn conductor_channel(c: f32, n: f32, k2: f32) -> f32 {
    let c2 = c * c;
    let s2 = 1.0 - c2;
    let s4 = s2 * s2;
    let t0 = n * n - k2 - s2;
    let a2b2 = sqrt(max(t0 * t0 + 4.0 * n * n * k2, 0.0));
    let a = sqrt(max(0.5 * (a2b2 + t0), 0.0));
    let rs = (a2b2 - 2.0 * a * c + c2) / max(a2b2 + 2.0 * a * c + c2, 1e-12);
    let rp = rs * (c2 * a2b2 - 2.0 * a * c * s2 + s4) / max(c2 * a2b2 + 2.0 * a * c * s2 + s4, 1e-12);
    return clamp(0.5 * (rs + rp), 0.0, 1.0);
}

// A complex index of refraction, k given squared
struct NK {
    n: vec3<f32>,
    k2: vec3<f32>,
}

// Gulbrandsen's n and k² from a reflectivity and an edge tint (boa-ray-shade's `gulbrandsen_nk2`)
fn gulbrandsen(r_in: vec3<f32>, g: vec3<f32>) -> NK {
    let r = clamp(r_in, vec3<f32>(0.0), vec3<f32>(0.9999));
    let rs = sqrt(r);
    let n_min = (vec3<f32>(1.0) - r) / (vec3<f32>(1.0) + r);
    let n_max = (vec3<f32>(1.0) + rs) / (vec3<f32>(1.0) - rs);
    var o: NK;
    o.n = n_max + (n_min - n_max) * g;
    let one = vec3<f32>(1.0);
    o.k2 = max(((o.n + one) * (o.n + one) * r - (o.n - one) * (o.n - one)) / (one - r), vec3<f32>(0.0));
    return o;
}

fn fresnel_conductor(cos_i: f32, nk: NK) -> vec3<f32> {
    let c = clamp(cos_i, 0.0, 1.0);
    return vec3<f32>(conductor_channel(c, nk.n.x, nk.k2.x), conductor_channel(c, nk.n.y, nk.k2.y), conductor_channel(c, nk.n.z, nk.k2.z));
}

// ------------------------------------------------------------------------------------------- the thin film
// Belcour and Barla's Airy reflectance (boa-ray-shade's `thin_film`, from Chaos's vraymtl_glsl `getFresnelAiry`)

// Polarised Fresnel amplitudes and phases at a boundary, (s, p) each
struct Polar {
    r: vec2<f32>,
    phi: vec2<f32>,
}

fn film_dielectric(c: f32, n1: f32, n2: f32) -> Polar {
    let eta2 = (n1 / n2) * (n1 / n2);
    let st2 = 1.0 - c * c;
    var o: Polar;
    if (eta2 * st2 >= 1.0) {
        var s = 1e6;
        if (abs(c) > 1e-6) {
            s = sqrt(max(st2 - 1.0 / eta2, 0.0)) / c;
        }
        o.r = vec2<f32>(1.0);
        o.phi = vec2<f32>(2.0 * atan(-eta2 * s), 2.0 * atan(-s));
        return o;
    }
    let ct = sqrt(1.0 - eta2 * st2);
    let rs = (n2 * c - n1 * ct) / (n2 * c + n1 * ct);
    let rp = (n1 * c - n2 * ct) / (n1 * c + n2 * ct);
    o.r = vec2<f32>(rs * rs, rp * rp);
    o.phi = vec2<f32>(select(0.0, PI, rs < 0.0), select(0.0, PI, rp < 0.0));
    return o;
}

fn film_conductor(c: f32, n1: f32, n2: f32, k2: f32) -> Polar {
    if (k2 < 1e-12) {
        return film_dielectric(c, n1, n2);
    }
    let k = sqrt(k2);
    let n1s = n1 * n1;
    let n2s = n2 * n2;
    let a = n2s * (1.0 - k2) - n1s * (1.0 - c * c);
    let b = sqrt(a * a + (2.0 * n2s * k2) * (2.0 * n2s * k2));
    let u = sqrt(max((a + b) * 0.5, 0.0));
    let v = sqrt(max((b - a) * 0.5, 0.0));
    let us = u * u;
    let vs = v * v;
    let cc = n1 * c;
    let fy = ((cc - u) * (cc - u) + vs) / ((cc + u) * (cc + u) + vs);
    let phi_y = atan2(2.0 * v * cc, us + vs - cc * cc) + PI;
    let d = n2s * c;
    let e = d * (1.0 - k2);
    let g = n1 * u;
    let h = 2.0 * n2s * k * c;
    let i = n1 * v;
    let fx = ((e - g) * (e - g) + (h - i) * (h - i)) / ((e + g) * (e + g) + (h + i) * (h + i));
    let phi_x = atan2(2.0 * n1 * i * (2.0 * k * u - (1.0 - k2) * v), (i * (1.0 + k2)) * (i * (1.0 + k2)) - n1s * (us + vs));
    var o: Polar;
    o.r = vec2<f32>(fx, fy);
    o.phi = vec2<f32>(phi_x, phi_y);
    return o;
}

// The XYZ sensitivity curves in Fourier space, at optical path difference `opd` and phase `shift`
fn film_sensitivity(opd: f32, shift: vec3<f32>) -> vec3<f32> {
    let phase = 2.0 * PI * opd;
    let val = vec3<f32>(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = vec3<f32>(1.6810e6, 1.7953e6, 2.2084e6);
    let spread = vec3<f32>(4.3278e9, 9.3046e9, 6.6121e9);
    // Arguments brought into one turn first: WGSL's cos is only promised accurate within ±π, and these reach tens
    let arg = pos * phase + shift;
    let arg_x = 2.2399e6 * phase + shift.x;
    var xyz = val * sqrt(2.0 * PI * spread) * cos(arg - 2.0 * PI * floor(arg / (2.0 * PI))) * exp(-spread * phase * phase);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e9) * cos(arg_x - 2.0 * PI * floor(arg_x / (2.0 * PI))) * exp(-4.5282e9 * phase * phase);
    return xyz / 1.0685e-7;
}

fn film_spectral(r12: f32, rs: vec3<f32>, t121: f32, r123: vec3<f32>, d: f32, phi2: vec3<f32>) -> vec3<f32> {
    var r = vec3<f32>(r12) + rs;
    var cm = rs - vec3<f32>(t121);
    for (var m = 1; m <= 2; m++) {
        cm *= r123;
        r += cm * (film_sensitivity(f32(m) * d, phi2 * f32(m)) * 2.0);
    }
    return r;
}

// Airy reflectance at incidence cosine `c`, over a base of index `ior` and extinction² `k2`, through a film
// `thickness` nanometres thick of index `film_ior`
fn airy(c: f32, ior: vec3<f32>, k2: vec3<f32>, thickness: f32, film_ior: f32) -> vec3<f32> {
    if (c < 1e-6) {
        return vec3<f32>(0.0);
    }
    if (ior.x <= 1e-6 || film_ior <= 1e-6) {
        return vec3<f32>(1.0);
    }
    let eta2 = film_ior;
    let sin2 = (1.0 / eta2) * (1.0 / eta2) * (1.0 - c * c);
    if (sin2 >= 1.0) {
        return vec3<f32>(1.0);
    }
    let cos2 = sqrt(1.0 - sin2);
    let d = 2.0 * eta2 * (thickness * 1e-9) * cos2;
    let p12 = film_dielectric(c, 1.0, eta2);
    let t121 = vec2<f32>(1.0) - p12.r;
    let phi21 = vec2<f32>(PI) - p12.phi;
    let px = film_conductor(cos2, eta2, ior.x, k2.x);
    let py = film_conductor(cos2, eta2, ior.y, k2.y);
    let pz = film_conductor(cos2, eta2, ior.z, k2.z);
    let r23s = vec3<f32>(px.r.x, py.r.x, pz.r.x);
    let r23p = vec3<f32>(px.r.y, py.r.y, pz.r.y);
    let phi2s = vec3<f32>(phi21.x) + vec3<f32>(px.phi.x, py.phi.x, pz.phi.x);
    let phi2p = vec3<f32>(phi21.y) + vec3<f32>(px.phi.y, py.phi.y, pz.phi.y);
    let r123s = r23s * p12.r.x;
    let r123p = r23p * p12.r.y;
    let rss = r23s * (t121.x * t121.x) / max(vec3<f32>(1.0) - r123s, vec3<f32>(1e-6));
    let rsp = r23p * (t121.y * t121.y) / max(vec3<f32>(1.0) - r123p, vec3<f32>(1e-6));
    let r = (film_spectral(p12.r.x, rss, t121.x, sqrt(max(r123s, vec3<f32>(0.0))), d, phi2s)
        + film_spectral(p12.r.y, rsp, t121.y, sqrt(max(r123p, vec3<f32>(0.0))), d, phi2p)) * 0.5;
    // XYZ to the renderer's RGB
    return clamp(vec3<f32>(
        2.370673 * r.x - 0.900039 * r.y - 0.470634 * r.z,
        -0.513883 * r.x + 1.425302 * r.y + 0.088581 * r.z,
        0.005298 * r.x - 0.014695 * r.y + 1.009397 * r.z,
    ), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ------------------------------------------------------------------------------------------- the sheen
// Estevez and Kulla's sheen with a fixed conductor Fresnel (boa-ray-shade's `sheen`); its albedo table follows the
// energy table in the data buffer: 16 roughness rows of 16 cosines, then 1 − the average albedo by roughness

const SHEEN_TABLE: u32 = 1024u;

fn pow_or_zero(x: f32, y: f32) -> f32 {
    return select(pow(x, y), 0.0, x <= 0.0);
}

fn sheen_fresnel(c: f32) -> f32 {
    let n = 2.9114;
    let k = 3.0893;
    let c2 = c * c;
    let n2k2 = n * n + k * k;
    let nc2 = 2.0 * n * c;
    let rsa = n2k2 + c2;
    let rpa = n2k2 * c2 + 1.0;
    return 0.5 * ((rsa - nc2) / (rsa + nc2) + (rpa - nc2) / (rpa + nc2));
}

fn sheen_fit(a: f32, b: f32, c: f32, d: f32, e: f32, x: f32) -> f32 {
    return a / (1.0 + b * pow_or_zero(x, c)) + d * x + e;
}

fn sheen_l(x: f32, roughness: f32) -> f32 {
    let t = (1.0 - roughness) * (1.0 - roughness);
    return t * sheen_fit(25.3245, 3.32435, 0.16801, -1.27393, -4.85967, x)
        + (1.0 - t) * sheen_fit(21.5473, 3.82987, 0.19823, -1.97760, -4.32054, x);
}

fn sheen_lambda(c: f32, roughness: f32) -> f32 {
    if (c < 0.5) {
        return exp(sheen_l(c, roughness));
    }
    return exp(2.0 * sheen_l(0.5, roughness) - sheen_l(1.0 - c, roughness));
}

fn sheen_shadowing(cos_o: f32, cos_i: f32, roughness: f32) -> f32 {
    let c1 = 1.0 - cos_i;
    let c4 = c1 * c1 * c1 * c1;
    let lambda_i = pow(sheen_lambda(cos_i, roughness), 1.0 + 2.0 * c4 * c4);
    return 1.0 / (1.0 + sheen_lambda(cos_o, roughness) + lambda_i);
}

// The sheen BRDF without its colour, for directions above the surface
fn sheen_brdf(wo: vec3<f32>, wi: vec3<f32>, roughness: f32) -> f32 {
    if (wo.z <= 1e-6 || wi.z <= 1e-6) {
        return 0.0;
    }
    let r = clamp(roughness, 1e-3, 1.0);
    let h = normalize(wo + wi);
    let sin2 = clamp(1.0 - h.z * h.z, 0.0, 1.0);
    let inv = 1.0 / r;
    let d = (2.0 + inv) * pow_or_zero(sin2, 0.5 * inv) / (2.0 * PI);
    return d * sheen_shadowing(wo.z, wi.z, r) * sheen_fresnel(clamp(dot(wo, h), 0.0, 1.0)) / (4.0 * wo.z * wi.z);
}

fn sheen_albedo(c: f32, roughness: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0) * 15.0;
    let y = clamp(roughness, 0.0, 1.0) * 15.0;
    let ix = u32(x);
    let iy = u32(y);
    let ix2 = min(ix + 1u, 15u);
    let iy2 = min(iy + 1u, 15u);
    let fx = x - f32(ix);
    let fy = y - f32(iy);
    let v1 = table(SHEEN_TABLE + iy * 16u + ix) * (1.0 - fx) + table(SHEEN_TABLE + iy * 16u + ix2) * fx;
    let v2 = table(SHEEN_TABLE + iy2 * 16u + ix) * (1.0 - fx) + table(SHEEN_TABLE + iy2 * 16u + ix2) * fx;
    return clamp(v1 * (1.0 - fy) + v2 * fy, 0.0, 1.0);
}

// How V-Ray's sheen dims the diffuse towards the light
fn sheen_light_dim(color: vec3<f32>, c: f32, roughness: f32) -> vec3<f32> {
    let y = clamp(roughness, 0.0, 1.0) * 15.0;
    let iy = u32(y);
    let iy2 = min(iy + 1u, 15u);
    let f = y - f32(iy);
    let average = table(SHEEN_TABLE + 256u + iy) * (1.0 - f) + table(SHEEN_TABLE + 256u + iy2) * f;
    return (vec3<f32>(1.0) - color * sheen_albedo(c, roughness)) / average;
}

// ------------------------------------------------------------------------------------------- the BSDF

struct M {
    base: vec3<f32>,
    diffuse_roughness: f32,
    specular: vec3<f32>,
    roughness: f32,
    ior: f32,
    metalness: f32,
    specular_weight: f32,
    openpbr: bool,
    energy: bool,
    multiple: vec3<f32>,
    refraction: vec3<f32>,
    refraction_roughness: f32,
    refraction_ior: f32,
    flags: u32,
    // Seen from inside a refracting surface (boa-ray-shade's `inside`): set by `set_side`
    inside: bool,
    coat_color: vec3<f32>,
    coat_amount: f32,
    coat_roughness: f32,
    coat_ior: f32,
    coat_darkening: f32,
    sheen_color: vec3<f32>,
    sheen_roughness: f32,
    sheen_weight: f32,
    film_thickness: f32,
    film_ior: f32,
    film_weight: f32,
    anisotropy: f32,
    // What of the surface is there
    opacity: vec3<f32>,
    // What it emits (set by `material_at`)
    emission: vec3<f32>,
}

// The side the surface is seen from: the back of a refracting surface is its inside, an opaque one's back just
// another front
fn set_side(m: ptr<function, M>, flip: bool) {
    (*m).inside = has(F_REFRACTION) && flip && max3((*m).refraction) > 0.0 && ((*m).flags & REFR_THIN) == 0u;
}

fn load_material(i: u32) -> M {
    let g = materials[i];
    var m: M;
    m.base = g.base.xyz;
    m.diffuse_roughness = g.base.w;
    m.specular = g.specular.xyz;
    m.roughness = g.specular.w;
    m.ior = g.params.x;
    m.metalness = g.params.y;
    m.specular_weight = g.params.z;
    m.openpbr = g.params.w > 0.5;
    m.energy = g.emission.w > 0.5;
    m.multiple = g.multiple.xyz;
    m.refraction = g.refraction.xyz;
    m.refraction_roughness = g.refraction.w;
    m.refraction_ior = g.medium.w;
    m.flags = g.depths.z;
    m.inside = false;
    m.coat_color = g.coat.xyz;
    m.coat_amount = g.coat.w;
    m.coat_roughness = g.coat2.x;
    m.coat_ior = g.coat2.y;
    m.coat_darkening = g.coat2.z;
    m.sheen_weight = g.coat2.w;
    m.sheen_color = g.sheen.xyz;
    m.sheen_roughness = g.sheen.w;
    m.film_thickness = g.film.x;
    m.film_ior = g.film.y;
    m.film_weight = g.film.z;
    m.anisotropy = g.film.w;
    m.opacity = g.opacity.xyz;
    return m;
}

fn glossy_cos(c: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.0, 1.0);
    let k = 0.1665 * r + 0.135 * r * r;
    return min(c + k * (1.0 - c * c), 1.0);
}

// OpenPBR's dielectric IOR ratio: against the coat where it is, the reflectivity scaled by specular_weight
fn openpbr_ior(m: M) -> f32 {
    let nb = max(m.ior, 1e-3);
    let c = clamp(m.coat_amount, 0.0, 1.0);
    let eta = nb + (nb / max(m.coat_ior, 1e-3) - nb) * c;
    let fs = ((1.0 - eta) / (1.0 + eta)) * ((1.0 - eta) / (1.0 + eta));
    let eps = select(-1.0, 1.0, eta - 1.0 >= 0.0) * sqrt(max(m.specular_weight, 0.0) * fs);
    return max((1.0 + eps) / max(1.0 - eps, 1e-4), 1e-3);
}

// How much a thin film covers: 0 with none
fn film_weight(m: M) -> f32 {
    return select(0.0, clamp(m.film_weight, 0.0, 1.0), has(F_FILM) && m.film_thickness > 0.0);
}

// Dielectric Fresnel for the reflection, through the thin film when there is one; on the inside of a refracting
// surface the internal one, total past the critical angle
fn dielectric_fresnel(m: M, c: f32) -> vec3<f32> {
    if (m.inside) {
        return vec3<f32>(fresnel_dielectric(c, 1.0 / max(m.refraction_ior, 1e-3)));
    }
    let ior = select(m.ior, openpbr_ior(m), m.openpbr);
    let bare = vec3<f32>(fresnel_dielectric(c, ior));
    let w = film_weight(m);
    if (w > 0.0) {
        let film = airy(c, vec3<f32>(ior), vec3<f32>(0.0), m.film_thickness, m.film_ior);
        return bare + (film - bare) * w;
    }
    return bare;
}

fn f82(m: M, c: f32) -> vec3<f32> {
    let f0 = clamp(m.base, vec3<f32>(0.0), vec3<f32>(1.0));
    let mu7 = 1.0 / 7.0;
    let s7 = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - mu7, 5.0);
    let edge = m.specular * s7;
    let mu = clamp(c, 0.0, 1.0);
    let s = f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - mu, 0.0), 5.0);
    let k = mu * pow(1.0 - mu, 6.0) / (mu7 * pow(1.0 - mu7, 6.0));
    return clamp(s - (s7 - edge) * k, vec3<f32>(0.0), vec3<f32>(1.0)) * m.specular_weight;
}

// The reflection's colour at incidence cosine c: dielectric Fresnel, blended towards the conductor's by
// metalness (a metal under a thin film is Gulbrandsen's conductor seen through it)
fn reflectance(m: M, c: f32) -> vec3<f32> {
    // Nothing on the inside of a refracting surface unless it reflects on its back
    if (m.inside && (m.flags & REFR_BACK) == 0u) {
        return vec3<f32>(0.0);
    }
    let dielectric = m.specular * dielectric_fresnel(m, c);
    let k = clamp(m.metalness, 0.0, 1.0);
    if (k > 0.0) {
        let w = film_weight(m);
        let nk = gulbrandsen(m.base, m.specular);
        var bare = vec3<f32>(0.0);
        if (w < 1.0) {
            if (m.openpbr) {
                bare = f82(m, c);
            } else {
                bare = fresnel_conductor(c, nk);
            }
        }
        var conductor = bare;
        if (w > 0.0) {
            conductor = bare + (airy(c, nk.n, nk.k2, m.film_thickness, m.film_ior) - bare) * w;
        }
        return dielectric + (conductor - dielectric) * k;
    }
    return dielectric;
}

// The reflection's GGX α across and along the tangent: V-Ray's anisotropy stretches by A = 1/(1 − v) for v > 0
// and A = 1 + v below, keeping the geometric mean (boa-ray-shade's `Ggx::anisotropic`)
fn ggx_alpha(m: M) -> vec2<f32> {
    let r = clamp(m.roughness, 0.0, 1.0);
    let alpha = max(r * r, 1e-4);
    let v = clamp(m.anisotropy, -0.99, 0.99);
    if (!has(F_ANISO) || v == 0.0) {
        return vec2<f32>(alpha);
    }
    let a = select(1.0 + v, 1.0 / (1.0 - v), v > 0.0);
    return vec2<f32>(alpha * a, alpha / a);
}

fn coat_alpha(m: M) -> vec2<f32> {
    let r = clamp(m.coat_roughness, 0.0, 1.0);
    return vec2<f32>(max(r * r, 1e-4));
}

// The roughness whose energy loss an anisotropic reflection has: by its axes' mean square α
fn effective_roughness(m: M) -> f32 {
    if (!has(F_ANISO) || m.anisotropy == 0.0) {
        return m.roughness;
    }
    let a = ggx_alpha(m);
    return sqrt(sqrt(0.5 * (a.x * a.x + a.y * a.y)));
}

// A metal's multiple-scattering share (boa-ray-shade's `metal_multiple_scattering`): worked out on the host for a
// material's constants, here for one whose maps changed it
fn metal_multiple(m: M) -> vec3<f32> {
    if (m.metalness <= 0.0) {
        return vec3<f32>(0.0);
    }
    let er = effective_roughness(m);
    var e_avg = 0.0;
    for (var i = 0u; i < 32u; i++) {
        let mu = (f32(i) + 0.5) / 32.0;
        e_avg += albedo_e(er, mu) * mu;
    }
    e_avg = 2.0 * e_avg / 32.0;
    var f_avg = vec3<f32>(0.0);
    for (var i = 0u; i < 16u; i++) {
        let mu = (f32(i) + 0.5) / 16.0;
        f_avg += reflectance(m, mu) * mu;
    }
    f_avg *= 2.0 / 16.0;
    return f_avg * e_avg / max(vec3<f32>(1.0) - f_avg * (1.0 - e_avg), vec3<f32>(1e-4));
}

// OpenPBR's coat darkening: the base under a coat loses light to reflections inside it, per channel by the base's
// own albedo, moderated by coat_darkening (boa-ray-shade's `coat_darkening_factor`)
fn coat_darkening_factor(m: M, c_view: f32) -> vec3<f32> {
    let c = clamp(m.coat_amount, 0.0, 1.0);
    let delta = clamp(m.coat_darkening, 0.0, 1.0);
    if (!has(F_COAT) || c * delta <= 0.0) {
        return vec3<f32>(1.0);
    }
    let eta_c = max(m.coat_ior, 1.0 + 1e-3);
    let average_fresnel = log((10893.0 * eta_c - 1438.2) / (-774.4 * eta_c * eta_c + 10212.0 * eta_c + 1.0));
    let k_rough = 1.0 - (1.0 - clamp(average_fresnel, 0.0, 1.0)) / (eta_c * eta_c);
    let k_smooth = fresnel_dielectric(c_view, eta_c);
    let r = clamp(m.roughness, 0.0, 1.0);
    let eta = openpbr_ior(m);
    let fs = clamp(((1.0 - eta) / (1.0 + eta)) * ((1.0 - eta) / (1.0 + eta)) * m.specular_weight, 0.0, 1.0);
    let k_m = clamp(m.metalness, 0.0, 1.0);
    let r_base = (1.0 + (r - 1.0) * fs) * (1.0 - k_m) + r * k_m;
    let k = k_smooth + (k_rough - k_smooth) * r_base;
    let dielectric = vec3<f32>(fs) + vec3<f32>(1.0 - fs) * m.base;
    let base_albedo = dielectric * (1.0 - k_m) + m.base * k_m;
    let darkened = vec3<f32>(1.0 - k) / max(vec3<f32>(1.0) - clamp(base_albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * k, vec3<f32>(1e-4));
    return vec3<f32>(1.0) + (darkened - vec3<f32>(1.0)) * (c * delta);
}

struct W {
    base: vec3<f32>,
    specular: vec3<f32>,
    refraction: vec3<f32>,
    sheen: vec3<f32>,
    coat: f32,
    // What the coat lets through, for the lobes below it
    coat_dim: vec3<f32>,
    // What the coat lobe keeps under what's above it (fuzz, in OpenPBR)
    coat_scale: f32,
}

// The lobes' weights seen from wo (boa-ray-shade's `weights` and `openpbr_weights`)
fn weights(m: M, wo: vec3<f32>) -> W {
    let c = glossy_cos(wo.z, m.roughness);
    var dielectric = m.specular * dielectric_fresnel(m, c);
    if (m.inside && (m.flags & REFR_BACK) == 0u) {
        dielectric = vec3<f32>(0.0);
    }
    let k = clamp(m.metalness, 0.0, 1.0);
    let specular = reflectance(m, wo.z);
    let through = (1.0 - k) * max(vec3<f32>(1.0) - dielectric, vec3<f32>(0.0));
    let refraction = select(vec3<f32>(0.0), m.refraction * through, has(F_REFRACTION));
    let coat_eta = select(m.coat_ior, 1.0 / max(m.refraction_ior, 1e-3), m.inside);
    let has_sheen = has(F_SHEEN) && max3(m.sheen_color) > 0.0 && m.sheen_roughness > 1e-5;
    var w: W;
    if (m.openpbr) {
        let base = m.base * (through - refraction);
        var coat = 0.0;
        var below = vec3<f32>(1.0);
        if (has(F_COAT) && m.coat_amount > 0.0) {
            let ca = clamp(m.coat_amount, 0.0, 1.0);
            let f = fresnel_dielectric(wo.z, coat_eta);
            coat = ca * f;
            below = (vec3<f32>(1.0 - ca) + m.coat_color * (ca * (1.0 - f))) * coat_darkening_factor(m, wo.z);
        }
        // Fuzz over everything, untinted: what it doesn't reflect passes on
        var fuzz = 1.0;
        w.sheen = vec3<f32>(0.0);
        if (has_sheen) {
            fuzz = max(1.0 - clamp(m.sheen_weight, 0.0, 1.0) * sheen_albedo(wo.z, m.sheen_roughness), 0.0);
            w.sheen = m.sheen_color;
        }
        below *= fuzz;
        w.base = base * below;
        w.specular = specular * below;
        w.refraction = refraction * below;
        w.coat = coat * fuzz;
        w.coat_dim = below;
        w.coat_scale = fuzz;
        return w;
    }
    let left = through - refraction;
    var base = m.base * left;
    var sheen = vec3<f32>(0.0);
    if (has_sheen) {
        base *= vec3<f32>(1.0) - m.sheen_color * sheen_albedo(wo.z, m.sheen_roughness);
        sheen = m.sheen_color * left;
    }
    var coat = 0.0;
    var coat_dim = vec3<f32>(1.0);
    if (has(F_COAT) && m.coat_amount > 0.0) {
        let f = fresnel_dielectric(wo.z, coat_eta);
        coat = m.coat_amount * f;
        coat_dim = vec3<f32>(1.0 - m.coat_amount) + m.coat_color * (m.coat_amount * (1.0 - f));
    }
    w.base = base * coat_dim;
    w.specular = specular * coat_dim;
    w.refraction = refraction * coat_dim;
    w.sheen = sheen * coat_dim;
    w.coat = coat;
    w.coat_dim = coat_dim;
    w.coat_scale = 1.0;
    return w;
}

// `wo` refracted through a microfacet of normal `h`, relative index `eta`; w = 0 past the critical angle
fn refract_about(wo: vec3<f32>, h: vec3<f32>, eta: f32) -> vec4<f32> {
    let cos_i = dot(wo, h);
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if (sin2_t >= 1.0) {
        return vec4<f32>(0.0);
    }
    let cos_t = sqrt(1.0 - sin2_t);
    return vec4<f32>(normalize(h * (cos_i / eta - cos_t) - wo / eta), 1.0);
}

// Where the refraction goes from wo: straight on through a thin wall; bent by Snell's law; back up past the
// critical angle
fn refracted_dir(m: M, wo: vec3<f32>) -> vec3<f32> {
    if ((m.flags & REFR_THIN) != 0u) {
        return -wo;
    }
    let ior = max(m.refraction_ior, 1e-3);
    let r = refract_about(wo, vec3<f32>(0.0, 0.0, 1.0), select(ior, 1.0 / ior, m.inside));
    if (r.w > 0.0) {
        return r.xyz;
    }
    return vec3<f32>(-wo.x, -wo.y, wo.z);
}

// V-Ray's rough refraction is a Phong lobe around the refracted direction: its exponent
fn refraction_exponent(m: M) -> f32 {
    let r = clamp(m.refraction_roughness, 1e-4, 1.0);
    return max(1.0 / pow(r, 3.5) - 1.0, 0.0);
}

fn refraction_density(m: M, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    let c = dot(wi, refracted_dir(m, wo));
    if (c <= 0.0) {
        return 0.0;
    }
    let k = refraction_exponent(m);
    return (k + 1.0) / (2.0 * PI) * pow(c, k);
}

// GGX with α across (x) and along (y) the frame's tangent
fn ggx_d(a: vec2<f32>, h: vec3<f32>) -> f32 {
    let a2 = a.x * a.y;
    let denom = h.z * h.z * a2 + h.x * h.x * (a.y / a.x) + h.y * h.y * (a.x / a.y);
    return a2 / max(PI * denom * denom, 1.17549435e-38);
}

fn ggx_g1(a: vec2<f32>, v: vec3<f32>) -> f32 {
    let c2 = v.z * v.z;
    if (c2 <= 0.0) {
        return 1.0;
    }
    let a2_tan2 = (v.x * v.x * a.x * a.x + v.y * v.y * a.y * a.y) / c2;
    return 1.0 / (1.0 + 0.5 * (-1.0 + sqrt(1.0 + a2_tan2)));
}

fn ggx_vndf(a: vec2<f32>, wo: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let vh = normalize(vec3<f32>(a.x * wo.x, a.y * wo.y, wo.z));
    let len2 = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if (len2 > 0.0) {
        t1 = vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(len2);
    }
    let t2 = cross(vh, t1);
    let r = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    let p1 = r * cos(phi);
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * r * sin(phi);
    let nh = t1 * p1 + t2 * p2 + vh * sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    return normalize(vec3<f32>(a.x * nh.x, a.y * nh.y, max(nh.z, 1e-6)));
}

fn ggx_reflection_pdf(a: vec2<f32>, wo: vec3<f32>, h: vec3<f32>) -> f32 {
    if (wo.z <= 0.0) {
        return 0.0;
    }
    return ggx_g1(a, wo) * ggx_d(a, h) / (4.0 * wo.z);
}

fn oren_nayar(m: M, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    if (m.diffuse_roughness <= 1e-6) {
        return 1.0;
    }
    let s = m.diffuse_roughness * m.diffuse_roughness;
    let a = 1.0 - 0.5 * s / (s + 0.33);
    let b = 0.45 * s / (s + 0.09);
    let sin_o = sqrt(max(1.0 - wo.z * wo.z, 0.0));
    let sin_i = sqrt(max(1.0 - wi.z * wi.z, 0.0));
    var cos_phi = 1.0;
    if (sin_o * sin_i >= 1e-6) {
        cos_phi = max((wo.x * wi.x + wo.y * wi.y) / (sin_o * sin_i), 0.0);
    }
    var sin_alpha: f32;
    var tan_beta: f32;
    if (wo.z < wi.z) {
        sin_alpha = sin_o;
        tan_beta = sin_i / max(wi.z, 1e-6);
    } else {
        sin_alpha = sin_i;
        tan_beta = sin_o / max(wo.z, 1e-6);
    }
    return a + b * cos_phi * sin_alpha * tan_beta;
}

struct Lobes {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
}

// The BSDF's diffuse part and everything else (reflection, coat, sheen, refraction), for lights limited to one
// `w` the weights seen from wo: every evaluation at a hit shares them, so they are worked out once (each call
// working them out again cost the GPU a quarter of its time)
fn eval_lobes(m: M, w: W, wo: vec3<f32>, wi: vec3<f32>) -> Lobes {
    var l: Lobes;
    l.diffuse = vec3<f32>(0.0);
    l.specular = vec3<f32>(0.0);
    if (wo.z <= 0.0) {
        return l;
    }
    // The rough refraction, on either side of the surface: its value over its density is its weight
    if (has(F_REFRACTION) && max3(w.refraction) > 0.0 && m.refraction_roughness >= SMOOTH_REFRACTION) {
        l.specular = w.refraction * (refraction_density(m, wo, wi) / max(abs(wi.z), 1e-6));
    }
    if (wi.z <= 0.0) {
        return l;
    }
    var f = w.base / PI * oren_nayar(m, wo, wi);
    let h = normalize(wo + wi);
    if (max3(w.specular) > 0.0) {
        let a = ggx_alpha(m);
        // Fresnel at the microfacet, under the coat
        var lobe = reflectance(m, clamp(dot(wo, h), 0.0, 1.0)) * w.coat_dim * (ggx_d(a, h) * ggx_g1(a, wo) * ggx_g1(a, wi) / (4.0 * wo.z * wi.z));
        if (m.energy) {
            let e = max(albedo_e(effective_roughness(m), wo.z), 1e-3);
            let k = clamp(m.metalness, 0.0, 1.0);
            lobe *= vec3<f32>((1.0 - k) / e) + (vec3<f32>(1.0) + m.multiple * ((1.0 - e) / e)) * k;
        }
        l.specular += lobe;
    }
    if (has(F_COAT) && w.coat > 0.0) {
        let a = coat_alpha(m);
        let fresnel = m.coat_amount * w.coat_scale * fresnel_dielectric(clamp(dot(wo, h), 0.0, 1.0), m.coat_ior);
        // The coat is a dielectric: its single-scattering loss restored in full
        var compensation = 1.0;
        if (m.energy) {
            compensation = 1.0 / max(albedo_e(m.coat_roughness, wo.z), 1e-3);
        }
        l.specular += vec3<f32>(fresnel * compensation * ggx_d(a, h) * ggx_g1(a, wo) * ggx_g1(a, wi) / (4.0 * wo.z * wi.z));
    }
    if (has(F_SHEEN) && max3(w.sheen) > 0.0) {
        // V-Ray's sheen dims the diffuse by its albedo towards the light as well
        if (!m.openpbr) {
            f *= sheen_light_dim(m.sheen_color, wi.z, m.sheen_roughness);
        }
        l.specular += w.sheen * sheen_brdf(wo, wi, m.sheen_roughness);
    }
    l.diffuse = f;
    return l;
}

// The chances of the diffuse, reflection, coat, sheen and refraction lobes (boa-ray-shade's `chances`): by weight,
// none under 0.1 if it has any, what the small ones take coming from the large ones
fn chances(m: M, wo: vec3<f32>, w: W) -> array<f32, 5> {
    var p = array<f32, 5>(
        luminance(w.base),
        luminance(w.specular),
        w.coat,
        select(0.0, luminance(w.sheen) * sheen_albedo(wo.z, m.sheen_roughness), has(F_SHEEN) && max3(w.sheen) > 0.0),
        luminance(w.refraction),
    );
    let total = p[0] + p[1] + p[2] + p[3] + p[4];
    if (total <= 0.0) {
        return p;
    }
    let floor_ = 0.1;
    var raised = 0.0;
    var large = 0.0;
    for (var i = 0; i < 5; i++) {
        p[i] /= total;
        if (p[i] > 0.0 && p[i] < floor_) {
            p[i] = floor_;
            raised += floor_;
        } else if (p[i] > 0.0) {
            large += p[i];
        }
    }
    if (raised > 0.0 && large > 0.0) {
        let scale = (1.0 - raised) / large;
        for (var i = 0; i < 5; i++) {
            if (p[i] > floor_) {
                p[i] *= scale;
            }
        }
    }
    return p;
}

fn bsdf_pdf(m: M, p: array<f32, 5>, wo: vec3<f32>, wi: vec3<f32>) -> f32 {
    if (wo.z <= 0.0) {
        return 0.0;
    }
    var pdf = 0.0;
    if (wi.z > 0.0) {
        pdf += p[0] * wi.z / PI;
        let h = normalize(wo + wi);
        if (p[1] > 0.0) {
            pdf += p[1] * ggx_reflection_pdf(ggx_alpha(m), wo, h);
        }
        if (has(F_COAT) && p[2] > 0.0) {
            pdf += p[2] * ggx_reflection_pdf(coat_alpha(m), wo, h);
        }
        if (has(F_SHEEN) && p[3] > 0.0) {
            pdf += p[3] / (2.0 * PI);
        }
    }
    if (has(F_REFRACTION) && p[4] > 0.0 && m.refraction_roughness >= SMOOTH_REFRACTION) {
        pdf += p[4] * refraction_density(m, wo, wi);
    }
    return pdf;
}

// Sampled lobes
const LOBE_DIFFUSE: u32 = 0u;
const LOBE_REFLECTION: u32 = 1u;
const LOBE_REFRACTION: u32 = 2u;
const LOBE_COAT: u32 = 3u;
const LOBE_SHEEN: u32 = 4u;

struct Sample {
    wi: vec3<f32>,
    f: vec3<f32>,
    pdf: f32,
    lobes: Lobes,
    // LOBE_*
    lobe: u32,
    ok: bool,
    // A perfectly smooth refraction, which light sampling can't reach: pdf is the lobe's chance
    delta: bool,
    // Crossed into or out of the surface's inside
    crossed: bool,
}

fn sample_bsdf(m: M, w: W, p: array<f32, 5>, wo: vec3<f32>, u_lobe: f32, u: vec2<f32>) -> Sample {
    var s: Sample;
    s.ok = false;
    s.delta = false;
    s.crossed = false;
    if (wo.z <= 0.0) {
        return s;
    }
    // boa-ray-shade's order: reflection, coat, sheen, refraction, then the diffuse
    let to_coat = p[1] + p[2];
    let to_sheen = to_coat + p[3];
    let at = to_sheen + p[4];
    if (u_lobe < p[1]) {
        let h = ggx_vndf(ggx_alpha(m), wo, u);
        s.wi = -wo + 2.0 * dot(wo, h) * h;
        s.lobe = LOBE_REFLECTION;
    } else if (has(F_COAT) && u_lobe < to_coat) {
        let h = ggx_vndf(coat_alpha(m), wo, u);
        s.wi = -wo + 2.0 * dot(wo, h) * h;
        s.lobe = LOBE_COAT;
    } else if (has(F_SHEEN) && u_lobe < to_sheen) {
        let r = sqrt(max(1.0 - u.x * u.x, 0.0));
        let phi = 2.0 * PI * u.y;
        s.wi = vec3<f32>(r * cos(phi), r * sin(phi), max(u.x, 1e-6));
        s.lobe = LOBE_SHEEN;
    } else if (has(F_REFRACTION) && u_lobe < at) {
        // The refraction (boa-ray-shade's `sample_refraction`): a Phong lobe around the refracted direction
        let sharp = m.refraction_roughness < SMOOTH_REFRACTION;
        var wi = refracted_dir(m, wo);
        if (!sharp) {
            let c = pow(max(u.x, 1e-9), 1.0 / (refraction_exponent(m) + 1.0));
            let sn = sqrt(max(1.0 - c * c, 0.0));
            let phi = 2.0 * PI * u.y;
            wi = to_world(basis(wi), vec3<f32>(sn * cos(phi), sn * sin(phi), c));
        }
        if (wi.z == 0.0) {
            return s;
        }
        s.wi = wi;
        s.lobe = LOBE_REFRACTION;
        // Past the critical angle the ray stays on this side
        s.crossed = wi.z < 0.0 && (m.flags & REFR_THIN) == 0u;
        if (sharp) {
            s.f = w.refraction / max(abs(wi.z), 1e-6);
            s.pdf = p[4];
            s.lobes.diffuse = vec3<f32>(0.0);
            s.lobes.specular = s.f;
            s.delta = true;
            s.ok = s.pdf > 0.0;
            return s;
        }
    } else {
        s.wi = cosine_hemisphere(u);
        s.lobe = LOBE_DIFFUSE;
    }
    if (s.lobe != LOBE_REFRACTION && s.wi.z <= 0.0) {
        return s;
    }
    s.pdf = bsdf_pdf(m, p, wo, s.wi);
    if (s.pdf <= 0.0) {
        return s;
    }
    s.lobes = eval_lobes(m, w, wo, s.wi);
    s.f = s.lobes.diffuse + s.lobes.specular;
    s.ok = true;
    return s;
}

// Everything the surface reflects seen from wo, refraction included: the denoiser's albedo guide
fn material_albedo(w: W) -> vec3<f32> {
    return min(w.base + w.specular + w.refraction + w.sheen + vec3<f32>(w.coat), vec3<f32>(1.0));
}

// ------------------------------------------------------------------------------------------- textures

fn param(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(data[frame.data_at.z + i]);
}

fn wrapped(t: f32, w: u32) -> f32 {
    if (w == 1u) {
        return clamp(t, 0.0, 1.0);
    }
    if (w == 2u) {
        // 3ds Max's mirror tiling: the image over 0..0.5, mirrored over 0.5..1
        let x = 2.0 * t - 2.0 * floor(t);
        return 1.0 - abs(x - 1.0);
    }
    return t - floor(t);
}

fn texel(base: u32, i: u32) -> vec4<f32> {
    let t = texels[base + i];
    return vec4<f32>(unpack2x16float(t.x), unpack2x16float(t.y));
}

// boa-ray-cpu's `sample_pixels`: bilinear, UV (0, 0) the image's bottom-left corner; a plain repeating map wraps its
// pixels (no seam), otherwise coordinates fold into 0..1, are cropped, and the lookup clamps at the edges
fn sample_level(header: vec4<u32>, at: vec3<f32>, flags: u32, crop: vec4<f32>) -> vec3<f32> {
    let base = header.x;
    let w = i32(header.y);
    let h = i32(header.z);
    let wu = flags & 3u;
    let wv = (flags >> 2u) & 3u;
    let cropped = (flags & 16u) != 0u;
    let seamless = !cropped && wu == 0u && wv == 0u;
    var u = at.x;
    var v = at.y;
    if (!seamless) {
        u = wrapped(u, wu);
        v = wrapped(v, wv);
        if (cropped) {
            u = crop.x + u * crop.z;
            v = (1.0 - crop.y - crop.w) + v * crop.w;
        }
    }
    let x = u * f32(w) - 0.5;
    let y = (1.0 - v) * f32(h) - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let fx = x - x0;
    let fy = y - y0;
    var c = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        var xi = i32(x0) + (k & 1);
        var yi = i32(y0) + (k >> 1);
        if (seamless) {
            xi = ((xi % w) + w) % w;
            yi = ((yi % h) + h) % h;
        } else {
            xi = clamp(xi, 0, w - 1);
            yi = clamp(yi, 0, h - 1);
        }
        let wx = select(1.0 - fx, fx, (k & 1) == 1);
        let wy = select(1.0 - fy, fy, (k >> 1) == 1);
        c += texel(base, u32(yi * w + xi)) * (wx * wy);
    }
    return c.xyz;
}

// Where the camera sees the surface, how a step of one pixel right and one down moves its UVW (boa-ray-cpu's
// `uv_footprint`, from the ray differentials): bitmaps filter over it. Zero elsewhere: unfiltered.
var<private> fp_x: vec3<f32>;
var<private> fp_y: vec3<f32>;

// A bitmap at `at`: bilinear, or trilinear between its mip levels at the level the footprint asks for (boa-ray-cpu's
// `level_of_detail` and `trilinear`) when `blur` is above 0. `m` maps UVW footprints into the bitmap's own.
fn bitmap(img: u32, at: vec3<f32>, flags: u32, crop: vec4<f32>, blur: f32, m: mat3x3<f32>) -> vec3<f32> {
    let header = data[frame.data_at.w + img];
    let count = header.w >> 24u;
    if (blur <= 0.0 || count == 0u || (all(fp_x == vec3<f32>(0.0)) && all(fp_y == vec3<f32>(0.0)))) {
        return sample_level(header, at, flags, crop);
    }
    let cw = select(1.0, crop.z, (flags & 16u) != 0u);
    let ch = select(1.0, crop.w, (flags & 16u) != 0u);
    let su = f32(header.y) * cw * select(1.0, 2.0, (flags & 3u) == 2u);
    let sv = f32(header.z) * ch * select(1.0, 2.0, ((flags >> 2u) & 3u) == 2u);
    let dx = m * fp_x;
    let dy = m * fp_y;
    let width = max(length(vec2<f32>(dx.x * su, dx.y * sv)), length(vec2<f32>(dy.x * su, dy.y * sv))) * blur * 0.8;
    if (!(width > 1.0) || width > F32_MAX) {
        return sample_level(header, at, flags, crop);
    }
    let lod = min(log2(width), f32(count));
    let k = u32(floor(lod));
    let t = lod - f32(k);
    let first = header.w & 0xffffffu;
    var a: vec3<f32>;
    if (k == 0u) {
        a = sample_level(header, at, flags, crop);
    } else {
        a = sample_level(data[frame.data_at.w + first + min(k - 1u, count - 1u)], at, flags, crop);
    }
    if (t <= 0.0) {
        return a;
    }
    let b = sample_level(data[frame.data_at.w + first + min(k, count - 1u)], at, flags, crop);
    return mix(a, b, t);
}

// One map's program, postfix over a value stack (crates/boa-ray-gpu/src/textures.rs compiles them)
// What textures see of the point (boa-ray-cpu's `texture::Shading`), set before a material's maps run (`set_texture_point`)
var<private> tex_prim: u32;
// the placement record it was met through
var<private> tex_inst: u32;
// The placement the triangle belongs to (tex_inst's own, or under the flat record its triangle's)
var<private> tex_obj: u32;
// The world position, the geometric normal facing the viewer, the way to the viewer, the barycentrics
var<private> tex_p: vec3<f32>;
var<private> tex_n: vec3<f32>;
var<private> tex_view: vec3<f32>;
var<private> tex_bary: vec3<f32>;
// Dirt traces its rays only where the path shades (not for shadow rays or light samples)
var<private> tex_dirt: bool;
// The triangle's mesh lacks the UV channel its textures read (set with the point, or by the path)
var<private> tex_no_uv: bool;
// A bump's lookups: object space reads the world point and multi/sub material ID 0, as boa-ray-cpu's `bumped` has them
var<private> tex_bump: bool;
// Inside a triplanar projection: every child reads `tex_proj` whatever channel it names, its footprint the
// projection's (boa-ray-cpu's `Texture::Triplanar`)
var<private> tex_override: bool;
var<private> tex_proj: vec3<f32>;
var<private> tri_w: vec3<f32>;
var<private> tri_q: vec3<f32>;
var<private> tri_px: vec3<f32>;
var<private> tri_py: vec3<f32>;
var<private> tri_saved_x: vec3<f32>;
var<private> tri_saved_y: vec3<f32>;
// How the point moves one pixel right and one down in the world, where the camera sees it (0 elsewhere)
var<private> fpw_x: vec3<f32>;
var<private> fpw_y: vec3<f32>;

// `view` towards the viewer; zero where nothing looks (a shadow ray, a light sample): the normal stands in
fn set_texture_point(inst: u32, prim: u32, u: f32, v: f32, view: vec3<f32>, dirt: bool) {
    let tri = world_tri(inst, prim);
    let ng = world_ng(inst, prim);
    tex_prim = prim;
    tex_inst = inst;
    tex_obj = attr_of(inst, prim);
    tex_p = tri.v0.xyz + tri.e1.xyz * u + tri.e2.xyz * v;
    tex_bary = vec3<f32>(1.0 - u - v, u, v);
    let looked = any(view != vec3<f32>(0.0));
    tex_view = select(ng, view, looked);
    tex_n = select(ng, -ng, looked && dot(view, ng) < 0.0);
    tex_dirt = dirt;
}

// A texture's coordinates: the mesh's UVW, the object's space, the world's
fn tex_coords(src: u32, uvw: vec3<f32>) -> vec3<f32> {
    if ((has(F_TRIPLANAR) || has(F_LIGHT_TEXTURES)) && tex_override) {
        return tex_proj;
    }
    if (src == 2u || (src == 1u && tex_bump)) {
        return tex_p;
    }
    if (has(F_OBJECT_SPACE) && src == 1u && !tex_bump) {
        return to_object_point(placement(tex_obj), tex_p);
    }
    return uvw;
}

fn xform_point(at: u32, p: vec3<f32>) -> vec3<f32> {
    let q = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(param(at), q), dot(param(at + 1u), q), dot(param(at + 2u), q));
}

fn xform_vector(at: u32, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(param(at).xyz, d), dot(param(at + 1u).xyz, d), dot(param(at + 2u).xyz, d));
}

// A number from 0 to 1 for a tile and which of its draws this is (boa-ray-cpu's `tile_random`)
fn tile_random(seed: u32, x: i32, y: i32, draw: u32) -> f32 {
    var h = bitcast<u32>(x) * 0x8DA6B343u + bitcast<u32>(y) * 0xD8163841u + seed * 0xCB1AB31Fu + draw * 0x9E3779B1u;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    h *= 0x297A2D39u;
    h ^= h >> 15u;
    return f32(h) / 4294967295.0;
}

// A bitmap whose tiles are each placed at random: the tile the point is in, blended near an edge with what the
// neighbour across it would show there (boa-ray-cpu's `randomized`); its settings in four params from `r`
fn randomized(img: u32, at: vec3<f32>, flags: u32, crop: vec4<f32>, blur: f32, m: mat3x3<f32>, r: u32) -> vec3<f32> {
    let r0 = param(r);
    let r1 = param(r + 1u);
    let r2 = param(r + 2u);
    let r3 = param(r + 3u);
    let seed = bitcast<u32>(r0.x);
    let tile = floor(at.xy);
    let fr = at.xy - tile;
    let near = select(vec2<f32>(1.0) - fr, fr, fr < vec2<f32>(0.5));
    let side = select(vec2<i32>(1), vec2<i32>(-1), fr < vec2<f32>(0.5));
    var share = vec2<f32>(0.0);
    if (r0.y > 0.0) {
        share = select(vec2<f32>(0.0), 0.5 * (vec2<f32>(1.0) - near / r0.y), near < vec2<f32>(r0.y));
    }
    var c = vec3<f32>(0.0);
    // This tile, the neighbour across x, across y, across both: one lookup site for the four
    for (var k = 0u; k < 4u; k++) {
        let across = vec2<u32>(k & 1u, k >> 1u);
        if ((across.x == 1u && share.x <= 0.0) || (across.y == 1u && share.y <= 0.0)) {
            continue;
        }
        let w = select(vec2<f32>(1.0) - share, share, across == vec2<u32>(1u));
        let x = i32(tile.x) + select(0, side.x, across.x == 1u);
        let y = i32(tile.y) + select(0, side.y, across.y == 1u);
        let angle = r2.x + (r2.y - r2.x) * tile_random(seed, x, y, 0u);
        let su = max(r2.z + (r2.w - r2.z) * tile_random(seed, x, y, 1u), 1e-3);
        let sv = max(r3.x + (r3.y - r3.x) * tile_random(seed, x, y, 2u), 1e-3);
        let ou = r1.x + (r1.y - r1.x) * tile_random(seed, x, y, 3u);
        let ov = r1.z + (r1.w - r1.z) * tile_random(seed, x, y, 4u);
        // About the tile's own centre, wherever the point lies from it
        var q = at.xy - vec2<f32>(f32(x), f32(y)) - vec2<f32>(0.5);
        if (r0.z > 0.5 && tile_random(seed, x, y, 5u) < 0.5) {
            q.x = -q.x;
        }
        if (r0.w > 0.5 && tile_random(seed, x, y, 6u) < 0.5) {
            q.y = -q.y;
        }
        let s = sin(angle);
        let co = cos(angle);
        let rot = vec2<f32>(co * q.x - s * q.y, s * q.x + co * q.y);
        let look = vec3<f32>(0.5 + rot.x / su + ou, 0.5 + rot.y / sv + ov, at.z);
        c += bitmap(img, look, flags, crop, blur, m) * (w.x * w.y);
    }
    return c;
}

// Classic Perlin gradient noise with unit gradients (boa-ray-cpu's `perlin`)
fn perlin_lattice(x: i32, y: i32, z: i32, d: vec3<f32>) -> f32 {
    var h = bitcast<u32>(x) * 0x8DA6B343u + bitcast<u32>(y) * 0xD8163841u + bitcast<u32>(z) * 0xCB1AB31Fu;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12u;
    var uv: vec2<f32>;
    switch (h & 3u) {
        case 0u: { uv = d.xy; }
        case 1u: { uv = d.yz; }
        case 2u: { uv = d.zx; }
        default: { uv = d.xz; }
    }
    return 0.70710678 * (select(uv.x, -uv.x, (h & 4u) != 0u) + select(uv.y, -uv.y, (h & 8u) != 0u));
}

fn perlin(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let d = p - i;
    let x = i32(i.x);
    let y = i32(i.y);
    let z = i32(i.z);
    let f = d * d * d * (d * (d * 6.0 - 15.0) + 10.0);
    let c000 = perlin_lattice(x, y, z, d);
    let c100 = perlin_lattice(x + 1, y, z, d - vec3<f32>(1.0, 0.0, 0.0));
    let c010 = perlin_lattice(x, y + 1, z, d - vec3<f32>(0.0, 1.0, 0.0));
    let c110 = perlin_lattice(x + 1, y + 1, z, d - vec3<f32>(1.0, 1.0, 0.0));
    let c001 = perlin_lattice(x, y, z + 1, d - vec3<f32>(0.0, 0.0, 1.0));
    let c101 = perlin_lattice(x + 1, y, z + 1, d - vec3<f32>(1.0, 0.0, 1.0));
    let c011 = perlin_lattice(x, y + 1, z + 1, d - vec3<f32>(0.0, 1.0, 1.0));
    let c111 = perlin_lattice(x + 1, y + 1, z + 1, d - vec3<f32>(1.0));
    let a = mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y);
    let b = mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y);
    return mix(a, b, f.z);
}

fn to_hsv(c: vec3<f32>) -> vec3<f32> {
    let mx = max3(c);
    let d = mx - min(min(c.x, c.y), c.z);
    var h = 0.0;
    if (d > 0.0) {
        if (mx == c.x) {
            let r = (c.y - c.z) / d;
            h = (r - 6.0 * floor(r / 6.0)) / 6.0;
        } else if (mx == c.y) {
            h = ((c.z - c.x) / d + 2.0) / 6.0;
        } else {
            h = ((c.x - c.y) / d + 4.0) / 6.0;
        }
    }
    return vec3<f32>(h, select(0.0, d / mx, mx > 0.0), mx);
}

fn from_hsv(hsv: vec3<f32>) -> vec3<f32> {
    let h6 = (hsv.x - floor(hsv.x)) * 6.0;
    let n = vec3<f32>(5.0, 3.0, 1.0) + vec3<f32>(h6);
    let k = n - 6.0 * floor(n / 6.0);
    return vec3<f32>(hsv.z) - hsv.z * hsv.y * clamp(min(k, vec3<f32>(4.0) - k), vec3<f32>(0.0), vec3<f32>(1.0));
}

// 3ds Max Color Correction's saturation: HSL saturation scaled, lightness kept (boa-ray-cpu's `saturate_hsl`)
fn saturate_hsl(c: vec3<f32>, amount: f32) -> vec3<f32> {
    let mx = max3(c);
    let mn = min(min(c.x, c.y), c.z);
    let l = 0.5 * (mx + mn);
    let chroma = mx - mn;
    if (chroma <= 0.0) {
        return c;
    }
    let s = chroma / max(1.0 - abs(2.0 * l - 1.0), 1e-6);
    let k = max(clamp(s * (1.0 + amount), 0.0, 1.0) / s, 0.0);
    return vec3<f32>(l) + (c - vec3<f32>(l)) * k;
}

// One channel of 3ds Max's Composite blend modes, b below and f over it (boa-ray-cpu's `blend`)
fn blend1(mode: u32, b: f32, f: f32) -> f32 {
    switch (mode) {
        case 0u: { return f; }
        case 1u: { return 0.5 * (b + f); }
        case 2u, 11u: { return b + f; }
        case 3u: { return b - f; }
        case 4u: { return min(b, f); }
        case 5u: { return b * f; }
        case 6u: { return select(0.0, 1.0 - (1.0 - b) / f, f > 0.0); }
        case 7u: { return b + f - 1.0; }
        case 8u: { return max(b, f); }
        case 9u: { return 1.0 - (1.0 - b) * (1.0 - f); }
        case 10u: { return select(1.0, b / (1.0 - f), f < 1.0); }
        case 12u: { return 2.0 * b * f; }
        case 13u: { return b * f + b; }
        case 14u: { return select(1.0 - 2.0 * (1.0 - b) * (1.0 - f), 2.0 * b * f, b < 0.5); }
        case 15u: {
            if (f < 0.5) {
                return b - (1.0 - 2.0 * f) * b * (1.0 - b);
            }
            let d = select(sqrt(b), ((16.0 * b - 12.0) * b + 4.0) * b, b <= 0.25);
            return b + (2.0 * f - 1.0) * (d - b);
        }
        // Hard light: overlay with the two swapped
        case 16u: { return select(1.0 - 2.0 * (1.0 - f) * (1.0 - b), 2.0 * f * b, f < 0.5); }
        case 17u: { return select(max(b, 2.0 * f - 1.0), min(b, 2.0 * f), f < 0.5); }
        case 18u: { return select(0.0, 1.0, b + f >= 1.0); }
        case 19u: { return abs(b - f); }
        default: { return b + f - 2.0 * b * f; }
    }
}

// A checker's square wave over a pixel's footprint w (Inigo Quilez's filtered checker): ±1 inside a square
fn checker_wave(p: f32, w: f32) -> f32 {
    if (w < 1e-6) {
        let i = floor(p);
        return select(-1.0, 1.0, i - 2.0 * floor(i / 2.0) == 0.0);
    }
    let a = (p - 0.5 * w) * 0.5;
    let b = (p + 0.5 * w) * 0.5;
    return 2.0 * (abs(a - floor(a) - 0.5) - abs(b - floor(b) - 0.5)) / w;
}

// Whether a ray from the point meets anything within `radius` (dirt's occlusion: every surface, as on the CPU)
fn occluded_within(dir: vec3<f32>, radius: f32) -> bool {
    let ng = world_ng(tex_inst, tex_prim);
    var r: Ray;
    r.origin = offset_point(tex_p, ng * select(-1.0, 1.0, dot(ng, dir) >= 0.0));
    r.dir = dir;
    return traverse(r, radius, ANY_AT_ALL, -1.0, vec2<u32>(0u)).found;
}

fn run_map(start: u32, len: u32, uvw: vec3<f32>) -> vec3<f32> {
    var stack: array<vec3<f32>, 8>;
    var sp = 0u;
    for (var i = 0u; i < len; i++) {
        let op = data[frame.data_at.y + start + i];
        switch (op.x) {
            case 0u: {
                stack[sp] = param(op.y).xyz;
                sp += 1u;
            }
            case 1u: {
                let p = op.z;
                let src = (op.w >> 5u) & 3u;
                if (src == 0u && tex_no_uv && !tex_override) {
                    stack[sp] = vec3<f32>(0.0);
                    sp += 1u;
                    continue;
                }
                let q = vec4<f32>(tex_coords(src, uvw), 1.0);
                let r0 = param(p);
                let r1 = param(p + 1u);
                let r2 = param(p + 2u);
                let at = vec3<f32>(dot(r0, q), dot(r1, q), dot(r2, q));
                // The transform's linear part, by columns, for the footprint
                let m = mat3x3<f32>(vec3<f32>(r0.x, r1.x, r2.x), vec3<f32>(r0.y, r1.y, r2.y), vec3<f32>(r0.z, r1.z, r2.z));
                let mult = param(p + 3u);
                if (has(F_PROCEDURAL) && (op.w & 128u) != 0u) {
                    stack[sp] = randomized(op.y, at, op.w, param(p + 4u), mult.w, m, p + 5u) * mult.xyz;
                } else {
                    stack[sp] = bitmap(op.y, at, op.w, param(p + 4u), mult.w, m) * mult.xyz;
                }
                sp += 1u;
            }
            case 2u: {
                stack[sp - 1u] = vec3<f32>(stack[sp - 1u][op.y]);
            }
            case 3u: {
                sp -= 1u;
                stack[sp - 1u] = stack[sp - 1u] * stack[sp];
            }
            case 4u: {
                sp -= 1u;
                stack[sp - 1u] = stack[sp - 1u] + (stack[sp] - stack[sp - 1u]) * param(op.y).x;
            }
            case 5u: {
                stack[sp - 1u] = clamp(stack[sp - 1u], vec3<f32>(0.0), vec3<f32>(1.0));
            }
            case 6u: {
                let c = stack[sp - 1u];
                stack[sp - 1u] = vec3<f32>((c.x + c.y + c.z) / 3.0);
            }
            default: {
                if (has(F_PROCEDURAL)) {
                    sp = run_procedural(op, uvw, &stack, sp);
                    // A checker, noise or gradient on a UV channel the mesh lacks reads nothing
                    if ((op.x == 7u || op.x == 9u || op.x == 16u) && op.z == 0u && tex_no_uv && !tex_override) {
                        stack[sp - 1u] = vec3<f32>(0.0);
                    }
                }
            }
        }
    }
    return stack[0];
}

// The procedural nodes (boa-ray-cpu's `texture::eval`), on the program's stack; the stack's new depth comes back
fn run_procedural(op: vec4<u32>, uvw: vec3<f32>, stack: ptr<function, array<vec3<f32>, 8>>, sp_in: u32) -> u32 {
    var sp = sp_in;
    switch (op.x) {
        // Checker: b where the squares' indices add up even, a elsewhere, filtered over the footprint
        case 7u: {
            sp -= 1u;
            let a = (*stack)[sp - 1u];
            let b = (*stack)[sp];
            let at = xform_point(op.y, tex_coords(op.z, uvw)) * 2.0;
            var dx = vec3<f32>(0.0);
            var dy = vec3<f32>(0.0);
            if (op.z == 0u || tex_override) {
                dx = xform_vector(op.y, fp_x) * 2.0;
                dy = xform_vector(op.y, fp_y) * 2.0;
            }
            let k = checker_wave(at.x, abs(dx.x) + abs(dy.x)) * checker_wave(at.y, abs(dx.y) + abs(dy.y));
            let t = 0.5 - 0.5 * k;
            (*stack)[sp - 1u] = b + (a - b) * t;
        }
        // Falloff: a to b by how the surface faces
        case 8u: {
            sp -= 1u;
            let a = (*stack)[sp - 1u];
            let b = (*stack)[sp];
            let c = clamp(dot(tex_view, tex_n), -1.0, 1.0);
            let pr = param(op.y);
            var t = 0.0;
            switch (op.z) {
                case 0u: { t = 0.5 * (1.0 - c); }
                case 1u: { t = 1.0 - abs(c); }
                case 2u: { t = fresnel_dielectric(abs(c), pr.x); }
                default: { t = clamp((length(tex_p - frame.origin.xyz) - pr.x) / max(pr.y - pr.x, 1e-6), 0.0, 1.0); }
            }
            (*stack)[sp - 1u] = a + (b - a) * t;
        }
        // Noise: fractal Perlin between a and b
        case 9u: {
            sp -= 1u;
            let a = (*stack)[sp - 1u];
            let b = (*stack)[sp];
            let n = param(op.y + 3u);
            var p = xform_point(op.y, tex_coords(op.z, uvw)) / max(n.x, 1e-6) + vec3<f32>(param(op.y + 4u).x);
            var sum = 0.0;
            var amp = 1.0;
            var left = max(n.y, 1.0);
            for (var k = 0; k < 16 && left > 0.0; k++) {
                sum += perlin(p) * amp * min(left, 1.0);
                p *= 2.0;
                amp *= 0.5;
                left -= 1.0;
            }
            let v = clamp(0.5 * (sum + 1.0), 0.0, 1.0);
            let t = clamp((v - n.z) / max(n.w - n.z, 1e-6), 0.0, 1.0);
            (*stack)[sp - 1u] = a + (b - a) * t;
        }
        // Compose: add, subtract, multiply, divide, minimum, maximum
        case 10u: {
            sp -= 1u;
            let x = (*stack)[sp - 1u];
            let y = (*stack)[sp];
            var c: vec3<f32>;
            switch (op.y) {
                case 0u: { c = x + y; }
                case 1u: { c = x - y; }
                case 2u: { c = x * y; }
                case 3u: { c = x / max(y, vec3<f32>(1e-6)); }
                case 4u: { c = min(x, y); }
                default: { c = max(x, y); }
            }
            (*stack)[sp - 1u] = c;
        }
        // Adjust: inverted, then a multiplier and an offset
        case 11u: {
            let m = param(op.y);
            var c = (*stack)[sp - 1u];
            if (m.w > 0.5) {
                c = vec3<f32>(1.0) - c;
            }
            (*stack)[sp - 1u] = c * m.xyz + param(op.y + 1u).xyz;
        }
        // Normal flip: red or green flipped, the two swapped
        case 12u: {
            let c = (*stack)[sp - 1u];
            let rg = select(c.xy, c.yx, (op.y & 4u) != 0u);
            (*stack)[sp - 1u] = vec3<f32>(select(rg.x, 1.0 - rg.x, (op.y & 1u) != 0u), select(rg.y, 1.0 - rg.y, (op.y & 2u) != 0u), c.z);
        }
        // Output: (input × colour multiplier + offset), inverted, × output multiplier, clamped
        case 13u: {
            let cm = param(op.y);
            let co = param(op.y + 1u);
            var c = (*stack)[sp - 1u] * cm.xyz + co.xyz;
            if (cm.w > 0.5) {
                c = vec3<f32>(1.0) - c;
            }
            c *= param(op.y + 2u).xyz;
            if (co.w > 0.5) {
                c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
            }
            (*stack)[sp - 1u] = c;
        }
        // Colour correction: hue shift and tint, saturation, brightness and contrast
        case 14u: {
            let a = param(op.y);
            let b = param(op.y + 1u);
            var c = (*stack)[sp - 1u];
            if (a.x != 0.0 || a.z != 0.0) {
                var hsv = to_hsv(c);
                let h = hsv.x + a.x / 360.0;
                hsv.x = h - floor(h);
                if (a.z != 0.0) {
                    let e = b.x - hsv.x + 0.5;
                    let d = e - floor(e) - 0.5;
                    let g = hsv.x + d * a.z;
                    hsv.x = g - floor(g);
                }
                c = from_hsv(hsv);
            }
            if (a.y != 0.0) {
                c = saturate_hsl(c, a.y);
            }
            (*stack)[sp - 1u] = (c - vec3<f32>(0.5)) * b.y + vec3<f32>(0.5 + a.w);
        }
        // A composite's layer over what's below it, by its mode, times its mask and opacity
        case 15u: {
            sp -= 2u;
            let below = (*stack)[sp - 1u];
            let fg = (*stack)[sp];
            let mask = (*stack)[sp + 1u];
            let weight = param(op.z).x * (mask.x + mask.y + mask.z) / 3.0;
            if (weight > 0.0) {
                let mixed = vec3<f32>(blend1(op.y, below.x, fg.x), blend1(op.y, below.y, fg.y), blend1(op.y, below.z, fg.z));
                (*stack)[sp - 1u] = below + (mixed - below) * weight;
            }
        }
        // Gradient: the third colour at v = 0, the second at the middle, the first at 1; or outward
        case 16u: {
            sp -= 2u;
            let c0 = (*stack)[sp - 1u];
            let c1 = (*stack)[sp];
            let c2 = (*stack)[sp + 1u];
            let p = xform_point(op.y, tex_coords(op.z, uvw));
            let g = param(op.y + 3u);
            var t = p.y;
            if (g.y > 0.5) {
                t = 1.0 - sqrt((p.x - 0.5) * (p.x - 0.5) + (p.y - 0.5) * (p.y - 0.5)) * 2.0;
            }
            t = clamp(t, 0.0, 1.0);
            let m = clamp(g.x, 1e-4, 1.0 - 1e-4);
            if (t < m) {
                (*stack)[sp - 1u] = c2 + (c1 - c2) * (t / m);
            } else {
                (*stack)[sp - 1u] = c1 + (c0 - c1) * ((t - m) / (1.0 - m));
            }
        }
        // Curve: each channel through the curve's table
        case 17u: {
            let h = param(op.y);
            let last = param(op.y + 1u).x;
            let n = u32(h.z);
            let c = (*stack)[sp - 1u];
            var out = vec3<f32>(0.0);
            for (var k = 0; k < 3; k++) {
                let x = c[k];
                if (x <= h.x) {
                    out[k] = h.w;
                } else if (x >= h.y) {
                    out[k] = last;
                } else {
                    let f = (x - h.x) / (h.y - h.x) * f32(n - 1u);
                    let j = min(u32(f), n - 2u);
                    let t = f - f32(j);
                    let y0 = param(op.y + 2u + j / 4u)[j % 4u];
                    let y1 = param(op.y + 2u + (j + 1u) / 4u)[(j + 1u) % 4u];
                    out[k] = y0 + (y1 - y0) * t;
                }
            }
            (*stack)[sp - 1u] = out;
        }
        // Edges: the edge colour within its width of a triangle's edge (a polygon's diagonals only if asked)
        case 18u: {
            sp -= 1u;
            let edge = (*stack)[sp - 1u];
            let background = (*stack)[sp];
            let tri = world_tri(tex_inst, tex_prim);
            let e1 = tri.e1.xyz;
            let e2 = tri.e2.xyz;
            let cr = length(cross(e1, e2));
            let heights = vec3<f32>(cr / max(length(e2 - e1), 1e-9), cr / max(length(e2), 1e-9), cr / max(length(e1), 1e-9));
            let hidden = tri_info[tex_prim]._a & 7u;
            var near = F32_MAX;
            for (var k = 0u; k < 3u; k++) {
                if (op.z != 0u || ((hidden >> k) & 1u) == 0u) {
                    near = min(near, tex_bary[k] * heights[k]);
                }
            }
            (*stack)[sp - 1u] = select(background, edge, near <= param(op.y).x);
        }
        // Dirt: black where other surfaces are near, by two rays over the hemisphere
        case 19u: {
            sp -= 1u;
            let white = (*stack)[sp - 1u];
            let black = (*stack)[sp];
            let d = param(op.y);
            var occluded = 0.0;
            if (has(F_DIRT) && tex_dirt) {
                let n = select(tex_n, -tex_n, d.z > 0.5);
                let f = basis(n);
                for (var k = 0; k < 2; k++) {
                    let a = rnd();
                    let b = rnd();
                    if (occluded_within(to_world(f, cosine_hemisphere(vec2<f32>(a, b))), d.x)) {
                        occluded += 0.5;
                    }
                }
            }
            let t = select(occluded, pow_or_zero(occluded, 1.0 / (1.0 + d.y)), d.y > 0.0);
            (*stack)[sp - 1u] = white + (black - white) * t;
        }
        // A triplanar projection: weights from the normal, the coordinates and footprint in its space over its size
        case 21u: {
            if (has(F_TRIPLANAR)) {
                let t = param(op.y);
                var p = tex_p;
                var n = tex_n;
                var px = fpw_x;
                var py = fpw_y;
                if (t.z > 0.5) {
                    let pl = placement(tex_obj);
                    p = tex_coords(1u, vec3<f32>(0.0));
                    let tri = world_tri(tex_inst, tex_prim);
                    let c = cross(to_object_vector(pl, tri.e1.xyz), to_object_vector(pl, tri.e2.xyz));
                    n = select(vec3<f32>(0.0, 0.0, 1.0), normalize(c), dot(c, c) > 0.0);
                    px = to_object_vector(pl, px);
                    py = to_object_vector(pl, py);
                }
                let a = abs(n);
                let lo = max3(a) * (1.0 - clamp(t.y, 0.0, 1.0));
                var w = max(a - vec3<f32>(lo), vec3<f32>(0.0)) + vec3<f32>(1e-6);
                tri_w = w / (w.x + w.y + w.z);
                let size = max(t.x, 1e-6);
                tri_q = p / size;
                tri_px = px / size;
                tri_py = py / size;
                tri_saved_x = fp_x;
                tri_saved_y = fp_y;
                (*stack)[sp] = vec3<f32>(0.0);
                sp += 1u;
            }
        }
        // Each projection: along X it reads (y, z), along Y (x, z), along Z (x, y)
        case 22u: {
            if (has(F_TRIPLANAR)) {
                tex_override = true;
                let pick = select(select(vec3<u32>(0u, 1u, 0u), vec3<u32>(0u, 2u, 0u), op.y == 1u), vec3<u32>(1u, 2u, 0u), op.y == 0u);
                tex_proj = vec3<f32>(tri_q[pick.x], tri_q[pick.y], 0.0);
                fp_x = vec3<f32>(tri_px[pick.x], tri_px[pick.y], 0.0);
                fp_y = vec3<f32>(tri_py[pick.x], tri_py[pick.y], 0.0);
            }
        }
        case 23u: {
            if (has(F_TRIPLANAR)) {
                sp -= 1u;
                let w = tri_w[op.y];
                if (w >= 1e-4) {
                    (*stack)[sp - 1u] += (*stack)[sp] * w;
                }
            }
        }
        case 24u: {
            if (has(F_TRIPLANAR)) {
                tex_override = false;
                fp_x = tri_saved_x;
                fp_y = tri_saved_y;
            }
        }
        // Multi/sub: one of the textures by the triangle's material ID, or at random by object
        case 20u: {
            let n = op.y & 0xffu;
            let ids = op.y >> 8u;
            let base = sp - n - 1u;
            var pick = n;
            if (op.w != 0u && n > 0u) {
                pick = ((placement(tex_obj).which * 0x9E3779B1u) >> 7u) % n;
            } else {
                let face = select(tri_info[tex_prim]._a >> 3u, 0u, tex_bump);
                for (var k = 0u; k < ids; k++) {
                    if (bitcast<u32>(param(op.z + k / 4u)[k % 4u]) == face) {
                        pick = k;
                        break;
                    }
                }
            }
            (*stack)[base] = (*stack)[base + pick];
            sp = base + 1u;
        }
        default: {}
    }
    return sp;
}

// Whether the last `apply_maps` changed what a metal's multiple scattering depends on
var<private> maps_reflection: bool;
// Which of a material's maps `apply_maps` works out: all of them, only opacity, only emission
var<private> maps_only: u32;
const MAPS_ALL: u32 = 0u;
const MAPS_OPACITY: u32 = 1u;
const MAPS_EMISSION: u32 = 2u;

// A material's maps at a point, into its shading values (boa-ray-cpu's `shading_material`); the emission comes back
fn apply_maps(g: Material, m: ptr<function, M>, uvw: vec3<f32>) -> vec3<f32> {
    var emission = g.emission.xyz;
    if (!has(F_MAPS)) {
        return emission;
    }
    maps_reflection = false;
    for (var k = 0u; k < g.maps.y; k++) {
        let map = data[frame.data_at.x + g.maps.x + k];
        // The bump is `bumped`'s: worked out here as well, it cost every hit its lookups (and dirt its rays)
        if (map.x == 7u || map.x == 8u) {
            continue;
        }
        // Only what the caller reads: a cut-out's shadow its opacity, an emitter's sample its emission
        if ((maps_only == MAPS_OPACITY && map.x != 9u && map.x != 10u) || (maps_only == MAPS_EMISSION && map.x != 6u)) {
            continue;
        }
        let c = run_map(map.y, map.z, uvw);
        let v = clamp(c.x, 0.0, 1.0);
        // Base, specular, roughness, metalness, anisotropy, coat and film change a metal's multiple scattering
        maps_reflection = maps_reflection || map.x == 0u || (map.x >= 2u && map.x <= 5u) || map.x == 14u || map.x == 15u || map.x == 22u;
        switch (map.x) {
            case 0u: { (*m).base = c; }
            case 1u: { (*m).diffuse_roughness = v; }
            case 2u: { (*m).specular = c; }
            case 3u: { (*m).roughness = v; }
            case 4u: { (*m).roughness = 1.0 - v; }
            case 5u: { (*m).metalness = v; }
            case 6u: { emission = c; }
            case 11u: { (*m).refraction = c; }
            case 12u: { (*m).refraction_roughness = v; }
            case 13u: { (*m).refraction_roughness = 1.0 - v; }
            case 14u: { (*m).anisotropy = clamp(c.x, -1.0, 1.0); }
            case 15u: { (*m).coat_amount = v; }
            case 16u: { (*m).coat_color = c; }
            case 17u: { (*m).coat_roughness = v; }
            case 18u: { (*m).coat_roughness = 1.0 - v; }
            case 19u: { (*m).sheen_color = c; }
            case 20u: { (*m).sheen_roughness = v; }
            case 21u: { (*m).sheen_roughness = 1.0 - v; }
            case 22u: { (*m).film_thickness = max(c.x, 0.0) * 1000.0; }
            case 9u: { (*m).opacity = vec3<f32>(v); }
            case 10u: { (*m).opacity = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)); }
            default: {}
        }
    }
    return emission;
}

// The material at a point, its maps applied (unfiltered) and seen from the side `flip` says: for a shadow ray
// crossing it (its opacity, glass's weight head on: boa-ray-cpu's `shadow_transmittance`) and a point sampled on an
// emitter (its emission)
fn material_at(material: u32, inst: u32, prim: u32, u: f32, v: f32, flip: bool) -> M {
    let g = materials[material];
    var m = load_material(material);
    m.emission = g.emission.xyz;
    if (g.maps.y > 0u) {
        let tn = tri_normals[prim];
        let uvw = (tn.uv0 * (1.0 - u - v) + tn.uv1 * u + tn.uv2 * v).xyz;
        if (has(F_PROCEDURAL)) {
            set_texture_point(inst, prim, u, v, vec3<f32>(0.0), false);
        }
        tex_no_uv = (tri_info[prim].flags & NO_UV) != 0u;
        m.emission = apply_maps(g, &m, uvw);
    }
    set_side(&m, flip);
    return m;
}

// The shading normal under a bump or normal map, where the camera sees the surface (boa-ray-cpu's `bumped`): a height
// map by forward differences in UV, a normal map in the frame of the UV directions; `e1`, `e2` the triangle's edges
fn bumped(g: Material, prim: u32, u: f32, v: f32, e1: vec3<f32>, e2: vec3<f32>, ns: vec3<f32>) -> vec3<f32> {
    for (var k = 0u; k < g.maps.y; k++) {
        let map = data[frame.data_at.x + g.maps.x + k];
        if (map.x != 7u && map.x != 8u) {
            continue;
        }
        let amount = bitcast<f32>(map.w);
        let tn = tri_normals[prim];
        let d1 = (tn.uv1 - tn.uv0).xy;
        let d2 = (tn.uv2 - tn.uv0).xy;
        let det = d1.x * d2.y - d1.y * d2.x;
        if (abs(det) < 1e-12) {
            return ns;
        }
        let dpdu = (e1 * d2.y - e2 * d1.y) / det;
        let dpdv = (e2 * d1.x - e1 * d2.x) / det;
        let uvw = (tn.uv0 * (1.0 - u - v) + tn.uv1 * u + tn.uv2 * v).xyz;
        if (map.x == 8u) {
            let c = run_map(map.y, map.z, uvw) * 2.0 - vec3<f32>(1.0);
            let tl = dpdu - ns * dot(ns, dpdu);
            let bl = dpdv - ns * dot(ns, dpdv);
            let t = select(vec3<f32>(0.0), normalize(tl), dot(tl, tl) > 0.0);
            let b = select(vec3<f32>(0.0), normalize(bl), dot(bl, bl) > 0.0);
            let z = 1.0 + (c.z - 1.0) * clamp(amount, 0.0, 1.0);
            let n = t * (c.x * amount) + b * (c.y * amount) + ns * max(z, 1e-3);
            if (dot(n, n) <= 0.0) {
                return ns;
            }
            return normalize(n);
        }
        let delta = 1.0 / 2048.0;
        let k_ = amount * 0.15;
        // Three lookups from one call: each call site is a copy of the texture interpreter
        var c0 = vec3<f32>(0.0);
        var cu = vec3<f32>(0.0);
        var cv = vec3<f32>(0.0);
        for (var j = 0u; j < 3u + (map.x & 0u); j++) {
            let off = select(select(vec3<f32>(0.0), vec3<f32>(delta, 0.0, 0.0), j == 1u), vec3<f32>(0.0, delta, 0.0), j == 2u);
            let c = run_map(map.y, map.z, uvw + off);
            if (j == 0u) {
                c0 = c;
            } else if (j == 1u) {
                cu = c;
            } else {
                cv = c;
            }
        }
        let h0 = (c0.x + c0.y + c0.z) / 3.0;
        let hu = k_ * ((cu.x + cu.y + cu.z) / 3.0 - h0) / delta;
        let hv = k_ * ((cv.x + cv.y + cv.z) / 3.0 - h0) / delta;
        let tu = dpdu - ns * dot(ns, dpdu);
        let tv = dpdv - ns * dot(ns, dpdv);
        let n = cross(tu + ns * hu, tv + ns * hv);
        if (dot(n, n) <= 0.0) {
            return ns;
        }
        let nn = normalize(n);
        return select(nn, -nn, dot(nn, ns) < 0.0);
    }
    return ns;
}

// ------------------------------------------------------------------------------------------- lights

// The BSDF towards a light (boa-ray-cpu's `Shading::lobes`)
fn nee_lobes(m: M, w: W, wo: vec3<f32>, wi: vec3<f32>, no_through: bool) -> Lobes {
    var l = eval_lobes(m, w, wo, wi);
    if (no_through && wi.z < 0.0) {
        l.specular = vec3<f32>(0.0);
    }
    return l;
}

fn lobes_by(d: bool, s: bool, l: Lobes) -> vec3<f32> {
    var f = vec3<f32>(0.0);
    if (d) {
        f += l.diffuse;
    }
    if (s) {
        f += l.specular;
    }
    return f;
}

fn word(i: u32) -> u32 {
    return texels[i >> 1u][i & 1u];
}

fn wordf(i: u32) -> f32 {
    return bitcast<f32>(word(i));
}

fn dome_size() -> vec2<u32> {
    return vec2<u32>(frame.dome_image.w & 0xffffu, frame.dome_image.w >> 16u);
}

// boa-ray-scene's `Dome::uv`: u = 0.5 + φ/2π with φ from +X towards +Y, v = θ/π from +Z (V-Ray's layout)
// (d normalised: a scaled dome helper leaves the dome's frame unnormalised)
fn dome_uv(d_in: vec3<f32>) -> vec2<f32> {
    let d = normalize(d_in);
    let u = 0.5 + atan2(d.y, d.x) / (2.0 * PI);
    return vec2<f32>(u - floor(u), acos(clamp(d.z, -1.0, 1.0)) / PI);
}

fn to_dome(dir: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(frame.dome_x.xyz, dir), dot(frame.dome_y.xyz, dir), dot(frame.dome_z.xyz, dir));
}

// The dome's radiance along `dir` (boa-ray-cpu's `lookup`: its image's nearest pixel times its colour)
fn dome_radiance(dir: vec3<f32>) -> vec3<f32> {
    let d = to_dome(dir);
    if (frame.dome_color.w < 0.5 && d.z < 0.0) {
        return vec3<f32>(0.0);
    }
    if (!has(F_DOME_IMAGE) || frame.dome_image.w == 0u) {
        return frame.dome_color.xyz;
    }
    // Bilinear, around in u and clamped in v (boa-ray-cpu's `dome_texel`)
    let size = dome_size();
    let uv = dome_uv(d);
    let fx = uv.x * f32(size.x) - 0.5;
    let fy = clamp(uv.y * f32(size.y) - 0.5, 0.0, f32(size.y - 1u));
    let x0 = floor(fx);
    let y0 = u32(fy);
    let tx = fx - x0;
    let ty = fy - f32(y0);
    let xa = u32(i32(x0) + i32(size.x)) % size.x;
    let xb = (xa + 1u) % size.x;
    let yb = min(y0 + 1u, size.y - 1u);
    var c = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let x = select(xa, xb, (k & 1u) != 0u);
        let y = select(y0, yb, k >= 2u);
        let w = select(1.0 - tx, tx, (k & 1u) != 0u) * select(1.0 - ty, ty, k >= 2u);
        let at = frame.dome_image.x + (y * size.x + x) * 4u;
        c += vec3<f32>(wordf(at), wordf(at + 1u), wordf(at + 2u)) * w;
    }
    return frame.dome_color.xyz * c;
}

// boa-ray-cpu's `dome_pdf`: by the image's table (luminance × sin θ), or uniform over the sphere without one
fn dome_pdf(dir: vec3<f32>) -> f32 {
    if (!has(F_DOME_IMAGE) || frame.dome_image.w == 0u) {
        return DOME_PDF;
    }
    let size = dome_size();
    let uv = dome_uv(to_dome(dir));
    let x = min(u32(uv.x * f32(size.x)), size.x - 1u);
    let y = min(u32(uv.y * f32(size.y)), size.y - 1u);
    let row = frame.dome_image.z + y * size.x;
    var weight = wordf(row + x);
    if (x > 0u) {
        weight -= wordf(row + x - 1u);
    }
    let total = max(wordf(frame.dome_image.y + size.y - 1u), 1e-30);
    let s = max(sin((f32(y) + 0.5) / f32(size.y) * PI), 1e-6);
    return weight / total * f32(size.x * size.y) / (2.0 * PI * PI * s);
}

// The first index in `count` cumulative weights from `at` above `goal` (Rust's partition_point(c <= goal))
fn first_above(at: u32, count: u32, goal: f32) -> u32 {
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (wordf(at + mid) <= goal) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// boa-ray-cpu's `dome_sample`: a direction towards the dome by its image's brightness (the row, then the pixel, the
// remainders placing the point within it), or uniformly over the sphere; its density in w
fn dome_sample(a: f32, b: f32) -> vec4<f32> {
    var d: vec3<f32>;
    if (!has(F_DOME_IMAGE) || frame.dome_image.w == 0u) {
        let z = 1.0 - 2.0 * a;
        let r = sqrt(max(1.0 - z * z, 0.0));
        let phi = 2.0 * PI * b;
        d = vec3<f32>(r * cos(phi), r * sin(phi), z);
    } else {
        let size = dome_size();
        let rows = frame.dome_image.y;
        let total = wordf(rows + size.y - 1u);
        let goal = a * total;
        let y = min(first_above(rows, size.y, goal), size.y - 1u);
        var row_start = 0.0;
        if (y > 0u) {
            row_start = wordf(rows + y - 1u);
        }
        let row = frame.dome_image.z + y * size.x;
        let row_total = wordf(row + size.x - 1u);
        let fy = clamp((goal - row_start) / max(row_total, 1e-20), 0.0, 1.0);
        let t2 = b * row_total;
        let x = min(first_above(row, size.x, t2), size.x - 1u);
        var lo = 0.0;
        if (x > 0u) {
            lo = wordf(row + x - 1u);
        }
        let fx = clamp((t2 - lo) / max(wordf(row + x) - lo, 1e-20), 0.0, 1.0);
        let u = (f32(x) + fx) / f32(size.x);
        let v = (f32(y) + fy) / f32(size.y);
        let phi = (u - 0.5) * 2.0 * PI;
        let theta = v * PI;
        d = vec3<f32>(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
    }
    // From the dome's frame to the world, as the CPU's `dome_sample` does (by the inverse, then normalised)
    let wi = normalize(vec3<f32>(dot(frame.dome_ix.xyz, d), dot(frame.dome_iy.xyz, d), dot(frame.dome_iz.xyz, d)));
    var pdf = DOME_PDF;
    if (frame.dome_image.w != 0u) {
        pdf = dome_pdf(wi);
    }
    return vec4<f32>(wi, pdf);
}

// The dome's radiance as light reaching a surface (boa-ray-cpu's `dome_light`): an environment map's is capped by the
// scene's max ray intensity, keeping its hue (frame.flags bit 0: the dome is V-Ray's environment)
fn dome_light(dir: vec3<f32>) -> vec3<f32> {
    let l = dome_radiance(dir);
    let max_i = frame.misc.y;
    if ((frame.flags & 1u) != 0u && max_i > 0.0 && max3(l) > max_i) {
        return l * (max_i / max3(l));
    }
    return l;
}

const DOME_PDF: f32 = 0.0795774715; // 1 / 4π: a plain dome is sampled uniformly over the sphere

// Where a ray meets rectangle light i before t_max: (t, distance² / cos), or t < 0
// Where a ray meets rectangle light i before t_max: (t, distance² / cos, s, t across it), or t < 0
fn hit_rect(i: u32, ray: Ray, t_max: f32) -> vec4<f32> {
    let l = rect_light(i);
    let denom = dot(ray.dir, l.normal.xyz);
    if ((denom >= 0.0 && l.flags.x == 0u) || denom == 0.0) {
        return vec4<f32>(-1.0);
    }
    let t = dot(l.corner.xyz - ray.origin, l.normal.xyz) / denom;
    if (t <= 0.0 || t >= t_max) {
        return vec4<f32>(-1.0);
    }
    let d = ray.origin + ray.dir * t - l.corner.xyz;
    let a = dot(d, l.u.xyz) / dot(l.u.xyz, l.u.xyz);
    let b = dot(d, l.v.xyz) / dot(l.v.xyz, l.v.xyz);
    if (!on_light(l, a, b)) {
        return vec4<f32>(-1.0);
    }
    return vec4<f32>(t, t * t / abs(denom), a, b);
}

// Whether (s, t) across the bounding rectangle lies on the light (boa-ray-scene's `RectLight::contains`)
fn on_light(l: RectLight, s: f32, t: f32) -> bool {
    if ((l.shape.x & 1u) != 0u) {
        return (s - 0.5) * (s - 0.5) + (t - 0.5) * (t - 0.5) <= 0.25;
    }
    return s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0;
}

// How much of its radiance the light sends at `c` from its normal: (1 − s) + s·(n+1)·cosⁿ for a directional one
fn light_spread(l: RectLight, c: f32) -> f32 {
    if (l.spread.y <= 0.0) {
        return 1.0;
    }
    return (1.0 - l.spread.y) + l.spread.y * (l.spread.x + 1.0) * pow_or_zero(max(c, 0.0), l.spread.x);
}

// The interval of a cumulative table of `count` words from `at` that x falls in, and where in it (boa-ray-scene's
// `invert`)
fn invert_table(at: u32, count: u32, x: f32) -> vec2<f32> {
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (table(at + mid) <= x) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let k = min(lo, count - 1u);
    let below = select(table(at + k - 1u), 0.0, k == 0u);
    let width = table(at + k) - below;
    let f = select(0.5, (x - below) / width, width > 0.0);
    return vec2<f32>(f32(k), clamp(f, 0.0, 1.0 - 1.1920929e-7));
}

// A textured light's radiance at (s, t): its texture there, every channel reading (s, t, 0) (boa-ray-cpu's
// `light_radiance`)
fn light_radiance(l: RectLight, s: f32, t: f32) -> vec3<f32> {
    if (!has(F_LIGHT_TEXTURES) || l.shape.z == 0u) {
        return l.radiance.xyz;
    }
    tex_p = l.corner.xyz + l.u.xyz * s + l.v.xyz * t;
    tex_n = l.normal.xyz;
    tex_view = l.normal.xyz;
    tex_no_uv = false;
    tex_override = true;
    tex_proj = vec3<f32>(s, t, 0.0);
    let c = run_map(l.shape.y, l.shape.z, tex_proj);
    tex_override = false;
    return l.radiance.xyz * c;
}

// The density per unit area of sampling (s, t) on the light: by its importance map, or uniformly
fn light_area_pdf(l: RectLight, s: f32, t: f32) -> f32 {
    let n = l.shape.x >> 8u;
    if (!has(F_LIGHT_TEXTURES) || n == 0u) {
        return l.normal.w;
    }
    let i = min(u32(max(s, 0.0) * f32(n)), n - 1u);
    let j = min(u32(max(t, 0.0) * f32(n)), n - 1u);
    return table(l.shape.w + n + n * n + j * n + i) * l.spread.w;
}

// A light sampled from a point, for next-event estimation
struct LightSample {
    wi: vec3<f32>,
    // How far the shadow ray goes
    t_max: f32,
    // What arrives over the sample's density
    weight: vec3<f32>,
    // The density to weigh against the BSDF's; 0 where the BSDF can't reach the light (a point, a direction)
    pdf: f32,
    affects_diffuse: bool,
    affects_specular: bool,
    shadows: bool,
    ok: bool,
}

// The emitters' density, per solid angle from a point `dist` away, of a point on a surface of a material whose
// emission weighs `weight`, its normal at cosine `c` with the way there (boa-ray-cpu's `Emitters::pdf`)
fn emitter_pdf(weight: f32, dist: f32, c: f32) -> f32 {
    if (c <= 0.0) {
        return 0.0;
    }
    return weight / bitcast<f32>(frame.emitters.z) * dist * dist / c;
}

// A point on an emissive triangle chosen by power (boa-ray-cpu's `Emitters::sample`)
fn sample_emitter(p: vec3<f32>) -> LightSample {
    var ls: LightSample;
    ls.ok = false;
    ls.shadows = true;
    let goal = rnd() * bitcast<f32>(frame.emitters.z);
    // The first whose running total passes the goal
    var lo = 0u;
    var hi = frame.emitters.y;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (bitcast<f32>(data[frame.emitters.x + mid].z) <= goal) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let chosen = data[frame.emitters.x + min(lo, frame.emitters.y - 1u)];
    let rec = chosen.x;
    let prim = chosen.y;
    let a = rnd();
    let b = rnd();
    let root = sqrt(a);
    let u = 1.0 - root;
    let v = b * root;
    let tri = world_tri(rec, prim);
    let q = tri.v0.xyz + tri.e1.xyz * u + tri.e2.xyz * v;
    let to = q - p;
    let dist = length(to);
    if (dist <= 0.0) {
        return ls;
    }
    let wi = to / dist;
    let info = placed_info(rec, prim);
    let facing = -dot(wi, world_ng(rec, prim));
    if (facing <= 0.0 && (info.flags & EMISSION_TWO_SIDED) == 0u) {
        return ls;
    }
    let g = materials[info.material];
    let pdf = emitter_pdf(g.opacity.w, dist, abs(facing));
    if (pdf <= 0.0) {
        return ls;
    }
    var radiance = g.emission.xyz;
    if (has(F_EMISSION_MAPS) && g.maps.y > 0u) {
        maps_only = MAPS_EMISSION;
        radiance = material_at(info.material, rec, prim, u, v, false).emission;
        maps_only = MAPS_ALL;
    }
    ls.wi = wi;
    ls.t_max = dist * (1.0 - 1e-3);
    ls.pdf = pdf;
    ls.weight = radiance / pdf;
    ls.affects_diffuse = (info.flags & LIGHT_NO_DIFFUSE) == 0u;
    ls.affects_specular = (info.flags & LIGHT_NO_SPECULAR) == 0u;
    ls.ok = true;
    return ls;
}

// Light k of the emitters (one sample of them all), the rectangle lights, the omni, spot and directional lights,
// then the dome, seen from p
fn sample_light(k_in: u32, p: vec3<f32>) -> LightSample {
    var ls: LightSample;
    ls.ok = false;
    ls.shadows = true;
    ls.pdf = 0.0;
    var k = k_in;
    if (has(F_EMITTERS) && frame.emitters.y > 0u) {
        if (k == 0u) {
            return sample_emitter(p);
        }
        k -= 1u;
    }
    if (k < frame.light_count) {
        // A rectangle light by area
        let l = rect_light(k);
        if (l.flags.z == 0u && l.flags.w == 0u) {
            return ls;
        }
        let a = rnd();
        let b = rnd();
        // By its importance map (a textured light), over a disc, or uniformly (boa-ray-cpu's `sample_light`)
        var st = vec2<f32>(a, b);
        var area_pdf = l.normal.w;
        let n = l.shape.x >> 8u;
        if (has(F_LIGHT_TEXTURES) && n > 0u) {
            let row = invert_table(l.shape.w, n, a);
            let j = u32(row.x);
            let cell = invert_table(l.shape.w + n + j * n, n, b);
            let i = u32(cell.x);
            st = vec2<f32>((f32(i) + cell.y) / f32(n), (f32(j) + row.y) / f32(n));
            area_pdf = table(l.shape.w + n + n * n + j * n + i) * l.spread.w;
        } else if ((l.shape.x & 1u) != 0u) {
            let r = 0.5 * sqrt(a);
            let phi = 2.0 * PI * b;
            st = vec2<f32>(0.5 + r * cos(phi), 0.5 + r * sin(phi));
        }
        if (!on_light(l, st.x, st.y)) {
            return ls;
        }
        let q = l.corner.xyz + l.u.xyz * st.x + l.v.xyz * st.y;
        let to = q - p;
        let dist2 = dot(to, to);
        let dist = sqrt(dist2);
        ls.wi = to / dist;
        var cos_light = -dot(ls.wi, l.normal.xyz);
        if (l.flags.x != 0u) {
            cos_light = abs(cos_light);
        }
        if (cos_light <= 0.0) {
            return ls;
        }
        ls.t_max = dist * (1.0 - 1e-4);
        ls.pdf = dist2 * area_pdf / cos_light;
        ls.weight = light_radiance(l, st.x, st.y) * light_spread(l, cos_light) / ls.pdf;
        ls.affects_diffuse = l.flags.z != 0u;
        ls.affects_specular = l.flags.w != 0u;
        ls.ok = true;
        return ls;
    }
    let pk = k - frame.light_count;
    if (has(F_POINTS) && pk < frame.points.y) {
        // Omni, spot and directional lights: one shadow ray each, no MIS (boa-ray-cpu's `PointLight::towards`)
        let at = frame.points.x + pk * 5u;
        let pos = bitcast<vec4<f32>>(data[at]);
        let ax = bitcast<vec4<f32>>(data[at + 1u]);
        let pr = bitcast<vec4<f32>>(data[at + 2u]);
        let ie = bitcast<vec4<f32>>(data[at + 3u]);
        let fl = data[at + 4u];
        var wi: vec3<f32>;
        var dist = F32_MAX;
        var e = ie.xyz;
        if (fl.x == 2u) {
            wi = -pos.xyz;
        } else {
            let to = pos.xyz - p;
            dist = length(to);
            if (dist <= 0.0) {
                return ls;
            }
            wi = to / dist;
            e = e / pow(max(dist * pr.w, 1e-6), pr.z);
            if (fl.x == 1u) {
                let c = dot(-wi, ax.xyz);
                let cos_inner = ax.w;
                let cos_outer = pr.x;
                if (c <= cos_outer) {
                    return ls;
                }
                var spot = 1.0;
                if (c < cos_inner) {
                    if (pr.y > 0.5) {
                        let t = clamp((c - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
                        spot = t * t * (3.0 - 2.0 * t);
                    } else {
                        spot = clamp((acos(cos_outer) - acos(c)) / max(acos(cos_outer) - acos(cos_inner), 1e-6), 0.0, 1.0);
                    }
                }
                e *= spot;
            }
        }
        // A directional light's disc (the sun) moves the direction within it
        if (ie.w > 0.0) {
            let a = rnd();
            let b = rnd();
            let r = ie.w * sqrt(a);
            let phi = 2.0 * PI * b;
            let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(wi.x) > 0.5);
            let t = normalize(cross(wi, helper));
            let s = cross(wi, t);
            wi = normalize(wi + (t * cos(phi) + s * sin(phi)) * r);
        }
        ls.wi = wi;
        ls.t_max = select(dist * (1.0 - 1e-4), F32_MAX, dist >= F32_MAX);
        ls.weight = e;
        ls.affects_diffuse = fl.y != 0u;
        ls.affects_specular = fl.z != 0u;
        ls.shadows = fl.w != 0u;
        ls.ok = true;
        return ls;
    }
    // The dome, by its image's tables or uniformly
    let a = rnd();
    let b = rnd();
    let ds = dome_sample(a, b);
    if (ds.w <= 0.0) {
        return ls;
    }
    ls.wi = ds.xyz;
    ls.t_max = F32_MAX;
    ls.pdf = ds.w;
    ls.weight = dome_light(ls.wi) / ds.w;
    ls.affects_diffuse = frame.dome_flags.z != 0u;
    ls.affects_specular = frame.dome_flags.w != 0u;
    ls.ok = true;
    return ls;
}

// ------------------------------------------------------------------------------------------- the path

struct Path {
    radiance: vec3<f32>,
    beta: vec3<f32>,
    alpha: f32,
    bsdf_pdf: f32,
    last_delta: bool,
    last_lobes: Lobes,
    through_refraction: bool,
    secondary: vec3<f32>,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    // Only perfectly smooth surfaces passed so far: what the path sees, the camera sees
    from_eye: bool,
    // It passed glass that lets shadows through after a surface that sampled the lights: light straight ahead
    // was already counted through it (boa-ray-cpu's `light_counted`)
    light_counted: bool,
    // The media it is inside, innermost last, by material (a liquid in a bottle: two). A vector, not an array: an
    // array indexed at run time sent the whole path to memory, and every sample took twice as long
    media: vec4<u32>,
    media_count: u32,
    // The camera ray has only refracted through surfaces that pass alpha: the pixel's alpha waits on what it reaches
    alpha_open: bool,
}

// How much of what is behind the glass shows through it, for alpha (boa-ray-cpu's `see_through`)
fn see_through(path: Path) -> f32 {
    return clamp(luminance(path.beta), 0.0, 1.0);
}

fn enter_medium(path: ptr<function, Path>, material: u32) {
    let n = (*path).media_count;
    if (n < 4u) {
        (*path).media = select((*path).media, vec4<u32>(material), vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(n));
        (*path).media_count = n + 1u;
    }
}

// Takes the innermost entry of `material` off the stack, the ones inside it moving down
fn leave_medium(path: ptr<function, Path>, material: u32) {
    let m = (*path).media;
    let n = (*path).media_count;
    let lanes = vec4<u32>(0u, 1u, 2u, 3u);
    let found = (m == vec4<u32>(material)) & (lanes < vec4<u32>(n));
    if (!any(found)) {
        return;
    }
    let at = select(select(select(0u, 1u, found.y), 2u, found.z), 3u, found.w);
    // Each slot from `at` on takes the next one's material
    (*path).media = select(m, vec4<u32>(m.y, m.z, m.w, 0u), lanes >= vec4<u32>(at));
    (*path).media_count = n - 1u;
}

// V-Ray's max ray intensity caps what a secondary ray brings back
fn clamp_indirect(path: Path, c: vec3<f32>) -> vec3<f32> {
    let max_i = frame.misc.y;
    if (max_i <= 0.0) {
        return c;
    }
    let carried = max3(c / max(path.secondary, vec3<f32>(1e-8)));
    if (carried > max_i) {
        return c * (max_i / carried);
    }
    return c;
}

// A neighbouring pixel's ray (direction `d` from `origin`) meeting the triangle's plane, as a step in the triangle's UVW
fn footprint(d: vec3<f32>, origin: vec3<f32>, p: vec3<f32>, ng: vec3<f32>, e1: vec3<f32>, e2: vec3<f32>, g11: f32, g12: f32, g22: f32, det: f32, tn: TriNormals) -> vec3<f32> {
    let den = dot(d, ng);
    let t = dot(p - origin, ng) / den;
    if (!(abs(den) > 1e-8) || !(t > 0.0) || t > F32_MAX) {
        return vec3<f32>(0.0);
    }
    let step = origin + d * t - p;
    let r1 = dot(e1, step);
    let r2 = dot(e2, step);
    return (tn.uv1 - tn.uv0).xyz * ((g22 * r1 - g12 * r2) / det) + (tn.uv2 - tn.uv0).xyz * ((g11 * r2 - g12 * r1) / det);
}

// A neighbouring pixel's ray meeting the triangle's plane, as a step in the world; w = 0 where it doesn't
fn world_step(d: vec3<f32>, origin: vec3<f32>, p: vec3<f32>, ng: vec3<f32>) -> vec4<f32> {
    let den = dot(d, ng);
    let t = dot(p - origin, ng) / den;
    if (!(abs(den) > 1e-8) || !(t > 0.0) || t > F32_MAX) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(origin + d * t - p, 1.0);
}

// The camera's neighbouring pixels' directions, for the footprint at the first hit
var<private> diff_x: vec3<f32>;
var<private> diff_y: vec3<f32>;

fn trace_path(ray_in: Ray) -> Path {
    var ray = ray_in;
    var path: Path;
    path.radiance = vec3<f32>(0.0);
    path.beta = vec3<f32>(1.0);
    path.alpha = 0.0;
    path.bsdf_pdf = 0.0;
    path.last_delta = false;
    path.last_lobes.diffuse = vec3<f32>(0.0);
    path.last_lobes.specular = vec3<f32>(1.0);
    path.through_refraction = true;
    path.secondary = vec3<f32>(1.0);
    path.albedo = vec3<f32>(0.0);
    path.normal = vec3<f32>(0.0);
    path.from_eye = true;
    path.light_counted = false;
    path.media_count = 0u;
    var depth = 0u;
    var passes = 0u;
    // Smooth refractions don't use up the path's depth: V-Ray counts refraction depth apart from GI depth
    var depth_limit = frame.max_depth;
    loop {
        if (depth >= depth_limit) {
            break;
        }
        let hit = visible_hit(ray, depth == 0u);
        let t_geom = select(F32_MAX, hit.t, hit.found);

        // Absorption in the medium the path is inside (Beer's law); out through an open mesh only what
        // doesn't absorb gets anywhere
        if (has(F_MEDIA) && path.media_count > 0u) {
            let top = path.media_count - 1u;
            let innermost = select(select(select(path.media.x, path.media.y, top == 1u), path.media.z, top == 2u), path.media.w, top == 3u);
            let absorption = materials[innermost].medium.xyz;
            if (hit.found) {
                path.beta *= exp(-absorption * hit.t);
            } else {
                path.beta *= select(vec3<f32>(1.0), vec3<f32>(0.0), absorption > vec3<f32>(0.0));
            }
            if (max3(path.beta) <= 0.0) {
                break;
            }
        }

        // The rectangle lights on the way (boa-ray-cpu's `lights_on_ray`)
        var light_hit = false;
        for (var li = 0u; li < frame.light_count; li++) {
            let l = rect_light(li);
            let visible = l.flags.y != 0u || (depth > 0u && !path.through_refraction);
            if (!visible || path.light_counted) {
                continue;
            }
            let h = hit_rect(li, ray, t_geom);
            if (h.x < 0.0) {
                continue;
            }
            let light_pdf = h.y * light_area_pdf(l, h.z, h.w);
            var w = 1.0;
            var share = vec3<f32>(1.0);
            if (depth > 0u) {
                if (!path.last_delta) {
                    w = power_heuristic(path.bsdf_pdf, light_pdf);
                }
                let total = max(path.last_lobes.diffuse + path.last_lobes.specular, vec3<f32>(1e-12));
                share = lobes_by(l.flags.z != 0u, l.flags.w != 0u, path.last_lobes) / total;
            }
            // Seen directly a light shows its radiance; what it lights follows its spread
            var spread = 1.0;
            if (depth > 0u) {
                spread = light_spread(l, abs(dot(ray.dir, l.normal.xyz)));
            }
            var c = path.beta * share * light_radiance(l, h.z, h.w) * (w * spread);
            if (depth >= 2u) {
                c = clamp_indirect(path, c);
            }
            path.radiance += c;
            light_hit = true;
        }
        if (light_hit && depth == 0u) {
            path.alpha = 1.0;
            path.albedo = vec3<f32>(1.0);
            path.normal = -ray.dir;
            break;
        }
        if (!hit.found) {
            // Out through glass that passes alpha: the background's alpha is 0 (a dome counted in alpha, 1), and what
            // comes through the glass is what isn't covered
            if (has(F_ALPHA) && path.alpha_open) {
                let behind = select(0.0, 1.0, frame.has_dome != 0u && frame.dome_flags.y != 0u && frame.dome_flags.x != 0u);
                path.alpha = 1.0 - see_through(path) * (1.0 - behind);
                path.alpha_open = false;
            }
            // The dome (boa-ray-cpu's `dome_on_escape`)
            if (frame.has_dome != 0u) {
                if (depth == 0u) {
                    if (frame.dome_flags.x != 0u) {
                        if (frame.dome_flags.y != 0u) {
                            path.alpha = 1.0;
                        }
                        path.radiance += dome_radiance(ray.dir);
                    }
                } else if (!path.light_counted) {
                    var w = 1.0;
                    if (!path.last_delta) {
                        w = power_heuristic(path.bsdf_pdf, dome_pdf(ray.dir));
                    }
                    let total = max(path.last_lobes.diffuse + path.last_lobes.specular, vec3<f32>(1e-12));
                    let lobes = lobes_by(frame.dome_flags.z != 0u, frame.dome_flags.w != 0u, path.last_lobes);
                    var c = path.beta * lobes / total * dome_light(ray.dir) * w;
                    if (depth >= 2u) {
                        c = clamp_indirect(path, c);
                    }
                    path.radiance += c;
                }
            }
            break;
        }

        // The triangle in the world, through its placement; its material and flags by the placement's table
        let tri = world_tri(hit.inst, hit.prim);
        let info = placed_info(hit.inst, hit.prim);
        let tn = world_normals(hit.inst, hit.prim);
        let p = tri.v0.xyz + tri.e1.xyz * hit.u + tri.e2.xyz * hit.v;
        let ng = tn.ng.xyz;
        let flip = dot(ng, ray.dir) > 0.0;
        let n = select(ng, -ng, flip);
        let g = materials[info.material];
        var m = load_material(info.material);
        let uvw = (tn.uv0 * (1.0 - hit.u - hit.v) + tn.uv1 * hit.u + tn.uv2 * hit.v).xyz;
        // The pixel's footprint on the surface, where the camera sees it (boa-ray-cpu's ray differentials): the
        // neighbouring pixels' rays meeting the triangle's plane, in the triangle's UVW by its edges' Gram matrix
        fp_x = vec3<f32>(0.0);
        fp_y = vec3<f32>(0.0);
        fpw_x = vec3<f32>(0.0);
        fpw_y = vec3<f32>(0.0);
        if (has(F_MAPS) && depth == 0u) {
            let tn0 = tn;
            let e1 = tri.e1.xyz;
            let e2 = tri.e2.xyz;
            let g11 = dot(e1, e1);
            let g12 = dot(e1, e2);
            let g22 = dot(e2, e2);
            let det = g11 * g22 - g12 * g12;
            if (abs(det) >= 1e-20) {
                fp_x = footprint(diff_x, ray.origin, p, ng, e1, e2, g11, g12, g22, det, tn0);
                fp_y = footprint(diff_y, ray.origin, p, ng, e1, e2, g11, g12, g22, det, tn0);
                // Both neighbours meet the plane or neither counts (boa-ray-cpu's `footprint`)
                if (all(fp_x == vec3<f32>(0.0)) || all(fp_y == vec3<f32>(0.0))) {
                    fp_x = vec3<f32>(0.0);
                    fp_y = vec3<f32>(0.0);
                }
            }
            // In the world too, for a triplanar projection: both or neither (boa-ray-cpu's `point_footprint`)
            if (has(F_TRIPLANAR)) {
                let sx = world_step(diff_x, ray.origin, p, ng);
                let sy = world_step(diff_y, ray.origin, p, ng);
                if (sx.w > 0.0 && sy.w > 0.0) {
                    fpw_x = sx.xyz;
                    fpw_y = sy.xyz;
                }
            }
        }
        if (has(F_PROCEDURAL)) {
            set_texture_point(hit.inst, hit.prim, hit.u, hit.v, -ray.dir, true);
        }
        tex_no_uv = (info.flags & NO_UV) != 0u;
        let emission = apply_maps(g, &m, uvw);
        set_side(&m, flip);
        // A metal's multiple scattering, again where maps changed it or the inside hides its reflection
        if (maps_reflection || (m.inside && m.metalness > 0.0)) {
            m.multiple = metal_multiple(m);
        }

        // Seen through glass that passes alpha, a surface leaves its own alpha behind it: a product shot's backdrop, hidden from
        // the camera with an alpha contribution of −1, keeps the background transparent
        if (has(F_ALPHA) && path.alpha_open && g.extra.x < 1.0) {
            path.alpha = 1.0 - see_through(path) * (1.0 - max(g.extra.x, 0.0));
            path.alpha_open = false;
        }

        // Opacity: the ray passes the part of the surface that isn't there, unbent and uncounted
        let opacity = m.opacity;
        // Bump, shadow rays and bounces read textures unfiltered, as on the CPU
        fp_x = vec3<f32>(0.0);
        fp_y = vec3<f32>(0.0);
        fpw_x = vec3<f32>(0.0);
        fpw_y = vec3<f32>(0.0);
        if (has(F_OPACITY) && any(opacity != vec3<f32>(1.0)) && passes < MAX_PASSES) {
            let there = clamp(luminance(opacity), 0.0, 1.0);
            if (rnd() >= there) {
                passes += 1u;
                path.beta *= (vec3<f32>(1.0) - opacity) / max(1.0 - there, 1e-4);
                ray.origin = offset_point(p, -n);
                continue;
            }
            path.beta *= opacity / max(there, 1e-4);
        }
        if (depth == 0u) {
            if (has(F_ALPHA) && (m.flags & REFR_ALPHA) != 0u) {
                path.alpha_open = true;
            } else {
                // MtlWrapper's alpha contribution: 0 leaves no alpha, −1 cuts a hole in it
                path.alpha = clamp(g.extra.x, 0.0, 1.0);
            }
        } else if (has(F_ALPHA) && path.alpha_open && (m.flags & REFR_ALPHA) == 0u) {
            path.alpha = 1.0;
            path.alpha_open = false;
        }

        let w0 = 1.0 - hit.u - hit.v;
        var interpolated = tn.n0.xyz * w0 + tn.n1.xyz * hit.u + tn.n2.xyz * hit.v;
        let len = length(interpolated);
        interpolated = select(ng, interpolated / len, len > 0.0);
        var ns = select(interpolated, -interpolated, flip);
        // Bump only where the camera sees the surface, as on the CPU
        if (has(F_BUMP) && depth == 0u) {
            // What the bump's texture sees, as on the CPU: no view (the normal), the world point for object space,
            // material ID 0, no dirt rays
            if (has(F_PROCEDURAL)) {
                set_texture_point(hit.inst, hit.prim, hit.u, hit.v, vec3<f32>(0.0), false);
                tex_bump = true;
            }
            ns = bumped(g, hit.prim, hit.u, hit.v, tri.e1.xyz, tri.e2.xyz, ns);
            tex_bump = false;
        }
        if (dot(ns, -ray.dir) <= 0.0) {
            ns = n;
        }
        var f = basis(ns);
        // An anisotropic reflection's frame lies along the object's axis, turned by its rotation (boa-ray-cpu's
        // `anisotropy_tangent`)
        if (has(F_ANISO) && m.anisotropy != 0.0 && g.depths.w != 0u) {
            let axis = vec3<f32>(tn.n0.w, tn.n1.w, tn.n2.w);
            var t = cross(ns, axis);
            if (dot(t, t) > 0.0) {
                t = normalize(t);
                let turn = 2.0 * PI * g.exit.w;
                if (turn != 0.0) {
                    t = t * cos(turn) - cross(t, ns) * sin(turn);
                }
                t -= ns * dot(ns, t);
                if (length(t) >= 1e-6) {
                    f.t = normalize(t);
                    f.b = cross(ns, f.t);
                }
            }
        }
        let wo = to_local(f, -ray.dir);
        // The lobes' weights and chances seen from wo, shared by every evaluation at this hit
        let mw = weights(m, wo);
        let mp = chances(m, wo, mw);
        if (depth == 0u) {
            path.albedo = material_albedo(mw);
            path.normal = ns;
        }

        // What the surface emits, seen directly or through a bounce, weighed against having been sampled as an
        // emitter (boa-ray-cpu's `trace_from`)
        if (any(emission != vec3<f32>(0.0)) && (depth == 0u || (info.flags & EMISSION_GI) != 0u) && (!flip || (info.flags & EMISSION_TWO_SIDED) != 0u)) {
            var w = 1.0;
            let sampled = has(F_EMITTERS) && frame.emitters.y > 0u && g.opacity.w > 0.0;
            if (depth > 0u && sampled) {
                if (path.light_counted) {
                    w = 0.0;
                } else if (!path.last_delta) {
                    w = power_heuristic(path.bsdf_pdf, emitter_pdf(g.opacity.w, hit.t, abs(dot(ray.dir, ng))));
                }
            }
            // Only the lobes a light affects carry its light
            var share = vec3<f32>(1.0);
            if (depth > 0u && (info.flags & IS_LIGHT) != 0u) {
                let total = max(path.last_lobes.diffuse + path.last_lobes.specular, vec3<f32>(1e-12));
                share = lobes_by((info.flags & LIGHT_NO_DIFFUSE) == 0u, (info.flags & LIGHT_NO_SPECULAR) == 0u, path.last_lobes) / total;
            }
            var c = path.beta * share * emission * w;
            if (depth >= 2u) {
                c = clamp_indirect(path, c);
            }
            path.radiance += c;
        }
        // A light isn't an object: the camera sees it as it sees any surface, and after a bounce the ray takes its
        // light and goes on, as with a rectangle light
        if (has(F_LIGHTS) && (info.flags & IS_LIGHT) != 0u) {
            if (depth == 0u) {
                path.albedo = vec3<f32>(1.0);
                path.normal = -ray.dir;
                break;
            }
            if (passes >= MAX_PASSES) {
                break;
            }
            passes += 1u;
            ray.origin = offset_point(p, -n);
            continue;
        }

        // Light from below the surface doesn't count through glass that lets shadows through, once the path has
        // left the camera's straight line: its shadow rays carry that light (boa-ray-cpu's `no_through`)
        let no_through = !path.from_eye && (m.flags & REFR_SHADOWS) != 0u;
        // Next event: one sample of each light, in one loop: the rectangle lights by area, the omni, spot and
        // directional lights, then the dome (boa-ray-cpu's `next_event`, in its order). One loop, not one per kind: the
        // compiler copies the BSDF and two tree walks into each, and the copies cost registers on every ray
        let nee_count = select(0u, 1u, has(F_EMITTERS) && frame.emitters.y > 0u) + frame.light_count + frame.points.y + select(0u, 1u, frame.has_dome != 0u && (frame.dome_flags.z != 0u || frame.dome_flags.w != 0u));
        for (var k = 0u; k < nee_count; k++) {
            let ls = sample_light(k, p);
            if (!ls.ok) {
                continue;
            }
            let wi_local = to_local(f, ls.wi);
            let lobes = nee_lobes(m, mw, wo, wi_local, no_through);
            let fv = lobes_by(ls.affects_diffuse, ls.affects_specular, lobes);
            if (max3(fv) <= 0.0) {
                continue;
            }
            var tr = vec3<f32>(1.0);
            if (ls.shadows) {
                // From the side the shading frame puts the light on, as the CPU's `Shading::shadow_ray`
                var sray: Ray;
                sray.origin = offset_point(p, select(-n, n, wi_local.z >= 0.0));
                sray.dir = ls.wi;
                tr = shadow(sray, ls.t_max);
                if (max3(tr) <= 0.0) {
                    continue;
                }
            }
            // Weighed against the BSDF's choice, where the BSDF could have found it
            var w = 1.0;
            if (ls.pdf > 0.0) {
                w = power_heuristic(ls.pdf, bsdf_pdf(m, mp, wo, wi_local));
            }
            var c = path.beta * fv * w * tr * abs(wi_local.z) * ls.weight;
            if (depth >= 1u) {
                c = clamp_indirect(path, c);
            }
            path.radiance += c;
        }

        // Continue by the BSDF
        var s = sample_bsdf(m, mw, mp, wo, rnd(), vec2<f32>(rnd(), rnd()));
        if (!s.ok) {
            break;
        }
        // Past the depth this material traces to, a reflection goes on to nothing. A refraction returns its exit
        // colour when that is on, and otherwise carries on straight, unbent (boa-ray-cpu's `trace_from`)
        var straight = false;
        let traced_to = select(select(0xffffffffu, g.depths.x, s.lobe != LOBE_DIFFUSE), g.depths.y, s.lobe == LOBE_REFRACTION);
        if (depth >= traced_to) {
            if (s.lobe != 2u) {
                break;
            }
            if ((m.flags & REFR_EXIT) != 0u) {
                path.radiance += path.beta * s.f * (abs(s.wi.z) / s.pdf) * g.exit.xyz;
                break;
            }
            straight = true;
        }
        path.last_lobes = s.lobes;
        path.through_refraction = path.through_refraction && s.lobe == LOBE_REFRACTION;
        // A reflection or the diffuse lobe stands for what covers the background, as does total internal reflection
        // sampled as the refraction staying on its side (V-Ray keeps glass seen edge-on opaque in alpha)
        if (has(F_ALPHA) && path.alpha_open && (s.lobe != LOBE_REFRACTION || (s.wi.z > 0.0 && !straight))) {
            path.alpha = 1.0;
            path.alpha_open = false;
        }
        path.beta *= s.f * (abs(s.wi.z) / s.pdf);
        if (max3(path.beta) <= 0.0) {
            break;
        }
        path.bsdf_pdf = s.pdf;
        // Carried on straight, the ray is no sampled direction: what it reaches takes no MIS weight
        path.last_delta = s.delta || straight;
        if (depth == 0u) {
            path.secondary = path.beta;
        }
        // Through glass that lets shadows through, on a path that has already sampled the lights, the light
        // straight ahead was counted by those shadow rays
        if (s.lobe == LOBE_REFRACTION) {
            if (!path.from_eye && (m.flags & REFR_SHADOWS) != 0u) {
                path.light_counted = true;
            }
        } else {
            path.light_counted = false;
        }
        if (s.delta) {
            depth_limit = min(depth_limit + 1u, frame.max_depth + MAX_PASSES);
        } else {
            path.from_eye = false;
        }
        // A refraction carried on straight goes through, even one sampled as total internal reflection
        if (straight) {
            s.wi = -wo;
            s.crossed = true;
        }
        if (has(F_MEDIA) && s.crossed) {
            if (flip) {
                leave_medium(&path, info.material);
            } else if ((m.flags & REFR_MEDIUM) != 0u) {
                enter_medium(&path, info.material);
            }
        }
        let wi = to_world(f, s.wi);
        ray.origin = offset_point(p, select(n, -n, s.wi.z < 0.0));
        ray.dir = wi;
        if (depth >= 3u) {
            let q = min(max3(path.beta), 0.95);
            if (rnd() >= q) {
                break;
            }
            path.beta /= q;
        }
        depth += 1u;
    }
    // Ended inside the glass (its depth, or nothing more to sample): as a surface
    if (path.alpha_open) {
        path.alpha = 1.0;
    }
    return path;
}

// ------------------------------------------------------------------------------------------- the camera

fn camera_ray(px: f32, py: f32) -> Ray {
    let w = f32(frame.width);
    let h = f32(frame.height);
    let t = frame.forward.w;
    let sx = (2.0 * px / w - 1.0 - 2.0 * frame.lens.x) * t;
    let sy = (1.0 - 2.0 * py / h - 2.0 * frame.lens.y) * t * h / w;
    var r: Ray;
    r.origin = frame.origin.xyz;
    r.dir = normalize(frame.forward.xyz + frame.right.xyz * sx + frame.up.xyz * sy);
    return r;
}

fn lens_ray(ray: Ray, a: f32, b: f32) -> Ray {
    let along = dot(ray.dir, frame.forward.xyz);
    if (along <= 0.0 || frame.lens.z <= 0.0) {
        return ray;
    }
    let focus = ray.origin + ray.dir * (frame.lens.w / along);
    let d = concentric_disk(vec2<f32>(a, b));
    var r: Ray;
    r.origin = ray.origin + (frame.right.xyz * d.x + frame.up.xyz * d.y) * frame.lens.z;
    r.dir = normalize(focus - r.origin);
    return r;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= frame.width || id.y >= frame.height) {
        return;
    }
    let pixel = id.y * frame.width + id.x;
    rng_state = pcg(pixel * 0x9E3779B9u + pcg(frame.seed + 0x85ebca6bu));
    let px = f32(id.x) + rnd();
    let py = f32(id.y) + rnd();
    var ray = camera_ray(px, py);
    diff_x = camera_ray(px + 1.0, py).dir;
    diff_y = camera_ray(px, py + 1.0).dir;
    var vignette = 1.0;
    if (frame.misc.x > 0.0) {
        let c = dot(ray.dir, frame.forward.xyz);
        vignette = 1.0 - frame.misc.x * (1.0 - c * c * c * c);
    }
    if (frame.lens.z > 0.0) {
        let a = rnd();
        let b = rnd();
        ray = lens_ray(ray, a, b);
    }
    let path = trace_path(ray);
    var l = path.radiance * vignette;
    // A failed sample (NaN or infinite) is dropped, as on the CPU, by counting nothing for it
    if (any(l != l) || any(abs(l) > vec3<f32>(F32_MAX))) {
        return;
    }
    let n = frame.width * frame.height;
    accum[pixel] += vec4<f32>(l, path.alpha);
    accum[n + pixel] += vec4<f32>(path.albedo, 1.0);
    accum[2u * n + pixel] += vec4<f32>(path.normal, 0.0);
}
