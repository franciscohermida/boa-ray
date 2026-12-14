//! boa-ray's renderer-neutral scene. Translators (V-Ray, glTF, USD) build it; backends render it.
//!
//! Positions are in scene units, as the source file gives them; light radiance is in the scene's
//! linear working space. Nothing here knows about V-Ray's plugin names.

pub use boa_ray_shade::Material;

pub mod mtlx;
use glam::{Affine3A, Vec3};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Shading normals, indexed per triangle corner by `normal_indices` (both empty when the source
    /// has none: the mesh is then flat-shaded).
    pub normals: Vec<Vec3>,
    pub normal_indices: Vec<[u32; 3]>,
    /// Texture coordinate sets, each with its own per-corner index list.
    pub uv_channels: Vec<UvChannel>,
    /// Each triangle's material slot (3ds Max's material ID, from 0), which an instance's
    /// `slot_materials` resolves; empty when the mesh has one material.
    pub face_slots: Vec<u32>,
    /// Which of each triangle's edges are the polygon's own and not its diagonals, as V-Ray writes it:
    /// three bits a triangle, ten triangles to a number, edge v0-v1 first. Empty when not known.
    pub edge_visibility: Vec<u32>,
    /// That it's to be made finer before rendering (`boa_ray_cpu::refine`).
    pub refine: Option<Refine>,
}

/// Subdivision and displacement to apply to a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct Refine {
    /// Catmull-Clark over the polygons; otherwise triangles are only split.
    pub catmull_clark: bool,
    /// The edge length to reach: in pixels when `view_dependent`, otherwise in scene units.
    pub edge_length: f32,
    pub view_dependent: bool,
    /// How many pieces an edge may become.
    pub max_subdivs: u32,
    /// How many pieces every edge becomes, whatever the edge length.
    pub fixed_divisions: Option<u32>,
    /// Points that coincide keep together, even where normals or map coordinates split.
    pub keep_continuity: bool,
    pub displacement: Option<Displacement>,
}

/// A surface moved along its normal: the texture's value × `amount` + `shift`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Displacement {
    pub texture: usize,
    pub amount: f32,
    pub shift: f32,
}

impl Mesh {
    /// Whether a triangle's edge (0: v0-v1, 1: v1-v2, 2: v2-v0) is one a modeller would see.
    pub fn edge_visible(&self, triangle: usize, edge: usize) -> bool {
        match self.edge_visibility.get(triangle / 10) {
            Some(bits) => bits >> (triangle % 10 * 3 + edge) & 1 != 0,
            None => true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct UvChannel {
    /// The channel number the source uses (3ds Max map channel).
    pub id: u32,
    pub uvw: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
}

/// A decoded image: linear RGBA floats, top row first.
#[derive(Clone, Debug)]
pub struct Image {
    pub path: String,
    /// What the pixels were decoded from: the path with the colour space and gamma that linearised
    /// it, so an edited scene can reuse the decoded image ([`Image::decoded_from`]).
    pub source: String,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

/// How a bitmap is filtered over the part of it a pixel covers (V-Ray's `BitmapBuffer.filter_type`
/// and `filter_blur`). Without filtering, detail finer than a pixel aliases into moiré, and adaptive
/// sampling takes it for noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TextureFilter {
    /// Bilinear lookups only (V-Ray's 0 none and −1 nearest).
    None,
    /// A mip-map level chosen from the footprint times `blur` (V-Ray's 1 mip-map, 5 sharp mip-map,
    /// and for now 2 summed-area table and 3 elliptical).
    Mip { blur: f32 },
}

/// V-Ray's light cache settings (`SettingsLightCache`), used when `SettingsGI.secondary_engine` is 3.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightCacheSettings {
    /// subdivs² paths are traced from the camera (boa-ray traces at most one per pixel).
    pub subdivs: u32,
    /// A cell's size as a fraction of the image width where the cell is (V-Ray's screen-space
    /// `sample_size`, `world_scale` 0).
    pub sample_size: f32,
    /// The longest path the cache traces.
    pub depth: u32,
    /// V-Ray's retrace, as its `retrace_threshold` (0 when `retrace_enabled` is off): a first bounce
    /// landing within 4 cells of where it left per unit of this is traced in full instead of read from
    /// the cache.
    pub retrace: f32,
    /// Light that reaches a surface by way of a reflection is in the cache (V-Ray's reflect_caustics,
    /// which 3ds Max turns on).
    pub reflect_caustics: bool,
}

/// An image's mip-map: the image halved again and again by 2×2 averages, down to one pixel. Level 0
/// is the image itself, so it isn't stored here.
#[derive(Clone, Debug)]
pub struct MipMap {
    pub levels: Vec<MipLevel>,
}

#[derive(Clone, Debug)]
pub struct MipLevel {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

/// What a texture does outside 0..1 on one axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wrap {
    Repeat,
    Clamp,
    /// 3ds Max's mirror tiling: 0..1 holds the image then its mirror image, so 0..0.5 shows it once.
    Mirror,
}

/// A node of a texture graph; textures refer to each other by index into `Scene::textures`.
#[derive(Clone, Debug)]
pub enum Texture {
    Constant(Vec3),
    /// An image looked up through a UV channel, after a UVW transform, wrapped per axis (U, V).
    /// `crop` maps 0..1 onto part of the image: [u, v, width, height] as fractions, v from the top.
    Bitmap {
        image: usize,
        channel: u32,
        transform: Affine3A,
        wrap: [Wrap; 2],
        crop: Option<[f32; 4]>,
        multiplier: Vec3,
        /// How the image is filtered over a pixel's footprint ([`TextureFilter`]).
        filter: TextureFilter,
        /// Each tile placed at random, so a repeat doesn't show.
        randomize: Option<TileRandom>,
    },
    /// A colour a node carries in its user attributes, or `default`.
    UserColor {
        name: String,
        default: Vec3,
    },
    /// A checker through a UV channel: two squares per unit of UVW along each axis (3ds Max's Checker
    /// at 1 tile shows 2 × 2), `b` where the squares' indices add up even (as in V-Ray).
    Checker {
        channel: u32,
        transform: Affine3A,
        a: usize,
        b: usize,
    },
    /// Blends `a` to `b` by how the surface faces (3ds Max's Falloff).
    Falloff {
        a: usize,
        b: usize,
        kind: FalloffKind,
    },
    /// V-Ray's dirt: `black` where other surfaces are near, within `radius`, `white` elsewhere.
    Dirt {
        white: usize,
        black: usize,
        radius: f32,
        /// How sharply it falls off: occlusion to the power 1 / (1 + falloff).
        falloff: f32,
        invert_normal: bool,
    },
    /// `edge` within `width` of a triangle's edge, `background` elsewhere (V-Ray's edges texture).
    Edges {
        edge: usize,
        background: usize,
        width: f32,
        /// Whether triangle edges inside a polygon count too.
        hidden: bool,
    },
    /// One of several textures by the triangle's material ID, or at random by object.
    MultiSub {
        ids: Vec<i32>,
        textures: Vec<usize>,
        default: usize,
        by_object: bool,
    },
    /// Fractal noise between `a` and `b` through a UVW source (3ds Max's Noise).
    Noise {
        a: usize,
        b: usize,
        channel: u32,
        transform: Affine3A,
        size: f32,
        levels: f32,
        low: f32,
        high: f32,
        phase: f32,
    },
    /// Two textures combined (3ds Max's Composite map as V-Ray's TexCompMax).
    Compose {
        a: usize,
        b: usize,
        operator: ComposeOperator,
    },
    /// Every texture's own output controls: inverted, then a multiplier and an offset.
    Adjust {
        input: usize,
        invert: bool,
        multiplier: Vec3,
        offset: Vec3,
    },
    /// A normal map with its axes changed: red or green flipped, the two swapped.
    NormalFlip {
        input: usize,
        flip_red: bool,
        flip_green: bool,
        swap: bool,
    },
    /// 3ds Max's Gradient: `colors` from v = 0 (the third) through `middle` (the second) to v = 1 (the first),
    /// along v, or outward from the centre when radial.
    Gradient {
        channel: u32,
        transform: Affine3A,
        colors: [usize; 3],
        middle: f32,
        radial: bool,
    },
    /// An output of a MaterialX graph (`Scene::graphs`), its first three components (a float in all three).
    Graph {
        graph: usize,
        node: u32,
        select: mtlx::MxSelect,
    },
    /// One of a texture's colour channels, in all three.
    Channel {
        input: usize,
        channel: usize,
    },
    /// a × b, channel by channel.
    Multiply {
        a: usize,
        b: usize,
    },
    /// a + (b − a) × amount.
    Mix {
        a: usize,
        b: usize,
        amount: f32,
    },
    /// The mean of the input's channels, in all three.
    Intensity(usize),
    /// Each channel clamped to [0, 1].
    Clamp(usize),
    /// A curve applied to each channel: cubic Bézier segments between points given as
    /// [x, y, in-handle x, in-handle y, out-handle x, out-handle y], handles relative to the point.
    Curve {
        input: usize,
        points: Vec<[f32; 6]>,
        /// The curve sampled evenly from the first point's x to the last's (see [`Texture::curve`]):
        /// solving each Bézier segment for x by bisection on every lookup was a large share of a
        /// textured product shot's render.
        table: Vec<f32>,
    },
    /// ((input × color_mult + color_offset), inverted if asked) × output_mult, clamped if asked.
    Output {
        input: usize,
        color_mult: Vec3,
        color_offset: Vec3,
        invert: bool,
        output_mult: Vec3,
        clamp: bool,
    },
    /// Hue shift (degrees), saturation (−1 grey … 0 unchanged), tint, brightness and contrast.
    ColorCorrect {
        input: usize,
        hue_shift: f32,
        saturation: f32,
        tint: Vec3,
        tint_strength: f32,
        brightness: f32,
        contrast: f32,
    },
    /// Layers bottom first, each blended over the ones below by its mode, times its mask and opacity.
    Composite {
        layers: Vec<CompositeLayer>,
    },
    /// Textures projected along the object's X, Y and Z axes and blended by the normal: the
    /// children see projected coordinates (position / size) in every UV channel.
    Triplanar {
        textures: [usize; 3],
        size: f32,
        /// Width of the transition between projections, 0 (hard) to 1.
        blend: f32,
        space: Space,
    },
}

/// One layer of a [`Texture::Composite`].
#[derive(Clone, Debug)]
pub struct CompositeLayer {
    pub texture: usize,
    pub mask: Option<usize>,
    pub mode: BlendMode,
    pub opacity: f32,
}

/// How a layer combines with what's below it (bg) — the modes of 3ds Max's Composite map, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Normal,
    Average,
    Add,
    Subtract,
    Darken,
    Multiply,
    ColorBurn,
    LinearBurn,
    Lighten,
    Screen,
    ColorDodge,
    LinearDodge,
    Spotlight,
    SpotlightBlend,
    Overlay,
    SoftLight,
    HardLight,
    PinLight,
    HardMix,
    Difference,
    Exclusion,
}

/// Where a projection's coordinates come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Object,
    World,
}

/// A material: constant values, and textures that replace some of them at each shading point.
#[derive(Clone, Debug)]
pub struct SurfaceMaterial {
    /// The name people know it by, for Cryptomatte.
    pub name: String,
    /// 3ds Max's material ID (effects channel).
    pub material_id: u32,
    pub constants: Material,
    /// Textures that replace constants at each shading point.
    pub maps: Vec<MaterialMap>,
    /// Bump from a height texture or a normal map; see [`BumpMap`].
    pub bump: Option<BumpMap>,
    pub visibility: Visibility,
    /// Set when the surface is a matte (a shadow catcher) for camera rays.
    pub matte: Option<Matte>,
    /// What fills the inside of a refracting surface.
    pub medium: Option<Medium>,
    /// Shadow rays pass it, tinted by its refraction (V-Ray's `refract_affect_shadows`).
    pub affects_shadows: bool,
    /// What the camera sees through it shows in alpha (V-Ray's `refract_affect_alpha` 1 or 2): glass over a
    /// transparent background stays as transparent as it is clear.
    pub refraction_in_alpha: bool,
    /// What it leaves in alpha (V-Ray's `MtlWrapper.alpha_contribution`, matte or not): 1 covers, 0 or below
    /// shows what's behind as background. A product shot's backdrop at −1, hidden from the camera, keeps the
    /// background transparent through glass.
    pub alpha_contribution: f32,
    /// Bounced light sees what it emits (V-Ray's `self_illumination_gi`).
    pub emission_gi: bool,
    /// Emits from its back as well as its front.
    pub emission_two_sided: bool,
    /// Set on the geometry of a mesh or sphere light; see [`GeometryLight`].
    pub light: Option<GeometryLight>,
    /// How deep in a path it still reflects and refracts (V-Ray's `reflect_depth`, `refract_depth`): past
    /// them that lobe goes on to nothing.
    pub reflect_depth: u32,
    pub refract_depth: u32,
    /// Past `refract_depth`, a refraction returns this colour (V-Ray's `refract_exit_color` with
    /// `refract_exit_color_on`); None carries the ray on straight, unbent.
    pub refract_exit: Option<Vec3>,
    /// What the surface's back looks like, when it differs (V-Ray's two-sided material).
    pub back: Option<usize>,
    /// What bounced light sees instead (V-Ray's override material).
    pub gi_material: Option<usize>,
    /// A blend material's layers, top first: one is picked at each hit.
    pub layers: Vec<Layer>,
    /// The frame an anisotropic reflection stretches along.
    pub anisotropy: Option<AnisotropyFrame>,
}

impl Default for SurfaceMaterial {
    fn default() -> SurfaceMaterial {
        SurfaceMaterial {
            name: String::new(),
            material_id: 0,
            constants: Material::default(),
            maps: Vec::new(),
            bump: None,
            visibility: Visibility::default(),
            matte: None,
            medium: None,
            affects_shadows: false,
            refraction_in_alpha: false,
            alpha_contribution: 1.0,
            emission_gi: true,
            emission_two_sided: true,
            light: None,
            reflect_depth: u32::MAX,
            refract_depth: u32::MAX,
            refract_exit: None,
            back: None,
            gi_material: None,
            layers: Vec::new(),
            anisotropy: None,
        }
    }
}

impl SurfaceMaterial {
    /// A surface that shows the same material on every hit.
    pub fn is_plain(&self) -> bool {
        self.back.is_none() && self.gi_material.is_none() && self.layers.is_empty()
    }

    /// Whether a shadow ray can get through at all: glass that lets shadows through, or a surface that
    /// isn't entirely there.
    pub fn passes_shadows(&self) -> bool {
        let textured = |slots: &[MapSlot]| self.maps.iter().any(|m| slots.contains(&m.slot));
        (self.affects_shadows
            && (self.constants.refraction.max_element() > 0.0 || textured(&[MapSlot::Refraction])))
            || self.constants.opacity != Vec3::ONE
            || textured(&[MapSlot::Opacity, MapSlot::OpacityColor])
    }
}

/// What makes a surface a light rather than an object (V-Ray's LightMesh and LightSphere): rays after a
/// bounce take its light and carry on through it, as they do through a rectangle light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryLight {
    pub affects_diffuse: bool,
    pub affects_specular: bool,
    /// Its number among the scene's lights, for light selects.
    pub index: usize,
}

/// One textured parameter of a material.
#[derive(Clone, Copy, Debug)]
pub struct MaterialMap {
    pub slot: MapSlot,
    pub texture: usize,
}

/// Which parameter a texture replaces. A float parameter reads the texture's first channel. A `...Gloss`
/// slot reads glossiness, which is 1 − roughness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapSlot {
    BaseColor,
    DiffuseRoughness,
    SpecularColor,
    SpecularRoughness,
    SpecularGloss,
    Metalness,
    Anisotropy,
    Refraction,
    RefractionRoughness,
    RefractionGloss,
    Opacity,
    OpacityColor,
    Emission,
    CoatAmount,
    CoatColor,
    CoatRoughness,
    CoatGloss,
    SheenColor,
    SheenRoughness,
    SheenGloss,
    Translucency,
    /// The thin film's thickness in micrometres (OpenPBR's unit; 0 is none).
    ThinFilmThickness,
}

/// How a falloff texture reads the way a surface faces, the view's cosine with the normal being c.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FalloffKind {
    /// (1 − c) / 2
    TowardsAway,
    /// 1 − |c|
    PerpendicularParallel,
    /// Dielectric Fresnel at c.
    Fresnel { ior: f32 },
    /// By the distance from the camera.
    Distance { near: f32, far: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposeOperator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Minimum,
    Maximum,
}

/// A map channel number standing for coordinates from the surface position: V-Ray's UVWGenObject and
/// UVWGenPlanarWorld.
pub const CHANNEL_OBJECT: u32 = u32::MAX;
pub const CHANNEL_WORLD: u32 = u32::MAX - 1;
/// Coordinates from a direction, as an environment map has them: u around, v up (V-Ray's
/// UVWGenEnvironment, spherical).
pub const CHANNEL_ENVIRONMENT: u32 = u32::MAX - 2;

/// V-Ray's UVW randomisation: each tile of a bitmap with its own offset, rotation and scale, drawn from
/// these ranges, and blended into its neighbours near the edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileRandom {
    pub seed: u32,
    pub offset_u: [f32; 2],
    pub offset_v: [f32; 2],
    /// Radians.
    pub rotation: [f32; 2],
    pub scale_u: [f32; 2],
    pub scale_v: [f32; 2],
    pub flip_u: bool,
    pub flip_v: bool,
    /// How far in from a tile's edge the blend reaches, in tiles.
    pub blend: f32,
}

/// One layer of a blend material, top first; the last has no weight of its own.
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    pub material: usize,
    /// How much of it there is: a texture, or a colour when None.
    pub weight_texture: Option<usize>,
    pub weight: Vec3,
}

/// How many extra-texture elements a render can hold.
pub const MAX_EXTRA_TEXTURES: usize = 4;

/// A render element: a named image beside the beauty.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderElement {
    pub name: String,
    pub kind: ElementKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ElementKind {
    Lighting,
    GlobalIllumination,
    Reflection,
    Specular,
    Refraction,
    SelfIllumination,
    Background,
    /// Photon-mapped caustics, which boa-ray doesn't make: black, as in V-Ray without them.
    Caustics,
    RawLighting,
    RawGlobalIllumination,
    DiffuseFilter,
    ReflectionFilter,
    RefractionFilter,
    ZDepth {
        black: f32,
        white: f32,
        clamp: bool,
        invert: bool,
    },
    /// The smooth normal in camera space.
    Normals,
    /// With the bump applied.
    BumpNormals,
    RenderId,
    ObjectId,
    MaterialId,
    /// Pixels per frame, divided by `max` and clamped to ±1 when `clamp`.
    Velocity {
        max: f32,
        clamp: bool,
    },
    /// A texture on what the camera sees, unlit.
    ExtraTexture {
        slot: usize,
    },
    Cryptomatte {
        by: CryptomatteBy,
        /// How many (ID, coverage) pairs a pixel keeps.
        levels: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CryptomatteBy {
    Node,
    Material,
    NodePath,
    Layer,
}

/// A homogeneous medium: light is absorbed and scattered per scene unit of distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Medium {
    pub absorption: Vec3,
    pub scattering: Vec3,
    /// Henyey–Greenstein's g: −1 scatters back, 1 forward.
    pub anisotropy: f32,
}

/// Where an anisotropic reflection's tangent comes from: normal × the object's own axis, turned about
/// the normal by `rotation` turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnisotropyFrame {
    pub axis: u8,
    pub rotation: f32,
}

/// Bump: the shading normal tilted by the slope of a texture read as height (its intensity), the
/// slope scaled by `amount`; or set from a tangent-space normal map.
#[derive(Clone, Copy, Debug)]
pub struct BumpMap {
    pub texture: usize,
    pub amount: f32,
    pub normal_map: bool,
    /// The texture is the shading normal itself, in world space (a MaterialX graph's `geometry_normal`).
    pub world: bool,
}

/// Which rays see a surface. Invisible surfaces let the ray carry on behind them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Visibility {
    pub camera: bool,
    /// Reflection, refraction and GI rays.
    pub secondary: bool,
    pub casts_shadows: bool,
}

impl Default for Visibility {
    fn default() -> Visibility {
        Visibility {
            camera: true,
            secondary: true,
            casts_shadows: true,
        }
    }
}

/// A matte surface: camera rays see the background through it, with the shadows it receives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matte {
    /// 1 opaque, 0 leaves alpha alone, −1 cuts alpha out (V-Ray's alpha contribution).
    pub alpha_contribution: f32,
    /// Show the shadows other objects cast on it.
    pub shadows: bool,
    /// Put those shadows into alpha, so they survive compositing onto any background.
    pub shadows_in_alpha: bool,
    pub shadow_tint: Vec3,
    pub shadow_brightness: f32,
    /// Also a matte for reflections and refractions (off: they see the real material).
    pub for_secondary_rays: bool,
}

/// One placement of a mesh, with its material: `slot_materials[s]` for triangles in slot `s` when the
/// list covers it, `material` otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct Instance {
    pub name: String,
    /// The name people know it by (V-Ray's `scene_name`: the node, then its path), for Cryptomatte.
    pub scene_names: Vec<String>,
    /// The name of the material the node names, whatever its faces show: Cryptomatte's material.
    pub material_name: String,
    /// 3ds Max's object ID (G-buffer channel).
    pub object_id: u32,
    /// Where it is one frame on, when it's animated, whether or not the render blurs it: what the
    /// velocity element measures.
    pub transform_next: Option<Affine3A>,
    /// Colours from its `user_attributes`, for textures that read them.
    pub attributes: Vec<(String, Vec3)>,
    pub mesh: usize,
    pub transform: Affine3A,
    /// Where it is at the end of the shutter, when it moves; it goes there in a straight line.
    pub transform_end: Option<Affine3A>,
    pub material: usize,
    pub slot_materials: Vec<usize>,
}

/// A rectangular area light: the corner plus two edge vectors span it; it emits towards `normal`. A
/// disc light is the ellipse inscribed in that rectangle.
#[derive(Clone, Debug)]
pub struct RectLight {
    pub name: String,
    pub corner: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub normal: Vec3,
    /// Emitted radiance (constant over the surface).
    pub radiance: Vec3,
    pub two_sided: bool,
    /// Whether camera rays see the light itself (V-Ray's "invisible" turns this off).
    pub visible_to_camera: bool,
    /// Whether reflected and refracted rays see it.
    pub visible_in_reflections: bool,
    pub disc: bool,
    /// Multiplies `radiance` across the surface: evaluated with UVW (s, t, 0), s along `u` and t
    /// along `v` from the corner.
    pub texture: Option<usize>,
    /// Narrows the light it sends (V-Ray's `directional`); see [`RectLight::spread`]. Seen directly,
    /// the light keeps `radiance`.
    pub directional: Option<Directional>,
    /// Whether the light reaches the diffuse and the specular lobes of materials (direct lighting).
    pub affects_diffuse: bool,
    pub affects_specular: bool,
    /// The resolution of the grid a textured light is importance-sampled on (V-Ray's
    /// `tex_resolution`), across `u` and along `v`; see [`LightMap`].
    pub texture_resolution: u32,
}

/// A light from a point or from a direction: V-Ray's LightOmni, LightSpot and LightDirect (three.js's
/// point, spot and directional lights). Nothing can hit it, so only next-event estimation reaches it,
/// and its shadows are hard.
#[derive(Clone, Debug)]
pub struct PointLight {
    pub name: String,
    pub kind: PointKind,
    /// For a point or spot: radiant intensity, so a surface facing it at distance d (in metres)
    /// receives `intensity / d^decay` of irradiance. For a directional light: the irradiance itself.
    pub intensity: Vec3,
    /// The falloff exponent: 2 is physical, 0 none (V-Ray's `decay`).
    pub decay: f32,
    /// Metres per scene unit, for the falloff.
    pub meters: f32,
    /// A directional light's disc, as its angular radius in radians: softens its shadows (the sun). The
    /// irradiance stays.
    pub angular_radius: f32,
    /// An IES light's distribution; [`PointLight::intensity`] then multiplies its candela.
    pub profile: Option<std::sync::Arc<IesProfile>>,
    pub affects_diffuse: bool,
    pub affects_specular: bool,
    pub shadows: bool,
}

/// A photometric web (IES LM-63, type C): candela by vertical angle from the light's −Z and horizontal
/// angle from its +X, in degrees.
#[derive(Clone, Debug, PartialEq)]
pub struct IesProfile {
    /// LM-63's photometric type: 1 is C, which boa-ray reads; 2 (B) and 3 (A) measure angles another way.
    pub photometric_type: u8,
    pub vertical: Vec<f32>,
    pub horizontal: Vec<f32>,
    /// `horizontal.len()` rows of `vertical.len()` values.
    pub candela: Vec<f32>,
    /// The lamps' lumens, as the file states them.
    pub lumens: f32,
}

impl IesProfile {
    /// Reads an LM-63 file; None if it isn't one.
    pub fn parse(text: &str) -> Option<IesProfile> {
        let tilt = text
            .lines()
            .position(|l| l.trim_start().starts_with("TILT"))?;
        let mut lines = text.lines().skip(tilt);
        let tilt_line = lines.next()?;
        if !tilt_line.trim().ends_with("NONE") {
            return None;
        }
        let rest: Vec<&str> = lines.collect();
        let mut numbers = rest
            .iter()
            .flat_map(|l| l.split(|c: char| c.is_whitespace() || c == ','))
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<f32>().ok());
        let mut next = || numbers.next();
        let (lamps, lumens, multiplier) = (next()?, next()?, next()?);
        let (n_vertical, n_horizontal) = (next()? as usize, next()? as usize);
        if n_vertical == 0 || n_horizontal == 0 {
            return None;
        }
        let photometric_type = next()? as u8;
        for _ in 0..7 {
            next()?; // units, three of shape, ballast, future use, watts
        }
        let vertical: Vec<f32> = (0..n_vertical).map(|_| next()).collect::<Option<_>>()?;
        let horizontal: Vec<f32> = (0..n_horizontal).map(|_| next()).collect::<Option<_>>()?;
        let candela: Vec<f32> = (0..n_vertical * n_horizontal)
            .map(|_| next().map(|v| v * multiplier))
            .collect::<Option<_>>()?;
        Some(IesProfile {
            photometric_type,
            vertical,
            horizontal,
            candela,
            lumens: (lamps * lumens).max(0.0),
        })
    }

    /// Candela at vertical angle `v` and horizontal angle `h`, in degrees.
    pub fn candela(&self, v: f32, h: f32) -> f32 {
        let last = *self.horizontal.last().unwrap_or(&0.0);
        // A web with less than the full circle repeats by symmetry: mirrored about its last plane
        let mut h = h.rem_euclid(360.0);
        let first = *self.horizontal.first().unwrap_or(&0.0);
        if (first - 90.0).abs() < 1e-3 && (last - 270.0).abs() < 1e-3 {
            // Symmetric about the 90°–270° plane
            if h < 90.0 {
                h = 180.0 - h;
            } else if h > 270.0 {
                h = 540.0 - h;
            }
        } else if last > 0.0 && last < 360.0 {
            let period = 2.0 * last;
            h = h.rem_euclid(period);
            if h > last {
                h = period - h;
            }
        }
        let span = |axis: &[f32], x: f32| -> (usize, usize, f32) {
            let hi = axis.partition_point(|&a| a <= x);
            if hi == 0 {
                (0, 0, 0.0)
            } else if hi >= axis.len() {
                (axis.len() - 1, axis.len() - 1, 0.0)
            } else {
                let (a, b) = (axis[hi - 1], axis[hi]);
                (hi - 1, hi, (x - a) / (b - a).max(1e-6))
            }
        };
        if v < *self.vertical.first().unwrap_or(&0.0) || v > *self.vertical.last().unwrap_or(&180.0)
        {
            return 0.0;
        }
        let n = self.vertical.len();
        let (v0, v1, fv) = span(&self.vertical, v);
        let (h0, h1, fh) = span(&self.horizontal, h);
        let at = |hi: usize, vi: usize| self.candela[hi * n + vi];
        let a = at(h0, v0) * (1.0 - fv) + at(h0, v1) * fv;
        let b = at(h1, v0) * (1.0 - fv) + at(h1, v1) * fv;
        a * (1.0 - fh) + b * fh
    }
}

#[derive(Clone, Copy, Debug)]
pub enum PointKind {
    /// Shines by a photometric web, from `position`; `to_light` turns world directions into the light's
    /// own axes.
    Ies {
        position: Vec3,
        to_light: glam::Mat3,
    },
    /// Shines every way from `position`.
    Omni { position: Vec3 },
    /// Shines from `position` along `axis` (unit), fading from the cone where cos(angle) =
    /// `cos_inner` to nothing at `cos_outer`, linearly in the angle or by smoothstep.
    Spot {
        position: Vec3,
        axis: Vec3,
        cos_inner: f32,
        cos_outer: f32,
        smooth: bool,
    },
    /// Parallel light travelling along `direction` (unit).
    Directional { direction: Vec3 },
}

impl PointLight {
    /// [`PointLight::towards`], the direction moved within the light's disc by two random numbers.
    pub fn towards_sampled(
        &self,
        p: Vec3,
        sample: impl FnOnce() -> (f32, f32),
    ) -> Option<(Vec3, f32, Vec3)> {
        let (wi, dist, e) = self.towards(p)?;
        if self.angular_radius <= 0.0 {
            return Some((wi, dist, e));
        }
        let (a, b) = sample();
        let r = self.angular_radius * a.sqrt();
        let phi = std::f32::consts::TAU * b;
        let helper = if wi.x.abs() > 0.5 { Vec3::Y } else { Vec3::X };
        let t = wi.cross(helper).normalize();
        let s = wi.cross(t);
        Some((
            (wi + (t * phi.cos() + s * phi.sin()) * r).normalize(),
            dist,
            e,
        ))
    }

    /// From `p`: the direction to the light (unit), the distance to it (infinite for a directional
    /// light) and the irradiance on a surface facing it; None where the light doesn't reach.
    pub fn towards(&self, p: Vec3) -> Option<(Vec3, f32, Vec3)> {
        let from = |position: Vec3| {
            let to = position - p;
            let dist = to.length();
            (dist > 0.0).then(|| {
                let falloff = (dist * self.meters).max(1e-6).powf(self.decay);
                (to / dist, dist, self.intensity / falloff)
            })
        };
        match self.kind {
            PointKind::Omni { position } => from(position),
            PointKind::Ies { position, to_light } => {
                let (wi, dist, e) = from(position)?;
                let d = to_light * -wi;
                let vertical = (-d.z).clamp(-1.0, 1.0).acos().to_degrees();
                let horizontal = d.y.atan2(d.x).to_degrees();
                let candela = self
                    .profile
                    .as_ref()
                    .map_or(0.0, |p| p.candela(vertical, horizontal));
                (candela > 0.0).then_some((wi, dist, e * candela))
            }
            PointKind::Spot {
                position,
                axis,
                cos_inner,
                cos_outer,
                smooth,
            } => {
                let (wi, dist, e) = from(position)?;
                let c = (-wi).dot(axis);
                if c <= cos_outer {
                    return None;
                }
                let k = if c >= cos_inner {
                    1.0
                } else if smooth {
                    let t = ((c - cos_outer) / (cos_inner - cos_outer)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    let (a, inner, outer) = (c.acos(), cos_inner.acos(), cos_outer.acos());
                    ((outer - a) / (outer - inner).max(1e-6)).clamp(0.0, 1.0)
                };
                Some((wi, dist, e * k))
            }
            PointKind::Directional { direction } => {
                Some((-direction, f32::INFINITY, self.intensity))
            }
        }
    }
}

impl Scene {
    /// How many lights a light select can name: rectangles, points, then mesh and sphere lights.
    pub fn light_count(&self) -> usize {
        self.lights.len() + self.point_lights.len() + self.geometry_lights
    }
}

impl RectLight {
    pub fn area(&self) -> f32 {
        let a = self.u.cross(self.v).length();
        if self.disc {
            a * std::f32::consts::FRAC_PI_4
        } else {
            a
        }
    }

    /// A point on the light from two uniform numbers, and its (s, t) across the bounding rectangle.
    pub fn sample(&self, a: f32, b: f32) -> (Vec3, f32, f32) {
        let (s, t) = if self.disc {
            let r = 0.5 * a.sqrt();
            let phi = std::f32::consts::TAU * b;
            (0.5 + r * phi.cos(), 0.5 + r * phi.sin())
        } else {
            (a, b)
        };
        (self.corner + self.u * s + self.v * t, s, t)
    }

    /// How much of `radiance` the light sends at `cos` from its normal: 1 for a plain light; for a
    /// directional one (1 − s) + s·(n+1)·cosⁿ, the part 1 − s left Lambertian and the rest in a lobe
    /// whose integral over solid angle matches the plain light's.
    pub fn spread(&self, cos: f32) -> f32 {
        match self.directional {
            Some(Directional {
                exponent: n,
                strength: s,
            }) => (1.0 - s) + s * (n + 1.0) * cos.max(0.0).powf(n),
            None => 1.0,
        }
    }

    /// Whether (s, t) across the bounding rectangle lies on the light.
    pub fn contains(&self, s: f32, t: f32) -> bool {
        if self.disc {
            (s - 0.5).powi(2) + (t - 0.5).powi(2) <= 0.25
        } else {
            (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t)
        }
    }
}

/// Where a textured light is bright, for sampling its points in proportion to what they send: a grid
/// over the light's (s, t) square, each cell weighted by the texture's luminance there. A product shot's lights
/// may carry HDR photographs of softboxes, bright tubes on a dark surround; sampled uniformly most samples
/// land on the surround and the direct light is noisy.
#[derive(Clone, Debug)]
pub struct LightMap {
    pub width: usize,
    pub height: usize,
    /// The cumulative share of rows 0..=j (the last is 1).
    pub row_cdf: Vec<f32>,
    /// Per row, the cumulative share of its cells 0..=i (each row's last is 1).
    pub cell_cdf: Vec<f32>,
    /// Each cell's density relative to uniform sampling (they average 1).
    pub density: Vec<f32>,
}

impl LightMap {
    /// From non-negative cell weights, row by row from t = 0. Every cell keeps a small share, so a
    /// texture that is black somewhere is still sampled there (the estimate stays unbiased if the
    /// weights miss a bright detail between their sample points). None when everything is black.
    pub fn new(width: usize, height: usize, weights: &[f32]) -> Option<LightMap> {
        let n = width * height;
        let total: f64 = weights.iter().map(|&w| w.max(0.0) as f64).sum();
        if n == 0 || weights.len() != n || total <= 0.0 {
            return None;
        }
        let floor = 0.02 * total / n as f64;
        let cells: Vec<f64> = weights.iter().map(|&w| w.max(0.0) as f64 + floor).collect();
        let total = total + floor * n as f64;
        let mut row_cdf = Vec::with_capacity(height);
        let mut cell_cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for row in cells.chunks(width) {
            let sum: f64 = row.iter().sum();
            let mut c = 0.0;
            for &w in row {
                c += w;
                cell_cdf.push((c / sum) as f32);
            }
            acc += sum;
            row_cdf.push((acc / total) as f32);
        }
        let density = cells
            .iter()
            .map(|&w| (w * n as f64 / total) as f32)
            .collect();
        Some(LightMap {
            width,
            height,
            row_cdf,
            cell_cdf,
            density,
        })
    }

    /// (s, t) from two uniform numbers, and the density there relative to uniform sampling.
    pub fn sample(&self, a: f32, b: f32) -> (f32, f32, f32) {
        let (j, fa) = invert(&self.row_cdf, a);
        let row = &self.cell_cdf[j * self.width..(j + 1) * self.width];
        let (i, fb) = invert(row, b);
        (
            (i as f32 + fb) / self.width as f32,
            (j as f32 + fa) / self.height as f32,
            self.density[j * self.width + i],
        )
    }

    /// The density at (s, t) relative to uniform sampling.
    pub fn density_at(&self, s: f32, t: f32) -> f32 {
        let i = ((s.max(0.0) * self.width as f32) as usize).min(self.width - 1);
        let j = ((t.max(0.0) * self.height as f32) as usize).min(self.height - 1);
        self.density[j * self.width + i]
    }
}

/// The interval of a cumulative table that `x` falls in, and where in it (0..1).
fn invert(cdf: &[f32], x: f32) -> (usize, f32) {
    let k = cdf.partition_point(|&c| c <= x).min(cdf.len() - 1);
    let lo = if k == 0 { 0.0 } else { cdf[k - 1] };
    let width = cdf[k] - lo;
    let f = if width > 0.0 { (x - lo) / width } else { 0.5 };
    (k, f.clamp(0.0, 1.0 - f32::EPSILON))
}

/// A directional light's lobe: cosⁿ with n = `exponent`, holding `strength` of its light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Directional {
    pub exponent: f32,
    pub strength: f32,
}

/// A light select: everything `lights` contribute to the image, direct and indirect.
#[derive(Clone, Debug)]
pub struct LightSelect {
    pub name: String,
    pub lights: Vec<usize>,
}

/// A pinhole camera. Rays leave `origin` through an image plane at distance 1 along `forward`, whose
/// half-width is `tan_half_fov` (horizontal) and half-height follows the image aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub origin: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    pub tan_half_fov: f32,
    /// Off-axis shift, as fractions of the image width and height, in V-Ray's and 3ds Max's sign
    /// (CameraPhysical's `horizontal_offset`, `vertical_offset`, Max's Lens Shift): positive moves
    /// the image's content right and up, so the frame left and down. V-Ray measures both in frame
    /// widths; the translator converts the vertical one.
    pub shift: glam::Vec2,
    /// An orthographic camera's width across the frame, in scene units; rays then run parallel.
    pub ortho_width: Option<f32>,
    /// Tilt correction, horizontal and vertical (V-Ray's `horizontal_shift` and `lens_shift`): the image
    /// plane turned, so verticals stay parallel.
    pub tilt: glam::Vec2,
    /// A thin lens, for depth of field.
    pub lens: Option<Lens>,
    /// How much of the natural cos⁴ falloff towards the frame's edge the image takes, 0 to 1.
    pub vignetting: f32,
    /// Where the camera is at the end of the shutter, when it moves.
    pub end: Option<CameraEnd>,
}

/// A thin lens: rays leave a disc (or a polygon of `blades` sides) and meet where they would at the
/// focus plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub aperture_radius: f32,
    pub focus_distance: f32,
    /// 0 is a round aperture.
    pub blades: u32,
    pub blade_rotation: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraEnd {
    pub origin: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
}

impl Scene {
    /// Whether a velocity element asks for each hit's movement.
    pub fn wants_velocity(&self) -> bool {
        self.wants_velocity
    }
}

impl Camera {
    /// The camera at `time` through the shutter, 0 to 1.
    pub fn at(&self, time: f32) -> Camera {
        match self.end {
            Some(e) => Camera {
                origin: self.origin.lerp(e.origin, time),
                right: self.right.lerp(e.right, time).normalize_or(self.right),
                up: self.up.lerp(e.up, time).normalize_or(self.up),
                forward: self
                    .forward
                    .lerp(e.forward, time)
                    .normalize_or(self.forward),
                ..*self
            },
            None => *self,
        }
    }
}

/// How samples are filtered into pixels. `width` is the filter's full width in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PixelFilter {
    Box {
        width: f32,
    },
    /// Lanczos with a = 2, stretched over the width.
    Lanczos {
        width: f32,
    },
    /// A Gaussian whose width covers ±3σ.
    Gaussian {
        width: f32,
    },
}

impl PixelFilter {
    pub fn radius(&self) -> f32 {
        match *self {
            PixelFilter::Box { width }
            | PixelFilter::Lanczos { width }
            | PixelFilter::Gaussian { width } => (width * 0.5).max(0.5),
        }
    }

    /// The filter's weight at an offset of `x` pixels from the pixel centre (one axis).
    pub fn weight(&self, x: f32) -> f32 {
        let r = self.radius();
        if x.abs() > r {
            return 0.0;
        }
        match *self {
            PixelFilter::Box { .. } => 1.0,
            PixelFilter::Lanczos { .. } => {
                let t = 2.0 * x / r;
                sinc(t) * sinc(t / 2.0)
            }
            PixelFilter::Gaussian { .. } => {
                let sigma = r / 3.0;
                (-(x * x) / (2.0 * sigma * sigma)).exp()
            }
        }
    }
}

fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-5 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        px.sin() / px
    }
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub width: u32,
    pub height: u32,
    pub camera: Camera,
    /// The camera or an instance moves through the shutter: samples spread over it.
    pub motion_blur: bool,
    pub filter: PixelFilter,
    /// Caps the radiance secondary rays bring back (V-Ray's "max ray intensity"). Biased: it removes
    /// energy along with fireflies, so it's only set when the source scene asks for it.
    pub indirect_clamp: Option<f32>,
    /// Caps each camera sample, per channel, after exposure and before the pixel filter (V-Ray's colour
    /// mapping with `subpixel_mapping` and `clamp_output`, at `clamp_level`): no dark rings from a sharp
    /// filter around a very bright pixel, such as the sun in a mirror.
    pub sample_clamp: Option<f32>,
    /// The image is multiplied by this before output: camera exposure and white balance.
    pub exposure: Vec3,
    pub meshes: Vec<Mesh>,
    pub instances: Vec<Instance>,
    pub materials: Vec<SurfaceMaterial>,
    pub textures: Vec<Texture>,
    /// MaterialX graphs, which `Texture::Graph` reads.
    pub graphs: Vec<mtlx::MxGraph>,
    pub images: Vec<Image>,
    pub lights: Vec<RectLight>,
    /// Point, spot and directional lights. In light selects they are numbered after `lights`.
    pub point_lights: Vec<PointLight>,
    /// Mesh and sphere lights (as geometry with a [`GeometryLight`] material). In light selects they
    /// are numbered after `point_lights`.
    pub geometry_lights: usize,
    /// The dome light, if the scene has one.
    pub dome: Option<Dome>,
    /// Each light's importance map (None for an untextured light), built by the renderer the first
    /// time it samples a light; translators leave it empty.
    pub light_maps: std::sync::OnceLock<Vec<Option<LightMap>>>,
    /// Each image's mip-map, built by the renderer the first time a filtered texture is looked up.
    pub mip_maps: std::sync::OnceLock<Vec<MipMap>>,
    /// Bounced light past the first bounce comes from a light cache, as V-Ray's light cache secondary
    /// engine does; None traces every bounce.
    pub light_cache: Option<LightCacheSettings>,

    /// Named groups of lights whose light is also output on its own (V-Ray's light selects, which
    /// the frame buffer's LightMix recombines).
    pub light_selects: Vec<LightSelect>,
    /// The render elements the scene asks for.
    pub elements: Vec<RenderElement>,
    /// A velocity element is among them.
    pub wants_velocity: bool,
    /// The textures extra-texture elements show, by the slot each names.
    pub extra_textures: Vec<usize>,
    /// What the translator couldn't represent; the render goes ahead without it.
    pub warnings: Vec<String>,
}

/// An infinitely distant light around the scene (V-Ray's Dome light): a colour, optionally times an
/// equirectangular image. Directions map to the image as V-Ray's `spherical_vray` environment mapping
/// does (see [`Dome::uv`]).
#[derive(Clone, Debug)]
pub struct Dome {
    pub name: String,
    /// Colour × intensity, multiplying the image.
    pub color: Vec3,
    /// The image, an index into [`Scene::images`].
    pub image: Option<usize>,
    /// World directions into the dome's own frame (Z up).
    pub to_dome: glam::Mat3,
    /// Only the upper hemisphere emits when false (V-Ray's `dome_spherical` off).
    pub spherical: bool,
    pub visible_to_camera: bool,
    /// Where the camera sees it, the pixel is covered in alpha (V-Ray's LightDome `affect_alpha`, on unless
    /// a scene turns it off as 3ds Max does); an environment's background leaves alpha 0.
    pub in_alpha: bool,
    pub affects_diffuse: bool,
    pub affects_specular: bool,
    /// V-Ray's environment map rather than a dome light: what a bounce finds there is a secondary ray's
    /// radiance, so the scene's max ray intensity caps it.
    pub environment: bool,
    /// Importance sampling: per image row, the cumulative weights of its pixels (luminance × sin θ),
    /// and the cumulative weights of the rows. Empty without an image.
    pub row_cdf: Vec<f32>,
    pub pixel_cdf: Vec<f32>,
    /// What the camera sees there instead, when it differs (V-Ray's environment with its own background).
    pub background: Option<Backdrop>,
    /// What reflections and refractions see there instead (V-Ray's reflection environment).
    pub reflection: Option<Backdrop>,
}

/// A colour times an optional image, as the camera sees the environment.
#[derive(Clone, Debug, PartialEq)]
pub struct Backdrop {
    pub color: Vec3,
    pub image: Option<usize>,
    /// A texture looked up by direction ([`CHANNEL_ENVIRONMENT`]), in place of an image.
    pub texture: Option<usize>,
}

impl Dome {
    /// Where a dome-frame direction lands on the image: u around the horizon, v from the top (+Z).
    pub fn uv(d: Vec3) -> (f32, f32) {
        // V-Ray's layout: u = 0.5 + φ / 2π with φ from +X towards +Y, neither mirrored nor turned by a
        // quarter
        // Normalised: a scaled dome helper leaves the dome's frame unnormalised, and the image was squeezed
        let d = d.normalize_or(Vec3::Z);
        let phi = d.y.atan2(d.x);
        let u = 0.5 + phi / std::f32::consts::TAU;
        let v = d.z.clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
        (u.rem_euclid(1.0), v)
    }

    /// The dome-frame direction at image coordinates (u, v), the inverse of [`Dome::uv`].
    pub fn direction(u: f32, v: f32) -> Vec3 {
        let phi = (u - 0.5) * std::f32::consts::TAU;
        let theta = v * std::f32::consts::PI;
        let s = theta.sin();
        Vec3::new(s * phi.cos(), s * phi.sin(), theta.cos())
    }

    /// Builds the sampling tables for `image` (luminance × sin θ per pixel), combined with BSDF
    /// sampling by plain multiple importance sampling.
    pub fn tables(image: &Image) -> (Vec<f32>, Vec<f32>) {
        let (w, h) = (image.width as usize, image.height as usize);
        let lum = |p: [f32; 4]| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0);
        let sin = |y: usize| (((y as f32 + 0.5) / h as f32) * std::f32::consts::PI).sin();
        let mut pixel_cdf = Vec::with_capacity(w * h);
        let mut row_cdf = Vec::with_capacity(h);
        let mut rows_total = 0.0f64;
        // Each pixel weighed by the brightest of it and its neighbours (around in u, clamped in v): the image is looked up
        // bilinearly, so a one-pixel sun lights its neighbours' directions too, and weighed by its own pixel alone those
        // were left to BSDF samples, as fireflies
        let lums: Vec<f32> = image.pixels.iter().map(|&p| lum(p)).collect();
        let around = |x: usize, y: usize| {
            let mut m = 0.0f32;
            for dy in [-1i64, 0, 1] {
                let yy = (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                for dx in [-1i64, 0, 1] {
                    let xx = (x as i64 + dx).rem_euclid(w as i64) as usize;
                    m = m.max(lums[yy * w + xx]);
                }
            }
            m
        };
        for y in 0..h {
            let sin = sin(y);
            let mut acc = 0.0f64;
            for x in 0..w {
                let l = around(x, y);
                acc += (l * sin) as f64 + 1e-12;
                pixel_cdf.push(acc as f32);
            }
            rows_total += acc;
            row_cdf.push(rows_total as f32);
        }
        (row_cdf, pixel_cdf)
    }
}

impl Image {
    /// The [`Image::source`] of a file decoded with a colour space and gamma.
    pub fn decoded_from(path: &str, color_space: i64, gamma: f32) -> String {
        format!("{path}|{color_space}|{gamma}")
    }
}

impl Texture {
    /// A [`Texture::Curve`] with its lookup table.
    pub fn curve(input: usize, points: Vec<[f32; 6]>) -> Texture {
        const SAMPLES: usize = 1024;
        let table = match (points.first(), points.last()) {
            (Some(a), Some(b)) if b[0] > a[0] => (0..SAMPLES)
                .map(|i| {
                    bezier_curve(
                        &points,
                        a[0] + (b[0] - a[0]) * i as f32 / (SAMPLES - 1) as f32,
                    )
                })
                .collect(),
            _ => Vec::new(),
        };
        Texture::Curve {
            input,
            points,
            table,
        }
    }
}

/// A curve of cubic Bézier segments at `x`: each segment solved for x by bisection. Outside the
/// points, the end values.
pub fn bezier_curve(points: &[[f32; 6]], x: f32) -> f32 {
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return x;
    };
    if x <= first[0] {
        return first[1];
    }
    if x >= last[0] {
        return last[1];
    }
    let i = points.windows(2).position(|w| x <= w[1][0]).unwrap_or(0);
    let (a, b) = (points[i], points[i + 1]);
    let xs = [a[0], a[0] + a[4], b[0] + b[2], b[0]];
    let ys = [a[1], a[1] + a[5], b[1] + b[3], b[1]];
    let at = |k: &[f32; 4], t: f32| {
        let u = 1.0 - t;
        u * u * u * k[0] + 3.0 * u * u * t * k[1] + 3.0 * u * t * t * k[2] + t * t * t * k[3]
    };
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if at(&xs, mid) < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(&ys, 0.5 * (lo + hi))
}
