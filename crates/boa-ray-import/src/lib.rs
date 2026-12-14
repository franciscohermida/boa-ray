//! Translates a V-Ray scene (`boa_ray_vrscene::Scene`) into boa-ray's scene, mapping its plugins' surface to
//! boa-ray's core. What can't be represented is reported in `Scene::warnings`, never silently dropped.

mod mtlx;
mod prague;
pub use prague::DATASET as PRAGUE_DATASET;
mod sky;

use std::collections::{BTreeMap, HashMap};

use boa_ray_scene::{
    AnisotropyFrame, BlendMode, BumpMap, Camera, ComposeOperator, CompositeLayer, CryptomatteBy,
    Directional, Dome, ElementKind, FalloffKind, Image, Instance, LightCacheSettings, LightSelect,
    MapSlot, MaterialMap, Matte, Medium, Mesh, PixelFilter, PointKind, PointLight, RectLight,
    RenderElement, Scene, Space, SurfaceMaterial, Texture, TextureFilter, UvChannel, Visibility,
    Wrap,
};
use boa_ray_shade::{Layering, Material, ReflectionModel};
use boa_ray_vrscene::PluginRef;
use boa_ray_vrscene::{Plugin, Scene as VrScene, Transform, Value};
use glam::{Affine3A, Mat3A, Vec3, Vec3A};
use std::borrow::Cow;

/// Plugins this translator reads.
const HANDLED: &[&str] = &[
    "Node",
    "GeomStaticMesh",
    "MtlSingleBRDF",
    "MtlRenderStats",
    "MtlWrapper",
    "BRDFVRayMtl",
    "MtlVRmat",
    "LightRectangle",
    "LightOmni",
    "LightSpot",
    "LightDirect",
    "LightDome",
    "LightIES",
    "SunLight",
    "TexSky",
    "SettingsEnvironment",
    "LightSphere",
    "LightMesh",
    "BRDFLight",
    "UVWGenEnvironment",
    "RenderView",
    "SettingsOutput",
    "FilterLanczos",
    "FilterBox",
    "FilterArea",
    "FilterGaussian",
    "TexBitmap",
    "TexChecker",
    "TexFalloff",
    "TexDirt",
    "TexEdges",
    "TexMulti",
    "TexNoiseMax",
    "TexCompMax",
    "TexUserColor",
    "TexRGBMultiplyMax",
    "TexNormalMapFlip",
    "TexGradient",
    "TexNormalBump",
    "TexAColorOp",
    "TexBezierCurve",
    "UVWGenObject",
    "UVWGenPlanarWorld",
    "Mtl2Sided",
    "MtlOverride",
    "BRDFLayered",
    "BitmapBuffer",
    "UVWGenChannel",
    "TexCombineColor",
    "TexAColor",
    "CameraPhysical",
    "MtlMulti",
    "TexCombineFloat",
    "TexFloatToColor",
    "TexBezierCurveColor",
    "TexOutput",
    "ColorCorrection",
    "TexLayeredMax",
    "TexTriPlanar",
    "UVWGenRandomizer",
    "RenderChannelLightSelect",
    "RenderChannelLightMix",
    "RenderChannelExtraTex",
    "RenderChannelColor",
    "RenderChannelZDepth",
    "RenderChannelNormals",
    "RenderChannelBumpNormals",
    "RenderChannelRenderID",
    "RenderChannelNodeID",
    "RenderChannelMtlID",
    "RenderChannelVelocity",
    "RenderChannelCryptomatte",
    "MtlMaterialID",
    "Instancer",
    "Instancer2",
    "GeomPlane",
    "GeomInfinitePlane",
    "GeomMeshFile",
    "GeomDisplacedMesh",
    "GeomStaticSmoothedMesh",
];

pub fn translate(vr: &VrScene) -> Scene {
    translate_with(vr, &|path| {
        std::fs::read(path)
            .or_else(|e| from_data_folder(path).ok_or(e))
            .ok()
            .map(Cow::Owned)
    })
}

/// [`translate`] for a scene file in `folder`: a file it names is looked for where it says, then
/// beside the scene (its own relative path, then by name), so a scene travels with its files, then in
/// boa-ray's data folder.
pub fn translate_at(vr: &VrScene, folder: &std::path::Path) -> Scene {
    translate_with(vr, &|path| {
        std::fs::read(path)
            .or_else(|_| std::fs::read(folder.join(path)))
            .or_else(
                |e| match std::path::Path::new(&path.replace('\\', "/")).file_name() {
                    Some(name) => std::fs::read(folder.join(name)),
                    None => Err(e),
                },
            )
            .or_else(|e| from_data_folder(path).ok_or(e))
            .ok()
            .map(Cow::Owned)
    })
}

/// A file by its name from boa-ray's data folder, for data too big to travel with a scene (the PRG sky's
/// dataset): `BOA_RAY_DATA`, else `%LOCALAPPDATA%\boa-ray\data` on Windows and `~/.local/share/boa-ray` elsewhere.
/// Only those files: a missing bitmap mustn't pick up a file of the same name there.
fn from_data_folder(path: &str) -> Option<Vec<u8>> {
    let name = std::path::Path::new(&path.replace('\\', "/"))
        .file_name()?
        .to_owned();
    if name != prague::DATASET {
        return None;
    }
    let folder = std::env::var_os("BOA_RAY_DATA")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA").map(|d| std::path::Path::new(&d).join("boa-ray/data"))
        })
        .or_else(|| {
            std::env::var_os("HOME").map(|d| std::path::Path::new(&d).join(".local/share/boa-ray"))
        })?;
    std::fs::read(folder.join(name)).ok()
}

/// [`translate`] with the files the scene names (bitmaps) read by `files`, for hosts without a file
/// system: the browser gets them from the page.
pub fn translate_with<'f>(
    vr: &'f VrScene,
    files: &'f dyn Fn(&str) -> Option<Cow<'f, [u8]>>,
) -> Scene {
    translate_reusing(vr, files, Vec::new())
}

/// [`translate_with`] for an edited scene: `decoded` holds images an earlier translation decoded
/// (its `Scene::images`), and one the scene still names, from the same file decoded the same way, is
/// moved in instead of decoded again. Leave out the images of files whose bytes changed.
pub fn translate_reusing<'f>(
    vr: &'f VrScene,
    files: &'f dyn Fn(&str) -> Option<Cow<'f, [u8]>>,
    decoded: Vec<Image>,
) -> Scene {
    let mut t = Translator {
        vr,
        files,
        decoded: decoded.into_iter().map(|i| (i.source.clone(), i)).collect(),
        warnings: Vec::new(),
        materials: Vec::new(),
        material_ids: HashMap::new(),
        meshes: Vec::new(),
        mesh_ids: HashMap::new(),
        textures: Vec::new(),
        graphs: Vec::new(),
        texture_ids: HashMap::new(),
        images: Vec::new(),
        image_ids: HashMap::new(),
        alpha_images: HashMap::new(),
        camera_exposure: Vec3::ONE,
        motion: false,
        camera_origin: Vec3::ZERO,
        plane_centre: Vec3::ZERO,
    };

    let (width, height) = t.resolution();
    let camera = t.camera();
    let filter = t.filter();
    let indirect_clamp = t.indirect_clamp();
    let sample_clamp = t.vr.of_kind("SettingsColorMapping").next().and_then(|c| {
        let float = |k: &str, d: f64| c.get(k).and_then(|v| v.first().as_f64()).unwrap_or(d);
        (float("subpixel_mapping", 0.0) != 0.0 && float("clamp_output", 0.0) != 0.0)
            .then(|| float("clamp_level", 1.0) as f32)
    });
    let light_cache = t.light_cache();
    let exposure = t.exposure() * t.camera_exposure;
    let mut instances = Vec::new();
    for node in vr.of_kind("Node") {
        if node.get("visible").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        let Some(geom) = t.reference(node, "geometry") else {
            continue;
        };
        if matches!(geom.kind.as_str(), "Instancer" | "Instancer2") {
            instances.extend(t.instanced(node, geom));
            continue;
        }
        if matches!(geom.kind.as_str(), "GeomPlane" | "GeomInfinitePlane") {
            let to_local = affine(transform(node.get("transform"))).inverse();
            t.plane_centre = to_local.transform_point3(t.camera_origin);
        }
        let Some(mesh) = t.mesh(geom) else { continue };
        let (material, slot_materials) = match node.get("material").and_then(|v| v.first().as_ref())
        {
            Some(r) => t.binding(&r.plugin.clone(), mesh),
            None => (t.default_material(), Vec::new()),
        };
        instances.push(Instance {
            name: node.name.clone(),
            scene_names: match node.get("scene_name").map(Value::first) {
                Some(Value::ListString(names)) => names.clone(),
                _ => Vec::new(),
            },
            object_id: node
                .get("objectID")
                .and_then(|v| v.first().as_f64())
                .unwrap_or(0.0) as u32,
            transform_next: node.get("transform").and_then(last_transform).map(affine),
            attributes: user_colors(node),
            material_name: node
                .get("material")
                .and_then(|v| v.first().as_ref())
                .and_then(|r| t.material_label(&r.plugin))
                .unwrap_or_default(),
            mesh,
            transform: affine(transform(node.get("transform"))),
            transform_end: node
                .get("transform")
                .filter(|_| t.motion)
                .and_then(last_transform)
                .map(affine),
            material,
            slot_materials,
        });
    }
    let mut lights = Vec::new();
    let mut light_plugins = Vec::new();
    for l in vr.of_kind("LightRectangle") {
        if let Some(light) = t.rect_light(l) {
            lights.push(light);
            light_plugins.push(l);
        }
    }
    // Point, spot and directional lights, numbered after the rectangles in light selects
    let mut point_lights = Vec::new();
    for kind in ["LightOmni", "LightSpot", "LightDirect"] {
        for l in vr.of_kind(kind) {
            if let Some(light) = t.point_light(l) {
                point_lights.push(light);
                light_plugins.push(l);
            }
        }
    }
    for l in vr.of_kind("LightIES") {
        if let Some(light) = t.ies_light(l) {
            point_lights.push(light);
            light_plugins.push(l);
        }
    }
    for l in vr.of_kind("SunLight") {
        if let Some(light) = t.sun_light(l) {
            point_lights.push(light);
            light_plugins.push(l);
        }
    }
    // Sphere and mesh lights are geometry that emits, numbered after those
    let mut geometry_lights = 0;
    for l in vr.of_kind("LightSphere").chain(vr.of_kind("LightMesh")) {
        let index = light_plugins.len();
        if let Some(instance) = t.geometry_light(l, index) {
            instances.push(instance);
            light_plugins.push(l);
            geometry_lights += 1;
        }
    }
    let light_selects = t.light_selects(&light_plugins);
    let mut domes = vr.of_kind("LightDome").filter_map(|l| t.dome(l));
    let dome = domes.next();
    if domes.next().is_some() {
        t.warn("more than one dome light; only the first is used".into());
    }
    // The environment map lights the scene as a dome does, when there's no dome light
    let environment = t.environment();
    let dome = match (dome, environment) {
        (Some(d), Some(_)) => {
            t.warn("a dome light beside an environment map: only the dome is used".into());
            Some(d)
        }
        (d, e) => d.or(e),
    };

    // Everything else in the file, counted by type
    let mut skipped: BTreeMap<&str, usize> = BTreeMap::new();
    for p in vr.plugins.values() {
        let kind = p.kind.as_str();
        if !HANDLED.contains(&kind) && !kind.starts_with("Settings") && kind != "InfoRenderEngine" {
            *skipped.entry(kind).or_default() += 1;
        }
    }
    for (kind, n) in skipped {
        t.warn(format!("{kind} ×{n} isn't supported yet; ignored"));
    }

    let motion_blur = camera.end.is_some() || instances.iter().any(|i| i.transform_end.is_some());
    let (elements, extra_textures) = render_elements(&mut t, vr);
    let wants_velocity = elements
        .iter()
        .any(|e: &RenderElement| matches!(e.kind, ElementKind::Velocity { .. }));
    Scene {
        width,
        height,
        camera,
        motion_blur,
        filter,
        indirect_clamp,
        sample_clamp,
        exposure,
        meshes: t.meshes,
        instances,
        materials: t.materials,
        dome,
        light_maps: Default::default(),
        mip_maps: Default::default(),
        light_cache,
        textures: t.textures,
        graphs: t.graphs,
        images: t.images,
        lights,
        point_lights,
        geometry_lights,
        light_selects,
        elements,
        wants_velocity,
        extra_textures,
        warnings: t.warnings,
    }
}

struct Translator<'a> {
    vr: &'a VrScene,
    files: &'a dyn Fn(&str) -> Option<Cow<'a, [u8]>>,
    /// Images decoded by an earlier translation, by [`Image::source`] ([`translate_reusing`]).
    decoded: HashMap<String, Image>,
    warnings: Vec<String>,
    materials: Vec<SurfaceMaterial>,
    material_ids: HashMap<String, usize>,
    meshes: Vec<Mesh>,
    mesh_ids: HashMap<String, usize>,
    textures: Vec<Texture>,
    /// MaterialX graphs read from `.mtlx` files (`mtlx.rs`).
    graphs: Vec<boa_ray_scene::mtlx::MxGraph>,
    texture_ids: HashMap<String, usize>,
    images: Vec<Image>,
    image_ids: HashMap<String, Option<usize>>,
    /// Each image whose alpha a texture reads (`out_alpha`), as a grey image of its own.
    alpha_images: HashMap<usize, usize>,
    /// What the physical camera's exposure multiplies the image by.
    camera_exposure: Vec3,
    /// Motion blur is on: objects' animated transforms matter.
    motion: bool,
    camera_origin: Vec3,
    /// The camera in the plane's own space, for an infinite plane's rings.
    plane_centre: Vec3,
}

impl<'a> Translator<'a> {
    fn warn(&mut self, w: String) {
        if !self.warnings.contains(&w) {
            self.warnings.push(w);
        }
    }

    fn reference(&mut self, p: &Plugin, param: &str) -> Option<&'a Plugin> {
        let r = p.get(param)?.first().as_ref()?;
        let target = self.vr.get(&r.plugin);
        if target.is_none() {
            self.warn(format!(
                "{}.{param} names {}, which isn't in the file",
                p.name, r.plugin
            ));
        }
        target
    }

    fn resolution(&self) -> (u32, u32) {
        let out = self.vr.of_kind("SettingsOutput").next();
        let get = |k: &str, d: i64| {
            out.and_then(|o| o.get(k))
                .and_then(Value::as_i64)
                .unwrap_or(d)
        };
        (
            get("img_width", 640).max(1) as u32,
            get("img_height", 480).max(1) as u32,
        )
    }

    /// RenderView: the camera looks down its transform's −Z, with +Y up; `fov` is horizontal, in
    /// radians.
    fn camera(&mut self) -> Camera {
        let view = self.vr.of_kind("RenderView").next();
        let tr = transform(view.and_then(|v| v.get("transform")));
        let fov = view
            .and_then(|v| v.get("fov"))
            .and_then(|v| v.first().as_f64())
            .unwrap_or(std::f64::consts::FRAC_PI_4) as f32;
        let orthographic =
            view.is_some_and(|v| v.get("orthographic").and_then(Value::as_bool) == Some(true));
        let ortho_width = orthographic.then(|| {
            view.and_then(|v| v.get("orthographicWidth"))
                .and_then(|v| v.first().as_f64())
                .map(|w| w as f32)
                // 3ds Max leaves the width out: what the field of view spans at the target's distance
                .unwrap_or_else(|| {
                    let focus = view
                        .and_then(|v| v.get("focalDistance"))
                        .and_then(|v| v.first().as_f64())
                        .unwrap_or(200.0) as f32;
                    2.0 * focus * (0.5 * fov).tan()
                })
        });
        self.camera_origin = Vec3::new(
            tr.offset[0] as f32,
            tr.offset[1] as f32,
            tr.offset[2] as f32,
        );
        let physical = self
            .vr
            .of_kind("CameraPhysical")
            .next()
            .map(|c| self.physical_camera(c, fov));
        let (fov, shift, tilt, lens, vignetting) = match &physical {
            Some(p) => (p.fov, p.shift, p.tilt, p.lens, p.vignetting),
            None => (fov, glam::Vec2::ZERO, glam::Vec2::ZERO, None, 0.0),
        };
        self.camera_exposure = physical.as_ref().map_or(Vec3::ONE, |p| p.exposure);
        // Motion blur: from SettingsMotionBlur or the physical camera's own switch
        self.motion = physical.as_ref().is_some_and(|p| p.motion)
            || self
                .vr
                .of_kind("SettingsMotionBlur")
                .next()
                .and_then(|p| p.get("on"))
                .and_then(|v| v.first().as_f64())
                .is_some_and(|v| v != 0.0);
        let end = view
            .and_then(|v| v.get("transform"))
            .filter(|_| self.motion)
            .and_then(last_transform)
            .filter(|e| e.matrix != tr.matrix || e.offset != tr.offset)
            .map(|e| boa_ray_scene::CameraEnd {
                origin: Vec3::new(e.offset[0] as f32, e.offset[1] as f32, e.offset[2] as f32),
                right: Vec3::from(e.matrix[0]).normalize(),
                up: Vec3::from(e.matrix[1]).normalize(),
                forward: -Vec3::from(e.matrix[2]).normalize(),
            });
        let m = tr.matrix;
        Camera {
            ortho_width,
            origin: Vec3::new(
                tr.offset[0] as f32,
                tr.offset[1] as f32,
                tr.offset[2] as f32,
            ),
            right: Vec3::from(m[0]).normalize(),
            up: Vec3::from(m[1]).normalize(),
            forward: -Vec3::from(m[2]).normalize(),
            tan_half_fov: (fov * 0.5).tan(),
            shift,
            tilt,
            lens,
            vignetting,
            end,
        }
    }

    /// CameraPhysical: the field of view (explicit, or from film width, focal
    /// length and zoom), the frame shift and tilt, depth of field, vignetting, exposure and motion blur.
    fn physical_camera(&mut self, c: &Plugin, view_fov: f32) -> PhysicalCamera {
        let float = |k: &str, d: f32| {
            c.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let focal = float("focal_length", 40.0);
        // The exporter writes the fov the lens gives at its focus (the thin-lens equation narrows it a
        // little), in the plugin and the view alike
        let fov = if float("specify_fov", 0.0) != 0.0 || c.get("fov").is_some() {
            float("fov", view_fov)
        } else {
            let (film, zoom) = (float("film_width", 36.0), float("zoom_factor", 1.0));
            2.0 * (film / (2.0 * focal * zoom.max(1e-3))).atan()
        };
        let f_number = float("f_number", 8.0).max(1e-3);
        // As in V-Ray, the image is multiplied by 390 × 2^−EV, EV = log2(N² × shutter speed × 100 / ISO),
        // the EV the exporter writes as exposure_value
        let exposure = match float("exposure", 1.0) as i32 {
            0 => Vec3::ONE,
            mode => {
                let ev = if mode == 2 {
                    float("exposure_value", 0.0)
                } else {
                    (f_number * f_number * float("shutter_speed", 300.0).max(1e-6) * 100.0
                        / float("ISO", 200.0).max(1e-6))
                    .log2()
                };
                let white = match c.get("white_balance").map(Value::first) {
                    Some(Value::Color(w)) => Vec3::from(*w),
                    Some(Value::AColor(w)) => Vec3::new(w[0], w[1], w[2]),
                    _ => Vec3::ONE,
                };
                // White balance: the colour rendered as white, hue only
                let hue = white / boa_ray_shade::luminance(white).max(1e-6);
                Vec3::splat(390.0 * 2f32.powf(-ev)) / hue.max(Vec3::splat(1e-6))
            }
        };
        let (meters, _) = self.units_info();
        let lens = (float("use_dof", 0.0) != 0.0).then(|| {
            let focus = if float("specify_focus", 0.0) != 0.0 {
                float("focus_distance", 200.0)
            } else {
                float("target_distance", 200.0)
            };
            boa_ray_scene::Lens {
                // The aperture's diameter is the focal length over the f-number, in millimetres
                aperture_radius: 0.5 * focal / f_number * 0.001 / meters.max(1e-9),
                focus_distance: focus,
                blades: if float("blades_enable", 0.0) != 0.0 {
                    float("blades_num", 5.0) as u32
                } else {
                    0
                },
                blade_rotation: float("blades_rotation", 0.0),
            }
        });
        for (key, what) in [
            ("optical_vignetting", "optical vignetting"),
            ("center_bias", "the aperture's center bias"),
            ("anisotropy", "anamorphic bokeh"),
            ("distortion", "lens distortion"),
        ] {
            if float(key, 0.0) != 0.0 {
                self.warn(format!("CameraPhysical {what} isn't supported yet"));
            }
        }
        // Both offsets are in frame widths (at 800x600, 3ds Max's Lens Shift Y 15% exports
        // vertical_offset 0.15, which moves the image up by 0.2 of its height); boa-ray's shift is in
        // widths and heights
        let (width, height) = self.resolution();
        PhysicalCamera {
            fov,
            shift: glam::Vec2::new(
                float("horizontal_offset", 0.0),
                float("vertical_offset", 0.0) * width as f32 / height as f32,
            ),
            tilt: glam::Vec2::new(float("horizontal_shift", 0.0), float("lens_shift", 0.0)),
            lens,
            vignetting: float("vignetting", 1.0).clamp(0.0, 1.0),
            exposure,
            motion: float("use_moblur", 0.0) != 0.0,
        }
    }

    /// The image filter: `size` is its full width in pixels. Without one, V-Ray uses a 1×1 box. Area is
    /// read as a box of its size for now.
    fn filter(&mut self) -> PixelFilter {
        let size = |p: &Plugin, d: f32| {
            p.get("size")
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        for p in self.vr.plugins.values() {
            match p.kind.as_str() {
                "FilterLanczos" => {
                    return PixelFilter::Lanczos {
                        width: size(p, 2.0),
                    };
                }
                "FilterBox" => {
                    return PixelFilter::Box {
                        width: size(p, 1.0),
                    };
                }
                "FilterGaussian" => {
                    return PixelFilter::Gaussian {
                        width: size(p, 2.0),
                    };
                }
                "FilterArea" => {
                    self.warn("FilterArea is read as a box of its size".into());
                    return PixelFilter::Box {
                        width: size(p, 1.5),
                    };
                }
                _ => {}
            }
        }
        PixelFilter::Box { width: 1.0 }
    }

    /// SettingsColorMapping: 3ds Max bakes the Physical Camera's exposure and white balance into
    /// `exposure`, a per-channel multiplier. Only the linear mappings are supported: Linear multiply
    /// (type 0) and Reinhard (type 6) with burn 1, both with multipliers of 1.
    fn exposure(&mut self) -> Vec3 {
        let Some(c) = self.vr.of_kind("SettingsColorMapping").next() else {
            return Vec3::ONE;
        };
        let float = |k: &str, d: f32| {
            c.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let kind = float("type", 0.0) as i32;
        let unit = float("dark_mult", 1.0) == 1.0 && float("bright_mult", 1.0) == 1.0;
        if !(matches!(kind, 0 | 6) && unit) {
            self.warn(format!("colour mapping type {kind} with its multipliers isn't supported yet; rendered linear"));
        }
        // adaptation_only 0 also applies the mapping's gamma to the output
        if float("adaptation_only", 0.0) == 0.0
            && float("gamma", 1.0) != 1.0
            && float("linearWorkflow", 0.0) == 0.0
        {
            self.warn("colour mapping gamma isn't applied yet".into());
        }
        match c.get("exposure").map(Value::first) {
            Some(Value::Color(e)) => Vec3::from(*e),
            Some(Value::AColor(e)) => Vec3::new(e[0], e[1], e[2]),
            _ => Vec3::ONE,
        }
    }

    /// The light cache, when GI is on and its secondary engine is the light cache (3). Other engines
    /// (brute force 2, irradiance map 0 as secondary isn't allowed) trace every bounce. boa-ray's cache
    /// works as V-Ray's defaults: screen-scale cells, direct light stored, retrace near the surface,
    /// used for glossy bounces too; other values of those switches are warned about.
    fn light_cache(&mut self) -> Option<LightCacheSettings> {
        let gi = self.vr.of_kind("SettingsGI").next()?;
        let int = |p: &Plugin, k: &str, d: i64| p.get(k).and_then(Value::as_i64).unwrap_or(d);
        if int(gi, "on", 0) == 0 || int(gi, "secondary_engine", 0) != 3 {
            return None;
        }
        let primary = int(gi, "primary_engine", 2);
        let lc = self.vr.of_kind("SettingsLightCache").next();
        let num = |k: &str, d: f64| {
            lc.and_then(|p| p.get(k))
                .and_then(|v| v.first().as_f64())
                .unwrap_or(d)
        };
        let mut unlike = Vec::new();
        if primary != 2 {
            unlike.push(format!(
                "primary_engine {primary} (boa-ray brute-forces the first bounce)"
            ));
        }
        for (key, default, what) in [
            (
                "world_scale",
                0.0,
                "world-scale cells (read as screen-scale)",
            ),
            (
                "store_direct_light",
                1.0,
                "store_direct_light off (direct light is stored)",
            ),
            (
                "use_for_glossy_rays",
                1.0,
                "use_for_glossy_rays off (the cache serves glossy bounces too)",
            ),
        ] {
            if num(key, default) != default {
                unlike.push(what.to_string());
            }
        }
        for u in unlike {
            self.warn(format!("SettingsLightCache: {u}"));
        }
        Some(LightCacheSettings {
            reflect_caustics: int(gi, "reflect_caustics", 0) != 0,
            subdivs: num("subdivs", 1000.0).max(1.0) as u32,
            sample_size: num("sample_size", 0.02).max(1e-4) as f32,
            depth: num("depth", 100.0).max(1.0) as u32,
            retrace: if num("retrace_enabled", 1.0) != 0.0 {
                num("retrace_threshold", 2.0).max(0.0) as f32
            } else {
                0.0
            },
        })
    }

    /// SettingsOptions.ray_max_intensity_on / ray_max_intensity (on at 20 in 3ds Max's defaults).
    fn indirect_clamp(&self) -> Option<f32> {
        let o = self.vr.of_kind("SettingsOptions").next()?;
        let on = o
            .get("ray_max_intensity_on")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let level = o
            .get("ray_max_intensity")
            .and_then(|v| v.first().as_f64())
            .unwrap_or(20.0) as f32;
        on.then_some(level)
    }

    fn mesh(&mut self, geom: &Plugin) -> Option<usize> {
        if let Some(&i) = self.mesh_ids.get(&geom.name) {
            return Some(i);
        }
        let made = match geom.kind.as_str() {
            "GeomStaticMesh" => None,
            "GeomPlane" | "GeomInfinitePlane" => Some(self.infinite_plane(geom)),
            "GeomMeshFile" => Some(self.proxy_mesh(geom)?),
            "GeomDisplacedMesh" | "GeomStaticSmoothedMesh" => Some(self.refined_mesh(geom)?),
            other => {
                self.warn(format!("{other} geometry isn't supported yet; ignored"));
                return None;
            }
        };
        if let Some(mesh) = made {
            self.meshes.push(mesh);
            let i = self.meshes.len() - 1;
            self.mesh_ids.insert(geom.name.clone(), i);
            return Some(i);
        }
        let Some(Value::ListVector(vertices)) = geom.get("vertices").map(Value::first) else {
            self.warn(format!("{} has no vertices", geom.name));
            return None;
        };
        let Some(Value::ListInt(faces)) = geom.get("faces").map(Value::first) else {
            self.warn(format!("{} has no faces", geom.name));
            return None;
        };
        // Normals have their own index list (faceNormals), one entry per triangle corner
        let (normals, normal_indices) = match (
            geom.get("normals").map(Value::first),
            geom.get("faceNormals").map(Value::first),
        ) {
            (Some(Value::ListVector(n)), Some(Value::ListInt(f))) if f.len() == faces.len() => (
                n.iter().map(|v| Vec3::from(*v)).collect(),
                f.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| c.map(|i| i as u32))
                    .collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        // map_channels: List(List(channel, ListVector uvw, ListInt faces), ...)
        let mut uv_channels = Vec::new();
        if let Some(Value::List(channels)) = geom.get("map_channels").map(Value::first) {
            for ch in channels {
                let Value::List(parts) = ch else { continue };
                if let [id, Value::ListVector(uvw), Value::ListInt(idx)] = parts.as_slice() {
                    uv_channels.push(UvChannel {
                        id: id.as_i64().unwrap_or(1) as u32,
                        uvw: uvw.iter().map(|v| Vec3::from(*v)).collect(),
                        indices: idx
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|c| c.map(|i| i as u32))
                            .collect(),
                    });
                }
            }
        }
        let face_slots = match geom.get("face_mtlIDs").map(Value::first) {
            Some(Value::ListInt(ids)) => ids.iter().map(|&i| i.max(0) as u32).collect(),
            _ => Vec::new(),
        };
        self.meshes.push(Mesh {
            name: geom.name.clone(),
            uv_channels,
            face_slots,
            edge_visibility: match geom.get("edge_visibility").map(Value::first) {
                Some(Value::ListInt(bits)) => bits.iter().map(|&b| b as u32).collect(),
                _ => Vec::new(),
            },
            refine: None,
            normals,
            normal_indices,
            positions: vertices.iter().map(|v| Vec3::from(*v)).collect(),
            triangles: faces
                .as_chunks::<3>()
                .0
                .iter()
                .map(|f| f.map(|i| i as u32))
                .collect(),
        });
        self.mesh_ids
            .insert(geom.name.clone(), self.meshes.len() - 1);
        Some(self.meshes.len() - 1)
    }

    fn default_material(&mut self) -> usize {
        self.material_by_key("__default", SurfaceMaterial::default())
    }

    fn material_by_key(&mut self, key: &str, m: SurfaceMaterial) -> usize {
        if let Some(&i) = self.material_ids.get(key) {
            return i;
        }
        self.materials.push(m);
        self.material_ids
            .insert(key.to_string(), self.materials.len() - 1);
        self.materials.len() - 1
    }

    /// V-Ray's instancer as a node's geometry: each particle shows the nodes it names, placed by the
    /// particle's transform under the outer node's.
    fn instanced(&mut self, outer: &Plugin, instancer: &Plugin) -> Vec<Instance> {
        let flag = |k: &str| {
            instancer
                .get(k)
                .and_then(|v| v.first().as_f64())
                .unwrap_or(0.0)
                != 0.0
        };
        if flag("use_additional_params") {
            self.warn(format!(
                "{}: an instancer's additional parameters aren't supported yet; ignored",
                instancer.name
            ));
        }
        let Some(Value::List(entries)) = instancer.get("instances").map(Value::first) else {
            self.warn(format!("{} has no instances", instancer.name));
            return Vec::new();
        };
        let use_visibility = flag("use_visibility");
        let around = affine(transform(outer.get("transform")));
        let mut out = Vec::new();
        for entry in entries.iter().skip(1) {
            let Value::List(items) = entry else {
                continue;
            };
            let Some(Value::Transform(place)) = items.get(1) else {
                continue;
            };
            let first_node = items.iter().position(|v| v.as_ref().is_some());
            if use_visibility
                && let Some(k) = first_node
                && k > 0
                && items[k - 1].as_f64() == Some(0.0)
            {
                continue;
            }
            for r in items.iter().filter_map(|v| v.as_ref()) {
                let Some(node) = self.vr.get(&r.plugin) else {
                    continue;
                };
                let Some(geom) = self.reference(node, "geometry") else {
                    continue;
                };
                let Some(mesh) = self.mesh(geom) else {
                    continue;
                };
                let (material, slot_materials) =
                    match node.get("material").and_then(|v| v.first().as_ref()) {
                        Some(m) => self.binding(&m.plugin.clone(), mesh),
                        None => (self.default_material(), Vec::new()),
                    };
                out.push(Instance {
                    name: node.name.clone(),
                    scene_names: match node.get("scene_name").map(Value::first) {
                        Some(Value::ListString(names)) => names.clone(),
                        _ => Vec::new(),
                    },
                    object_id: 0,
                    transform_next: None,
                    attributes: user_colors(node),
                    material_name: String::new(),
                    mesh,
                    transform: around * affine(*place),
                    transform_end: None,
                    material,
                    slot_materials,
                });
            }
        }
        out
    }

    /// V-Ray's infinite plane: rings of quads around where the camera stands, each twice as far out as
    /// the last. One huge triangle would have a shadow ray start a whole grid step off the surface.
    fn infinite_plane(&mut self, geom: &Plugin) -> Mesh {
        let centre = Vec3::new(self.plane_centre.x, self.plane_centre.y, 0.0);
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        let mut square = |from: Vec3, size: f32, positions: &mut Vec<Vec3>| {
            let base = positions.len() as u32;
            positions.extend([
                from,
                from + Vec3::X * size,
                from + Vec3::new(size, size, 0.0),
                from + Vec3::Y * size,
            ]);
            triangles.push([base, base + 1, base + 2]);
            triangles.push([base, base + 2, base + 3]);
        };
        // The middle, then eight squares around what's there so far, three times as wide each time
        let mut half = 8.0f32;
        square(
            centre - Vec3::new(half, half, 0.0),
            half * 2.0,
            &mut positions,
        );
        for _ in 0..14 {
            let side = half * 2.0;
            for gy in -1..=1 {
                for gx in -1..=1 {
                    if gx != 0 || gy != 0 {
                        let at = centre
                            + Vec3::new(gx as f32 * side - half, gy as f32 * side - half, 0.0);
                        square(at, side, &mut positions);
                    }
                }
            }
            half *= 3.0;
        }
        Mesh {
            name: geom.name.clone(),
            uv_channels: vec![UvChannel {
                id: 1,
                uvw: positions.clone(),
                indices: triangles.clone(),
            }],
            positions,
            triangles,
            ..Mesh::default()
        }
    }

    /// V-Ray's proxy: a mesh in a .vrmesh file. Its first frame; it loads whole, not voxel by voxel.
    fn proxy_mesh(&mut self, geom: &Plugin) -> Option<Mesh> {
        let path = geom.get("file").and_then(Value::as_str)?.to_string();
        let Some(bytes) = (self.files)(&path) else {
            self.warn(format!(
                "{}: {path} wasn't found; the proxy is left out",
                geom.name
            ));
            return None;
        };
        if !path.to_ascii_lowercase().ends_with(".vrmesh") {
            self.warn(format!(
                "{}: {path}: only .vrmesh proxies are supported yet; left out",
                geom.name
            ));
            return None;
        }
        let file = match boa_ray_vrscene::vrmesh::read(&bytes) {
            Ok(f) => f,
            Err(e) => {
                self.warn(format!("{}: {path}: {e}; the proxy is left out", geom.name));
                return None;
            }
        };
        let float = |k: &str, d: f32| {
            geom.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let scale = float("scale", 1.0);
        let flip = float("flip_axis", 0.0) as i32;
        if flip > 1 {
            self.warn(format!(
                "{}: flip_axis {flip} isn't supported yet",
                geom.name
            ));
        }
        let turn = |v: [f32; 3]| {
            if flip == 1 {
                Vec3::new(v[0], -v[2], v[1])
            } else {
                Vec3::from(v)
            }
        };
        Some(Mesh {
            name: geom.name.clone(),
            positions: file.positions.iter().map(|&v| turn(v) * scale).collect(),
            normals: file.normals.iter().map(|&v| turn(v)).collect(),
            normal_indices: file.normal_faces,
            uv_channels: file
                .channels
                .into_iter()
                .map(|c| UvChannel {
                    id: c.id,
                    uvw: c.uvw.iter().map(|&v| Vec3::from(v)).collect(),
                    indices: c.faces,
                })
                .collect(),
            face_slots: file.face_ids,
            triangles: file.faces,
            ..Mesh::default()
        })
    }

    /// A mesh subdivided or displaced (or both, the same parameters serving each): the base mesh, with
    /// what to do to it, which `boa_ray_cpu::refine` does once textures can be read.
    fn refined_mesh(&mut self, geom: &Plugin) -> Option<Mesh> {
        let base = self.reference(geom, "mesh")?;
        let i = self.mesh(base)?;
        let float = |k: &str, d: f32| {
            geom.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let globals = self.vr.of_kind("SettingsDefaultDisplacement").next();
        let global = |k: &str, d: f32| {
            globals
                .and_then(|p| p.get(k))
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let use_globals = float("use_globals", 1.0) != 0.0;
        let (edge_length, view_dependent, max_subdivs) = if use_globals {
            (
                global("edgeLength", 4.0),
                global("viewDependent", 1.0) != 0.0,
                global("maxSubdivs", 256.0),
            )
        } else {
            (
                float("edge_length", 4.0),
                float("view_dep", 1.0) != 0.0,
                float("max_subdivs", 256.0),
            )
        };
        if float("vector_displacement", 0.0) != 0.0 {
            self.warn(format!(
                "{}: vector displacement isn't supported yet; along the normal",
                geom.name
            ));
        }
        let texture = ["displacement_tex_color", "displacement_tex_float"]
            .iter()
            .find_map(|k| geom.get(k).and_then(|v| v.first().as_ref()))
            .cloned();
        let displacement = texture.map(|r| boa_ray_scene::Displacement {
            texture: self.texture_ref(&r),
            amount: float("displacement_amount", 1.0),
            shift: float("displacement_shift", 0.0),
        });
        let plane_2d = float("displace_2d", 0.0) != 0.0;
        let mut mesh = self.meshes[i].clone();
        mesh.name = geom.name.clone();
        mesh.refine = Some(boa_ray_scene::Refine {
            catmull_clark: geom.kind == "GeomStaticSmoothedMesh",
            edge_length,
            view_dependent,
            max_subdivs: max_subdivs as u32,
            fixed_divisions: plane_2d.then(|| float("resolution", 256.0) as u32),
            keep_continuity: float("keep_continuity", 0.0) != 0.0,
            displacement,
        });
        Some(mesh)
    }

    /// A node's material: one, or a MtlMulti giving each face slot of the mesh its own. MtlMulti's
    /// `ids_list` names the slot of each `mtls_list` entry; with `wrap_id`, slots past the largest ID
    /// wrap around (slot mod (largest + 1)), as 3ds Max's Multi/Sub-Object does.
    fn binding(&mut self, name: &str, mesh: usize) -> (usize, Vec<usize>) {
        let Some(p) = self.vr.get(name).filter(|p| p.kind == "MtlMulti") else {
            return (self.material(name), Vec::new());
        };
        let refs: Vec<String> = match p.get("mtls_list").map(Value::first) {
            Some(Value::List(items)) => items
                .iter()
                .filter_map(|v| v.as_ref().map(|r| r.plugin.clone()))
                .collect(),
            _ => Vec::new(),
        };
        let ids: Vec<i64> = match p.get("ids_list").map(Value::first) {
            Some(Value::ListInt(ids)) => ids.iter().map(|&i| i as i64).collect(),
            _ => (0..refs.len() as i64).collect(),
        };
        let wrap = p.get("wrap_id").and_then(Value::as_bool).unwrap_or(false);
        let by_id: HashMap<i64, usize> = ids
            .iter()
            .zip(&refs)
            .map(|(&id, r)| (id, self.material(r)))
            .collect();
        let largest = ids.iter().copied().max().unwrap_or(0);
        let slots = self.meshes[mesh]
            .face_slots
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as i64;
        let fallback = self.default_material();
        let mut missing = false;
        let slot_materials = (0..=slots)
            .map(|s| {
                let id = if wrap && s > largest {
                    s % (largest + 1)
                } else {
                    s
                };
                by_id.get(&id).copied().unwrap_or_else(|| {
                    missing = true;
                    fallback
                })
            })
            .collect();
        if missing {
            self.warn(format!(
                "{name}: some faces' material IDs have no material; shown grey"
            ));
        }
        (fallback, slot_materials)
    }

    /// Follows material wrappers down to a BRDF and translates it. MtlRenderStats sets which rays see
    /// the surface; MtlWrapper can make it a matte (the shadow catcher).
    /// A material, with what people know it by: the first name and material ID on the way to it.
    fn material(&mut self, name: &str) -> usize {
        let i = self.shaded_material(name);
        let (mut label, mut id) = (None, None);
        let mut current = name.to_string();
        for _ in 0..8 {
            let Some(p) = self.vr.get(&current) else {
                break;
            };
            if label.is_none() {
                label = first_string(p.get("scene_name"));
            }
            if p.kind == "MtlMaterialID" {
                id = p.get("material_id_number").and_then(|v| v.first().as_f64());
            }
            match ["base_mtl", "brdf"]
                .iter()
                .find_map(|k| p.get(k).and_then(|v| v.first().as_ref()))
            {
                Some(r) if p.kind != "BRDFVRayMtl" => current = r.plugin.clone(),
                _ => break,
            }
        }
        let m = &mut self.materials[i];
        if let Some(l) = label {
            m.name = l;
        }
        if let Some(id) = id {
            m.material_id = id as u32;
        }
        i
    }

    /// The first name along a material's wrappers, for what people know it by.
    fn material_label(&self, name: &str) -> Option<String> {
        let mut current = name.to_string();
        for _ in 0..8 {
            let p = self.vr.get(&current)?;
            if let Some(l) = first_string(p.get("scene_name")) {
                return Some(l);
            }
            let next = ["base_mtl", "brdf"]
                .iter()
                .find_map(|k| p.get(k).and_then(|v| v.first().as_ref()))?;
            current = next.plugin.clone();
        }
        None
    }

    fn shaded_material(&mut self, name: &str) -> usize {
        if let Some(&i) = self.material_ids.get(name) {
            return i;
        }
        let mut visibility = Visibility::default();
        let mut matte = None;
        let mut alpha_contribution = 1.0;
        let mut current = name.to_string();
        for _ in 0..8 {
            let Some(p) = self.vr.get(&current) else {
                break;
            };
            let next = match p.kind.as_str() {
                "MtlSingleBRDF" => "brdf",
                "MtlMaterialID" => "base_mtl",
                "MtlRenderStats" => {
                    let flag = |k: &str| p.get(k).and_then(Value::as_bool).unwrap_or(true);
                    let all = flag("visibility");
                    visibility.camera &= all && flag("camera_visibility");
                    visibility.secondary &=
                        all && flag("reflections_visibility") && flag("gi_visibility");
                    visibility.casts_shadows &= all && flag("shadows_visibility");
                    "base_mtl"
                }
                "MtlWrapper" => {
                    let float = |k: &str, d: f32| {
                        p.get(k)
                            .and_then(|v| v.first().as_f64())
                            .map_or(d, |v| v as f32)
                    };
                    alpha_contribution = float("alpha_contribution", 1.0);
                    if float("matte_surface", 0.0) != 0.0 {
                        let tint = match p.get("shadow_tint_color").map(Value::first) {
                            Some(Value::Color(c)) => Vec3::from(*c),
                            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
                            _ => Vec3::ZERO,
                        };
                        matte = Some(Matte {
                            alpha_contribution: float("alpha_contribution", 1.0),
                            shadows: float("shadows", 0.0) != 0.0,
                            shadows_in_alpha: float("affect_alpha", 0.0) != 0.0,
                            shadow_tint: tint,
                            shadow_brightness: float("shadow_brightness", 1.0),
                            for_secondary_rays: float("matte_for_secondary_rays", 0.0) != 0.0,
                        });
                        if float("reflection_amount", 1.0) != 0.0 {
                            self.warn("reflections on matte surfaces aren't supported yet".into());
                        }
                    }
                    "base_material"
                }
                "BRDFVRayMtl" => {
                    let mut m = self.vray_mtl(p);
                    m.visibility = visibility;
                    m.matte = matte;
                    m.alpha_contribution = alpha_contribution;
                    return self.material_by_key(name, m);
                }
                // V-Ray's material file loader, as 3ds Max exports its MaterialX materials: a `.mtlx`
                // file's material by name (`mtlname`) or the first
                "MtlVRmat" => {
                    let file = p
                        .get("filename")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let wanted = p
                        .get("mtlname")
                        .and_then(Value::as_str)
                        .filter(|n| !n.is_empty())
                        .map(str::to_string);
                    if !file.to_lowercase().ends_with(".mtlx") {
                        self.warn(format!(
                            "MtlVRmat {file}: only MaterialX (.mtlx) files are read yet"
                        ));
                        break;
                    }
                    let Some(text) =
                        (self.files)(&file).map(|b| String::from_utf8_lossy(&b).into_owned())
                    else {
                        self.warn(format!("MaterialX file {file} not found"));
                        break;
                    };
                    let folder = file
                        .replace('\\', "/")
                        .rsplit_once('/')
                        .map_or(String::new(), |(f, _)| f.to_string());
                    let Some(mut m) = self.material_x(&text, wanted.as_deref(), &folder) else {
                        break;
                    };
                    m.visibility = visibility;
                    m.matte = matte;
                    m.alpha_contribution = alpha_contribution;
                    return self.material_by_key(name, m);
                }
                // VRay2SidedMtl: the front's material, with its back's and the light that passes through
                "Mtl2Sided" => {
                    let side = |t: &mut Self, k: &str| {
                        p.get(k)
                            .and_then(|v| v.first().as_ref())
                            .map(|r| t.material(&r.plugin.clone()))
                    };
                    let Some(front) = side(self, "front") else {
                        break;
                    };
                    let back = side(self, "back").unwrap_or(front);
                    let through = match p.get("translucency").map(Value::first) {
                        Some(Value::Color(c)) => Vec3::from(*c),
                        Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
                        _ => Vec3::splat(0.5),
                    };
                    if let Some(Value::Ref(r)) = p.get("translucency_tex").map(Value::first) {
                        self.warn(format!(
                            "{name}: a textured translucency ({}) is read as its colour",
                            r.plugin
                        ));
                    }
                    let mut m = self.materials[front].clone();
                    m.back = (back != front).then_some(back);
                    m.constants.translucency = through;
                    m.visibility = visibility;
                    if let Some(b) = m.back {
                        let mut bm = self.materials[b].clone();
                        bm.constants.translucency = through;
                        let key = format!("{name}__back");
                        m.back = Some(self.material_by_key(&key, bm));
                    }
                    return self.material_by_key(name, m);
                }
                // VRayOverrideMtl: the base, and what bounced light sees instead
                "MtlOverride" => {
                    let side = |t: &mut Self, k: &str| {
                        p.get(k)
                            .and_then(|v| v.first().as_ref())
                            .map(|r| t.material(&r.plugin.clone()))
                    };
                    let Some(base) = side(self, "base_mtl") else {
                        break;
                    };
                    let on =
                        |k: &str| p.get(k).and_then(|v| v.first().as_f64()).unwrap_or(1.0) != 0.0;
                    let gi = if on("enable_gi_mtl") {
                        side(self, "gi_mtl")
                    } else {
                        None
                    };
                    for (k, s) in [
                        ("reflect_mtl", "enable_reflect_mtl"),
                        ("refract_mtl", "enable_refract_mtl"),
                        ("shadow_mtl", "enable_shadow_mtl"),
                    ] {
                        if on(s) && p.get(k).and_then(|v| v.first().as_ref()).is_some() {
                            self.warn(format!("{name}: MtlOverride's {k} isn't supported yet; bounced rays use the GI material"));
                        }
                    }
                    let mut m = self.materials[base].clone();
                    m.gi_material = gi;
                    m.visibility = visibility;
                    return self.material_by_key(name, m);
                }
                // VRayBlendMtl: layers, top first
                "BRDFLayered" => {
                    let list = |k: &str| -> Vec<Value> {
                        match p.get(k).map(Value::first) {
                            Some(Value::List(items)) => items.clone(),
                            _ => Vec::new(),
                        }
                    };
                    let (brdfs, weights) = (list("brdfs"), list("weights"));
                    let mut layers = Vec::new();
                    for (k, b) in brdfs.iter().enumerate() {
                        let Some(r) = b.as_ref() else { continue };
                        let material = self.material(&r.plugin.clone());
                        let (weight_texture, weight) = match weights.get(k) {
                            Some(Value::Ref(w)) => (Some(self.texture_ref(&w.clone())), Vec3::ONE),
                            Some(Value::Color(c)) => (None, Vec3::from(*c)),
                            Some(Value::AColor(c)) => (None, Vec3::new(c[0], c[1], c[2])),
                            Some(v) => (None, Vec3::splat(v.as_f64().unwrap_or(1.0) as f32)),
                            None => (None, Vec3::ONE),
                        };
                        layers.push(boa_ray_scene::Layer {
                            material,
                            weight_texture,
                            weight,
                        });
                    }
                    if p.get("additive_mode")
                        .and_then(|v| v.first().as_f64())
                        .unwrap_or(0.0)
                        != 0.0
                    {
                        self.warn(format!(
                            "{name}: BRDFLayered's additive mode isn't supported yet; blended"
                        ));
                    }
                    let Some(last) = layers.last() else {
                        break;
                    };
                    let mut m = self.materials[last.material].clone();
                    m.layers = layers;
                    m.visibility = visibility;
                    return self.material_by_key(name, m);
                }
                // 3ds Max's VRayLightMtl
                "BRDFLight" => {
                    let mut m = self.light_mtl(p);
                    m.visibility = visibility;
                    m.matte = matte;
                    m.alpha_contribution = alpha_contribution;
                    return self.material_by_key(name, m);
                }
                other => {
                    self.warn(format!(
                        "{other} materials aren't supported yet; shown grey"
                    ));
                    break;
                }
            };
            match p.get(next).and_then(|v| v.first().as_ref()) {
                Some(r) => current = r.plugin.clone(),
                None => break,
            }
        }
        self.default_material()
    }

    /// BRDFLight: a surface that only emits. Its colour may be a texture.
    fn light_mtl(&mut self, p: &Plugin) -> SurfaceMaterial {
        let float = |k: &str, d: f32| {
            p.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let mult = float("colorMultiplier", 1.0);
        let mut maps = Vec::new();
        let colour = match p.get("color").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            Some(Value::Ref(r)) => {
                let t = self.texture_ref(&r.clone());
                let m = self.constant(Vec3::splat(mult));
                self.textures.push(Texture::Multiply { a: t, b: m });
                maps.push(MaterialMap {
                    slot: MapSlot::Emission,
                    texture: self.textures.len() - 1,
                });
                Vec3::ONE
            }
            _ => Vec3::ZERO,
        };
        if float("compensateExposure", 0.0) != 0.0 {
            self.warn("BRDFLight compensateExposure isn't supported yet; ignored".into());
        }
        SurfaceMaterial {
            constants: Material {
                base_color: Vec3::ZERO,
                emission: colour * mult,
                ..Material::default()
            },
            maps,
            emission_gi: float("affect_gi", 1.0) != 0.0,
            emission_two_sided: float("doubleSided", 0.0) != 0.0
                || float("emitOnBackSide", 1.0) != 0.0,
            ..SurfaceMaterial::default()
        }
    }

    /// BRDFVRayMtl → the core material. Every layer's colours and amounts
    /// may be textured.
    fn vray_mtl(&mut self, p: &Plugin) -> SurfaceMaterial {
        let colour = |k: &str, d: Vec3| match p.get(k).map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            _ => d,
        };
        let float = |k: &str, d: f32| {
            p.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let slot_texture = |t: &mut Self, slot: &str| match p.get(slot).map(Value::first) {
            Some(Value::Ref(r)) => Some(t.texture_ref(&r.clone())),
            _ => None,
        };
        // Glossiness g gives GGX α = (1 − g)², so roughness = 1 − g; with option_use_roughness the
        // parameter already is roughness
        let use_roughness = float("option_use_roughness", 0.0) != 0.0;
        let roughness = |g: f32| if use_roughness { g } else { 1.0 - g };
        let (gloss_slot, refraction_gloss_slot, coat_gloss_slot, sheen_gloss_slot) =
            if use_roughness {
                (
                    MapSlot::SpecularRoughness,
                    MapSlot::RefractionRoughness,
                    MapSlot::CoatRoughness,
                    MapSlot::SheenRoughness,
                )
            } else {
                (
                    MapSlot::SpecularGloss,
                    MapSlot::RefractionGloss,
                    MapSlot::CoatGloss,
                    MapSlot::SheenGloss,
                )
            };
        let mut maps = Vec::new();
        for (slot, target) in [
            ("diffuse", MapSlot::BaseColor),
            ("roughness", MapSlot::DiffuseRoughness),
            ("reflect", MapSlot::SpecularColor),
            ("reflect_glossiness", gloss_slot),
            ("metalness", MapSlot::Metalness),
            ("anisotropy", MapSlot::Anisotropy),
            ("refract", MapSlot::Refraction),
            ("refract_glossiness", refraction_gloss_slot),
            ("opacity", MapSlot::Opacity),
            ("opacity_color", MapSlot::OpacityColor),
            ("self_illumination", MapSlot::Emission),
            ("coat_amount", MapSlot::CoatAmount),
            ("coat_color", MapSlot::CoatColor),
            ("coat_glossiness", coat_gloss_slot),
            ("sheen_color", MapSlot::SheenColor),
            ("sheen_glossiness", sheen_gloss_slot),
        ] {
            if let Some(texture) = slot_texture(self, slot) {
                maps.push(MaterialMap {
                    slot: target,
                    texture,
                });
            }
        }
        // Bump from the texture's intensity: type 0 (bump) and 5 (the texture's own bump output, which
        // for colour-corrected bitmaps is the same height field). A normal map either as
        // type 1, or wrapped in TexNormalBump (3ds Max's VRayNormalMap)
        let wrapped = match p.get("bump_map").map(Value::first) {
            Some(Value::Ref(r)) => self.vr.get(&r.plugin).filter(|b| b.kind == "TexNormalBump"),
            _ => None,
        };
        let bump = if let Some(b) = wrapped {
            let texture = match b.get("bump_tex_color").map(Value::first) {
                Some(Value::Ref(r)) => Some(self.texture_ref(&r.clone())),
                _ => None,
            };
            let map_type = b
                .get("map_type")
                .and_then(|v| v.first().as_f64())
                .unwrap_or(0.0) as i64;
            let mult = b
                .get("bump_tex_mult")
                .and_then(|v| v.first().as_f64())
                .unwrap_or(1.0) as f32;
            if !matches!(map_type, 0 | 1) {
                self.warn(format!(
                    "TexNormalBump map_type {map_type} isn't supported yet; read as a tangent-space normal map"
                ));
            }
            texture.map(|texture| BumpMap {
                texture,
                amount: mult * float("bump_amount", 1.0),
                normal_map: map_type != 0,
                world: false,
            })
        } else {
            match (
                slot_texture(self, "bump_map"),
                float("bump_type", 0.0) as i64,
            ) {
                (None, _) => None,
                (Some(texture), t @ (0 | 1 | 5)) => Some(BumpMap {
                    texture,
                    amount: float("bump_amount", 1.0),
                    normal_map: t == 1,
                    world: false,
                }),
                (Some(_), t) => {
                    self.warn(format!(
                        "VRayMtl bump_type {t} (object, camera or world normals) isn't supported yet; ignored"
                    ));
                    None
                }
            }
        };
        let refract_on = float("refract_trace", 1.0) != 0.0;
        let refraction = if refract_on {
            colour("refract", Vec3::ZERO)
        } else {
            Vec3::ZERO
        };
        let refraction_ior = float("refract_ior", 1.6).max(1e-3);
        // An IOR below 1 with a refraction above it is the inverse: IOR maps are usually 0 to 1
        let unmap = |ior: f32| {
            if ior > 1e-6 && ior < 1.0 && refraction_ior >= 1.0 {
                1.0 / ior
            } else {
                ior
            }
        };
        // Fresnel off: the reflection colour applies at every angle, as with an infinite IOR. Locked, the
        // reflection's IOR is the refraction's
        let fresnel = float("fresnel", 0.0) != 0.0;
        let locked = float("fresnel_ior_lock", 0.0) != 0.0;
        let specular_ior = if !fresnel {
            1e4
        } else if locked {
            refraction_ior
        } else {
            unmap(float("fresnel_ior", 1.6))
        };
        let thin_film_on = float("thin_film_on", 0.0) != 0.0;
        let film = |t: f32| {
            let (lo, hi) = (
                float("thin_film_thickness_min", 250.0),
                float("thin_film_thickness_max", 400.0),
            );
            lo + t.clamp(0.0, 1.0) * (hi - lo)
        };
        let sheen_amount = float("sheen_amount", 1.0);
        let openpbr = float("option_shading_model", 0.0) as i64 == 1;
        let constants = Material {
            base_color: colour("diffuse", Vec3::splat(0.5)),
            diffuse_roughness: float("roughness", 0.0),
            // In OpenPBR mode the weight modulates the IOR (or the metal's Fresnel) instead
            specular_color: colour("reflect", Vec3::ZERO)
                * if openpbr {
                    1.0
                } else {
                    float("reflect_weight", 1.0)
                },
            specular_roughness: roughness(float("reflect_glossiness", 1.0)),
            specular_ior,
            metalness: float("metalness", 0.0),
            anisotropy: float("anisotropy", 0.0),
            // Plugin default 0 (off); 3ds Max writes 2
            energy_compensation: float("gtr_energy_compensation", 0.0) != 0.0,
            layering: if openpbr {
                Layering::OpenPbr
            } else {
                Layering::FresnelDimming
            },
            specular_weight: float("reflect_weight", 1.0),
            coat_darkening: float("coat_darkening", 0.0),
            sheen_weight: sheen_amount,
            refraction,
            refraction_roughness: roughness(float("refract_glossiness", 1.0)),
            refraction_ior,
            thin_walled: float("refract_thin_walled", 0.0) != 0.0,
            reflect_on_back: float("option_reflect_on_back", 0.0) != 0.0,
            coat_amount: float("coat_amount", 0.0),
            coat_color: colour("coat_color", Vec3::ONE),
            coat_roughness: roughness(float("coat_glossiness", 1.0)),
            coat_ior: unmap(float("coat_ior", 1.6)),
            sheen_color: colour("sheen_color", Vec3::ZERO) * sheen_amount,
            sheen_roughness: roughness(float("sheen_glossiness", 0.8)),
            thin_film_thickness: if thin_film_on {
                film(float("thin_film_thickness", 0.0))
            } else {
                0.0
            },
            thin_film_ior: unmap(float("thin_film_ior", 1.47)),
            thin_film_weight: 1.0,
            metal_multiple: None,
            opacity: colour("opacity_color", Vec3::ONE) * float("opacity", 1.0),
            emission: colour("self_illumination", Vec3::ZERO),
            backside: false,
            translucency: Vec3::ZERO,
            reflection_model: match float("brdf_type", 4.0) as i64 {
                0 => ReflectionModel::Phong,
                1 => ReflectionModel::Blinn,
                2 => ReflectionModel::Ward,
                _ if (float("gtr_gamma", 2.0) - 2.0).abs() > 1e-3 => ReflectionModel::Gtr {
                    gamma: float("gtr_gamma", 2.0).clamp(1.0, 4.0),
                },
                _ => ReflectionModel::Ggx,
            },
            abbe: if float("dispersion_on", 0.0) != 0.0 {
                float("dispersion", 50.0).max(1.0)
            } else {
                0.0
            },
        };
        // The fog: the colour light takes after fog_depth / fog_mult, in centimetres when
        // fog_unit_scale_on (the plugin default) and in scene units otherwise
        let fog_color = colour("fog_color", Vec3::ONE).clamp(Vec3::splat(1e-6), Vec3::ONE);
        let mut depth = float("fog_depth", 1.0).max(1e-6) / float("fog_mult", 1.0).max(1e-6);
        if float("fog_unit_scale_on", 1.0) != 0.0 {
            depth *= 0.01 / self.units_info().0.max(1e-9);
        }
        let absorption = Vec3::new(-fog_color.x.ln(), -fog_color.y.ln(), -fog_color.z.ln()) / depth;
        let translucency = float("translucency", 0.0) as i64;
        let scattering = if translucency != 0 && refraction.max_element() > 0.0 {
            colour("translucency_color", Vec3::ONE) * float("translucency_amount", 1.0) / depth
        } else {
            Vec3::ZERO
        };
        let medium = (refraction.max_element() > 0.0
            && !constants.thin_walled
            && (absorption.max_element() > 0.0 || scattering.max_element() > 0.0))
            .then_some(Medium {
                absorption,
                scattering,
                // g = 2·d − 1: 0.5 scatters evenly, 1 forward, 0 backward
                anisotropy: 2.0 * float("translucency_scatter_dir", 0.5) - 1.0,
            });
        {
            let (key, what) = ("fog_color_tex", "a textured fog colour");
            let on = match p.get(key).map(Value::first) {
                Some(Value::Ref(_)) => true,
                Some(v) => v.as_f64().is_some_and(|v| v != 0.0),
                None => false,
            };
            if on {
                self.warn(format!("VRayMtl {what} isn't supported yet; ignored"));
            }
        }
        if float("fog_bias", 0.0) != 0.0 {
            self.warn("VRayMtl fog_bias isn't supported yet; read as 0".into());
        }
        if constants.reflection_model != ReflectionModel::Ggx && constants.anisotropy != 0.0 {
            self.warn("VRayMtl anisotropy is only for GGX; left out for Phong, Blinn, Ward and other GTR tails".into());
        }
        if float("anisotropy_derivation", 0.0) != 0.0 {
            self.warn(
                "VRayMtl anisotropy from a UV channel isn't supported yet; a local axis is used"
                    .into(),
            );
        }
        let anisotropy = (constants.anisotropy != 0.0
            || maps.iter().any(|m| m.slot == MapSlot::Anisotropy))
        .then_some(AnisotropyFrame {
            axis: float("anisotropy_axis", 2.0) as u8,
            rotation: float("anisotropy_rotation", 0.0),
        });
        SurfaceMaterial {
            reflect_depth: float("reflect_depth", 5.0).max(0.0) as u32,
            refract_depth: float("refract_depth", 5.0).max(0.0) as u32,
            refract_exit: (float("refract_exit_color_on", 0.0) != 0.0).then(|| {
                match p.get("refract_exit_color").map(Value::first) {
                    Some(Value::Color(c)) => Vec3::from(*c),
                    Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
                    _ => Vec3::ZERO,
                }
            }),
            constants,
            maps,
            bump,
            medium,
            affects_shadows: float("refract_affect_shadows", 0.0) != 0.0,
            refraction_in_alpha: float("refract_affect_alpha", 0.0) >= 1.0,
            emission_gi: float("self_illumination_gi", 1.0) != 0.0,
            anisotropy,
            ..SurfaceMaterial::default()
        }
    }

    fn add_texture(&mut self, key: &str, t: Texture) -> usize {
        self.textures.push(t);
        let i = self.textures.len() - 1;
        self.texture_ids.insert(key.to_string(), i);
        i
    }

    fn constant(&mut self, c: Vec3) -> usize {
        self.textures.push(Texture::Constant(c));
        self.textures.len() - 1
    }

    /// A reference to a texture, or to one of its outputs: `out_intensity` is the mean of its colour.
    fn texture_ref(&mut self, r: &PluginRef) -> usize {
        let t = self.texture(&r.plugin);
        match r.output.as_deref() {
            None | Some("out_color") => t,
            Some("out_intensity") => {
                self.textures.push(Texture::Intensity(t));
                self.textures.len() - 1
            }
            // TexAColorOp's names for a channel; every texture takes them here
            Some(c @ ("red" | "green" | "blue")) => {
                self.textures.push(Texture::Channel {
                    input: t,
                    channel: ["red", "green", "blue"]
                        .iter()
                        .position(|n| *n == c)
                        .unwrap_or(0),
                });
                self.textures.len() - 1
            }
            Some("out_alpha") => self.alpha_of(t),
            Some(other) => {
                self.warn(format!(
                    "texture output {other} isn't supported yet; using the colour"
                ));
                t
            }
        }
    }

    /// A texture's alpha as a grey texture: a bitmap's from its image (filtered and placed as its colour
    /// is), anything else opaque.
    fn alpha_of(&mut self, t: usize) -> usize {
        let Texture::Bitmap {
            image,
            channel,
            transform,
            wrap,
            crop,
            filter,
            randomize,
            ..
        } = self.textures[t].clone()
        else {
            self.warn("out_alpha is read from bitmaps only; another texture's alpha is taken as 1".into());
            return self.constant(Vec3::ONE);
        };
        let alpha = match self.alpha_images.get(&image) {
            Some(&i) => i,
            None => {
                let from = &self.images[image];
                let grey = Image {
                    path: from.path.clone(),
                    source: format!("{}#alpha", from.source),
                    width: from.width,
                    height: from.height,
                    pixels: from
                        .pixels
                        .iter()
                        .map(|p| [p[3], p[3], p[3], 1.0])
                        .collect(),
                };
                self.images.push(grey);
                self.alpha_images.insert(image, self.images.len() - 1);
                self.images.len() - 1
            }
        };
        self.textures.push(Texture::Bitmap {
            image: alpha,
            channel,
            transform,
            wrap,
            crop,
            multiplier: Vec3::ONE,
            filter,
            randomize,
        });
        self.textures.len() - 1
    }

    /// A parameter that is either a texture reference or a constant (colour or number).
    fn input(&mut self, p: &Plugin, k: &str, d: Vec3) -> usize {
        match p.get(k).map(Value::first) {
            Some(Value::Ref(r)) => self.texture_ref(&r.clone()),
            Some(Value::AColor(c)) => self.constant(Vec3::new(c[0], c[1], c[2])),
            Some(Value::Color(c)) => self.constant(Vec3::from(*c)),
            Some(v) => match v.as_f64() {
                Some(f) => self.constant(Vec3::splat(f as f32)),
                None => self.constant(d),
            },
            None => self.constant(d),
        }
    }

    /// A V-Ray texture plugin as a texture graph node. Unsupported textures become mid grey, reported.
    fn texture(&mut self, name: &str) -> usize {
        if let Some(&i) = self.texture_ids.get(name) {
            return i;
        }
        let Some(p) = self.vr.get(name) else {
            self.warn(format!("texture {name} isn't in the file; shown grey"));
            return self.constant(Vec3::splat(0.5));
        };
        let colour = |k: &str, d: Vec3| match p.get(k).map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) | Some(Value::Vector(c)) => Vec3::from(*c),
            _ => d,
        };
        let float = |k: &str, d: f32| {
            p.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let node = match p.kind.as_str() {
            // How 3ds Max writes a material slot with a map: the slot colour, the map, the slot amount
            "TexCombineColor" => {
                let a = self.constant(colour("color", Vec3::splat(0.5)));
                // With no map, the colour alone
                let b = match p.get("texture").map(Value::first) {
                    // Edges with a clear background are drawn over the colour; textures have no alpha
                    // here, so the colour becomes the background
                    Some(Value::Ref(r)) if self.clear_edges(&r.plugin) => {
                        let edges = self.texture(&r.plugin.clone());
                        return self.edges_over(edges, a);
                    }
                    Some(Value::Ref(r)) => self.texture(&r.plugin.clone()),
                    _ => return a,
                };
                Texture::Mix {
                    a,
                    b,
                    amount: float("texture_multiplier", 1.0),
                }
            }
            "TexAColor" => Texture::Constant(colour("texture", Vec3::ONE)),
            // A float slot with a map: value, map, amount, then optionally clamped to [0, 1]
            "TexCombineFloat" => {
                let a = self.constant(Vec3::splat(float("value", 0.0)));
                let b = self.input(p, "texture", Vec3::ZERO);
                let mix = Texture::Mix {
                    a,
                    b,
                    amount: float("texture_multiplier", 1.0),
                };
                if float("texture_clamp", 0.0) != 0.0 {
                    let m = self.add_texture(&format!("{name}::unclamped"), mix);
                    Texture::Clamp(m)
                } else {
                    mix
                }
            }
            "TexUserColor" => Texture::UserColor {
                name: p
                    .get("user_attribute")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                default: colour("default_color", Vec3::splat(0.5)),
            },
            "TexGradient" => {
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let colors = [
                    side(self, "color1", Vec3::ZERO),
                    side(self, "color2", Vec3::splat(0.5)),
                    side(self, "color3", Vec3::ONE),
                ];
                let uvwgen = self.reference(p, "uvwgen");
                let (channel, transform, _) = self.uvw_channel(uvwgen);
                if float("noise_amount", 0.0) != 0.0 {
                    self.warn("Gradient noise isn't supported yet".into());
                }
                Texture::Gradient {
                    channel,
                    transform,
                    colors,
                    middle: float("middle", 0.5),
                    radial: float("type", 0.0) != 0.0,
                }
            }
            "TexNormalMapFlip" => {
                let input = match p.get("texmap").map(Value::first) {
                    Some(Value::Ref(r)) => self.texture_ref(&r.clone()),
                    _ => self.constant(Vec3::new(0.5, 0.5, 1.0)),
                };
                Texture::NormalFlip {
                    input,
                    flip_red: float("flip_red", 0.0) != 0.0,
                    flip_green: float("flip_green", 0.0) != 0.0,
                    swap: float("swap_redgreen", 0.0) != 0.0,
                }
            }
            // color_a × mult_a and color_b × mult_b, and what `mode` makes of them
            "TexAColorOp" => {
                let side = |t: &mut Self, color: &str, mult: &str| {
                    let c = match p.get(color).map(Value::first) {
                        Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                        _ => t.constant(colour(color, Vec3::ZERO)),
                    };
                    let m = match p.get(mult).map(Value::first) {
                        Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                        Some(v) => t.constant(Vec3::splat(v.as_f64().unwrap_or(1.0) as f32)),
                        None => t.constant(Vec3::ONE),
                    };
                    t.textures.push(Texture::Multiply { a: c, b: m });
                    t.textures.len() - 1
                };
                let a = side(self, "color_a", "mult_a");
                let b = side(self, "color_b", "mult_b");
                let compose = |operator| Texture::Compose { a, b, operator };
                match float("mode", 0.0) as i32 {
                    0 => Texture::Compose {
                        a,
                        b: a,
                        operator: ComposeOperator::Minimum,
                    },
                    1 => Texture::Compose {
                        a: b,
                        b,
                        operator: ComposeOperator::Minimum,
                    },
                    2 => compose(ComposeOperator::Multiply),
                    3 => compose(ComposeOperator::Add),
                    4 => compose(ComposeOperator::Subtract),
                    6 => compose(ComposeOperator::Divide),
                    7 => compose(ComposeOperator::Minimum),
                    8 => compose(ComposeOperator::Maximum),
                    other => {
                        self.warn(format!(
                            "TexAColorOp mode {other} isn't supported yet; read as its first colour"
                        ));
                        Texture::Compose {
                            a,
                            b: a,
                            operator: ComposeOperator::Minimum,
                        }
                    }
                }
            }
            "TexRGBMultiplyMax" => {
                let side = |t: &mut Self, k: &str| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, Vec3::ONE)),
                };
                let (a, b) = (side(self, "color_a"), side(self, "color_b"));
                Texture::Multiply { a, b }
            }
            "TexFalloff" => {
                self.warn_mix_curve(p, name);
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let a = side(self, "color1", Vec3::ONE);
                let b = side(self, "color2", Vec3::ZERO);
                let kind = match float("type", 0.0) as i32 {
                    0 => FalloffKind::TowardsAway,
                    1 => FalloffKind::PerpendicularParallel,
                    2 => FalloffKind::Fresnel {
                        ior: float("fresnel_ior", 1.6),
                    },
                    4 => FalloffKind::Distance {
                        near: float("dist_near", 0.0),
                        far: float("dist_far", 100.0),
                    },
                    other => {
                        self.warn(format!("TexFalloff type {other} isn't supported yet; read as perpendicular/parallel"));
                        FalloffKind::PerpendicularParallel
                    }
                };
                Texture::Falloff { a, b, kind }
            }
            "TexDirt" => {
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let white = side(self, "white_color", Vec3::ONE);
                let black = side(self, "black_color", Vec3::ZERO);
                Texture::Dirt {
                    white,
                    black,
                    radius: float("radius", 10.0),
                    falloff: float("falloff", 0.0),
                    invert_normal: float("invert_normal", 0.0) != 0.0,
                }
            }
            "TexEdges" => {
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let edge = side(self, "edges_tex", Vec3::ONE);
                let background = side(self, "bg_tex", Vec3::ZERO);
                if float("width_type", 0.0) != 0.0 {
                    self.warn(
                        "TexEdges in pixel widths isn't supported yet; read as world units".into(),
                    );
                }
                Texture::Edges {
                    edge,
                    background,
                    width: float("world_width", 1.0),
                    hidden: float("show_hidden_edges", 0.0) != 0.0,
                }
            }
            "TexMulti" => {
                let default = match p.get("default_texture").map(Value::first) {
                    Some(Value::Ref(r)) => self.texture_ref(&r.clone()),
                    _ => self.constant(colour("default_texture", Vec3::splat(0.5))),
                };
                let items: Vec<Value> = match p.get("textures_list").map(Value::first) {
                    Some(Value::List(items)) => items.clone(),
                    _ => Vec::new(),
                };
                let mut textures = Vec::new();
                for v in &items {
                    textures.push(match v.as_ref() {
                        Some(r) => self.texture_ref(&r.clone()),
                        None => default,
                    });
                }
                let ids = match p.get("ids_list").map(Value::first) {
                    Some(Value::ListInt(ids)) => ids.clone(),
                    _ => (0..textures.len() as i32).collect(),
                };
                let mode = float("mode", 0.0) as i32;
                if mode > 1 {
                    self.warn(format!("TexMulti mode {mode} is read as random by object"));
                }
                Texture::MultiSub {
                    ids,
                    textures,
                    default,
                    by_object: mode != 0,
                }
            }
            "TexNoiseMax" => {
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let a = side(self, "color1", Vec3::ZERO);
                let b = side(self, "color2", Vec3::ONE);
                let uvwgen = self.reference(p, "uvwgen");
                let (channel, transform, _) = self.uvw_channel(uvwgen);
                Texture::Noise {
                    a,
                    b,
                    channel,
                    transform,
                    size: float("size", 25.0),
                    // Regular noise has one level; fractal has `iterations` of them
                    levels: if float("type", 0.0) == 0.0 {
                        1.0
                    } else {
                        float("iterations", 3.0)
                    },
                    low: float("low", 0.0),
                    high: float("high", 1.0),
                    phase: float("phase", 0.0),
                }
            }
            "TexCompMax" => {
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let a = side(self, "sourceA", Vec3::ZERO);
                let b = side(self, "sourceB", Vec3::ZERO);
                let operator = match float("operator", 0.0) as i32 {
                    0 => ComposeOperator::Add,
                    1 => ComposeOperator::Subtract,
                    2 => ComposeOperator::Multiply,
                    3 => ComposeOperator::Divide,
                    4 => ComposeOperator::Minimum,
                    _ => ComposeOperator::Maximum,
                };
                Texture::Compose { a, b, operator }
            }
            "TexChecker" => {
                let uvwgen = self.reference(p, "uvwgen");
                let (channel, transform, _) = self.uvw_channel(uvwgen);
                let side = |t: &mut Self, k: &str, d: Vec3| match p.get(k).map(Value::first) {
                    Some(Value::Ref(r)) => t.texture_ref(&r.clone()),
                    _ => t.constant(colour(k, d)),
                };
                let a = side(self, "black_color", Vec3::ZERO);
                let b = side(self, "white_color", Vec3::ONE);
                Texture::Checker {
                    channel,
                    transform,
                    a,
                    b,
                }
            }
            "TexFloatToColor" => {
                let t = self.input(p, "input", Vec3::ZERO);
                Texture::Mix {
                    a: t,
                    b: t,
                    amount: 0.0,
                }
            }
            // 3ds Max's Output map's colour curve. One curve (points_r only) applies to every channel.
            "TexBezierCurveColor" => {
                let input = self.input(p, "input_color", Vec3::ZERO);
                if p.get("points_g").is_some() || p.get("points_b").is_some() {
                    self.warn("per-channel Bézier curves aren't supported yet; the red curve applies to all".into());
                }
                let points = match p.get("points_r").map(Value::first) {
                    Some(Value::ListFloat(v)) => v.as_chunks::<6>().0.to_vec(),
                    _ => Vec::new(),
                };
                if float("out_of_range_type_r", 0.0) != 1.0 && !points.is_empty() {
                    self.warn("Bézier curve out-of-range modes other than 1 are read as holding the end values".into());
                }
                Texture::curve(input, points)
            }
            "TexOutput" => {
                let input = self.input(p, "texmap", Vec3::ZERO);
                // One value, the mean of its colour
                let input = if float("mono_output", 0.0) != 0.0 {
                    self.textures.push(Texture::Intensity(input));
                    self.textures.len() - 1
                } else {
                    input
                };
                Texture::Output {
                    input,
                    color_mult: colour("color_mult", Vec3::ONE),
                    color_offset: colour("color_offset", Vec3::ZERO),
                    invert: float("invert", 0.0) != 0.0,
                    output_mult: colour("output_mult", Vec3::ONE),
                    clamp: float("output_clamp", 0.0) != 0.0,
                }
            }
            // 3ds Max's Color Correction map, standard lightness mode
            "ColorCorrection" => {
                let input = if p.get("texture_map").is_some() {
                    self.input(p, "texture_map", Vec3::ZERO)
                } else {
                    self.input(p, "source_color", Vec3::ZERO)
                };
                let rewired = [
                    ("rewire_red", 0.0),
                    ("rewire_green", 1.0),
                    ("rewire_blue", 2.0),
                    ("rewire_alpha", 3.0),
                ]
                .iter()
                .any(|(k, d)| float(k, *d) != *d);
                if rewired {
                    self.warn("Color Correction channel rewiring isn't supported yet".into());
                }
                if float("lightness_mode", 0.0) != 0.0 {
                    self.warn(
                        "Color Correction advanced lightness mode isn't supported yet".into(),
                    );
                }
                Texture::ColorCorrect {
                    input,
                    hue_shift: float("hue_shift", 0.0),
                    saturation: float("saturation", 0.0),
                    tint: colour("hue_tint", Vec3::ZERO),
                    tint_strength: float("tint_strength", 0.0),
                    brightness: float("brightness", 0.0),
                    contrast: float("contrast", 1.0),
                }
            }
            // 3ds Max's Composite map: layers bottom first, each with a mask, blend mode and opacity
            "TexLayeredMax" => {
                let refs = |k: &str| -> Vec<Option<PluginRef>> {
                    match p.get(k).map(Value::first) {
                        Some(Value::List(items)) => {
                            items.iter().map(|v| v.as_ref().cloned()).collect()
                        }
                        _ => Vec::new(),
                    }
                };
                let (textures, masks) = (refs("textures"), refs("masks"));
                let modes = match p.get("blend_modes").map(Value::first) {
                    Some(Value::ListInt(v)) => v.clone(),
                    _ => Vec::new(),
                };
                let opacities = match p.get("opacities").map(Value::first) {
                    Some(Value::ListFloat(v)) => v.clone(),
                    _ => Vec::new(),
                };
                let mut layers = Vec::new();
                for (i, t) in textures.iter().enumerate() {
                    let Some(t) = t else { continue };
                    let texture = self.texture_ref(t);
                    let mask = masks
                        .get(i)
                        .cloned()
                        .flatten()
                        .map(|m| self.texture_ref(&m));
                    let index = modes.get(i).copied().unwrap_or(0);
                    let mode = blend_mode(index).unwrap_or_else(|| {
                        self.warn(format!(
                            "Composite blend mode {index} isn't supported yet; read as Normal"
                        ));
                        BlendMode::Normal
                    });
                    layers.push(CompositeLayer {
                        texture,
                        mask,
                        mode,
                        opacity: opacities.get(i).copied().unwrap_or(1.0),
                    });
                }
                Texture::Composite { layers }
            }
            "TexTriPlanar" => {
                let x = self.input(p, "texture_x", Vec3::splat(0.5));
                let textures = if float("texture_mode", 0.0) == 0.0 {
                    [x; 3]
                } else {
                    [
                        x,
                        self.input(p, "texture_y", Vec3::splat(0.5)),
                        self.input(p, "texture_z", Vec3::splat(0.5)),
                    ]
                };
                let randomised = [
                    "random_texture_offset",
                    "random_texture_rotation",
                    "random_axis",
                    "random_frame_rotation",
                ]
                .iter()
                .any(|k| float(k, 0.0) != 0.0);
                let moved = colour("frame_offset", Vec3::ZERO) != Vec3::ZERO
                    || colour("texture_rotation", Vec3::ZERO) != Vec3::ZERO;
                if randomised || moved {
                    self.warn(
                        "triplanar offsets, rotations and randomisation aren't supported yet"
                            .into(),
                    );
                }
                Texture::Triplanar {
                    textures,
                    size: float("size", 1.0),
                    blend: float("blend", 0.1),
                    space: if float("ref_space", 0.0) == 0.0 {
                        Space::Object
                    } else {
                        Space::World
                    },
                }
            }
            "TexBitmap" => match self.bitmap(p) {
                Some(t) => t,
                None => Texture::Constant(Vec3::splat(0.5)),
            },
            other => {
                self.warn(format!("{other} textures aren't supported yet; shown grey"));
                Texture::Constant(Vec3::splat(0.5))
            }
        };
        self.add_texture(name, node)
    }

    /// 3ds Max gives every falloff a mix curve; the straight one it starts with changes nothing.
    fn warn_mix_curve(&mut self, p: &Plugin, name: &str) {
        let Some(Value::Ref(r)) = p.get("blend_input").map(Value::first) else {
            return;
        };
        let Some(curve) = self.vr.get(&r.plugin) else {
            return;
        };
        let straight = match curve.get("points").map(Value::first) {
            Some(Value::ListFloat(v)) => v
                .chunks(2)
                .all(|c| c.len() == 2 && (c[0] - c[1]).abs() < 1e-4),
            _ => true,
        };
        if !straight {
            self.warn(format!(
                "{name}: a falloff's mix curve isn't supported yet; read as straight"
            ));
        }
    }

    /// Whether a texture is V-Ray's edges with a background that covers nothing.
    fn clear_edges(&self, name: &str) -> bool {
        let Some(p) = self.vr.get(name) else {
            return false;
        };
        p.kind == "TexEdges"
            && matches!(p.get("bg_tex").map(Value::first), Some(Value::AColor(c)) if c[3] == 0.0)
    }

    /// A copy of an edges texture with another background.
    fn edges_over(&mut self, edges: usize, background: usize) -> usize {
        let Texture::Edges {
            edge,
            width,
            hidden,
            ..
        } = self.textures[edges]
        else {
            return edges;
        };
        self.textures.push(Texture::Edges {
            edge,
            background,
            width,
            hidden,
        });
        self.textures.len() - 1
    }

    /// A UV generator's map channel, UVW transform and wrapping per axis.
    fn uvw_channel(&mut self, uvwgen: Option<&'a Plugin>) -> (u32, Affine3A, [Wrap; 2]) {
        match uvwgen {
            Some(g) if g.kind == "UVWGenEnvironment" => {
                let mapping = g.get("mapping_type").and_then(Value::as_str).unwrap_or("");
                if !matches!(mapping, "" | "max_spherical" | "spherical_vray") {
                    self.warn(format!(
                        "environment mapping {mapping} on {} isn't supported; read as spherical",
                        g.name
                    ));
                }
                (
                    boa_ray_scene::CHANNEL_ENVIRONMENT,
                    Affine3A::IDENTITY,
                    [Wrap::Repeat; 2],
                )
            }
            Some(g) if g.kind == "UVWGenObject" => (
                boa_ray_scene::CHANNEL_OBJECT,
                affine(transform(g.get("uvw_transform"))),
                [Wrap::Repeat; 2],
            ),
            Some(g) if g.kind == "UVWGenPlanarWorld" => (
                boa_ray_scene::CHANNEL_WORLD,
                affine(transform(g.get("uvw_transform"))),
                [Wrap::Repeat; 2],
            ),
            Some(g) if g.kind == "UVWGenChannel" => {
                let int = |k: &str, d: i64| g.get(k).and_then(Value::as_i64).unwrap_or(d);
                // 0 no tiling, 1 tile, 2 mirror (3ds Max's Mirror checkbox)
                let mode = |k: &str| match int(k, 1) {
                    0 => Wrap::Clamp,
                    2 => Wrap::Mirror,
                    _ => Wrap::Repeat,
                };
                let wrap = [mode("wrap_u"), mode("wrap_v")];
                (
                    int("uvw_channel", 1) as u32,
                    affine(transform(g.get("uvw_transform"))),
                    wrap,
                )
            }
            Some(g) => {
                self.warn(format!(
                    "{} UV generators aren't supported yet; using channel 1",
                    g.kind
                ));
                (1, Affine3A::IDENTITY, [Wrap::Repeat; 2])
            }
            None => (1, Affine3A::IDENTITY, [Wrap::Repeat; 2]),
        }
    }

    /// TexBitmap: an image (BitmapBuffer) through a UV generator (UVWGenChannel), times color_mult.
    fn bitmap(&mut self, p: &Plugin) -> Option<Texture> {
        let buffer = self.reference(p, "bitmap")?;
        let image = self.image(buffer)?;
        let mut uvwgen = self.reference(p, "uvwgen");
        let mut randomize = None;
        if let Some(g) = uvwgen.filter(|g| g.kind == "UVWGenRandomizer") {
            let f = |k: &str, d: f32| {
                g.get(k)
                    .and_then(|v| v.first().as_f64())
                    .map_or(d, |v| v as f32)
            };
            let range = |what: &str, low: f32, high: f32, scale: f32| {
                [
                    f(&format!("variance_{what}_min"), low) * scale,
                    f(&format!("variance_{what}_max"), high) * scale,
                ]
            };
            let scale_u = range("uscale", 100.0, 100.0, 0.01);
            randomize = Some(boa_ray_scene::TileRandom {
                seed: f("seed", 0.0) as u32,
                offset_u: range("u", 0.0, 0.0, 1.0),
                offset_v: range("v", 0.0, 0.0, 1.0),
                rotation: range("rot", 0.0, 0.0, std::f32::consts::PI / 180.0),
                scale_u,
                scale_v: if f("variance_vscale_unlocked", 0.0) != 0.0 {
                    range("vscale", 100.0, 100.0, 0.01)
                } else {
                    scale_u
                },
                flip_u: f("variance_u_flip", 0.0) != 0.0,
                flip_v: f("variance_v_flip", 0.0) != 0.0,
                blend: f("tile_blend", 0.05).clamp(0.0, 0.5),
            });
            if f("mode", 256.0) as u32 & 256 == 0 {
                self.warn(format!(
                    "{}: only randomising by tile (mode 256) is supported yet",
                    g.name
                ));
            }
            uvwgen = self.reference(g, "input");
        }
        let (channel, transform, wrap) = self.uvw_channel(uvwgen);
        // placement_type 1 crops the image to (u, v, w, h); 2 places it, which isn't supported yet
        let float = |k: &str, d: f32| {
            p.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let crop = match p.get("placement_type").and_then(Value::as_i64).unwrap_or(0) {
            1 => Some([
                float("u", 0.0),
                float("v", 0.0),
                float("w", 1.0),
                float("h", 1.0),
            ]),
            2 => {
                self.warn("TexBitmap placement (placement_type 2) isn't supported yet; the whole image is used".into());
                None
            }
            _ => None,
        };
        let multiplier = match p.get("color_mult").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            _ => Vec3::ONE,
        };
        // BitmapBuffer.filter_type: −1 nearest, 0 none, 1 mip-map, 2 summed-area table, 3 elliptical,
        // 5 sharp mip-map (V-Ray's default for 3ds Max bitmaps)
        let filter = match buffer
            .get("filter_type")
            .and_then(Value::as_i64)
            .unwrap_or(1)
        {
            -1 | 0 => TextureFilter::None,
            kind => {
                if kind == 2 || kind == 3 {
                    self.warn(format!(
                        "BitmapBuffer filter_type {kind} is filtered as a mip-map"
                    ));
                }
                let blur = buffer
                    .get("filter_blur")
                    .and_then(|v| v.first().as_f64())
                    .unwrap_or(1.0) as f32;
                TextureFilter::Mip { blur }
            }
        };
        Some(Texture::Bitmap {
            image,
            channel,
            transform,
            wrap,
            crop,
            multiplier,
            filter,
            randomize,
        })
    }

    /// BitmapBuffer: loads and linearises the file. color_space 0 linear, 1 gamma (1 / `gamma`), 2 sRGB,
    /// 3 auto (8- and 16-bit files are sRGB, float files linear).
    fn image(&mut self, b: &Plugin) -> Option<usize> {
        if let Some(&i) = self.image_ids.get(&b.name) {
            return i;
        }
        let path = b
            .get("file")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let space = b.get("color_space").and_then(Value::as_i64).unwrap_or(3);
        // V-Ray's default, 1, leaves the file as it is (3ds Max always writes it)
        let gamma = b
            .get("gamma")
            .and_then(|v| v.first().as_f64())
            .unwrap_or(1.0) as f32;
        let source = Image::decoded_from(&path, space, gamma);
        if let Some(image) = self.decoded.remove(&source) {
            self.images.push(image);
            let i = Some(self.images.len() - 1);
            self.image_ids.insert(b.name.clone(), i);
            return i;
        }
        let decoded = match (self.files)(&path) {
            Some(bytes) => {
                let reader = image::ImageReader::new(std::io::Cursor::new(bytes));
                // The content says the format; Targa has no signature, so the extension is the fallback
                let reader = match image::ImageFormat::from_path(&path) {
                    Ok(f) => {
                        let guessed = reader
                            .with_guessed_format()
                            .map_err(image::ImageError::IoError);
                        guessed.map(|r| {
                            if r.format().is_some() {
                                r
                            } else {
                                let mut r = r;
                                r.set_format(f);
                                r
                            }
                        })
                    }
                    Err(_) => reader
                        .with_guessed_format()
                        .map_err(image::ImageError::IoError),
                };
                reader.and_then(|r| r.decode())
            }
            None => Err(image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "not found",
            ))),
        };
        let loaded = match decoded {
            Ok(img) => {
                let float = matches!(
                    img.color(),
                    image::ColorType::Rgb32F | image::ColorType::Rgba32F
                );
                let rgba = img.into_rgba32f();
                let decode: Box<dyn Fn(f32) -> f32> = match space {
                    0 => Box::new(|v| v),
                    // `gamma` is the inverse of the file's: 3ds Max writes 1 / 2.2 for a file at 2.2, and
                    // V-Ray decodes it as one
                    1 => Box::new(move |v: f32| v.max(0.0).powf(1.0 / gamma.max(1e-3))),
                    3 if float => Box::new(|v| v),
                    _ => Box::new(srgb_decode),
                };
                let pixels = rgba
                    .pixels()
                    .map(|p| [decode(p[0]), decode(p[1]), decode(p[2]), p[3]])
                    .collect();
                self.images.push(Image {
                    path: path.clone(),
                    source,
                    width: rgba.width(),
                    height: rgba.height(),
                    pixels,
                });
                Some(self.images.len() - 1)
            }
            Err(e) => {
                self.warn(format!("can't read {path}: {e}; shown grey"));
                None
            }
        };
        self.image_ids.insert(b.name.clone(), loaded);
        loaded
    }

    /// RenderChannelLightSelect: a light belongs to a select when one of its `channels_*` lists names
    /// it. Mode 4 ("full", direct and indirect, listed under `channels_full`) is what LightMix uses;
    /// the other modes are reported.
    fn light_selects(&mut self, lights: &[&Plugin]) -> Vec<LightSelect> {
        let mut out = Vec::new();
        for ch in self.vr.of_kind("RenderChannelLightSelect") {
            let mode = ch
                .get("light_select_mode")
                .and_then(Value::as_i64)
                .unwrap_or(4);
            if mode != 4 {
                self.warn(format!(
                    "light select mode {mode} isn't supported yet; output as full"
                ));
            }
            let members = lights
                .iter()
                .enumerate()
                .filter(|(_, l)| {
                    [
                        "channels_full",
                        "channels",
                        "channels_raw",
                        "channels_diffuse",
                        "channels_specular",
                    ]
                    .iter()
                    .any(|k| match l.get(k).map(Value::first) {
                        Some(Value::List(items)) => items
                            .iter()
                            .any(|v| v.as_ref().is_some_and(|r| r.plugin == ch.name)),
                        Some(Value::Ref(r)) => r.plugin == ch.name,
                        _ => false,
                    })
                })
                .map(|(i, _)| i)
                .collect();
            let name = ch
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(&ch.name)
                .to_string();
            out.push(LightSelect {
                name,
                lights: members,
            });
        }
        out
    }

    /// LightRectangle. `u_size` and `v_size` are half sizes along the light's X and Y (a disc's radius
    /// is `u_size`); it emits along its −Z. Radiance in image units from `intensity` by `units`, as in
    /// V-Ray, with ps = SettingsUnitsInfo's photometric_scale and A the emitting area in m²:
    ///
    /// | units | radiance |
    /// | --- | --- |
    /// | 0 image | intensity |
    /// | 1 lm | intensity · ps / (π A) |
    /// | 2 lm/m²/sr | intensity · ps |
    /// | 3 W | intensity · 683 · ps / (π A) |
    /// | 4 W/m²/sr | intensity · 683 · ps |
    ///
    /// In the power units (1, 3) a light texture is divided by its mean, so the light keeps its power.
    /// LightDome: colour × intensity, times an HDRI through a spherical environment mapping.
    fn dome(&mut self, l: &Plugin) -> Option<Dome> {
        if l.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
        let float = |k: &str, d: f32| {
            l.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        if float("units", 0.0) != 0.0 {
            self.warn(
                "dome light units other than default (image) aren't supported; read as default"
                    .into(),
            );
        }
        let color = match l.get("color").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            _ => Vec3::ONE,
        } * float("intensity", 1.0);
        let mut image = None;
        let mut rotation = glam::Mat3::IDENTITY;
        if float("use_dome_tex", 0.0) != 0.0 {
            match self.reference(l, "dome_tex") {
                Some(tex) if tex.kind == "TexBitmap" => {
                    let uvwgen = self.reference(tex, "uvwgen");
                    match uvwgen {
                        Some(g) if g.kind == "UVWGenEnvironment" => {
                            // Supported: spherical_vray (3ds Max's VRayHDRI spherical). V-Ray's plain spherical is another
                            // layout, not supported yet: a sky written for it as a three.js equirect came out mirrored
                            let mapping = g.get("mapping_type").and_then(Value::as_str).unwrap_or("spherical");
                            if mapping != "spherical_vray" {
                                self.warn(format!("dome mapping {mapping} isn't supported yet; read as spherical_vray (u = 0.5 + φ/2π, φ from +X towards +Y)"));
                            }
                            let t = transform(g.get("uvw_transform"));
                            rotation = glam::Mat3::from_cols(t.matrix[0].into(), t.matrix[1].into(), t.matrix[2].into());
                        }
                        _ => self.warn("a dome texture without an environment mapping is read as spherical".into()),
                    }
                    if let Some(buffer) = self.reference(tex, "bitmap") {
                        image = self.image(buffer);
                    }
                }
                Some(tex) => self.warn(format!("dome textures other than a bitmap ({}) aren't supported yet; the dome is its colour", tex.kind)),
                None => {}
            }
        }
        let t = transform(l.get("transform"));
        let light =
            glam::Mat3::from_cols(t.matrix[0].into(), t.matrix[1].into(), t.matrix[2].into());
        let to_dome = (light * rotation).inverse();
        let (row_cdf, pixel_cdf) = match image {
            Some(i) => Dome::tables(&self.images[i]),
            None => (Vec::new(), Vec::new()),
        };
        Some(Dome {
            name: l.name.clone(),
            color,
            image,
            to_dome,
            spherical: float("dome_spherical", 0.0) != 0.0,
            visible_to_camera: float("invisible", 0.0) == 0.0,
            in_alpha: float("affect_alpha", 1.0) != 0.0,
            affects_diffuse: float("affectDiffuse", 1.0) != 0.0,
            affects_specular: float("affectSpecular", 1.0) != 0.0,
            environment: false,
            row_cdf,
            pixel_cdf,
            background: None,
            reflection: None,
        })
    }

    /// LightOmni, LightSpot and LightDirect: a light from a point, a cone or a direction. Not verified
    /// yet: units, falloff and the spot's edge follow the parameters' documentation, with
    /// distances in metres for the falloff, so three.js's lights carry over as they are (@boxofapps/ray-three).
    fn point_light(&mut self, l: &Plugin) -> Option<PointLight> {
        if l.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
        let float = |k: &str, d: f32| {
            l.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let colour = match l.get("color").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            _ => Vec3::ONE,
        };
        let a = affine(transform(l.get("transform")));
        let position = Vec3::from(a.translation);
        // Spots and directional lights shine down their −Z, as V-Ray's do
        let axis = -Vec3::from(a.matrix3.z_axis).normalize_or_zero();
        let (meters, ps) = self.units_info();
        let units = float("units", 0.0) as i32;
        let directional = l.kind == "LightDirect";
        // Image units: the intensity as it is. Lumens (or watts at 683 lm/W) spread over the sphere
        let scale = match units {
            0 => 1.0,
            1 if !directional => ps / (4.0 * std::f32::consts::PI),
            3 if !directional => 683.0 * ps / (4.0 * std::f32::consts::PI),
            u => {
                self.warn(format!(
                    "{}: units {u} aren't supported on a {}; read as image units",
                    l.name, l.kind
                ));
                1.0
            }
        };
        if float("shadowRadius", 0.0) > 0.0 {
            self.warn(format!(
                "{}: soft shadows (shadowRadius) aren't supported yet; its shadows are hard",
                l.name
            ));
        }
        let kind = match l.kind.as_str() {
            "LightDirect" => PointKind::Directional { direction: axis },
            "LightSpot" => {
                let half = float("coneAngle", std::f32::consts::FRAC_PI_4) / 2.0;
                let penumbra = float("penumbraAngle", 0.0);
                let (inner, outer) = if penumbra >= 0.0 {
                    (half, half + penumbra)
                } else {
                    ((half + penumbra).max(0.0), half)
                };
                if float("dropOff", 0.0) != 0.0 {
                    self.warn(format!("{}: a spot's dropOff isn't supported yet", l.name));
                }
                PointKind::Spot {
                    position,
                    axis,
                    cos_inner: inner.min(std::f32::consts::PI).cos(),
                    cos_outer: outer.min(std::f32::consts::PI).cos(),
                    smooth: float("falloffType", 0.0) != 0.0,
                }
            }
            _ => PointKind::Omni { position },
        };
        Some(PointLight {
            name: l.name.clone(),
            kind,
            intensity: colour * float("intensity", 1.0) * scale,
            decay: if directional {
                0.0
            } else {
                float("decay", 2.0)
            },
            meters,
            angular_radius: 0.0,
            profile: None,
            affects_diffuse: float("affectDiffuse", 1.0) != 0.0,
            affects_specular: float("affectSpecular", 1.0) != 0.0,
            shadows: float("shadows", 1.0) != 0.0,
        })
    }

    /// LightSphere and LightMesh: the shape as geometry whose material emits. Rays pass it, as they
    /// pass a rectangle light, and it casts no shadows.
    fn geometry_light(&mut self, l: &Plugin, index: usize) -> Option<Instance> {
        if l.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
        let float = |k: &str, d: f32| {
            l.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let a = affine(transform(l.get("transform")));
        let mesh = if l.kind == "LightSphere" {
            self.meshes
                .push(sphere_mesh(&l.name, float("radius", 1.0), 48, 24));
            self.meshes.len() - 1
        } else {
            let geom = self.reference(l, "geometry")?;
            self.mesh(geom)?
        };
        let (meters, ps) = self.units_info();
        let m = &self.meshes[mesh];
        let area: f32 = m
            .triangles
            .iter()
            .map(|t| {
                let [p, q, r] = t.map(|i| a.transform_point3(m.positions[i as usize]));
                0.5 * (q - p).cross(r - p).length()
            })
            .sum::<f32>()
            * meters
            * meters;
        let two_sided = float("doubleSided", 0.0) != 0.0;
        let colour = match l.get("color").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            _ => Vec3::ONE,
        };
        let pi_a = std::f32::consts::PI * area.max(1e-12) * if two_sided { 2.0 } else { 1.0 };
        let scale = match float("units", 0.0) as i32 {
            0 => 1.0,
            1 => ps / pi_a,
            2 => ps,
            3 => 683.0 * ps / pi_a,
            4 => 683.0 * ps,
            other => {
                self.warn(format!(
                    "{}: units {other} aren't known; read as image units",
                    l.name
                ));
                1.0
            }
        };
        let mut surface = SurfaceMaterial {
            constants: Material {
                base_color: Vec3::ZERO,
                emission: colour * float("intensity", 1.0) * scale,
                ..Material::default()
            },
            visibility: Visibility {
                camera: float("invisible", 0.0) == 0.0,
                secondary: true,
                casts_shadows: false,
            },
            emission_two_sided: two_sided,
            light: Some(boa_ray_scene::GeometryLight {
                affects_diffuse: float("affectDiffuse", 1.0) != 0.0,
                affects_specular: float("affectSpecular", 1.0) != 0.0,
                index,
            }),
            ..SurfaceMaterial::default()
        };
        if float("use_tex", 0.0) != 0.0
            && let Some(Value::Ref(r)) = l.get("tex").map(Value::first)
        {
            let texture = self.texture_ref(&r.clone());
            surface.maps.push(MaterialMap {
                slot: MapSlot::Emission,
                texture,
            });
        }
        let material = self.material_by_key(&l.name.clone(), surface);
        Some(Instance {
            name: l.name.clone(),
            scene_names: Vec::new(),
            object_id: 0,
            transform_next: None,
            attributes: Vec::new(),
            material_name: String::new(),
            mesh,
            transform: a,
            transform_end: None,
            material,
            slot_materials: Vec::new(),
        })
    }

    /// What a SunLight or TexSky says of the sky (a TexSky takes all of it from the sun it names).
    fn sky_of(&mut self, p: &Plugin) -> sky::Sky {
        let source = match p.get("sun").and_then(|v| v.first().as_ref()) {
            Some(r) => self.vr.get(&r.plugin).unwrap_or(p),
            None => p,
        };
        let float = |k: &str, d: f32| {
            source
                .get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let model = match float("sky_model", 0.0) as i32 {
            0 => sky::SkyModel::Preetham,
            1 => sky::SkyModel::CieClear,
            2 => sky::SkyModel::CieOvercast,
            4 | 5 => sky::SkyModel::Prague,
            other => {
                self.warn(format!(
                    "sky_model {other} (Hošek) is rendered with Preetham's model"
                ));
                sky::SkyModel::Preetham
            }
        };
        let a = affine(transform(source.get("transform")));
        let ground = match source.get("ground_albedo").map(Value::first) {
            Some(Value::Color(c)) => Vec3::from(*c),
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            _ => Vec3::splat(0.2),
        };
        let mut sky = sky::Sky {
            sun: Vec3::from(a.matrix3.z_axis).normalize_or(Vec3::Z),
            turbidity: float("turbidity", 3.0),
            model,
            horizontal_lux: float("horiz_illum", 25000.0),
            ground_albedo: ground,
            prague: None,
        };
        if model == sky::SkyModel::Prague {
            sky.prague = self.prague(sky.visibility());
            if sky.prague.is_none() {
                sky.model = sky::SkyModel::Preetham;
            }
        }
        sky
    }

    /// The PRG sky's model for a visibility: its dataset is a file of its own ([`prague::DATASET`]), beside
    /// the scene or in boa-ray's data folder. The last two visibilities stay loaded (a few tens of MB each), so a
    /// re-render reuses them and a turbidity slider doesn't pile them up.
    fn prague(&mut self, visibility: f32) -> Option<std::sync::Arc<prague::Prague>> {
        type Loaded = Vec<(u32, std::sync::Arc<prague::Prague>)>;
        static LOADED: std::sync::Mutex<Loaded> = std::sync::Mutex::new(Vec::new());
        let key = (visibility * 10.0).round() as u32;
        if let Some((_, m)) = LOADED.lock().ok()?.iter().find(|(k, _)| *k == key) {
            return Some(m.clone());
        }
        let Some(bytes) = (self.files)(prague::DATASET) else {
            self.warn(format!(
                "the PRG sky needs the Prague sky model's dataset, {} (Zenodo record 19140728), beside the scene or in boa-ray's data folder; rendered with Preetham's model",
                prague::DATASET
            ));
            return None;
        };
        match prague::Prague::parse(&bytes, visibility as f64) {
            Ok(m) => {
                let m = std::sync::Arc::new(m);
                let mut loaded = LOADED.lock().ok()?;
                if loaded.len() >= 2 {
                    loaded.remove(0);
                }
                loaded.push((key, m.clone()));
                Some(m)
            }
            Err(e) => {
                self.warn(format!(
                    "{e}; the PRG sky is rendered with Preetham's model"
                ));
                None
            }
        }
    }

    /// LightIES: a point with a photometric web. Candela × photometric_scale is the image-unit intensity,
    /// as a Lambertian panel's in lumens is; `power` sets its lumens, against the file's.
    fn ies_light(&mut self, l: &Plugin) -> Option<PointLight> {
        if l.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
        let float = |k: &str, d: f32| {
            l.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let path = l.get("ies_file").and_then(Value::as_str)?.to_string();
        let Some(bytes) = (self.files)(&path) else {
            self.warn(format!(
                "{}: {path} wasn't found; the light is left out",
                l.name
            ));
            return None;
        };
        let Some(profile) = boa_ray_scene::IesProfile::parse(&String::from_utf8_lossy(&bytes)) else {
            self.warn(format!(
                "{}: {path} isn't an IES file boa-ray reads (TILT=NONE); left out",
                l.name
            ));
            return None;
        };
        if profile.photometric_type != 1 {
            self.warn(format!(
                "{}: {path} is photometric type {}; read as type C",
                l.name, profile.photometric_type
            ));
        }
        let colour = match l.get("color").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            _ => Vec3::ONE,
        };
        // Only the colour's hue: the lumens are the lumens
        let colour = colour / boa_ray_shade::luminance(colour).max(1e-6);
        let power = float("power", 0.0);
        let scale = if power > 0.0 && profile.lumens > 0.0 {
            power / profile.lumens
        } else {
            1.0
        };
        let a = affine(transform(l.get("transform")));
        let (meters, ps) = self.units_info();
        Some(PointLight {
            name: l.name.clone(),
            kind: PointKind::Ies {
                position: Vec3::from(a.translation),
                to_light: {
                    let m = glam::Mat3::from(a.matrix3);
                    glam::Mat3::from_cols(
                        m.x_axis.normalize_or_zero(),
                        m.y_axis.normalize_or_zero(),
                        m.z_axis.normalize_or_zero(),
                    )
                    .inverse()
                },
            },
            intensity: colour * (ps * scale),
            decay: 2.0,
            meters,
            angular_radius: 0.0,
            profile: Some(std::sync::Arc::new(profile)),
            affects_diffuse: float("affectDiffuse", 1.0) != 0.0,
            affects_specular: float("affectSpecular", 1.0) != 0.0,
            shadows: float("shadows", 1.0) != 0.0,
        })
    }

    /// SunLight: a directional light whose colour and strength come from the sky model.
    fn sun_light(&mut self, l: &Plugin) -> Option<PointLight> {
        if l.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
        let float = |k: &str, d: f32| {
            l.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let filter = match l.get("filter_color").map(Value::first) {
            Some(Value::Color(c)) => Vec3::from(*c),
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            _ => Vec3::ONE,
        };
        let s = self.sky_of(l);
        if float("color_mode", 0.0) != 0.0 {
            self.warn("SunLight color_mode other than filter is read as filter".into());
        }
        let (meters, ps) = self.units_info();
        Some(PointLight {
            name: l.name.clone(),
            kind: PointKind::Directional { direction: -s.sun },
            intensity: s.sun_illuminance() * filter * ps * float("intensity_multiplier", 1.0),
            decay: 0.0,
            meters,
            angular_radius: sky::SUN_RADIUS * float("size_multiplier", 1.0),
            profile: None,
            affects_diffuse: true,
            affects_specular: true,
            shadows: float("shadows", 1.0) != 0.0,
        })
    }

    /// SettingsEnvironment: the environment map as a dome, from `gi_tex` (or `gi_color`) times
    /// `gi_tex_mult`; the camera sees `bg_tex` (or `bg_color`) times `bg_tex_mult` where that differs. A sky
    /// is drawn into an image; a bitmap goes as it is.
    fn environment(&mut self) -> Option<Dome> {
        let env = self.vr.of_kind("SettingsEnvironment").next()?;
        let tex = |k: &str| match env.get(k).map(Value::first) {
            Some(Value::Ref(r)) => Some(r.plugin.clone()),
            _ => None,
        };
        let colour = |k: &str| match env.get(k).map(Value::first) {
            Some(Value::Color(c)) => Vec3::from(*c),
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            _ => Vec3::ZERO,
        };
        let mult = |k: &str| {
            env.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(1.0, |v| v as f32)
        };
        let (gi, bg) = (tex("gi_tex"), tex("bg_tex"));
        // Each as (colour, image): a texture times its multiplier, else the plain colour
        let gi_side = match gi.clone() {
            Some(name) => (
                Vec3::splat(mult("gi_tex_mult")),
                self.environment_image(&name),
            ),
            None => (colour("gi_color"), None),
        };
        // A backdrop from a texture: the GI map's own image when it's the same map, a sky or bitmap as an
        // image, anything else looked up by direction
        let side = |t: &mut Self, name: Option<String>, m: f32, plain: Vec3| match name {
            Some(n) if Some(&n) == gi.as_ref() => (Vec3::splat(m), gi_side.1, None),
            Some(n) => match t.vr.get(&n).map(|p| p.kind.as_str()) {
                Some("TexSky" | "TexBitmap") => (Vec3::splat(m), t.environment_image(&n), None),
                Some(_) => (Vec3::splat(m), None, Some(t.texture(&n))),
                None => (plain, None, None),
            },
            None => (plain, None, None),
        };
        let bg_side = side(self, bg.clone(), mult("bg_tex_mult"), colour("bg_color"));
        // 3ds Max writes the background into `reflect_tex` when there's no override, as a colour when the
        // background is one: reflections see that colour, not the GI map
        let reflect_plain = match env.get("reflect_tex").map(Value::first) {
            Some(Value::Color(_) | Value::AColor(_)) => colour("reflect_tex"),
            _ => colour("reflect_color"),
        };
        let reflect_given = env.get("reflect_tex").is_some();
        let reflect = side(
            self,
            tex("reflect_tex"),
            mult("reflect_tex_mult"),
            reflect_plain,
        );
        if tex("refract_tex").is_some() && tex("refract_tex") != tex("reflect_tex") {
            self.warn(
                "the environment's refraction map differs from its reflection map; refractions see the reflection map"
                    .into(),
            );
        }
        let backdrop = |s: (Vec3, Option<usize>, Option<usize>)| boa_ray_scene::Backdrop {
            color: s.0,
            image: s.1,
            texture: s.2,
        };
        // Without anything for GI, the background lights the scene too (as V-Ray does without the override)
        let (color, image) = if gi.is_some() || gi_side.0.max_element() > 0.0 {
            gi_side
        } else if bg_side.2.is_none() {
            (bg_side.0, bg_side.1)
        } else {
            self.warn(
                "a background map that isn't a bitmap or sky lights the scene by its colour only"
                    .into(),
            );
            (bg_side.0, None)
        };
        if color.max_element() <= 0.0 {
            return None;
        }
        let (row_cdf, pixel_cdf) = match image {
            Some(i) => Dome::tables(&self.images[i]),
            None => (Vec::new(), Vec::new()),
        };
        let visible = bg_side.0.max_element() > 0.0;
        Some(Dome {
            name: gi.or(bg).unwrap_or_else(|| "environment".into()),
            color,
            image,
            to_dome: glam::Mat3::IDENTITY,
            spherical: true,
            visible_to_camera: visible,
            in_alpha: false,
            affects_diffuse: true,
            affects_specular: true,
            environment: true,
            row_cdf,
            pixel_cdf,
            background: ((bg_side.0, bg_side.1) != (color, image) || bg_side.2.is_some())
                .then(|| backdrop(bg_side)),
            reflection: (reflect_given && reflect != (color, image, None))
                .then(|| backdrop(reflect)),
        })
    }

    /// An environment texture as an image: a sky drawn into one, or a bitmap.
    fn environment_image(&mut self, name: &str) -> Option<usize> {
        let name = name.to_string();
        let p = self.vr.get(&name)?;
        match p.kind.as_str() {
            "TexSky" => {
                let float = |k: &str, d: f32| {
                    p.get(k)
                        .and_then(|v| v.first().as_f64())
                        .map_or(d, |v| v as f32)
                };
                let s = self.sky_of(p);
                let (_, ps) = self.units_info();
                let (w, h) = (1024u32, 512u32);
                let scale = ps * float("intensity_multiplier", 1.0);
                let mut pixels = Vec::with_capacity((w * h) as usize);
                let ground = s.ground();
                for y in 0..h {
                    for x in 0..w {
                        let d = Dome::direction(
                            (x as f32 + 0.5) / w as f32,
                            (y as f32 + 0.5) / h as f32,
                        );
                        let c = if d.z <= 0.0 { ground } else { s.radiance(d) } * scale;
                        pixels.push([c.x, c.y, c.z, 1.0]);
                    }
                }
                self.images.push(Image {
                    path: format!("{name}.sky"),
                    source: format!("{name}.sky"),
                    width: w,
                    height: h,
                    pixels,
                });
                Some(self.images.len() - 1)
            }
            "TexBitmap" => {
                let buffer = self.reference(p, "bitmap")?;
                self.image(buffer)
            }
            other => {
                self.warn(format!(
                    "environment textures of type {other} aren't supported yet; ignored"
                ));
                None
            }
        }
    }

    fn rect_light(&mut self, l: &Plugin) -> Option<RectLight> {
        if l.get("enabled").and_then(Value::as_bool) == Some(false) {
            return None;
        }
        let float = |k: &str, d: f32| {
            l.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let units = float("units", 0.0) as i32;
        // directional_strength is the share of the light in the lobe; at directional 1 all of it goes
        // there (no Lambertian floor), whatever the strength
        let directional = float("directional", 0.0);
        let strength = if directional >= 1.0 {
            1.0
        } else {
            float("directional_strength", 1.0).clamp(0.0, 1.0)
        };
        let texture = match l.get("rect_tex").map(Value::first) {
            Some(Value::Ref(r)) if float("use_rect_tex", 0.0) != 0.0 => {
                Some(self.texture_ref(&r.clone()))
            }
            _ => None,
        };
        let colour = match l.get("color").map(Value::first) {
            Some(Value::AColor(c)) => Vec3::new(c[0], c[1], c[2]),
            Some(Value::Color(c)) => Vec3::from(*c),
            _ => Vec3::ONE,
        };
        let a = affine(transform(l.get("transform")));
        let disc = float("is_disc", 0.0) != 0.0;
        let hu = float("u_size", 1.0);
        let hv = if disc { hu } else { float("v_size", 1.0) };
        let x = Vec3::from(a.matrix3.x_axis);
        let y = Vec3::from(a.matrix3.y_axis);
        let z = Vec3::from(a.matrix3.z_axis);
        let centre = Vec3::from(a.translation);

        let (meters, ps) = self.units_info();
        let mut area = 4.0 * hu * hv * x.length() * y.length() * meters * meters;
        if disc {
            area *= std::f32::consts::FRAC_PI_4;
        }
        let sides = if float("doubleSided", 0.0) != 0.0 {
            2.0
        } else {
            1.0
        };
        let intensity = float("intensity", 1.0);
        let pi_a = std::f32::consts::PI * area.max(1e-12) * sides;
        let (scale, power) = match units {
            0 => (1.0, false),
            1 => (ps / pi_a, true),
            2 => (ps, false),
            3 => (683.0 * ps / pi_a, true),
            4 => (683.0 * ps, false),
            other => {
                self.warn(format!(
                    "LightRectangle units {other} aren't known; read as image units"
                ));
                (1.0, false)
            }
        };
        if sides > 1.0 && power {
            self.warn("double-sided lights in power units split their power over both sides (assumed)".into());
        }
        // In power units the texture only shapes the light: divided by its mean, the power stays
        let mut radiance = colour * intensity * scale;
        if let Some(t) = texture.filter(|_| power) {
            match self.texture_mean(t, disc) {
                Some(mean) if mean > 0.0 => radiance /= mean,
                _ => self.warn(format!(
                    "{}: can't average its texture, so its power isn't normalised",
                    l.name
                )),
            }
        }
        Some(RectLight {
            name: l.name.clone(),
            corner: centre - x * hu - y * hv,
            u: x * (2.0 * hu),
            v: y * (2.0 * hv),
            normal: -z.normalize(),
            radiance,
            two_sided: sides > 1.0,
            visible_to_camera: float("invisible", 0.0) == 0.0,
            visible_in_reflections: float("affectReflections", 1.0) != 0.0,
            disc,
            texture,
            directional: (directional > 0.0).then(|| Directional {
                exponent: directional_exponent(directional),
                strength,
            }),
            affects_diffuse: float("affectDiffuse", 1.0) != 0.0,
            affects_specular: float("affectSpecular", 1.0) != 0.0,
            texture_resolution: float("tex_resolution", 512.0).max(1.0) as u32,
        })
    }

    /// SettingsUnitsInfo: metres per scene unit, and the photometric scale (3ds Max writes 0.002094395,
    /// which is also used when the file has none).
    fn units_info(&self) -> (f32, f32) {
        let u = self.vr.of_kind("SettingsUnitsInfo").next();
        let get = |k: &str, d: f32| {
            u.and_then(|u| u.get(k))
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        (
            get("meters_scale", 1.0),
            get("photometric_scale", 0.002_094_395),
        )
    }

    /// The mean of a light texture over the light, when it is a plain bitmap: the mean of its pixels'
    /// channel means, inside the inscribed circle for a disc.
    fn texture_mean(&self, t: usize, disc: bool) -> Option<f32> {
        let Texture::Bitmap {
            image, multiplier, ..
        } = &self.textures[t]
        else {
            return None;
        };
        let img = &self.images[*image];
        let (w, h) = (img.width as usize, img.height as usize);
        let (mut sum, mut n) = (0.0f64, 0.0f64);
        for y in 0..h {
            for x in 0..w {
                if disc {
                    let (s, t) = (
                        (x as f32 + 0.5) / w as f32 - 0.5,
                        (y as f32 + 0.5) / h as f32 - 0.5,
                    );
                    if s * s + t * t > 0.25 {
                        continue;
                    }
                }
                let p = img.pixels[y * w + x];
                sum += ((p[0] + p[1] + p[2]) / 3.0) as f64;
                n += 1.0;
            }
        }
        let m = (multiplier.x + multiplier.y + multiplier.z) / 3.0;
        (n > 0.0).then(|| (sum / n) as f32 * m)
    }
}

fn transform(v: Option<&Value>) -> Transform {
    match v.map(Value::first) {
        Some(Value::Transform(t)) => *t,
        _ => Transform::IDENTITY,
    }
}

/// The render channels the scene holds, as elements.
fn render_elements(t: &mut Translator, vr: &VrScene) -> (Vec<RenderElement>, Vec<usize>) {
    const KINDS: [&str; 10] = [
        "RenderChannelExtraTex",
        "RenderChannelColor",
        "RenderChannelZDepth",
        "RenderChannelNormals",
        "RenderChannelBumpNormals",
        "RenderChannelRenderID",
        "RenderChannelNodeID",
        "RenderChannelMtlID",
        "RenderChannelVelocity",
        "RenderChannelCryptomatte",
    ];
    let mut out = Vec::new();
    let mut extra = Vec::new();
    for p in KINDS.iter().flat_map(|k| vr.of_kind(k)) {
        let float = |k: &str, d: f32| {
            p.get(k)
                .and_then(|v| v.first().as_f64())
                .map_or(d, |v| v as f32)
        };
        let kind = match p.kind.as_str() {
            "RenderChannelColor" => match float("alias", 0.0) as i32 {
                101 => ElementKind::DiffuseFilter,
                102 => ElementKind::Reflection,
                103 => ElementKind::Refraction,
                104 => ElementKind::SelfIllumination,
                106 => ElementKind::Specular,
                107 => ElementKind::Lighting,
                108 => ElementKind::GlobalIllumination,
                109 => ElementKind::Caustics,
                110 => ElementKind::RawGlobalIllumination,
                111 => ElementKind::RawLighting,
                118 => ElementKind::ReflectionFilter,
                120 => ElementKind::RefractionFilter,
                124 => ElementKind::Background,
                other => {
                    t.warn(format!(
                        "{}: render element alias {other} isn't supported yet; not written",
                        p.name
                    ));
                    continue;
                }
            },
            "RenderChannelZDepth" => ElementKind::ZDepth {
                black: float("depth_black", 0.0),
                white: float("depth_white", 1000.0),
                clamp: float("depth_clamp", 1.0) != 0.0,
                invert: float("depth_invert", 0.0) != 0.0,
            },
            "RenderChannelExtraTex" => {
                let Some(Value::Ref(r)) = p.get("texmap").map(Value::first) else {
                    continue;
                };
                if extra.len() >= boa_ray_scene::MAX_EXTRA_TEXTURES {
                    t.warn(format!(
                        "{}: at most {} extra-texture elements; not written",
                        p.name,
                        boa_ray_scene::MAX_EXTRA_TEXTURES
                    ));
                    continue;
                }
                extra.push(t.texture_ref(&r.clone()));
                ElementKind::ExtraTexture {
                    slot: extra.len() - 1,
                }
            }
            "RenderChannelNormals" => ElementKind::Normals,
            "RenderChannelBumpNormals" => ElementKind::BumpNormals,
            "RenderChannelRenderID" => ElementKind::RenderId,
            "RenderChannelNodeID" => ElementKind::ObjectId,
            "RenderChannelMtlID" => ElementKind::MaterialId,
            "RenderChannelVelocity" => ElementKind::Velocity {
                max: float("max_velocity", 1.0),
                clamp: float("clamp_velocity", 1.0) != 0.0,
            },
            "RenderChannelCryptomatte" => {
                let by = match float("id_type", 0.0) as i32 {
                    0 => CryptomatteBy::Node,
                    1 => CryptomatteBy::Material,
                    2 => CryptomatteBy::NodePath,
                    5 => CryptomatteBy::Layer,
                    other => {
                        t.warn(format!(
                            "{}: Cryptomatte by id_type {other} isn't supported yet; by node",
                            p.name
                        ));
                        CryptomatteBy::Node
                    }
                };
                ElementKind::Cryptomatte {
                    by,
                    levels: float("num_level", 6.0).max(2.0) as u32,
                }
            }
            _ => continue,
        };
        let name = match p.get("name").map(Value::first) {
            Some(Value::String(n)) => n.clone(),
            _ => p.name.clone(),
        };
        out.push(RenderElement { name, kind });
    }
    (out, extra)
}

/// A node's `user_attributes`: `name=value;` pairs, the values that are one or three numbers.
fn user_colors(node: &Plugin) -> Vec<(String, Vec3)> {
    let Some(text) = node.get("user_attributes").and_then(Value::as_str) else {
        return Vec::new();
    };
    text.split(';')
        .filter_map(|pair| {
            let (name, value) = pair.split_once('=')?;
            let numbers: Option<Vec<f32>> =
                value.split(',').map(|v| v.trim().parse().ok()).collect();
            let c = match numbers?.as_slice() {
                [v] => Vec3::splat(*v),
                [r, g, b] => Vec3::new(*r, *g, *b),
                _ => return None,
            };
            Some((name.to_string(), c))
        })
        .collect()
}

/// The first of a list of names, or the name.
fn first_string(v: Option<&Value>) -> Option<String> {
    match v.map(Value::first) {
        Some(Value::ListString(names)) => names.first().cloned(),
        Some(Value::String(n)) => Some(n.clone()),
        _ => None,
    }
}

/// The last key of an animated transform, where the shutter closes; None when it isn't animated.
fn last_transform(v: &Value) -> Option<Transform> {
    match v {
        Value::Animated(keys) if keys.len() > 1 => match keys.last().map(|k| &k.value) {
            Some(Value::Transform(t)) => Some(*t),
            _ => None,
        },
        _ => None,
    }
}

/// What a CameraPhysical says beyond the view.
struct PhysicalCamera {
    fov: f32,
    shift: glam::Vec2,
    tilt: glam::Vec2,
    lens: Option<boa_ray_scene::Lens>,
    vignetting: f32,
    exposure: Vec3,
    motion: bool,
}

fn affine(t: Transform) -> Affine3A {
    let m = t.matrix;
    Affine3A {
        matrix3: Mat3A::from_cols(Vec3A::from(m[0]), Vec3A::from(m[1]), Vec3A::from(m[2])),
        translation: Vec3A::new(t.offset[0] as f32, t.offset[1] as f32, t.offset[2] as f32),
    }
}

fn srgb_decode(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// 3ds Max's Composite map blend modes by index; the HSV modes (21 to 24) aren't supported yet.
fn blend_mode(i: i32) -> Option<BlendMode> {
    use BlendMode::*;
    Some(match i {
        0 => Normal,
        1 => Average,
        2 => Add,
        3 => Subtract,
        4 => Darken,
        5 => Multiply,
        6 => ColorBurn,
        7 => LinearBurn,
        8 => Lighten,
        9 => Screen,
        10 => ColorDodge,
        11 => LinearDodge,
        12 => Spotlight,
        13 => SpotlightBlend,
        14 => Overlay,
        15 => SoftLight,
        16 => HardLight,
        17 => PinLight,
        18 => HardMix,
        19 => Difference,
        20 => Exclusion,
        _ => return None,
    })
}

/// A sphere as triangles, with smooth normals, for a sphere light.
fn sphere_mesh(name: &str, radius: f32, around: u32, down: u32) -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for j in 0..=down {
        let theta = std::f32::consts::PI * j as f32 / down as f32;
        for i in 0..=around {
            let phi = std::f32::consts::TAU * i as f32 / around as f32;
            let n = Vec3::new(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
            normals.push(n);
            positions.push(n * radius);
        }
    }
    let at = |i: u32, j: u32| j * (around + 1) + i;
    let mut triangles = Vec::new();
    for j in 0..down {
        for i in 0..around {
            let (a, b, c, d) = (at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j));
            if j > 0 {
                triangles.push([a, b, d]);
            }
            if j + 1 < down {
                triangles.push([b, c, d]);
            }
        }
    }
    Mesh {
        name: name.to_string(),
        normal_indices: triangles.clone(),
        positions,
        triangles,
        normals,
        uv_channels: Vec::new(),
        face_slots: Vec::new(),
        refine: None,
        edge_visibility: Vec::new(),
    }
}

/// The cosⁿ exponent a light's `directional` amount gives its lobe (`RectLight::spread`),
/// interpolated in log(n + 1) between the amounts in the table.
fn directional_exponent(d: f32) -> f32 {
    // n per amount; at 1 the lobe is effectively parallel light
    const EXPONENTS: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.1, 0.30),
        (0.2, 0.73),
        (0.25, 1.00),
        (0.3, 1.34),
        (0.4, 2.27),
        (0.5, 3.82),
        (0.6, 6.67),
        (0.7, 12.8),
        (0.75, 19.0),
        (0.8, 30.4),
        (0.9, 124.0),
        (0.95, 500.0),
        (1.0, 7100.0),
    ];
    let d = d.clamp(0.0, 1.0);
    let i = EXPONENTS
        .windows(2)
        .position(|w| d <= w[1].0)
        .unwrap_or(EXPONENTS.len() - 2);
    let ((d0, n0), (d1, n1)) = (EXPONENTS[i], EXPONENTS[i + 1]);
    let t = (d - d0) / (d1 - d0);
    let log = |n: f32| (n + 1.0).ln();
    (log(n0) + (log(n1) - log(n0)) * t).exp() - 1.0
}
