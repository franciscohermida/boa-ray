//! Round trips of V-Ray settings into the core: each test writes the plugins a
//! .vrscene holds and checks what the translator makes of them.

use boa_ray_scene::{LightCacheSettings, PointKind, Texture, TextureFilter};

/// A 1×1 PNG, for bitmaps that need a file to load.
const PIXEL_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0,
    0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 56, 145, 98, 4, 0, 3, 86,
    1, 95, 232, 23, 132, 82, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

fn translate(src: &str) -> boa_ray_scene::Scene {
    let vr = boa_ray_vrscene::Scene::parse(src).expect("parses");
    boa_ray_import::translate_with(&vr, &|_| Some(std::borrow::Cow::Borrowed(PIXEL_PNG)))
}

/// A light whose texture is the bitmap under test: a bitmap is translated where something uses it.
fn bitmap_scene(buffer: &str) -> String {
    format!(
        "LightRectangle light {{ use_rect_tex=1; rect_tex=tex; }}\n\
         TexBitmap tex {{ bitmap=buf; }}\n\
         BitmapBuffer buf {{ file=\"pixel.png\"; {buffer} }}\n"
    )
}

fn bitmap_filter(scene: &boa_ray_scene::Scene) -> TextureFilter {
    scene
        .textures
        .iter()
        .find_map(|t| match t {
            Texture::Bitmap { filter, .. } => Some(*filter),
            _ => None,
        })
        .expect("a bitmap texture")
}

#[test]
fn bitmap_filter_type_and_blur() {
    let sharp = translate(&bitmap_scene("filter_type=5; filter_blur=0.5;"));
    assert_eq!(bitmap_filter(&sharp), TextureFilter::Mip { blur: 0.5 });
    let none = translate(&bitmap_scene("filter_type=0;"));
    assert_eq!(bitmap_filter(&none), TextureFilter::None);
    let nearest = translate(&bitmap_scene("filter_type=-1;"));
    assert_eq!(bitmap_filter(&nearest), TextureFilter::None);
    // V-Ray's default is a mip-map at blur 1
    let default = translate(&bitmap_scene(""));
    assert_eq!(bitmap_filter(&default), TextureFilter::Mip { blur: 1.0 });
}

#[test]
fn light_cache_settings() {
    let lc = translate(
        "SettingsGI gi { on=1; primary_engine=2; secondary_engine=3; }\n\
         SettingsLightCache lc { subdivs=1200; sample_size=0.02; depth=50; }\n",
    );
    assert_eq!(
        lc.light_cache,
        Some(LightCacheSettings {
            subdivs: 1200,
            sample_size: 0.02,
            depth: 50,
            retrace: 2.0,
            reflect_caustics: false,
        })
    );
    // Brute force as the secondary engine, or GI off: every bounce traced
    let brute = translate("SettingsGI gi { on=1; primary_engine=2; secondary_engine=2; }\n");
    assert_eq!(brute.light_cache, None);
    let off = translate("SettingsGI gi { on=0; secondary_engine=3; }\n");
    assert_eq!(off.light_cache, None);
    // A switch boa-ray doesn't follow is said, not dropped
    let world = translate(
        "SettingsGI gi { on=1; primary_engine=2; secondary_engine=3; }\n\
         SettingsLightCache lc { world_scale=1; }\n",
    );
    assert!(world.warnings.iter().any(|w| w.contains("world-scale")));
    // Retrace reads V-Ray's threshold; switched off it is 0
    let near = translate(
        "SettingsGI gi { on=1; primary_engine=2; secondary_engine=3; }\n\
         SettingsLightCache lc { retrace_threshold=5; }\n",
    );
    assert_eq!(near.light_cache.map(|c| c.retrace), Some(5.0));
    let never = translate(
        "SettingsGI gi { on=1; primary_engine=2; secondary_engine=3; }\n\
         SettingsLightCache lc { retrace_enabled=0; retrace_threshold=5; }\n",
    );
    assert_eq!(never.light_cache.map(|c| c.retrace), Some(0.0));
}

#[test]
fn point_lights() {
    let lights = translate(
        "LightOmni omni { intensity=2; decay=2; }\n\
         LightDirect sun { intensity=3; }\n\
         LightSpot spot { intensity=4; coneAngle=1; }\n",
    )
    .point_lights;
    assert_eq!(lights.len(), 3);
    assert!(
        lights
            .iter()
            .any(|l| matches!(l.kind, PointKind::Directional { .. }))
    );
    let off = translate("LightOmni omni { enabled=0; }\n");
    assert!(off.point_lights.is_empty());
}

#[test]
fn camera_offsets_are_both_in_frame_widths() {
    // 3ds Max's Lens Shift, as V-Ray writes it: the vertical offset comes in widths, and the core's in heights
    let shift = translate(
        "SettingsOutput output { img_width=800; img_height=400; }\n\
         RenderView view { fov=1; }\n\
         CameraPhysical camera { specify_fov=1; fov=1; horizontal_offset=0.1; vertical_offset=0.1; }\n",
    )
    .camera
    .shift;
    assert!((shift.x - 0.1).abs() < 1e-6, "{shift}");
    assert!((shift.y - 0.2).abs() < 1e-6, "{shift}");
}

#[test]
fn blend_two_sided_and_override_materials() {
    let scene = translate(
        "Node blend { geometry=mesh; material=blend_mtl; }\n\
         GeomStaticMesh mesh { vertices=ListVector(Vector(0,0,0),Vector(1,0,0),Vector(0,1,0)); faces=ListInt(0,1,2); }\n\
         MtlSingleBRDF blend_mtl { brdf=layered; }\n\
         BRDFLayered layered { brdfs=List(red, white); weights=List(half, one); additive_mode=0; }\n\
         TexCombineColor half { color=Color(0.25, 0.25, 0.25); texture_multiplier=1; }\n\
         TexAColor one { texture=AColor(1, 1, 1, 1); }\n\
         BRDFVRayMtl red { diffuse=AColor(1, 0, 0, 1); }\n\
         BRDFVRayMtl white { diffuse=AColor(1, 1, 1, 1); }\n\
         Node two { geometry=mesh; material=two_mtl; }\n\
         Mtl2Sided two_mtl { front=white; translucency=Color(0.5, 0.5, 0.5); force_1sided=1; }\n\
         Node over { geometry=mesh; material=over_mtl; }\n\
         MtlOverride over_mtl { base_mtl=white; gi_mtl=red; }\n",
    );
    let blend = scene
        .materials
        .iter()
        .find(|m| !m.layers.is_empty())
        .expect("a blend");
    assert_eq!(blend.layers.len(), 2);
    assert!(
        scene.materials[blend.layers[0].material]
            .constants
            .base_color
            .y
            == 0.0
    );
    // A weight with no map is its colour, not black
    let weight = blend.layers[0].weight_texture.expect("a texture");
    assert!(matches!(scene.textures[weight], Texture::Constant(c) if c.x == 0.25));
    let two = scene
        .materials
        .iter()
        .find(|m| m.constants.translucency.x == 0.5)
        .expect("a two-sided material");
    assert!(two.back.is_none());
    let over = scene
        .materials
        .iter()
        .find(|m| m.gi_material.is_some())
        .expect("an override");
    assert_eq!(over.constants.base_color.y, 1.0);
    assert_eq!(
        scene.materials[over.gi_material.unwrap()]
            .constants
            .base_color
            .y,
        0.0
    );
}

#[test]
fn edges_over_a_colour_keep_it_as_their_background() {
    let scene = translate(
        "LightRectangle light { use_rect_tex=1; rect_tex=slot; }\n\
         TexCombineColor slot { color=Color(0.5, 0.5, 0.5); texture=edges; texture_multiplier=1; }\n\
         TexEdges edges { edges_tex=AColor(0, 0, 0, 1); bg_tex=AColor(0, 0, 0, 0); world_width=2; }\n",
    );
    let background = scene
        .textures
        .iter()
        .rev()
        .find_map(|t| match t {
            Texture::Edges {
                background, width, ..
            } => {
                assert_eq!(*width, 2.0);
                Some(*background)
            }
            _ => None,
        })
        .expect("edges");
    assert!(matches!(scene.textures[background], Texture::Constant(c) if c.x == 0.5));
}

#[test]
fn render_channels_become_elements() {
    use boa_ray_scene::{CryptomatteBy, ElementKind};
    let scene = translate(
        "RenderChannelColor refr { name=\"VRayRefraction\"; alias=103; }\n\
         RenderChannelZDepth z { name=\"Z\"; depth_black=100; depth_white=900; depth_invert=1; }\n\
         RenderChannelVelocity v { name=\"V\"; max_velocity=2; clamp_velocity=0; }\n\
         RenderChannelCryptomatte c { name=\"C\"; id_type=1; num_level=4; }\n",
    );
    let kind = |name: &str| {
        scene
            .elements
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.kind)
            .expect(name)
    };
    assert_eq!(kind("VRayRefraction"), ElementKind::Refraction);
    assert_eq!(
        kind("Z"),
        ElementKind::ZDepth {
            black: 100.0,
            white: 900.0,
            clamp: true,
            invert: true
        }
    );
    assert_eq!(
        kind("V"),
        ElementKind::Velocity {
            max: 2.0,
            clamp: false
        }
    );
    assert_eq!(
        kind("C"),
        ElementKind::Cryptomatte {
            by: CryptomatteBy::Material,
            levels: 4
        }
    );
    assert!(scene.wants_velocity);
}

#[test]
fn an_instancer_places_its_nodes_by_particle() {
    let scene = translate(
        "GeomStaticMesh mesh { vertices=ListVector(Vector(0,0,0),Vector(1,0,0),Vector(0,1,0)); faces=ListInt(0,1,2); }\n\
         Node hidden { geometry=mesh; visible=1; }\n\
         Instancer copies { use_visibility=1; instances=List(0, \
           List(1, Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(5,0,0)), Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(0,0,0)), 1, hidden), \
           List(2, Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(9,0,0)), Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(0,0,0)), 0, hidden)); }\n\
         Node outer { geometry=copies; transform=Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(0,2,0)); }\n",
    );
    // The node itself, and the one visible particle under the outer node
    assert_eq!(scene.instances.len(), 2);
    let particle = scene.instances[1].transform.translation;
    assert_eq!((particle.x, particle.y), (5.0, 2.0));
}

#[test]
fn a_vrmesh_proxy_becomes_a_mesh() {
    // A file with one voxel holding a triangle, its channels uncompressed
    let floats = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let mut file = b"vrmesh\0".to_vec();
    file.extend(0x1000u32.to_le_bytes());
    let table_at = file.len();
    file.extend(0u64.to_le_bytes());
    let voxel = file.len() as u64;
    file.extend(2u32.to_le_bytes());
    for (count, id, depends, flags) in [(3u32, 0u16, 1u16, 1u32), (1, 1, 0, 2)] {
        file.extend(12u32.to_le_bytes());
        file.extend(count.to_le_bytes());
        file.extend(id.to_le_bytes());
        file.extend(depends.to_le_bytes());
        file.extend(flags.to_le_bytes());
    }
    file.extend(floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
    for i in [0u32, 1, 2] {
        file.extend(i.to_le_bytes());
    }
    let table = file.len() as u64;
    file[table_at..table_at + 8].copy_from_slice(&table.to_le_bytes());
    file.extend(1u32.to_le_bytes());
    file.extend(voxel.to_le_bytes());
    file.extend(floats(&[0.0; 6]));
    file.extend(1u32.to_le_bytes());
    let mesh = boa_ray_vrscene::vrmesh::read(&file).expect("reads");
    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.faces, vec![[0, 1, 2]]);
    assert_eq!(mesh.positions[1], [1.0, 0.0, 0.0]);
}

#[test]
fn reflection_models_dispersion_and_tile_randomising() {
    use boa_ray_shade::ReflectionModel;
    let scene = translate(
        "GeomStaticMesh mesh { vertices=ListVector(Vector(0,0,0),Vector(1,0,0),Vector(0,1,0)); faces=ListInt(0,1,2); }\n\
         Node a { geometry=mesh; material=ward; }\n\
         BRDFVRayMtl ward { brdf_type=2; }\n\
         Node b { geometry=mesh; material=tail; }\n\
         BRDFVRayMtl tail { brdf_type=4; gtr_gamma=3; dispersion_on=1; dispersion=20; diffuse=random; }\n\
         TexBitmap random { bitmap=buf; uvwgen=rand; }\n\
         BitmapBuffer buf { file=\"pixel.png\"; }\n\
         UVWGenRandomizer rand { input=uv; mode=256; variance_rot_max=90; tile_blend=0.1; }\n\
         UVWGenChannel uv { uvw_channel=1; }\n",
    );
    let models: Vec<ReflectionModel> = scene
        .materials
        .iter()
        .map(|m| m.constants.reflection_model)
        .collect();
    assert!(models.contains(&ReflectionModel::Ward));
    assert!(models.contains(&ReflectionModel::Gtr { gamma: 3.0 }));
    assert!(scene.materials.iter().any(|m| m.constants.abbe == 20.0));
    let random = scene
        .textures
        .iter()
        .find_map(|t| match t {
            Texture::Bitmap { randomize, .. } => *randomize,
            _ => None,
        })
        .expect("a randomised bitmap");
    assert_eq!(random.blend, 0.1);
    assert!((random.rotation[1] - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
}

const TRIANGLE: &str = "GeomStaticMesh mesh { vertices=ListVector(Vector(0,0,0),Vector(1,0,0),Vector(0,1,0)); faces=ListInt(0,1,2); map_channels=List(List(1, ListVector(Vector(0,0,0),Vector(1,0,0),Vector(0,1,0)), ListInt(0,1,2))); }\n";

#[test]
fn vray_mtl_layers_fog_and_trace_depths() {
    let scene = translate(&format!(
        "{TRIANGLE}Node n {{ geometry=mesh; material=m; }}\n\
         BRDFVRayMtl m {{ diffuse=AColor(0.2,0.2,0.2,1); refract=AColor(1,1,1,1); refract_ior=1.5; fog_color=Color(0.5,0.5,0.5); fog_depth=2; fog_mult=1; fog_unit_scale_on=0; coat_amount=0.5; coat_glossiness=0.8; sheen_color=AColor(1,1,1,1); sheen_amount=0.5; thin_film_on=1; thin_film_thickness=0.5; thin_film_thickness_min=200; thin_film_thickness_max=400; refract_depth=3; reflect_depth=4; }}\n"
    ));
    let m = scene
        .materials
        .iter()
        .find(|m| m.constants.coat_amount > 0.0)
        .expect("the material");
    assert_eq!(m.constants.coat_amount, 0.5);
    assert!((m.constants.coat_roughness - 0.2).abs() < 1e-5);
    assert_eq!(m.constants.thin_film_thickness, 300.0);
    assert_eq!(m.constants.sheen_color.x, 0.5);
    assert_eq!((m.refract_depth, m.reflect_depth), (3, 4));
    // Fog: half the light left after 2 units
    let medium = m.medium.expect("fog");
    assert!((medium.absorption.x - std::f32::consts::LN_2 / 2.0).abs() < 1e-4);
}

#[test]
fn light_material_falloff_and_dirt() {
    let scene = translate(&format!(
        "{TRIANGLE}Node a {{ geometry=mesh; material=glow; }}\n\
         BRDFLight glow {{ color=Color(2,1,0.5); colorMultiplier=3; affect_gi=0; }}\n\
         Node b {{ geometry=mesh; material=shaded; }}\n\
         BRDFVRayMtl shaded {{ diffuse=fall; reflect=dirt; }}\n\
         TexFalloff fall {{ color1=AColor(1,1,1,1); color2=AColor(0,0,0,1); type=2; fresnel_ior=1.3; }}\n\
         TexDirt dirt {{ radius=7; falloff=0.5; invert_normal=1; }}\n"
    ));
    let glow = scene
        .materials
        .iter()
        .find(|m| m.constants.emission.x > 0.0)
        .expect("the light material");
    assert_eq!(glow.constants.emission, glam::Vec3::new(6.0, 3.0, 1.5));
    assert!(!glow.emission_gi);
    assert!(scene.textures.iter().any(|t| matches!(t,
        Texture::Falloff { kind: boa_ray_scene::FalloffKind::Fresnel { ior }, .. } if *ior == 1.3)));
    assert!(scene.textures.iter().any(|t| matches!(t,
        Texture::Dirt { radius, invert_normal: true, .. } if *radius == 7.0)));
}

#[test]
fn infinite_plane_and_displacement() {
    let scene = translate(&format!(
        "{TRIANGLE}GeomPlane plane {{ }}\n\
         Node floor {{ geometry=plane; transform=Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(5,0,0)); }}\n\
         GeomDisplacedMesh bumpy {{ mesh=mesh; displacement_tex_color=heights; displacement_amount=2; displacement_shift=0.5; use_globals=0; edge_length=3; view_dep=0; max_subdivs=8; }}\n\
         TexAColor heights {{ texture=AColor(1,1,1,1); }}\n\
         Node shaped {{ geometry=bumpy; }}\n"
    ));
    let plane = scene
        .meshes
        .iter()
        .find(|m| m.name == "plane")
        .expect("the plane");
    assert!(plane.triangles.len() > 100);
    // Rings centre on the camera as the plane's node sees it: the camera is at the origin, the node at x = 5
    let middle = plane.positions[..4].iter().copied().sum::<glam::Vec3>() / 4.0;
    assert!((middle.x + 5.0).abs() < 1e-3, "{middle}");
    let refine = scene
        .meshes
        .iter()
        .find_map(|m| m.refine.clone())
        .expect("a refined mesh");
    assert!(!refine.catmull_clark && !refine.view_dependent);
    assert_eq!((refine.edge_length, refine.max_subdivs), (3.0, 8));
    let d = refine.displacement.expect("displacement");
    assert_eq!((d.amount, d.shift), (2.0, 0.5));
}

#[test]
fn sun_and_ies_light() {
    let scene = translate_with_files(
        "SunLight sun { transform=Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(0,0,10)); turbidity=3; intensity_multiplier=1; }\n\
         LightIES lamp { ies_file=\"lamp.ies\"; power=0; transform=Transform(Matrix(Vector(2,0,0),Vector(0,2,0),Vector(0,0,2)),Vector(0,0,1)); }\n",
        b"IESNA:LM-63-1995\nTILT=NONE\n1 1000 1\n2 1 2 1 0 0 0\n1 1 0\n0 90\n0\n100 50\n",
    );
    assert_eq!(scene.point_lights.len(), 2);
    let ies = scene
        .point_lights
        .iter()
        .find_map(|l| match &l.kind {
            PointKind::Ies { to_light, .. } => Some(*to_light),
            _ => None,
        })
        .expect("the IES light");
    // Its axes without the transform's scale
    assert!((ies.x_axis.length() - 1.0).abs() < 1e-5);
    assert!(
        scene
            .warnings
            .iter()
            .any(|w| w.contains("photometric type 2"))
    );
}

fn translate_with_files(src: &str, file: &'static [u8]) -> boa_ray_scene::Scene {
    let vr = boa_ray_vrscene::Scene::parse(src).expect("parses");
    boa_ray_import::translate_with(&vr, &|_| Some(std::borrow::Cow::Borrowed(file)))
}

#[test]
fn a_vrmesh_with_an_index_past_its_points_is_refused() {
    let floats = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let mut file = b"vrmesh\0".to_vec();
    file.extend(0x1000u32.to_le_bytes());
    let table_at = file.len();
    file.extend(0u64.to_le_bytes());
    let voxel = file.len() as u64;
    file.extend(2u32.to_le_bytes());
    for (count, id, depends, flags) in [(3u32, 0u16, 1u16, 1u32), (1, 1, 0, 2)] {
        file.extend(12u32.to_le_bytes());
        file.extend(count.to_le_bytes());
        file.extend(id.to_le_bytes());
        file.extend(depends.to_le_bytes());
        file.extend(flags.to_le_bytes());
    }
    file.extend(floats(&[0.0; 9]));
    for i in [0u32, 1, 7] {
        file.extend(i.to_le_bytes());
    }
    let table = file.len() as u64;
    file[table_at..table_at + 8].copy_from_slice(&table.to_le_bytes());
    file.extend(1u32.to_le_bytes());
    file.extend(voxel.to_le_bytes());
    file.extend(floats(&[0.0; 6]));
    file.extend(1u32.to_le_bytes());
    assert!(boa_ray_vrscene::vrmesh::read(&file).is_err());
}

#[test]
fn openpbr_mode() {
    use boa_ray_shade::Layering;
    let scene = translate(&format!(
        "{TRIANGLE}Node n {{ geometry=mesh; material=m; }}\n\
         BRDFVRayMtl m {{ option_shading_model=1; reflect=AColor(1,0.5,0.25,1); reflect_weight=0.5; coat_amount=1; coat_darkening=0.7; sheen_color=AColor(1,1,1,1); sheen_amount=0.4; }}\n"
    ));
    let m = &scene
        .materials
        .iter()
        .find(|m| m.constants.layering == Layering::OpenPbr)
        .expect("an OpenPBR material")
        .constants;
    // The weight modulates the IOR, so the colour isn't scaled by it
    assert_eq!(m.specular_color.y, 0.5);
    assert_eq!(
        (m.specular_weight, m.coat_darkening, m.sheen_weight),
        (0.5, 0.7, 0.4)
    );
}

#[test]
fn environment_with_its_own_background_and_reflections() {
    use boa_ray_scene::Texture;
    // 3ds Max's environment map as a gradient for the camera and reflections, a GI colour for the light
    let scene = translate(
        "UVWGenEnvironment env_uvw { mapping_type=\"max_spherical\"; }\n\
         TexGradient sky { uvwgen=env_uvw; color1=AColor(0,0,1,1); color2=AColor(1,1,1,1); color3=AColor(0.5,0.25,0,1); middle=0.4; }\n\
         SettingsEnvironment env { bg_tex=sky; bg_tex_mult=1; gi_tex=AColor(2,1.5,1,1); gi_color=Color(2,1.5,1); reflect_tex=sky; reflect_tex_mult=0.5; }\n",
    );
    let dome = scene.dome.as_ref().expect("a dome");
    assert_eq!(
        (dome.color, dome.image),
        (glam::Vec3::new(2.0, 1.5, 1.0), None)
    );
    let bg = dome.background.as_ref().expect("its own background");
    let refl = dome.reflection.as_ref().expect("its own reflections");
    assert_eq!((bg.color.x, refl.color.x), (1.0, 0.5));
    let Some(Texture::Gradient {
        channel, middle, ..
    }) = bg.texture.map(|i| &scene.textures[i])
    else {
        panic!("a gradient");
    };
    assert_eq!((*channel, *middle), (boa_ray_scene::CHANNEL_ENVIRONMENT, 0.4));
}

#[test]
fn a_bitmaps_alpha_as_opacity() {
    use boa_ray_scene::MapSlot;
    // A cut-out as 3ds Max writes one: the same bitmap for the colour and, through its alpha, the opacity
    let scene = translate(&format!(
        "{TRIANGLE}Node n {{ geometry=mesh; material=m; }}\n\
         MtlSingleBRDF m {{ brdf=b; }}\n\
         BRDFVRayMtl b {{ diffuse=tex; opacity=tex::out_alpha; }}\n\
         TexBitmap tex {{ bitmap=buf; }}\n\
         BitmapBuffer buf {{ file=\"pixel.png\"; }}\n"
    ));
    let material = scene
        .materials
        .iter()
        .find(|m| m.maps.iter().any(|map| map.slot == MapSlot::Opacity))
        .expect("an opacity map");
    let image = |slot| {
        let map = material
            .maps
            .iter()
            .find(|map| map.slot == slot)
            .expect("the map");
        match scene.textures[map.texture] {
            Texture::Bitmap { image, .. } => image,
            _ => panic!("a bitmap"),
        }
    };
    let (colour, alpha) = (image(MapSlot::BaseColor), image(MapSlot::Opacity));
    assert_ne!(colour, alpha);
    // The pixel is opaque, so its alpha reads as white
    assert_eq!(scene.images[alpha].pixels[0], [1.0; 4]);
}

#[test]
fn a_prg_sky_without_its_dataset_says_so() {
    // The Prague model's dataset travels apart from scenes; without it the sun still lights the scene
    let vr = boa_ray_vrscene::Scene::parse(
        "SunLight sun { transform=Transform(Matrix(Vector(1,0,0),Vector(0,1,0),Vector(0,0,1)),Vector(0,0,10)); sky_model=5; }\n",
    )
    .expect("parses");
    let scene = boa_ray_import::translate_with(&vr, &|_| None);
    assert_eq!(scene.point_lights.len(), 1);
    assert!(
        scene
            .warnings
            .iter()
            .any(|w| w.contains(boa_ray_import::PRAGUE_DATASET))
    );
}

#[test]
fn glass_passes_alpha_and_a_wrapper_keeps_its_alpha_contribution() {
    // A product shot's glass (refract_affect_alpha 2) in front of its backdrop: hidden from the camera, not a matte,
    // alpha contribution −1
    let scene = translate(&format!(
        "{TRIANGLE}Node glass {{ geometry=mesh; material=glass_mtl; }}\n\
         Node bg {{ geometry=mesh; material=bg_stats; }}\n\
         MtlSingleBRDF glass_mtl {{ brdf=glass_brdf; }}\n\
         BRDFVRayMtl glass_brdf {{ refract=AColor(1,1,1,1); refract_affect_alpha=2; }}\n\
         MtlRenderStats bg_stats {{ base_mtl=bg_wrapper; camera_visibility=0; }}\n\
         MtlWrapper bg_wrapper {{ base_material=bg_mtl; alpha_contribution=-1; matte_surface=0; }}\n\
         MtlSingleBRDF bg_mtl {{ brdf=bg_brdf; }}\n\
         BRDFVRayMtl bg_brdf {{ diffuse=AColor(0.5,0.5,0.5,1); }}\n"
    ));
    assert!(scene.materials.iter().any(|m| m.refraction_in_alpha));
    let bg = scene
        .materials
        .iter()
        .find(|m| m.alpha_contribution < 0.0)
        .expect("the backdrop's alpha contribution");
    assert!(bg.matte.is_none());
}

#[test]
fn a_visible_dome_counts_in_alpha_unless_told_not_to() {
    // V-Ray's LightDome default is affect_alpha 1, which scenes written from three.js rely on; 3ds Max writes 0
    let dome = |extra: &str| {
        translate(&format!(
            "LightDome sky {{ color=Color(1,1,1); invisible=0; {extra} }}\n"
        ))
        .dome
        .expect("a dome")
    };
    assert!(dome("").in_alpha);
    assert!(!dome("affect_alpha=0;").in_alpha);
}

#[test]
fn a_materialx_file_through_v_rays_loader() {
    use boa_ray_scene::{MapSlot, mtlx::MxOp};
    // 3ds Max exports a MaterialX material as MtlVRmat; its graph drives the base colour and the normal
    const MTLX: &str = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <nodegraph name="NG">
    <input name="tint" type="color3" value="0.8, 0.2, 0.1" />
    <noise3d name="n" type="float"><input name="amplitude" type="float" value="0.5" /></noise3d>
    <multiply name="c" type="color3">
      <input name="in1" type="color3" interfacename="tint" />
      <input name="in2" type="float" nodename="n" />
    </multiply>
    <normal name="nrm" type="vector3"><input name="space" type="string" value="world" /></normal>
    <output name="color_out" type="color3" nodename="c" />
    <output name="normal_out" type="vector3" nodename="nrm" />
  </nodegraph>
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="base_color" type="color3" nodegraph="NG" output="color_out" />
    <input name="specular_roughness" type="float" value="0.25" />
    <input name="geometry_normal" type="vector3" nodegraph="NG" output="normal_out" />
  </open_pbr_surface>
  <surfacematerial name="M" type="material"><input name="surfaceshader" type="surfaceshader" nodename="S" /></surfacematerial>
</materialx>"#;
    let vr = boa_ray_vrscene::Scene::parse(&format!(
        "{TRIANGLE}Node n {{ geometry=mesh; material=m; }}\nMtlVRmat m {{ filename=\"m.mtlx\"; }}\n"
    ))
    .expect("parses");
    let scene = boa_ray_import::translate_with(&vr, &|path| {
        (path == "m.mtlx").then(|| std::borrow::Cow::Borrowed(MTLX.as_bytes()))
    });
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    let m = scene
        .materials
        .iter()
        .find(|m| m.constants.layering == boa_ray_shade::Layering::OpenPbr)
        .expect("the material");
    assert_eq!(m.constants.specular_roughness, 0.25);
    assert!(m.maps.iter().any(|map| map.slot == MapSlot::BaseColor));
    assert!(m.bump.is_some_and(|b| b.world));
    let ops: Vec<MxOp> = scene.graphs[0].nodes.iter().map(|n| n.op).collect();
    for op in [MxOp::Noise3d, MxOp::Multiply, MxOp::Normal, MxOp::Position] {
        assert!(ops.contains(&op), "{op:?} in {ops:?}");
    }
}

/// A `.mtlx` read through MtlVRmat, with the files it may name.
fn material_x(mtlx: &str, files: &[&str]) -> boa_ray_scene::Scene {
    let vr = boa_ray_vrscene::Scene::parse(&format!(
        "{TRIANGLE}Node n {{ geometry=mesh; material=m; }}
MtlVRmat m {{ filename=\"m.mtlx\"; }}
"
    ))
    .expect("parses");
    boa_ray_import::translate_with(&vr, &|path| {
        if path == "m.mtlx" {
            return Some(std::borrow::Cow::Owned(mtlx.as_bytes().to_vec()));
        }
        // a 1×1 PNG for any image named
        files.iter().any(|f| path.ends_with(f)).then(|| {
            let mut png = Vec::new();
            image::RgbImage::new(1, 1)
                .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
                .expect("encodes");
            std::borrow::Cow::Owned(png)
        })
    })
}

#[test]
fn materialx_that_loops_or_is_malformed_warns_instead_of_crashing() {
    // Found by review: a loop overflowed the stack, an unquoted non-ASCII value panicked
    let looped = material_x(
        r#"<materialx version="1.39">
  <add name="a" type="float"><input name="in1" type="float" nodename="b" /></add>
  <multiply name="b" type="float"><input name="in1" type="float" nodename="a" /></multiply>
  <open_pbr_surface name="S" type="surfaceshader"><input name="base_weight" type="float" nodename="a" /></open_pbr_surface>
  <surfacematerial name="M" type="material"><input name="surfaceshader" type="surfaceshader" nodename="S" /></surfacematerial>
</materialx>"#,
        &[],
    );
    assert!(looped.warnings.iter().any(|w| w.contains("loops")), "{:?}", looped.warnings);
    let unquoted = material_x(
        r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader" x=é/></materialx>"#,
        &[],
    );
    assert!(!unquoted.warnings.is_empty());
}

#[test]
fn a_materialx_image_named_through_its_graphs_interface() {
    // The usual exporter's pattern: the file is an input of the nodegraph, the image reads it by interfacename
    let scene = material_x(
        r#"<materialx version="1.39" fileprefix="tex/">
  <nodegraph name="NG">
    <input name="file" type="filename" value="wood.jpg" />
    <image name="img" type="color3">
      <input name="file" type="filename" interfacename="file" />
      <input name="uaddressmode" type="string" value="clamp" />
    </image>
    <output name="out" type="color3" nodename="img" />
  </nodegraph>
  <open_pbr_surface name="S" type="surfaceshader"><input name="base_color" type="color3" nodegraph="NG" output="out" /></open_pbr_surface>
  <surfacematerial name="M" type="material"><input name="surfaceshader" type="surfaceshader" nodename="S" /></surfacematerial>
</materialx>"#,
        &["tex/wood.jpg"],
    );
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    let image = scene.graphs[0]
        .nodes
        .iter()
        .find(|n| n.op == boa_ray_scene::mtlx::MxOp::Image)
        .expect("the image node");
    assert!(matches!(image.inputs[0], boa_ray_scene::mtlx::MxInput::Image(_)));
    assert!(matches!(image.inputs[3], boa_ray_scene::mtlx::MxInput::Value(v, _) if v[0] == 1.0));
}

#[test]
fn each_materialx_image_is_its_own() {
    // Found by review: every image after the first read the first (all were cached under one name)
    let scene = material_x(
        r#"<materialx version="1.39">
  <image name="c" type="color3"><input name="file" type="filename" value="colour.png" /></image>
  <image name="r" type="float"><input name="file" type="filename" value="rough.png" /></image>
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="base_color" type="color3" nodename="c" />
    <input name="specular_roughness" type="float" nodename="r" />
  </open_pbr_surface>
  <surfacematerial name="M" type="material"><input name="surfaceshader" type="surfaceshader" nodename="S" /></surfacematerial>
</materialx>"#,
        &["colour.png", "rough.png"],
    );
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    let images: Vec<usize> = scene.graphs[0]
        .nodes
        .iter()
        .filter_map(|n| match n.inputs.first() {
            Some(&boa_ray_scene::mtlx::MxInput::Image(i)) => Some(i),
            _ => None,
        })
        .collect();
    assert_eq!(images.len(), 2);
    assert_ne!(images[0], images[1]);
}

#[test]
fn a_refraction_past_its_depth_returns_its_exit_colour_only_when_that_is_on() {
    // V-Ray carries a refraction on past refract_depth when the exit colour is off
    let scene = translate(&format!(
        "{TRIANGLE}Node a {{ geometry=mesh; material=on; }}\nNode b {{ geometry=mesh; material=off; }}\n\
         BRDFVRayMtl on {{ refract=AColor(1,1,1,1); refract_depth=8; refract_exit_color_on=1; refract_exit_color=Color(1,0,0); }}\n\
         BRDFVRayMtl off {{ refract=AColor(1,1,1,1); refract_depth=8; refract_exit_color=Color(1,0,0); }}\n"
    ));
    let exits: Vec<_> = scene.materials.iter().map(|m| m.refract_exit).collect();
    assert!(exits.contains(&Some(glam::Vec3::new(1.0, 0.0, 0.0))));
    assert!(exits.contains(&None));
}

#[test]
fn sub_pixel_mapping_with_clamped_output_clamps_each_sample() {
    let clamp = |cm: &str| translate(&format!("{TRIANGLE}{cm}\n")).sample_clamp;
    assert_eq!(
        clamp("SettingsColorMapping cm { subpixel_mapping=1; clamp_output=1; clamp_level=8; }"),
        Some(8.0)
    );
    // Either one alone leaves samples as they are (3ds Max's default)
    assert_eq!(
        clamp("SettingsColorMapping cm { subpixel_mapping=0; clamp_output=1; clamp_level=1; }"),
        None
    );
    assert_eq!(clamp(""), None);
}
