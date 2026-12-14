//! boa-ray's CPU backend: the reference path tracer.
//!
//! Unidirectional path tracing with next-event estimation to every light and multiple importance
//! sampling (power heuristic) against BSDF sampling; Russian roulette after a few bounces; no
//! clamping. Samples come from Owen-scrambled Sobol sequences, and adaptive sampling stops each pixel once
//! its noise is low enough.

pub(crate) mod bvh;
mod elements;
mod guide;
mod integrator;
mod kernel;
mod light_cache;
mod lights;
mod mtlx;
mod refine;
mod report;
mod sampler;
mod spectrum;
mod spherical;
mod surface;
mod texture;

use boa_ray_scene::{Camera, LightMap, MapSlot, RectLight, Scene};
use boa_ray_shade::sampling::{cosine_hemisphere, power_heuristic};
use boa_ray_shade::{Frame, Vec2};
use glam::Vec3;
use rayon::prelude::*;

pub use bvh::{Bvh, Ray, Triangle};
pub use elements::{
    CRYPTOMATTE_CONVERSION, CRYPTOMATTE_HASH, cryptomatte_hash, cryptomatte_names, element_channels,
};
pub use boa_ray_scene::ElementKind;
use integrator::*;
pub use integrator::{MAX_EXTRA, PARTS, Part, alpha_from_parts};
pub use kernel::PixelKernel;
pub use lights::light_map;
pub use texture::mip_levels;
use lights::*;
pub use refine::refine;
pub use report::{Picked, pick, pierce, reflection_report, shadow_report};
use sampler::Sampler as Rng;
pub use sampler::SamplerKind;
pub(crate) use surface::*;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Samples per pixel; with a noise threshold, the most a pixel takes.
    pub samples_per_pixel: u32,
    pub max_depth: u32,
    /// Adaptive sampling: a pixel stops once its noise falls below this (see [`noise`]), after at
    /// least `min_samples`.
    pub noise_threshold: Option<f32>,
    pub min_samples: u32,
    pub sampler: SamplerKind,
    /// Varies every random number: renders with different seeds have independent noise.
    pub seed: u64,
    /// Use the scene's light cache, when it asks for one (V-Ray's light cache secondary engine), as
    /// V-Ray does; off traces every bounce. On by default: it is as fast as tracing or faster (the
    /// Cornell box 1.7×).
    pub light_cache: bool,
    /// Path guiding: learn where light arrives from before the render, and aim diffuse bounces
    /// there (`guide.rs`). For interiors lit through small openings, where the same error comes
    /// sooner. Off by default, and V-Ray's own switch (its light cache's `path_guiding`) doesn't turn
    /// it on: on product shots it changes little for more time, and on open scenes it adds noise (it
    /// takes bounces from the Sobol sequence's even spread).
    pub guiding: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            samples_per_pixel: 64,
            max_depth: 8,
            noise_threshold: None,
            min_samples: 16,
            sampler: SamplerKind::Sobol,
            seed: 0,
            light_cache: true,
            guiding: false,
        }
    }
}

/// One rendered row: RGBA, each light's share, samples taken, and the first hits' surfaces.
type Row = (
    Vec<[f32; 4]>,
    Vec<Vec3>,
    u64,
    Vec<First>,
    Vec<integrator::Coverage>,
);

/// Linear RGB with straight alpha, top row first.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<[f32; 4]>,
    /// Each light's contribution (RGB, same layout as `rgba`), when the scene has light selects.
    pub light_rgb: Vec<Vec<[f32; 3]>>,
    /// The diffuse colour of what each pixel sees first (V-Ray's Diffuse Filter), filtered like rgba.
    pub diffuse_filter: Vec<[f32; 3]>,
    /// What the first surface reflects in all (diffuse and specular), filtered like rgba: a
    /// denoiser's albedo guide.
    pub albedo: Vec<[f32; 3]>,
    /// The first surface's shading normal in world space, filtered like rgba: a denoiser's normal guide.
    pub normal: Vec<[f32; 3]>,
    /// The radiance as V-Ray's component elements, indexed by [`Part`], filtered like rgba.
    pub parts: [Vec<[f32; 3]>; PARTS],
    /// What the scene's render elements need beyond those, filtered like rgba; empty when it asks for
    /// none of it. Distance from the camera and how much of the pixel has a surface.
    pub depth: Vec<[f32; 3]>,
    /// In V-Ray's frame for its normals elements, before and after bump.
    pub smooth_normal: Vec<[f32; 3]>,
    pub bump_normal: Vec<[f32; 3]>,
    pub reflection_filter: Vec<[f32; 3]>,
    pub refraction_filter: Vec<[f32; 3]>,
    pub velocity: Vec<[f32; 3]>,
    pub extra: [Vec<[f32; 3]>; MAX_EXTRA],
    /// Instance and material each pixel's first sample saw, not filtered.
    pub hit: Vec<Option<(u32, u32)>>,
    /// What each pixel saw and how much, when a Cryptomatte element asks.
    pub coverage: Vec<Vec<(u32, u32, f32)>>,
    /// Samples taken per pixel, on average (less than the maximum when sampling adaptively).
    pub mean_samples: f64,
    pub seconds: f64,
    /// Worker threads the render ran on.
    pub threads: usize,
}

/// Wall-clock time, where the platform has one: `std::time::Instant` panics in the browser, where the
/// page times the render itself.
mod clock {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn now() -> std::time::Instant {
        std::time::Instant::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn since(t: std::time::Instant) -> f64 {
        t.elapsed().as_secs_f64()
    }
    #[cfg(target_arch = "wasm32")]
    pub fn now() {}
    #[cfg(target_arch = "wasm32")]
    pub fn since(_: ()) -> f64 {
        0.0
    }
}

/// A scene ready to trace, built once for a render or for many passes of [`render_rows`].
pub struct Prepared {
    bvh: Bvh,
    /// The light cache, when the scene asks for one and the render uses it.
    cache: Option<light_cache::LightCache>,
    /// The path guide, when the render uses one.
    guide: Option<guide::Guide>,
    /// Every emissive triangle, for sampling them directly.
    emitters: Option<Emitters>,
}

impl Prepared {
    /// Part `part` of `parts` of the scene's light cache as bytes, its paths seeded by `seed`; None
    /// when the scene asks for no light cache. For building the cache across Web Workers: each
    /// builds one part, then every one is given all of them ([`Prepared::set_light_cache`]).
    pub fn light_cache_part(
        &self,
        scene: &Scene,
        seed: u64,
        part: u32,
        parts: u32,
    ) -> Option<Vec<u8>> {
        light_cache::build_part(
            scene,
            &self.bvh,
            self.emitters.as_ref(),
            seed,
            part as u64,
            parts as u64,
        )
        .map(|c| c.to_bytes())
    }

    /// Reads the light cache made of these parts ([`Prepared::light_cache_part`], for this scene),
    /// or none when `parts` is empty. Errs on bytes that aren't a part.
    pub fn set_light_cache(&mut self, parts: &[&[u8]]) -> Result<(), String> {
        let mut cache: Option<light_cache::LightCache> = None;
        for bytes in parts {
            let part =
                light_cache::LightCache::from_bytes(bytes).ok_or("not a light cache part")?;
            match &mut cache {
                Some(c) => c.merge(&part),
                None => cache = Some(part),
            }
        }
        self.cache = cache;
        Ok(())
    }

    /// Whether the render reads a light cache.
    pub fn has_light_cache(&self) -> bool {
        self.cache.is_some()
    }
}

/// [`prepare_with`] the default settings: with the light cache, when the scene asks for one. (The
/// browser prepares without it and builds it across its Web Workers: [`Prepared::light_cache_part`].)
pub fn prepare(scene: &Scene) -> Prepared {
    prepare_with(scene, &Settings::default())
}

/// Everything a render shares, built before it starts, here on the calling thread: the BVH, the light
/// maps, the mip-maps and, when `settings.light_cache` is set and the scene asks for one, the light
/// cache (seeded by `settings.seed`). Built lazily from inside the render instead, a rayon build within
/// a `OnceLock` initializer could make its thread take on a render job that waits for the same lock:
/// renders hung about one time in fifteen. The lazy fallbacks left build without rayon.
pub fn prepare_with(scene: &Scene, settings: &Settings) -> Prepared {
    let bvh = Bvh::build(scene);
    finish_prepare(scene, settings, bvh)
}

/// [`prepare_with`] for `scene` after an edit of `previous_scene`, which `previous` was prepared for:
/// the BVH is kept when the geometry is the same (the same meshes, placed the same way with the same
/// materials), so a camera, light or material edit doesn't rebuild it; a mesh that didn't change keeps
/// its tree. The light cache is always rebuilt (when `settings` asks for it): any edit may change the
/// light. Returns whether any of the BVH was rebuilt.
pub fn prepare_after_edit(
    scene: &Scene,
    previous_scene: &Scene,
    previous: Prepared,
    settings: &Settings,
) -> (Prepared, bool) {
    let (bvh, rebuilt) = previous.bvh.update(scene, previous_scene);
    (finish_prepare(scene, settings, bvh), rebuilt)
}

fn finish_prepare(scene: &Scene, settings: &Settings, bvh: Bvh) -> Prepared {
    scene.light_maps.get_or_init(|| {
        scene
            .lights
            .par_iter()
            .map(|l| build_light_map(scene, l))
            .collect()
    });
    texture::prepare_mip_maps(scene);
    let emitters = Emitters::build(scene);
    let cache = settings
        .light_cache
        .then(|| light_cache::build(scene, &bvh, emitters.as_ref(), settings.seed))
        .flatten();
    let guide = settings
        .guiding
        .then(|| guide::train(scene, &bvh, emitters.as_ref(), settings.seed));
    Prepared {
        bvh,
        cache,
        guide,
        emitters,
    }
}

/// Floats per pixel from [`render_rows`].
pub const ROW_STRIDE: usize = 17;

/// Rows `rows` of the image at `settings`, on the calling thread, top row first. Per pixel
/// ([`ROW_STRIDE`] floats): linear RGBA with exposure applied and straight alpha; the denoiser's albedo
/// and normal (as in [`Image`]); then the alpha's parts, for a caller that averages passes: the
/// alpha of samples off a shadow catcher, the share of samples on one, and the catcher's shadow terms
/// (light received, light it would receive, bounced light, shadow brightness, samples). Averaging the
/// alpha itself would divide each pass's few samples on its own and bias shadows dark; summing the
/// terms over passes and dividing once doesn't ([`alpha_from_parts`]). For progressive rendering in
/// the browser, one pass per call with its own `settings.seed`.
pub fn render_rows(
    scene: &Scene,
    prepared: &Prepared,
    settings: Settings,
    rows: std::ops::Range<u32>,
) -> Vec<[f32; ROW_STRIDE]> {
    let e = scene.exposure;
    let mut out = Vec::with_capacity(rows.len() * scene.width as usize);
    for y in rows {
        for x in 0..scene.width as usize {
            let ([r, g, b, a], _, d, parts) =
                pixel(scene, prepared, settings, x, y as usize, &mut [], None);
            let (al, n, s) = (d.albedo, d.normal, parts.shadow);
            out.push([
                r * e.x,
                g * e.y,
                b * e.z,
                a,
                al.x,
                al.y,
                al.z,
                n.x,
                n.y,
                n.z,
                parts.rest,
                parts.catcher,
                s.lit,
                s.total,
                s.bounced,
                s.brightness,
                s.hits,
            ]);
        }
    }
    out
}

pub fn render(scene: &Scene, settings: Settings) -> Image {
    let start = clock::now();
    let prepared = prepare_with(scene, &settings);
    let (w, h) = (scene.width as usize, scene.height as usize);
    // Per-light images only when something will read them
    let lights = if scene.light_selects.is_empty() {
        0
    } else {
        scene.light_count()
    };
    let e = scene.exposure;
    let wants_coverage = scene
        .elements
        .iter()
        .any(|el| matches!(el.kind, boa_ray_scene::ElementKind::Cryptomatte { .. }));
    let wants_utility = !scene.elements.is_empty();
    let rows: Vec<Row> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut rgba = Vec::with_capacity(w);
            let mut diffuse = Vec::with_capacity(w);
            let mut per_light = vec![Vec3::ZERO; w * lights];
            let mut samples = 0u64;
            let mut coverage = Vec::new();
            for x in 0..w {
                let mut seen = Vec::new();
                let ([r, g, b, a], n, d, _) = pixel(
                    scene,
                    &prepared,
                    settings,
                    x,
                    y,
                    &mut per_light[x * lights..(x + 1) * lights],
                    wants_coverage.then_some(&mut seen),
                );
                if wants_coverage {
                    coverage.push(seen);
                }
                samples += n as u64;
                rgba.push([r * e.x, g * e.y, b * e.z, a]);
                diffuse.push(d);
            }
            (rgba, per_light, samples, diffuse, coverage)
        })
        .collect();
    let mut diffuse_filter = Vec::with_capacity(w * h);
    let mut albedo = Vec::with_capacity(w * h);
    let mut normal = Vec::with_capacity(w * h);
    let mut parts: [Vec<[f32; 3]>; PARTS] = std::array::from_fn(|_| Vec::with_capacity(w * h));
    let (mut depth, mut smooth_normal, mut bump_normal) = (Vec::new(), Vec::new(), Vec::new());
    let (mut reflection_filter, mut refraction_filter) = (Vec::new(), Vec::new());
    let (mut velocity, mut hit, mut coverage) = (Vec::new(), Vec::new(), Vec::new());
    let mut extra: [Vec<[f32; 3]>; MAX_EXTRA] = std::array::from_fn(|_| Vec::new());
    let mut light_rgb = vec![Vec::with_capacity(w * h); lights];
    let mut rgba = Vec::with_capacity(w * h);
    let mut samples = 0u64;
    for (row, per_light, n, diffuse, seen) in rows {
        samples += n;
        coverage.extend(seen);
        for d in diffuse {
            diffuse_filter.push(d.diffuse_filter.to_array());
            albedo.push(d.albedo.to_array());
            normal.push(d.normal.to_array());
            for (plane, p) in parts.iter_mut().zip(d.parts) {
                plane.push((p * e).to_array());
            }
            if wants_utility {
                depth.push([d.depth, d.covered, 0.0]);
                smooth_normal.push(d.smooth_normal.to_array());
                bump_normal.push(d.bump_normal.to_array());
                reflection_filter.push(d.reflection_filter.to_array());
                refraction_filter.push(d.refraction_filter.to_array());
                velocity.push(d.velocity.to_array());
                for (plane, e) in extra
                    .iter_mut()
                    .zip(d.extra)
                    .take(scene.extra_textures.len())
                {
                    plane.push(e.to_array());
                }
                hit.push(d.hit);
            }
        }
        rgba.extend(row);
        for x in 0..w {
            for (k, plane) in light_rgb.iter_mut().enumerate() {
                let c = per_light[x * lights + k] * e;
                plane.push([c.x, c.y, c.z]);
            }
        }
    }
    // The scene's filter, over the finished pixels: the beauty, alpha, elements and light selects (the
    // denoiser's albedo and normal guides stay sharp)
    let kernel = PixelKernel::new(scene.filter);
    kernel.apply(w, h, &mut rgba);
    kernel.apply(w, h, &mut diffuse_filter);
    for plane in parts.iter_mut().chain(light_rgb.iter_mut()) {
        kernel.apply(w, h, plane);
    }
    if wants_utility {
        for plane in [
            &mut depth,
            &mut smooth_normal,
            &mut bump_normal,
            &mut reflection_filter,
            &mut refraction_filter,
            &mut velocity,
        ] {
            kernel.apply(w, h, plane);
        }
        for plane in extra.iter_mut().take(scene.extra_textures.len()) {
            kernel.apply(w, h, plane);
        }
    }
    Image {
        width: scene.width,
        height: scene.height,
        rgba,
        light_rgb,
        diffuse_filter,
        albedo,
        normal,
        parts,
        depth,
        smooth_normal,
        bump_normal,
        reflection_filter,
        refraction_filter,
        velocity,
        extra,
        hit,
        coverage,
        mean_samples: samples as f64 / (w * h).max(1) as f64,
        seconds: clock::since(start),
        threads: rayon::current_num_threads(),
    }
}
