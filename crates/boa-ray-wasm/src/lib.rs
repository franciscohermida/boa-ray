//! boa-ray in the browser. A page hands over a `.vrscene`'s text and the files it names, then asks for
//! rows of the image one pass at a time; several Web Workers each render their share of rows, and the
//! page averages the passes into a progressive image.
//!
//! For interactive rendering a page edits the scene in place: [`Renderer::set_camera`] and
//! [`Renderer::set_resolution`] change the view without translating anything, and
//! [`Renderer::update`] takes the whole edited `.vrscene` and keeps the BVH when the geometry is the
//! same. Each starts a new image: passes rendered before it no longer add up with those after.
//!
//! The light cache (V-Ray's, when the scene asks for one) is built across the workers: each builds one
//! part ([`Renderer::light_cache_part`]) and every one reads all of them
//! ([`Renderer::set_light_cache`]). A scene loaded or updated starts without one, so its first,
//! coarse pass doesn't wait; a camera move or a new resolution keeps it.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use wasm_bindgen::prelude::*;

mod gpu;
pub use gpu::GpuRenderer;

/// Scenes are prepared without their light cache, which the workers build together.
const NO_CACHE: boa_ray_cpu::Settings = boa_ray_cpu::Settings {
    samples_per_pixel: 1,
    max_depth: 8,
    noise_threshold: None,
    min_samples: 1,
    sampler: boa_ray_cpu::SamplerKind::Sobol,
    seed: 0,
    light_cache: false,
    guiding: false,
};

#[wasm_bindgen]
pub struct Renderer {
    scene: boa_ray_scene::Scene,
    /// Always there between calls; taken only while [`Renderer::update`] prepares the edit.
    prepared: Option<boa_ray_cpu::Prepared>,
    /// The bitmaps and meshes by lower-case file name, kept for [`Renderer::update`].
    files: HashMap<String, Vec<u8>>,
}

/// The files a page sends: `names[i]` is a file name, `sizes[i]` its length in bytes, and `blob`
/// all of them one after another.
fn unpack(
    files: &mut HashMap<String, Vec<u8>>,
    names: Vec<String>,
    sizes: Vec<u32>,
    blob: &[u8],
) -> Result<(), JsError> {
    let mut at = 0usize;
    for (name, size) in names.into_iter().zip(sizes) {
        let end = at + size as usize;
        let bytes = blob
            .get(at..end)
            .ok_or_else(|| JsError::new("the file sizes don't add up to the blob"))?;
        files.insert(name.to_lowercase(), bytes.to_vec());
        at = end;
    }
    Ok(())
}

/// A path's file name, lower-case: how a file the scene names by any path is found.
fn file_name(path: &str) -> String {
    path.rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .to_lowercase()
}

/// The scene a `.vrscene` describes, moving in the `decoded` images it still uses.
fn translate(
    vr: &boa_ray_vrscene::Scene,
    files: &HashMap<String, Vec<u8>>,
    decoded: Vec<boa_ray_scene::Image>,
) -> boa_ray_scene::Scene {
    let mut scene = boa_ray_import::translate_reusing(
        vr,
        &|path: &str| {
            files
                .get(&file_name(path))
                .map(|bytes| std::borrow::Cow::Borrowed(bytes.as_slice()))
        },
        decoded,
    );
    boa_ray_cpu::refine(&mut scene);
    scene
}

#[wasm_bindgen]
impl Renderer {
    /// A renderer for `vrscene`, with the bitmaps it names (see [`unpack`]).
    #[wasm_bindgen(constructor)]
    pub fn new(
        vrscene: &str,
        names: Vec<String>,
        sizes: Vec<u32>,
        blob: &[u8],
    ) -> Result<Renderer, JsError> {
        let mut files = HashMap::new();
        unpack(&mut files, names, sizes, blob)?;
        let vr = boa_ray_vrscene::Scene::parse(vrscene).map_err(|e| JsError::new(&e.to_string()))?;
        let scene = translate(&vr, &files, Vec::new());
        let prepared = Some(boa_ray_cpu::prepare_with(&scene, &NO_CACHE));
        Ok(Renderer {
            scene,
            prepared,
            files,
        })
    }

    /// Replaces the scene with an edited `vrscene`. Bitmaps sent here are added to (or replace) those
    /// already sent, so an edit that changes no bitmap sends none, and the others aren't decoded
    /// again; files the edited scene no longer names are dropped. The BVH is kept when the geometry is
    /// unchanged; returns whether it was rebuilt.
    pub fn update(
        &mut self,
        vrscene: &str,
        names: Vec<String>,
        sizes: Vec<u32>,
        blob: &[u8],
    ) -> Result<bool, JsError> {
        let changed: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
        unpack(&mut self.files, names, sizes, blob)?;
        // Read first: an edit that doesn't parse leaves the scene as it was, with its images
        let vr = boa_ray_vrscene::Scene::parse(vrscene).map_err(|e| JsError::new(&e.to_string()))?;
        let decoded = std::mem::take(&mut self.scene.images)
            .into_iter()
            .filter(|i| !changed.contains(&file_name(&i.path)))
            .collect();
        let scene = translate(&vr, &self.files, decoded);
        // A file the scene no longer names goes, or a long session keeps every bitmap and mesh it was
        // ever sent. Named anywhere in the text is enough: one kept by a stray mention costs only memory.
        // A MaterialX file's images count as named by the scene, and the PRG sky's dataset always stays
        let mut text = vrscene.to_lowercase();
        for (name, bytes) in &self.files {
            if name.ends_with(".mtlx") && text.contains(name.as_str()) {
                text += &String::from_utf8_lossy(bytes).to_lowercase();
            }
        }
        let dataset = boa_ray_import::PRAGUE_DATASET.to_lowercase();
        self.files
            .retain(|name, _| *name == dataset || text.contains(name.as_str()));
        let previous_scene = std::mem::replace(&mut self.scene, scene);
        let (prepared, rebuilt) = match self.prepared.take() {
            Some(previous) => {
                boa_ray_cpu::prepare_after_edit(&self.scene, &previous_scene, previous, &NO_CACHE)
            }
            None => (boa_ray_cpu::prepare_with(&self.scene, &NO_CACHE), true),
        };
        self.prepared = Some(prepared);
        Ok(rebuilt)
    }

    /// Moves the camera without touching the rest of the scene. `transform` is the camera's placement
    /// in the scene's own axes as a `.vrscene` writes it: its X, Y and Z axes, then its position (12
    /// numbers); it looks down its −Z with +Y up. `fov` is the horizontal field of view in radians;
    /// `shift_x`, `shift_y` move the frame by fractions of its width and height, positive right and
    /// up, so the subject moves left and down, as three's `setViewOffset(1, 1, x, -y, 1, 1)` does. 3ds Max's Lens Shift and V-Ray's `horizontal_offset` and
    /// `vertical_offset` have the opposite sign, and measure the vertical shift in frame widths.
    pub fn set_camera(
        &mut self,
        transform: &[f32],
        fov: f32,
        shift_x: f32,
        shift_y: f32,
    ) -> Result<(), JsError> {
        let [xx, xy, xz, yx, yy, yz, zx, zy, zz, ox, oy, oz] = <[f32; 12]>::try_from(transform)
            .map_err(|_| {
                JsError::new("a camera transform is 12 numbers: X, Y, Z axes and position")
            })?;
        self.scene.camera = boa_ray_scene::Camera {
            origin: Vec3::new(ox, oy, oz),
            right: Vec3::new(xx, xy, xz).normalize(),
            up: Vec3::new(yx, yy, yz).normalize(),
            forward: -Vec3::new(zx, zy, zz).normalize(),
            tan_half_fov: (fov * 0.5).tan(),
            shift: Vec2::new(-shift_x, -shift_y),
            // The end of a shutter set for the old view would blur towards it
            end: None,
            ..self.scene.camera
        };
        Ok(())
    }

    /// Part `part` of `parts` of the scene's light cache, as bytes for [`Renderer::set_light_cache`];
    /// undefined when the scene asks for no light cache. Every worker builds the same parts from the
    /// same scene: the paths are seeded by their index.
    pub fn light_cache_part(&self, part: u32, parts: u32) -> Option<Vec<u8>> {
        self.prepared
            .as_ref()?
            .light_cache_part(&self.scene, 0, part, parts)
    }

    /// Reads the light cache from all its parts (`sizes[i]` bytes each, one after another in
    /// `blob`); with none, renders without one.
    pub fn set_light_cache(&mut self, sizes: Vec<u32>, blob: &[u8]) -> Result<(), JsError> {
        let mut parts = Vec::with_capacity(sizes.len());
        let mut at = 0usize;
        for size in sizes {
            let end = at + size as usize;
            parts.push(
                blob.get(at..end)
                    .ok_or_else(|| JsError::new("the part sizes don't add up to the blob"))?,
            );
            at = end;
        }
        self.prepared
            .as_mut()
            .ok_or_else(|| JsError::new("no scene"))?
            .set_light_cache(&parts)
            .map_err(|e| JsError::new(&e))
    }

    /// Renders at another size, for a coarse image while the view moves; the frame stays the same
    /// (the horizontal field of view is kept, so keep the aspect ratio too).
    pub fn set_resolution(&mut self, width: u32, height: u32) {
        self.scene.width = width.max(1);
        self.scene.height = height.max(1);
    }

    pub fn width(&self) -> u32 {
        self.scene.width
    }

    pub fn height(&self) -> u32 {
        self.scene.height
    }

    /// The scene's pixel filter as weights along one axis, to convolve the finished image with:
    /// `render_rows` samples each pixel over its own area (see `boa_ray_cpu::PixelKernel`).
    pub fn filter_kernel(&self) -> Vec<f32> {
        boa_ray_cpu::PixelKernel::new(self.scene.filter)
            .weights()
            .to_vec()
    }

    /// What the translation skipped or approximated, one warning per line.
    pub fn warnings(&self) -> String {
        self.scene.warnings.join("\n")
    }

    /// Rows `y0..y1` at `samples` per pixel with this pass's `seed`: `boa_ray_cpu::ROW_STRIDE` (17) floats
    /// per pixel, as `boa_ray_cpu::render_rows` lays them out: linear RGBA (straight alpha), albedo and
    /// normal for the denoiser, then the alpha's parts, to sum over passes before dividing.
    pub fn render_rows(
        &self,
        y0: u32,
        y1: u32,
        samples: u32,
        seed: u32,
        max_depth: u32,
    ) -> Vec<f32> {
        let settings = boa_ray_cpu::Settings {
            samples_per_pixel: samples,
            max_depth,
            noise_threshold: None,
            seed: seed as u64,
            ..boa_ray_cpu::Settings::default()
        };
        let y1 = y1.min(self.scene.height);
        let Some(prepared) = &self.prepared else {
            return Vec::new();
        };
        boa_ray_cpu::render_rows(&self.scene, prepared, settings, y0.min(y1)..y1)
            .into_iter()
            .flatten()
            .collect()
    }
}
