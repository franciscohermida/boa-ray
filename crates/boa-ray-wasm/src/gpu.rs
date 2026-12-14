//! boa-ray on the page's GPU (WebGPU): the scene uploaded once, passes queued, the frame read back. One renderer
//! does the work of all the CPU workers; a page uses it when WebGPU is there and the scene is one the GPU
//! kernel renders ([`GpuRenderer::unsupported`]), and the workers otherwise.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use glam::{Vec2, Vec3};
use wasm_bindgen::prelude::*;

use crate::{translate, unpack};

#[wasm_bindgen]
pub struct GpuRenderer {
    // Shared with the future `read` returns; a page awaits it before queuing more passes
    inner: Rc<RefCell<boa_ray_gpu::GpuRenderer>>,
    camera: boa_ray_scene::Camera,
    warnings: String,
}

fn scene_of(
    vrscene: &str,
    names: Vec<String>,
    sizes: Vec<u32>,
    blob: &[u8],
) -> Result<boa_ray_scene::Scene, JsError> {
    let mut files = HashMap::new();
    unpack(&mut files, names, sizes, blob)?;
    let vr = boa_ray_vrscene::Scene::parse(vrscene).map_err(|e| JsError::new(&e.to_string()))?;
    Ok(translate(&vr, &files, Vec::new()))
}

/// The renderer, to change: refused while a read holds it (a page awaits each read before an edit), rather than
/// panicking, which would end the module.
fn changing(
    inner: &Rc<RefCell<boa_ray_gpu::GpuRenderer>>,
) -> Result<std::cell::RefMut<'_, boa_ray_gpu::GpuRenderer>, JsError> {
    inner
        .try_borrow_mut()
        .map_err(|_| JsError::new("boa-ray's GPU renderer is reading a frame; await the read first"))
}

#[wasm_bindgen]
impl GpuRenderer {
    /// What the scene uses that the GPU kernel doesn't do yet, one item a line; empty when it renders it.
    pub fn unsupported(
        vrscene: &str,
        names: Vec<String>,
        sizes: Vec<u32>,
        blob: &[u8],
    ) -> Result<String, JsError> {
        let scene = scene_of(vrscene, names, sizes, blob)?;
        Ok(boa_ray_gpu::unsupported(&scene).join("\n"))
    }

    /// A renderer for `vrscene` and the files it names (as [`crate::Renderer`]'s constructor takes them), on
    /// the page's GPU. Fails without WebGPU, or when the scene is unsupported.
    pub async fn create(
        vrscene: String,
        names: Vec<String>,
        sizes: Vec<u32>,
        blob: Vec<u8>,
        max_depth: u32,
    ) -> Result<GpuRenderer, JsError> {
        let scene = scene_of(&vrscene, names, sizes, &blob)?;
        let inner = boa_ray_gpu::GpuRenderer::new(&scene, max_depth, 0)
            .await
            .map_err(|e| JsError::new(&e))?;
        Ok(GpuRenderer {
            inner: Rc::new(RefCell::new(inner)),
            camera: scene.camera,
            warnings: scene.warnings.join("\n"),
        })
    }

    /// Queues `passes` passes, one sample per pixel each; returns at once.
    pub fn render(&self, passes: u32) -> Result<(), JsError> {
        changing(&self.inner)?.render(passes);
        Ok(())
    }

    /// Passes in the frame since it last started again.
    pub fn passes(&self) -> u32 {
        self.inner.borrow().passes()
    }

    /// The frame so far, once the passes queued are done: linear RGBA, 4 floats a pixel, row by row from the
    /// top, exposure applied, straight alpha, the scene's pixel filter applied (a `Float32Array`). Await it
    /// before queuing more passes.
    pub fn read(&self) -> wasm_bindgen_futures::js_sys::Promise {
        let inner = self.inner.clone();
        // The renderer stays borrowed through the read: @boxofapps/ray-wasm's BoaRayRenderer awaits the read before any edit
        #[allow(clippy::await_holding_refcell_ref)]
        wasm_bindgen_futures::future_to_promise(async move {
            let rgba = inner
                .borrow()
                .read_rgba()
                .await
                .map_err(|e| JsValue::from(JsError::new(&e)))?;
            let flat: Vec<f32> = rgba.into_iter().flatten().collect();
            Ok(JsValue::from(flat))
        })
    }

    /// The denoiser's guides so far: albedo then normal, 3 floats a pixel each, one after the other (a
    /// `Float32Array` of 6 floats a pixel).
    pub fn read_guides(&self) -> wasm_bindgen_futures::js_sys::Promise {
        let inner = self.inner.clone();
        // The renderer stays borrowed through the read: @boxofapps/ray-wasm's BoaRayRenderer awaits the read before any edit
        #[allow(clippy::await_holding_refcell_ref)]
        wasm_bindgen_futures::future_to_promise(async move {
            let (albedo, normal) = inner
                .borrow()
                .read_guides()
                .await
                .map_err(|e| JsValue::from(JsError::new(&e)))?;
            let flat: Vec<f32> = albedo.into_iter().flatten().chain(normal.into_iter().flatten()).collect();
            Ok(JsValue::from(flat))
        })
    }

    /// Renders at another size, the frame the same, from the start.
    pub fn set_resolution(&self, width: u32, height: u32) -> Result<(), JsError> {
        changing(&self.inner)?
            .set_resolution(width, height)
            .map_err(|e| JsError::new(&e))
    }

    /// Moves the camera as [`crate::Renderer::set_camera`] does, and starts the frame again.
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
        self.camera = boa_ray_scene::Camera {
            origin: Vec3::new(ox, oy, oz),
            right: Vec3::new(xx, xy, xz).normalize(),
            up: Vec3::new(yx, yy, yz).normalize(),
            forward: -Vec3::new(zx, zy, zz).normalize(),
            tan_half_fov: (fov * 0.5).tan(),
            shift: Vec2::new(-shift_x, -shift_y),
            end: None,
            ..self.camera
        };
        changing(&self.inner)?.set_camera(&self.camera);
        Ok(())
    }

    /// Starts the frame again.
    pub fn reset(&self) -> Result<(), JsError> {
        changing(&self.inner)?.reset();
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.inner.borrow().width()
    }

    pub fn height(&self) -> u32 {
        self.inner.borrow().height()
    }

    /// What translating the scene warned about, one a line.
    pub fn warnings(&self) -> String {
        self.warnings.clone()
    }

    /// The GPU it runs on.
    pub fn adapter(&self) -> String {
        self.inner.borrow().adapter.clone()
    }
}
