// @boxofapps/ray-wasm: boa-ray in the browser. BoaRayRenderer renders a .vrscene progressively, on the page's GPU
// (WebGPU) when it has one and the GPU kernel takes the scene, else in Web Workers, and
// takes edits (camera, resolution, an edited scene) for interactive rendering; ./denoise runs Open
// Image Denoise's network on a frame. Build the WebAssembly and the denoiser's models first:
// `pnpm --filter @boxofapps/ray-wasm build`.
export { convolve, BoaRayRenderer } from "./renderer";
export type { BoaRayFile, BoaRayFrame, BoaRayOptions, BoaRayScene } from "./renderer";
