# boa-ray

A path tracer written in Rust that renders `.vrscene` files: on the CPU, on the GPU through wgpu, and in
the browser through WebAssembly and WebGPU.

`.vrscene` is the text scene format that V-Ray and its host plugins export. boa-ray reads it and
renders it with its own physically based core. Not every plugin or parameter is supported yet. A scene
using something the GPU backend doesn't do is refused there with the reason, and renders on the CPU.

## What's here

| Path | What |
| --- | --- |
| `crates/boa-ray-vrscene` | Reads `.vrscene` files, including compressed lists, and `.vrmesh` geometry |
| `crates/boa-ray-import` | Turns the file's plugins into the renderer's scene |
| `crates/boa-ray-scene` | The scene: meshes, instances, materials, textures, lights, camera |
| `crates/boa-ray-shade` | Materials and BSDFs |
| `crates/boa-ray-cpu` | The CPU path tracer: next-event estimation with multiple importance sampling, a light cache, path guiding, adaptive sampling |
| `crates/boa-ray-gpu` | The same renderer as a wgpu compute kernel, natively and on WebGPU |
| `crates/boa-ray-denoise` | Denoising with Intel Open Image Denoise, loaded at run time when installed |
| `crates/boa-ray-wasm` | The WebAssembly build |
| `crates/boa-ray-cli` | The command line |
| `packages/wasm` | The renderer in the browser: progressive and interactive, on WebGPU or in Web Workers, with Open Image Denoise's network |
| `packages/three` | A three.js scene written as `.vrscene`, for the browser renderer |

## Build and render

Rust (stable, MSVC on Windows) and, for the packages, Node 24 with pnpm.

```bash
cargo build --release
target/release/boa-ray render scene.vrscene out.exr --png out.png
target/release/boa-ray render scene.vrscene out.exr --png out.png --gpu
```

`boa-ray render --help` lists the options: samples per pixel, adaptive sampling, denoising, path guiding.
`boa-ray vrscene scene.vrscene` summarises a file.

For the browser:

```bash
pnpm install
pnpm --filter @boxofapps/ray-wasm build
```

The build writes the WebAssembly and its bindings into `packages/wasm/src/wasm`; run it before type-checking
`packages/wasm` or `packages/three`, which import them.

## Licence

Copyright the boa-ray contributors. Apache License 2.0 ([LICENSE](LICENSE)). Code adapted from other projects is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), with the licence texts in [LICENSES/](LICENSES/).

V-Ray is a trademark of Chaos Software. boa-ray is an independent project, not affiliated with or
endorsed by Chaos. It reads the `.vrscene` format for interoperability.
