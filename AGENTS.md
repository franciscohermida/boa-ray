# AGENTS.md

Notes for anyone, person or agent, changing boa-ray.

## How it's built

- **The file's vocabulary stays at the edge.** `crates/boa-ray-import` is the only place that knows the
  `.vrscene` plugins and parameter names. It turns them into the scene in `crates/boa-ray-scene`, which speaks
  physics: radiance, IOR, roughness. Don't add a file-format parameter or legacy switch to the scene,
  the shading code or the renderers; add a mapping instead.
- **The CPU and GPU backends stay paired.** A feature lands on both, or on the CPU with the GPU refusing
  the scene and naming why (`boa_ray_gpu::unsupported`), so a caller can say why a render went to the CPU.
- **The browser build is part of every change.** `cargo check -p boa-ray-wasm --target wasm32-unknown-unknown`
  has to pass, and the GPU kernel runs on WebGPU as well as natively.

## Checks

```bash
cargo check --workspace
cargo test --workspace
cargo check -p boa-ray-wasm --target wasm32-unknown-unknown
```

## Writing

Comments say what the code does and why, in plain sentences. Name the file format's own plugin and
parameter names where you mean them (`BRDFVRayMtl`, `LightRectangle`), and "the scene" or "the core"
where you mean this renderer's.
