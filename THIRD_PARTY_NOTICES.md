# Third-party code in boa-ray

Code adapted from other projects, with where it lives and its licence. The licence texts are in
[LICENSES/](LICENSES/).

## MaterialX graph evaluation

`crates/boa-ray-cpu/src/mtlx.rs` ports MuTracer 0.4.0's material-graph evaluator (`src/renderer/materialGraph/numeric.ts`,
`noise.ts`, `evaluate.ts`), and `crates/boa-ray-import/src/mtlx.rs` its node input defaults (`nodes.ts`).
Copyright (c) 2022-present Yi Shen. MIT License ([LICENSES/MuTracer-MIT.txt](LICENSES/MuTracer-MIT.txt)).
https://github.com/pissang/mutracer

Those follow MaterialX 1.39.4's standard library definitions and implementations
(https://github.com/AcademySoftwareFoundation/MaterialX/tree/v1.39.4/libraries/stdlib), Copyright Contributors to the
MaterialX Project, Apache License 2.0 ([LICENSES/MaterialX-Apache-2.0.txt](LICENSES/MaterialX-Apache-2.0.txt)). The
noise is adapted from `libraries/stdlib/genglsl/lib/mx_noise.glsl` and the HSV operators from `mx_hsv.glsl`, which
derive from Open Shading Language, Copyright (c) 2009-2010 Sony Pictures Imageworks Inc., et al., BSD 3-Clause
([LICENSES/MaterialX-OSL-BSD-3-Clause.txt](LICENSES/MaterialX-OSL-BSD-3-Clause.txt)). Changes: Rust, values of up
to four components, the shading point's geometry from boa-ray's renderer.

## Prague sky model

`crates/boa-ray-import/src/prague.rs` ports `PragueSkyModel.cpp` and `.h` (radiance and transmittance only, the solar
table's visible part, XYZ output). Copyright 2022 Charles University. Apache License 2.0
([LICENSES/PragueSkyModel-Apache-2.0.txt](LICENSES/PragueSkyModel-Apache-2.0.txt)).
https://github.com/PetrVevoda/pragueskymodel. Its dataset (Zenodo record 19140728, Apache-2.0 as the record states, checked 2026-11-21) is not in the repo.

## VRayMtl reference shaders

`crates/boa-ray-shade/src/microfacet.rs` (the GTR shadowing, its anisotropy, the conductor Fresnel `getOleNK2`),
`sheen.rs` (the sheen BRDF, and its directional-albedo table copied as published, `sheenAlbedoLUT`),
`thin_film.rs` (`getFresnelAiry`) and `material.rs` (how the layers dim one another, `initVRayMtlContext`, and the
Phong and refraction glossiness), and their GPU counterparts in `crates/boa-ray-gpu/src/kernel.wgsl`, port parts of
Chaos's GLSL reference for VRayMtl. Copyright (c) 2020 Chaos Group. MIT License
([LICENSES/vraymtl_glsl-MIT.txt](LICENSES/vraymtl_glsl-MIT.txt)). https://github.com/ChaosGroup/vraymtl_glsl. Changes:
Rust and WGSL, boa-ray's sampling and shading frame.

## Open Image Denoise

`packages/wasm/src/denoise.ts` follows OIDN 2.x's RT filter around the network (`core/unet_filter.cpp` and
`devices/gpu/gpu_{autoexposure,input_process,output_process}.h`: autoexposure, the PU transfer function, padding),
and `packages/wasm/src/oidn-network.ts` builds OIDN's U-Net (`training/model.py`) as an ONNX model from OIDN's
`.tza` weights. Copyright 2018 Intel Corporation. Apache License 2.0
([LICENSES/OIDN-Apache-2.0.txt](LICENSES/OIDN-Apache-2.0.txt)). https://github.com/RenderKit/oidn and
https://github.com/RenderKit/oidn-weights. Changes: TypeScript, one tile. `crates/boa-ray-denoise` links nothing of OIDN:
it loads an installed OIDN library at run time.

The trained weights (https://github.com/RenderKit/oidn-weights, Apache License 2.0) are not in the repo:
`packages/wasm`'s build (`build-denoiser.ts`) downloads them and writes them, as `.tza` and converted to `.onnx`, into
`packages/wasm/src/wasm/` with their licence beside them (`OIDN-WEIGHTS-LICENSE.txt`). They are included wherever that
build output ships, as are the Rust crates compiled into the WebAssembly, listed with their licences in
`THIRD-PARTY-LICENSES.txt` there (`build-licences.ts`).

## Tray Racing and GPU-Raytracer

The CWBVH traversal in `crates/boa-ray-gpu/src/kernel.wgsl` follows Tray Racing's
(https://github.com/DGriffin91/tray_racing), MIT or Apache License 2.0 at the user's choice; boa-ray takes it under MIT
([LICENSES/tray_racing-MIT.txt](LICENSES/tray_racing-MIT.txt)). Tray Racing's traversal is itself after Jan van
Bergen's GPU-Raytracer (https://github.com/jan-van-bergen/GPU-Raytracer), Copyright (c) 2021-2022 Jan van Bergen, MIT
License ([LICENSES/GPU-Raytracer-MIT.txt](LICENSES/GPU-Raytracer-MIT.txt)). Changes: WGSL, boa-ray's node layout and
buffers.

## pbrt-v4

`crates/boa-ray-cpu/src/sampler.rs` (the padded, Owen-scrambled Sobol sampler and its hashes) and
`crates/boa-ray-cpu/src/spherical.rs` (sampling a rectangle light by solid angle, and when to fall back to area
sampling) follow pbrt-v4's `PaddedSobolSampler` and `SampleSphericalRectangle`
(https://github.com/mmp/pbrt-v4). Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob and Greg Humphreys. Apache License
2.0 ([LICENSES/pbrt-v4-Apache-2.0.txt](LICENSES/pbrt-v4-Apache-2.0.txt)). Changes: Rust, boa-ray's dimensions and
pixel hashing.

None of the Apache-2.0 projects above ships a NOTICE file (checked 2026-12-14), so there is none to pass on.
