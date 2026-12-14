// Builds the browser denoiser's weights: Intel Open Image Denoise's trained networks as OIDN's own
// .tza archives, which oidn-webgpu runs on WebGPU, and as ONNX models (src/oidn-network.ts), which ONNX
// Runtime Web runs without WebGPU (or when handed the .onnx directly). Writes
// src/wasm/oidn-<weights>.{tza,onnx} (generated, not in git), and the weights' licence beside them
// (OIDN-WEIGHTS-LICENSE.txt, Apache-2.0): the weights ship wherever src/wasm does.
//
//   node build-denoiser.ts
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { onnxFromTza } from "./src/oidn-network.ts";

// The weights repository at the commit OIDN 2.x uses
const weightsCommit = "28883d1769d5930e13cf7f1676dd852bd81ed9e7";
// HDR colour with clean albedo and normal (boa-ray's are noise-free first-hit features): what
// boa-ray-denoise asks native OIDN for. "_large" is OIDN's "high" quality; the base model is 4× cheaper.
const models = ["rt_hdr_calb_cnrm", "rt_hdr_calb_cnrm_large"];

const cache = join(import.meta.dirname, "node_modules", ".cache", "oidn-weights", weightsCommit);
const out = join(import.meta.dirname, "src", "wasm");
mkdirSync(cache, { recursive: true });
mkdirSync(out, { recursive: true });

for (const model of models) {
  const tza = join(cache, `${model}.tza`);
  if (!existsSync(tza)) {
    const url = `https://media.githubusercontent.com/media/RenderKit/oidn-weights/${weightsCommit}/${model}.tza`;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    writeFileSync(tza, new Uint8Array(await response.arrayBuffer()));
  }
  const name = join(out, `oidn-${model.replace(/_/g, "-")}`);
  copyFileSync(tza, `${name}.tza`);
  writeFileSync(`${name}.onnx`, onnxFromTza(readFileSync(tza)));
  console.log(`${name}.tza, .onnx`);
}

// The weights' licence, from the same commit, to go wherever the weights go
const licence = join(cache, "LICENSE.txt");
if (!existsSync(licence)) {
  const url = `https://raw.githubusercontent.com/RenderKit/oidn-weights/${weightsCommit}/LICENSE.txt`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  writeFileSync(licence, await response.text());
}
copyFileSync(licence, join(out, "OIDN-WEIGHTS-LICENSE.txt"));
console.log(join(out, "OIDN-WEIGHTS-LICENSE.txt"));
