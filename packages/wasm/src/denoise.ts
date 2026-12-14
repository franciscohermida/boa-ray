/// <reference types="@webgpu/types" />
// Open Image Denoise in the browser: OIDN's own trained network, run so the result matches native OIDN
// (boa-ray-denoise) on the same input. Two routes:
//
// - oidn-webgpu, on WebGPU: the network in its own WGSL kernels, fp16 where the GPU has shader-f16,
//   reading OIDN's .tza weights. It is the default: 3-80× faster than ONNX Runtime at 1080p and
//   steadier.
// - ONNX Runtime Web: the same network as ONNX (oidn-network.ts), on wasm for machines without
//   WebGPU, or on its WebGPU backend when asked for.
//
// Around the network, both follow OIDN 2.x's RT filter for HDR colour with clean albedo and normal
// (core/unet_filter.cpp and devices/gpu/gpu_{autoexposure,input_process,output_process}.h):
// autoexposure over the whole frame, the PU transfer function, zero padding to a multiple of 16, the
// network, then the inverse. One tile: OIDN tiles only images too large for the device's memory, and
// oidn-webgpu's tiles leave seams.
import type * as Ort from "onnxruntime-web";

import { isTza, onnxFromTza } from "./oidn-network";

export type Denoiser = {
  /** What runs the network: "oidn-webgpu", or ONNX Runtime's "webgpu" or "wasm" */
  backend: string;
  /** Denoises a linear RGB image (3 floats per pixel, top row first). The guides are required: a BoaRayRenderer's frames carry them unless its `guides` is off. */
  run(width: number, height: number, color: Float32Array, albedo: Float32Array, normal: Float32Array): Promise<Float32Array>;
  /** Releases the network and its GPU memory */
  dispose(): void;
};

/** The oidn-webgpu route, as a backend name for `createDenoiser` */
export const OIDN_WEB = "oidn-webgpu";

// PU transfer function (OIDN core/color.h): perceptually uniform encoding of HDR values
const PU = { a: 1.41283765e3, b: 1.64593172, c: 4.31384981e-1, d: -2.94139609e-3, e: 1.92653254e-1, f: 6.26026094e-3, g: 9.98620152e-1, y0: 1.5794576e-6, y1: 3.22087631e-2, x0: 2.23151711e-3, x1: 3.70974749e-1 };
const puForward = (y: number) => (y <= PU.y0 ? PU.a * y : y <= PU.y1 ? PU.b * y ** PU.c + PU.d : PU.e * Math.log(y + PU.f) + PU.g);
const puInverse = (x: number) => (x <= PU.x0 ? x / PU.a : x <= PU.x1 ? ((x - PU.d) / PU.b) ** (1 / PU.c) : Math.exp((x - PU.g) / PU.e) - PU.f);
// Encoded values are normalised so the largest half float (65504) encodes to 1
const puNorm = 1 / puForward(65504);

const finite = (v: number) => (Number.isFinite(v) ? v : 0);
const luminance = (r: number, g: number, b: number) => 0.212671 * r + 0.71516 * g + 0.072169 * b;
// OIDN's guide encoding: albedo in 0..1, normals from -1..1 to 0..1
const encodeAlbedo = (v: number) => Math.min(Math.max(finite(v), 0), 1);
const encodeNormal = (v: number) => Math.min(Math.max(finite(v), -1), 1) * 0.5 + 0.5;

/** OIDN's autoexposure: 0.18 over the geometric mean luminance of the image's ~16×16 pixel bins. */
export function autoexposure(width: number, height: number, color: Float32Array): number {
  const binsH = Math.ceil(height / 16);
  const binsW = Math.ceil(width / 16);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < binsH; i++) {
    const [h0, h1] = [Math.floor((i * height) / binsH), Math.floor(((i + 1) * height) / binsH)];
    for (let j = 0; j < binsW; j++) {
      const [w0, w1] = [Math.floor((j * width) / binsW), Math.floor(((j + 1) * width) / binsW)];
      let L = 0;
      for (let y = h0; y < h1; y++)
        for (let x = w0; x < w1; x++) {
          const k = 3 * (y * width + x);
          L += luminance(Math.max(finite(color[k]!), 0), Math.max(finite(color[k + 1]!), 0), Math.max(finite(color[k + 2]!), 0));
        }
      L /= (h1 - h0) * (w1 - w0);
      if (L > 1e-8) {
        sum += Math.log2(L);
        count++;
      }
    }
  }
  return count > 0 ? 0.18 / 2 ** (sum / count) : 1;
}

/**
 * ONNX Runtime's WebGPU backend, kept in the model's own channel order. By default it rewrites the
 * network to channels-last (NHWC), and in onnxruntime-web 1.30 that rewrite breaks this U-Net: the
 * large network came out nearly black, the small one 15 sRGB steps off (denoise-check.html). Channels
 * first it matches wasm exactly.
 */
export const WEBGPU = { name: "webgpu", preferredLayout: "NCHW" } as Ort.InferenceSession.ExecutionProviderConfig;

/**
 * Loads the network and returns a denoiser, trying `backends` in order. `model` is the weights: OIDN's
 * .tza archive (`@boxofapps/ray-wasm/models/oidn-rt-hdr-calb-cnrm.tza`, or `-large` for OIDN's high quality),
 * which every route reads, or an .onnx model, which only ONNX Runtime reads. By default a .tza runs on
 * oidn-webgpu and falls back to ONNX Runtime's wasm; an .onnx tries ONNX Runtime's WebGPU, then wasm.
 * `ort` (onnxruntime-web, or its /webgpu build for [`WEBGPU`]) is needed only for those backends, so
 * pass null to rely on oidn-webgpu alone.
 */
export async function createDenoiser(
  ort: typeof Ort | null,
  model: Uint8Array,
  backends: (string | Ort.InferenceSession.ExecutionProviderConfig)[] = isTza(model) ? [OIDN_WEB, "wasm"] : [WEBGPU, "wasm"],
  options: Ort.InferenceSession.SessionOptions = {},
): Promise<Denoiser> {
  const failures: string[] = [];
  let onnx: Uint8Array | undefined;
  for (const b of backends) {
    const name = typeof b === "string" ? b : b.name;
    try {
      if (name === OIDN_WEB) {
        if (!isTza(model)) throw new Error("needs the .tza weights");
        return await oidnWeb(model);
      }
      if (!ort) throw new Error("needs onnxruntime-web");
      onnx ??= isTza(model) ? onnxFromTza(model) : model;
      return await onnxRuntime(ort, onnx, b, name, options);
    } catch (err) {
      failures.push(`${name}: ${String(err)}`);
    }
  }
  throw new Error(`no backend could load the denoiser (${failures.join("; ")})`);
}

/** Runs one call at a time: a denoiser's buffers are shared between its calls. */
function serial(run: Denoiser["run"]): Denoiser["run"] {
  let last: Promise<unknown> = Promise.resolve();
  return (...args) => {
    const [width, height, , albedo, normal] = args;
    if (albedo.length !== 3 * width * height || normal.length !== 3 * width * height) {
      return Promise.reject(new Error("the denoiser needs albedo and normal guides: the frame has none (BoaRayRenderer's guides is off)"));
    }
    const next = last.then(() => run(...args));
    last = next.catch(() => {});
    return next;
  };
}

async function onnxRuntime(
  ort: typeof Ort,
  model: Uint8Array,
  backend: string | Ort.InferenceSession.ExecutionProviderConfig,
  name: string,
  options: Ort.InferenceSession.SessionOptions,
): Promise<Denoiser> {
  const s = await ort.InferenceSession.create(model, { graphOptimizationLevel: "all", ...options, executionProviders: [backend] });
  return {
    backend: name,
    dispose: () => void s.release(),
    run: serial(async (width, height, color, albedo, normal) => {
      const H = Math.ceil(height / 16) * 16;
      const W = Math.ceil(width / 16) * 16;
      const plane = H * W;
      const input = new Float32Array(9 * plane); // NCHW, zero padding right and bottom
      const scale = autoexposure(width, height, color);
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++) {
          const k = 3 * (y * width + x);
          const p = y * W + x;
          for (let c = 0; c < 3; c++) {
            input[c * plane + p] = puForward(Math.max(finite(color[k + c]! * scale), 0)) * puNorm;
            input[(3 + c) * plane + p] = encodeAlbedo(albedo[k + c]!);
            input[(6 + c) * plane + p] = encodeNormal(normal[k + c]!);
          }
        }
      const feeds = { input: new ort.Tensor("float32", input, [1, 9, H, W]) };
      const result = await s.run(feeds);
      const output = result.output!;
      const data = (await output.getData()) as Float32Array;
      output.dispose();
      const out = new Float32Array(3 * width * height);
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++)
          for (let c = 0; c < 3; c++) {
            const v = Math.max(finite(data[c * plane + y * W + x]!), 0);
            out[3 * (y * width + x) + c] = puInverse(v / puNorm) / scale;
          }
      return out;
    }),
  };
}

/**
 * oidn-webgpu on its own WebGPU device. oidn-webgpu does the PU transfer on the GPU; boa-ray hands it the
 * frame already scaled by OIDN's whole-frame autoexposure and zero-padded to a multiple of 16, and
 * runs it as one tile. oidn-webgpu's own exposure (per tile), padding (repeated edge pixels) and tiling
 * (seams) each put its result up to 70 sRGB steps from native OIDN; this way it matches it within 3.5.
 * A device that can't hold the whole frame falls back to oidn-webgpu's tiles.
 */
async function oidnWeb(tza: Uint8Array): Promise<Denoiser> {
  if (typeof navigator === "undefined" || !navigator.gpu) throw new Error("no WebGPU");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  // One tile of a 1080p frame needs buffers well over WebGPU's default 128 MiB binding
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has("shader-f16") ? ["shader-f16"] : [],
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
  });
  const { initUNetFromBuffer } = await import("oidn-webgpu");
  let unet: Awaited<ReturnType<typeof initUNetFromBuffer>>;
  try {
    const weights = tza.buffer.slice(tza.byteOffset, tza.byteOffset + tza.byteLength) as ArrayBuffer;
    unet = await initUNetFromBuffer(weights, { device }, { aux: true, hdr: true, precision: "auto" });
  } catch (err) {
    device.destroy();
    throw err;
  }

  let frame: { W: number; H: number; buffers: GPUBuffer[]; readback: GPUBuffer } | undefined;
  let wholeImage = true;
  const free = () => {
    for (const b of [...(frame?.buffers ?? []), frame?.readback]) b?.destroy();
    frame = undefined;
  };
  const execute = (W: number, H: number) =>
    new Promise<GPUBuffer>((resolve, reject) => {
      const [color, albedo, normal] = frame!.buffers.map((data) => ({ data, width: W, height: H }));
      unet.tileExecute({ color: color!, albedo, normal, wholeImage, done: (o) => resolve(o.data), error: reject });
    });

  return {
    backend: OIDN_WEB,
    dispose: () => {
      free();
      unet.dispose();
      device.destroy();
    },
    run: serial(async (width, height, color, albedo, normal) => {
      const [W, H] = [Math.ceil(width / 16) * 16, Math.ceil(height / 16) * 16];
      const bytes = 16 * W * H;
      if (frame?.W !== W || frame.H !== H) {
        free();
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
        frame = {
          W,
          H,
          buffers: [0, 1, 2].map(() => device.createBuffer({ size: bytes, usage })),
          readback: device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
        };
      }
      // RGBA float rows of W pixels, zeros right and bottom
      const scale = autoexposure(width, height, color);
      const planes = [new Float32Array(4 * W * H), new Float32Array(4 * W * H), new Float32Array(4 * W * H)] as const;
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++) {
          const k = 3 * (y * width + x);
          const p = 4 * (y * W + x);
          for (let c = 0; c < 3; c++) {
            planes[0][p + c] = Math.max(finite(color[k + c]!), 0) * scale;
            planes[1][p + c] = encodeAlbedo(albedo[k + c]!);
            planes[2][p + c] = encodeNormal(normal[k + c]!);
          }
          planes[0][p + 3] = planes[1][p + 3] = planes[2][p + 3] = 1;
        }
      planes.forEach((plane, i) => device.queue.writeBuffer(frame!.buffers[i]!, 0, plane));
      let output: GPUBuffer;
      try {
        output = await execute(W, H);
      } catch (err) {
        if (!wholeImage) throw err;
        wholeImage = false;
        output = await execute(W, H);
      }
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(output, 0, frame.readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await frame.readback.mapAsync(GPUMapMode.READ);
      const px = new Float32Array(frame.readback.getMappedRange().slice(0));
      frame.readback.unmap();
      const out = new Float32Array(3 * width * height);
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++)
          for (let c = 0; c < 3; c++) out[3 * (y * width + x) + c] = Math.max(finite(px[4 * (y * W + x) + c]!), 0) / scale;
      return out;
    }),
  };
}
