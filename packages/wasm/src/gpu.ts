// boa-ray on the page's GPU (WebGPU): the bindings loaded on the page itself (the GPU renderer needs no
// workers), and whether a scene is one the GPU kernel renders. BoaRayRenderer uses it when it can.
import init, { GpuRenderer } from "./wasm/boa_ray_wasm.js";

let ready: Promise<unknown> | null = null;

/** Whether the page has WebGPU at all. */
export function hasWebGpu(): boolean {
  return typeof navigator !== "undefined" && "gpu" in navigator && !!(navigator as { gpu?: unknown }).gpu;
}

export type Packed = { names: string[]; sizes: number[]; blob: Uint8Array };

/**
 * A GPU renderer for the scene, or why there isn't one: no WebGPU, something in the scene the GPU kernel
 * doesn't do yet (one item a line), or the GPU refused.
 */
export async function gpuRendererFor(
  vrscene: string,
  packed: Packed,
  maxDepth: number,
): Promise<{ renderer: GpuRenderer } | { reason: string; details: string }> {
  if (!hasWebGpu()) return { reason: "no WebGPU on this page", details: "" };
  ready ??= init();
  await ready;
  const sizes = Uint32Array.from(packed.sizes);
  // create checks what the scene lacks itself, and says so: the scene is translated once
  try {
    return { renderer: await GpuRenderer.create(vrscene, packed.names, sizes, packed.blob.slice(), maxDepth) };
  } catch (e) {
    // The causes on the first line (one each, with how many have it), which materials, objects and lights after it
    const [reason = "", ...details] = (e instanceof Error ? e.message : String(e)).split("\n");
    return { reason, details: details.join("\n") };
  }
}

export type { GpuRenderer };
