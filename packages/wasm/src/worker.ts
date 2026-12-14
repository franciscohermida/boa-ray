// One boa-ray renderer in a Web Worker, driven by BoaRayRenderer (./renderer.ts). Messages are handled in
// the order they arrive, so an edit sent between two bands applies to every band after it; each band
// names the image it belongs to, and the page drops bands of an image it has moved past.
import init, { Renderer } from "./wasm/boa_ray_wasm.js";

/** The bitmaps a scene names: `names[i]` is a file name, `sizes[i]` its length, `blob` all of them. */
export type Files = { names: string[]; sizes: number[]; blob: Uint8Array };

export type ToWorker =
  | ({ type: "load"; id: number; scene: string } & Files)
  | ({ type: "update"; id: number; scene: string } & Files)
  | { type: "camera"; id: number; transform: number[]; fov: number; shift: [number, number] }
  | { type: "resolution"; id: number; width: number; height: number }
  | { type: "cachePart"; id: number; part: number; parts: number }
  | { type: "cacheSet"; id: number; sizes: number[]; blob: Uint8Array }
  | { type: "rows"; image: number; y0: number; y1: number; seed: number; samples: number; maxDepth: number };

export type FromWorker =
  | { type: "done"; id: number; width: number; height: number; warnings: string; kernel: number[]; rebuilt: boolean }
  | { type: "rows"; image: number; y0: number; y1: number; data: Float32Array }
  /** One part of the light cache, or null when the scene asks for none */
  | { type: "cachePart"; id: number; data: Uint8Array | null }
  /** `image` when a band failed */
  | { type: "error"; id: number | null; image?: number; message: string };

let renderer: Renderer | null = null;
let ready: Promise<unknown> | null = null;
const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

function done(id: number, rebuilt: boolean) {
  const r = renderer!;
  post({ type: "done", id, width: r.width(), height: r.height(), warnings: r.warnings(), kernel: [...r.filter_kernel()], rebuilt });
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const m = e.data;
  const id = "id" in m ? m.id : null;
  try {
    ready ??= init();
    await ready;
    if (m.type === "load") {
      renderer?.free();
      renderer = new Renderer(m.scene, m.names, new Uint32Array(m.sizes), m.blob);
      done(m.id, true);
      return;
    }
    if (!renderer) throw new Error("no scene loaded");
    if (m.type === "update") {
      done(m.id, renderer.update(m.scene, m.names, new Uint32Array(m.sizes), m.blob));
    } else if (m.type === "camera") {
      renderer.set_camera(new Float32Array(m.transform), m.fov, m.shift[0], m.shift[1]);
      done(m.id, false);
    } else if (m.type === "resolution") {
      renderer.set_resolution(m.width, m.height);
      done(m.id, false);
    } else if (m.type === "cachePart") {
      const data = renderer.light_cache_part(m.part, m.parts) ?? null;
      post({ type: "cachePart", id: m.id, data }, data ? [data.buffer] : []);
    } else if (m.type === "cacheSet") {
      renderer.set_light_cache(new Uint32Array(m.sizes), m.blob);
      done(m.id, false);
    } else {
      const data = renderer.render_rows(m.y0, m.y1, m.samples, m.seed, m.maxDepth);
      post({ type: "rows", image: m.image, y0: m.y0, y1: m.y1, data }, [data.buffer]);
    }
  } catch (err) {
    post({ type: "error", id, ...("image" in m ? { image: m.image } : {}), message: String(err) });
  }
};
