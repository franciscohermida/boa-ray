// boa-ray as a progressive, interactive renderer for a page: a pool of Web Workers (./worker.ts) each
// rendering bands of rows, one sample per pixel per pass, summed here into an image that refines pass
// by pass, as V-Ray's progressive sampler and IPR do. Edits (camera, resolution, the whole scene)
// start a new image; with `coarse` the first pass after an edit is rendered smaller, so a moving view
// stays responsive.
//
// The scene's light cache (V-Ray's, when the scene asks for one) is built after the coarse pass of a
// loaded or edited scene: each worker builds one part, and every worker gets all of them. With 7
// workers the Cornell box's takes about 110 ms where one worker took 760. A camera move or a new
// resolution keeps it; its cells are fixed in the world.
//
// Where the page has WebGPU and the scene is one the GPU kernel renders (crates/boa-ray-gpu), the same
// renderer runs on the GPU instead: no workers, one pass at a time in growing batches, read back as the
// frame. An anodised recorder scene at 1080p: 128 passes in about 2 s on an RTX 4070 Ti SUPER natively, where
// the workers took 8 minutes. `backend` says which it took, `gpuReason` why not the GPU.
import { gpuRendererFor, type GpuRenderer } from "./gpu";
import type { FromWorker, ToWorker } from "./worker";

/** A bitmap or mesh the scene names, found by its file name whatever the path in the scene says. */
export type BoaRayFile = { name: string; bytes: Uint8Array };

export type BoaRayOptions = {
  /** Web Workers to render with (default: the cores less one, at most 16). */
  workers?: number;
  /** Bounces per path (default 8). */
  maxDepth?: number;
  /** Passes (samples per pixel) before the image is final; Infinity renders until edited or stopped. */
  passes?: number;
  /** The first pass after an edit at 1/coarse of the size (default 4; 1 renders full size at once). */
  coarse?: number;
  /** Rows per job (default 8). */
  band?: number;
  /**
   * Whether frames carry the denoiser's guides, `albedo` and `normal` (default true). Without them a
   * frame costs less to build; turn them on with `renderer.guides` when the denoiser is.
   */
  guides?: boolean;
  /**
   * Render on the GPU (WebGPU) when the page has it and the GPU kernel renders the scene ("auto", the
   * default), always (true: create fails otherwise, saying why) or never (false).
   */
  gpu?: boolean | "auto";
};

/**
 * The image so far, linear and with the scene's pixel filter applied: `color` RGB (3 floats per pixel,
 * top row first), `alpha` straight; `albedo` and `normal` are the denoiser's guides (unfiltered), so
 * `denoiser.run(width, height, color, albedo, normal)` takes a frame as it is. A coarse frame is
 * smaller than the scene's resolution: draw it scaled up.
 */
export type BoaRayFrame = {
  width: number;
  height: number;
  /** Samples per pixel in the least refined row. */
  passes: number;
  coarse: boolean;
  /** The last frame of this image: `passes` reached the target. */
  final: boolean;
  color: Float32Array;
  alpha: Float32Array;
  /** Empty when the renderer's `guides` are off. */
  albedo: Float32Array;
  normal: Float32Array;
};

export type BoaRayScene = { width: number; height: number; warnings: string };

type Done = Extract<FromWorker, { type: "done" }>;

// Floats per pixel from a worker (boa_ray_cpu::ROW_STRIDE): RGBA, albedo, normal, then the alpha's parts
const STRIDE = 17;

function pack(files: BoaRayFile[]) {
  const sizes = files.map((f) => f.bytes.byteLength);
  const total = sizes.reduce((a, b) => a + b, 0);
  // On a cross-origin isolated page the workers read one copy; otherwise each is sent its own
  const shared = globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined";
  const blob = new Uint8Array(shared ? new SharedArrayBuffer(total) : new ArrayBuffer(total));
  let at = 0;
  for (const f of files) {
    blob.set(f.bytes, at);
    at += f.bytes.byteLength;
  }
  return { names: files.map((f) => f.name), sizes, blob };
}

/**
 * A pixel's alpha over its passes, as boa_ray_cpu::alpha_from_parts: a shadow catcher's shadow divides its
 * terms summed over all passes, once. Averaging each one-sample pass's own shadow biased it dark.
 */
function alphaOf(sum: Float32Array, j: number, passes: number) {
  const at = (k: number) => sum[j + k]!;
  const [lit, total, bounced, brightness, hits] = [at(12), at(13), at(14), at(15), at(16)];
  const shadow = hits > 0 && total > 0 ? (Math.min(Math.max(1 - (lit + bounced) / total, 0), 1) * brightness) / hits : 0;
  return (at(10) + at(11) * shadow) / passes;
}

/**
 * `kernel` along rows then columns over `channels` floats per pixel, holding the edge pixels
 * (boa_ray_cpu::PixelKernel::apply). `out` and `scratch` (each as long as `src`) are reused when given,
 * so a page that filters every frame allocates nothing.
 */
export function convolve(
  src: Float32Array,
  w: number,
  h: number,
  channels: number,
  kernel: number[],
  out = new Float32Array(src.length),
  scratch = new Float32Array(src.length),
): Float32Array {
  if (kernel.length <= 1) return src;
  const taps = kernel.length;
  const reach = (taps - 1) / 2;
  const weights = Float32Array.from(kernel);
  // Each tap's source along an axis, edges held: no clamping in the loops
  const sources = (n: number) => {
    const at = new Int32Array(n * taps);
    for (let i = 0; i < n; i++) for (let k = 0; k < taps; k++) at[i * taps + k] = Math.min(Math.max(i + k - reach, 0), n - 1);
    return at;
  };
  const xs = sources(w);
  const ys = sources(h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const to = channels * (row + x);
      for (let c = 0; c < channels; c++) {
        let v = 0;
        for (let k = 0; k < taps; k++) v += src[channels * (row + xs[x * taps + k]!) + c]! * weights[k]!;
        scratch[to + c] = v;
      }
    }
  }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const to = channels * (y * w + x);
      for (let c = 0; c < channels; c++) {
        let v = 0;
        for (let k = 0; k < taps; k++) v += scratch[channels * (ys[y * taps + k]! * w + x) + c]! * weights[k]!;
        out[to + c] = v;
      }
    }
  return out;
}

export class BoaRayRenderer {
  readonly scene: BoaRayScene;
  private readonly workers: Worker[];
  private readonly options: Required<BoaRayOptions>;
  private kernel: number[];
  private listeners = new Set<(frame: BoaRayFrame) => void>();
  private nextId = 0;
  // Edits sent to every worker, by id: how many have yet to answer, and the last answer
  private pending = new Map<number, { left: number; rebuilt: boolean; last: Done | null; resolve: (d: { rebuilt: boolean; last: Done | null }) => void; reject: (e: Error) => void }>();
  // The image being rendered: its number (bands of older ones are dropped), size and sums
  private image = 0;
  private size = { width: 0, height: 0, coarse: false };
  private sum = new Float32Array(0);
  private rowPasses = new Uint32Array(0);
  // The finished coarse pass (unfiltered RGBA, albedo, normal): it stands in for the rows the first
  // full-size pass hasn't reached, which would otherwise show black on every edit
  private coarseImage: { width: number; height: number; rgba: Float32Array; albedo: Float32Array; normal: Float32Array } | null = null;
  private nextJob = 0;
  private jobsTotal = 0;
  private busy = 0;
  private disposed = false;
  private dirty = false;
  private frameRequest = 0;
  // When the next frame may be built: building and drawing one is main-thread time, so frames come
  // no more often than four times its cost (at 800×600 the page kept 57 fps where it fell to 6.5)
  private nextEmit = 0;
  // The unfiltered image and the filter's buffers, kept between frames
  private rgba = new Float32Array(0);
  private filtered = new Float32Array(0);
  private filterScratch = new Float32Array(0);
  /** Whether frames carry `albedo` and `normal`, the denoiser's guides (see `BoaRayOptions.guides`). */
  guides: boolean;
  private edits: Promise<unknown> = Promise.resolve();
  private stopped = false;
  // The scene's version, raised by each scene edit, and the version the light cache was built for:
  // parts built for an older version are dropped
  private version = 0;
  private cached = -1;
  private parts = new Map<number, (data: Uint8Array | null) => void>();
  /** Where it renders: on the page's GPU, or in Web Workers on the CPU. */
  backend: "gpu" | "cpu" = "cpu";
  /** Why it isn't on the GPU, when it isn't: no WebGPU, or what the scene uses that the GPU kernel lacks, one entry per
   * cause with how many materials, objects or lights have it ("a MaterialX texture (47 materials)"). */
  gpuReason = "";
  /** Which materials, objects and lights have each cause in `gpuReason`, one a line: for debugging. */
  gpuDetails = "";
  // The GPU path: the renderer, every file the scene was given (an edit sends only new ones, the GPU
  // renderer is made again from all of them), the current run, and the read in flight (edits wait for it:
  // the renderer is busy while a read is)
  private gpu: GpuRenderer | null = null;
  private gpuFiles = new Map<string, BoaRayFile>();
  private gpuRun = 0;
  private gpuIdle: Promise<unknown> = Promise.resolve();
  private gpuGuides: { albedo: Float32Array; normal: Float32Array } | null = null;

  private constructor(workers: Worker[], options: Required<BoaRayOptions>, scene: BoaRayScene, kernel: number[]) {
    this.workers = workers;
    this.options = options;
    this.scene = scene;
    this.kernel = kernel;
    this.guides = options.guides;
  }

  /** Loads `vrscene` with the bitmaps it names into every worker and starts rendering. */
  static async create(vrscene: string, files: BoaRayFile[] = [], options: BoaRayOptions = {}): Promise<BoaRayRenderer> {
    const cores = Math.max(1, (globalThis.navigator?.hardwareConcurrency || 4) - 1);
    const o: Required<BoaRayOptions> = { workers: Math.min(cores, 16), maxDepth: 8, passes: Infinity, coarse: 4, band: 8, guides: true, gpu: "auto", ...options };
    let gpuReason = "not asked for";
    let gpuDetails = "";
    if (o.gpu !== false) {
      const found = await gpuRendererFor(vrscene, pack(files), o.maxDepth);
      if ("renderer" in found) {
        const g = found.renderer;
        const r = new BoaRayRenderer([], o, { width: g.width(), height: g.height(), warnings: g.warnings() }, [1]);
        r.gpu = g;
        r.backend = "gpu";
        for (const file of files) r.gpuFiles.set(file.name.toLowerCase(), file);
        void r.runGpu();
        return r;
      }
      if (o.gpu === true) throw new Error(`boa-ray can't render this scene on the GPU: ${found.reason}`);
      gpuReason = found.reason;
      gpuDetails = found.details;
    }
    // Each worker gets its own copy of the scene's text and bitmaps: past about 3 GB in all the page's
    // thread stops answering, with no error (a 203 MB scene ran with 15 workers and froze with 16).
    const size = vrscene.length + files.reduce((sum, f) => sum + f.bytes.byteLength, 0);
    const affordable = Math.max(1, Math.floor(2.5e9 / Math.max(size, 1)));
    const workers = Array.from({ length: Math.max(1, Math.min(o.workers, affordable)) }, () => new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }));
    const packed = pack(files);
    // The first worker's answer says the scene's size and filter; all of them load the same scene
    const loaded = await Promise.all(
      workers.map(
        (w) =>
          new Promise<Extract<FromWorker, { type: "done" }>>((resolve, reject) => {
            w.onmessage = (e: MessageEvent<FromWorker>) => (e.data.type === "done" ? resolve(e.data) : e.data.type === "error" && reject(new Error(e.data.message)));
            w.onerror = (e) => reject(new Error(`boa-ray worker: ${e.message}`));
            w.postMessage({ type: "load", id: 0, scene: vrscene, ...packed } satisfies ToWorker);
          }),
      ),
    ).catch((e: unknown) => {
      for (const w of workers) w.terminate();
      throw e;
    });
    const first = loaded[0]!;
    const r = new BoaRayRenderer(workers, o, { width: first.width, height: first.height, warnings: first.warnings }, first.kernel);
    r.gpuReason = gpuReason;
    r.gpuDetails = gpuDetails;
    for (const w of workers) {
      w.onmessage = (e: MessageEvent<FromWorker>) => r.onMessage(w, e.data);
      w.onerror = (e) => console.error(`boa-ray worker: ${e.message}`);
    }
    r.restart();
    return r;
  }

  /** Calls `listener` with each new frame; returns a function that removes it. */
  onFrame(listener: (frame: BoaRayFrame) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Replaces the scene with an edited `vrscene`; send only bitmaps that are new or changed. Resolves to whether the geometry was rebuilt. */
  update(vrscene: string, files: BoaRayFile[] = []): Promise<boolean> {
    if (this.gpu) return this.updateGpu(vrscene, files);
    const packed = pack(files);
    return this.edit((id) => ({ type: "update", id, scene: vrscene, ...packed }), (m) => {
      // Raised here, once the workers have the edit: raised when it was queued, an edit still building
      // its cache from the old scene would have filed it under the new version
      this.version++;
      Object.assign(this.scene, { width: m.width, height: m.height, warnings: m.warnings });
      this.kernel = m.kernel;
    });
  }

  /**
   * Moves the camera. `transform` is its placement in the scene's axes as a .vrscene writes it (X, Y, Z
   * axes then position, 12 numbers; it looks down −Z with +Y up), `fov` the horizontal field of view in
   * radians, `shift` the frame's shift in fractions of its width and height, positive right and up
   * (three's `setViewOffset(1, 1, x, -y, 1, 1)`, which `cameraOf` reads; 3ds Max's Lens Shift is the
   * opposite sign, and its vertical value is in frame widths).
   */
  setCamera(transform: ArrayLike<number>, fov: number, shift: [number, number] = [0, 0]): Promise<boolean> {
    const t = Array.from(transform);
    if (this.gpu) return this.editGpu((g) => g.set_camera(Float32Array.from(t), fov, shift[0], shift[1]));
    return this.edit((id) => ({ type: "camera", id, transform: t, fov, shift }));
  }

  /** Renders at another size (keep the aspect ratio: the horizontal field of view stays). */
  setResolution(width: number, height: number): Promise<boolean> {
    if (this.gpu)
      return this.editGpu((g) => {
        g.set_resolution(width, height);
        Object.assign(this.scene, { width, height });
      });
    return this.edit((id) => ({ type: "resolution", id, width, height }), () => Object.assign(this.scene, { width, height }));
  }

  /** Stops rendering; the last frame stays the last. An edit starts it again. */
  stop() {
    this.stopped = true;
    this.image++;
    this.gpuRun++;
  }

  dispose() {
    this.stop();
    this.disposed = true;
    cancelAnimationFrame(this.frameRequest);
    for (const w of this.workers) w.terminate();
    const g = this.gpu;
    this.gpu = null;
    // Freed once a read in flight is done with it
    if (g) void this.gpuIdle.then(() => g.free());
    this.listeners.clear();
    // Nothing answers now: what was waiting ends
    for (const p of this.pending.values()) p.resolve({ rebuilt: false, last: null });
    this.pending.clear();
    for (const resolve of this.parts.values()) resolve(null);
    this.parts.clear();
  }

  /** A GPU edit: once the renderer is idle, `change` it and start a new image. */
  private editGpu(change: (g: GpuRenderer) => void): Promise<boolean> {
    this.gpuRun++;
    const run = this.edits.then(async () => {
      await this.gpuIdle;
      if (this.disposed || !this.gpu) return false;
      try {
        change(this.gpu);
      } finally {
        // A refused edit keeps the old view rendering, as the workers keep theirs
        this.gpuGuides = null;
        this.stopped = false;
        void this.runGpu();
      }
      return false;
    });
    this.edits = run.catch(() => undefined);
    return run;
  }

  /** An edited scene on the GPU: the renderer made again from it and every file it was given. */
  private updateGpu(vrscene: string, files: BoaRayFile[]): Promise<boolean> {
    this.gpuRun++;
    const run = this.edits.then(async () => {
      await this.gpuIdle;
      if (this.disposed || !this.gpu) return false;
      const all = new Map(this.gpuFiles);
      for (const file of files) all.set(file.name.toLowerCase(), file);
      const found = await gpuRendererFor(vrscene, pack([...all.values()]), this.options.maxDepth);
      if (!("renderer" in found)) {
        // The edit uses what the GPU kernel lacks: the old scene stays, as the workers keep theirs on a refused edit
        void this.runGpu();
        throw new Error(`boa-ray can't render the edited scene on the GPU: ${found.reason}`);
      }
      if (this.disposed) {
        found.renderer.free();
        return false;
      }
      this.gpu?.free();
      this.gpu = found.renderer;
      this.gpuFiles = all;
      Object.assign(this.scene, { width: found.renderer.width(), height: found.renderer.height(), warnings: found.renderer.warnings() });
      this.gpuGuides = null;
      this.stopped = false;
      void this.runGpu();
      return true;
    });
    this.edits = run.catch(() => undefined);
    return run;
  }

  /**
   * Renders on the GPU until the passes are done, an edit starts another image, or it stops: batches of
   * passes, each read back as a frame, a batch twice as many passes while one takes under 150 ms (reading a
   * 1080p frame back moves 33 MB, so frames come a few times a second at most). The guides come with the last frame, and
   * once a second before it, since reading them moves three times the colour's bytes.
   */
  private async runGpu() {
    const run = ++this.gpuRun;
    const g = this.gpu;
    if (!g) return;
    let batch = 1;
    let guidesAt = 0;
    const target = this.options.passes;
    while (run === this.gpuRun && !this.disposed && !this.stopped) {
      const left = target - g.passes();
      if (left <= 0) break;
      const n = Math.min(batch, left);
      const start = performance.now();
      g.render(n);
      const reading = g.read() as Promise<Float32Array>;
      this.gpuIdle = reading.catch(() => undefined);
      let rgba: Float32Array;
      try {
        rgba = await reading;
      } catch (e) {
        console.error(`boa-ray on the GPU: ${e instanceof Error ? e.message : String(e)}`);
        return;
      }
      if (run !== this.gpuRun || this.disposed) return;
      const took = performance.now() - start;
      if (took < 150) batch = Math.min(batch * 2, 256);
      else if (took > 400 && batch > 1) batch = Math.floor(batch / 2);
      const passes = g.passes();
      const final = passes >= target;
      if (this.guides && (final || performance.now() - guidesAt > 1000)) {
        const reading = g.read_guides() as Promise<Float32Array>;
        this.gpuIdle = reading.catch(() => undefined);
        const both = await reading.catch(() => null);
        if (run !== this.gpuRun || this.disposed) return;
        if (both) {
          const n3 = both.length / 2;
          this.gpuGuides = { albedo: both.slice(0, n3), normal: both.slice(n3) };
        }
        guidesAt = performance.now();
      }
      this.emitGpu(rgba, g.width(), g.height(), passes, final);
    }
  }

  private emitGpu(rgba: Float32Array, w: number, h: number, passes: number, final: boolean) {
    if (!this.listeners.size) return;
    const color = new Float32Array(3 * w * h);
    const alpha = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      color[3 * i] = rgba[4 * i]!;
      color[3 * i + 1] = rgba[4 * i + 1]!;
      color[3 * i + 2] = rgba[4 * i + 2]!;
      alpha[i] = rgba[4 * i + 3]!;
    }
    const guides = this.guides && this.gpuGuides && this.gpuGuides.albedo.length === 3 * w * h ? this.gpuGuides : null;
    const frame: BoaRayFrame = {
      width: w,
      height: h,
      passes,
      coarse: false,
      final,
      color,
      alpha,
      albedo: guides ? guides.albedo : new Float32Array(this.guides ? 3 * w * h : 0),
      normal: guides ? guides.normal : new Float32Array(this.guides ? 3 * w * h : 0),
    };
    for (const l of this.listeners) l(frame);
  }

  /** Sends one edit to every worker, in order after earlier edits, then starts a new image. */
  private edit(message: (id: number) => ToWorker, onDone?: (m: Done) => void): Promise<boolean> {
    this.image++; // bands still in flight belong to the old image
    const run = this.edits.then(async () => {
      if (this.disposed) return false;
      const { rebuilt, last } = await this.broadcast(message).catch(async (e: unknown) => {
        // The workers refused it and keep the scene they had: go on rendering that
        await this.restart();
        throw e;
      });
      if (this.disposed) return false;
      if (last) onDone?.(last);
      this.stopped = false;
      await this.restart();
      return rebuilt;
    });
    this.edits = run.catch(() => undefined);
    return run;
  }

  /** Sends a message to every worker; resolves when all have answered. */
  private broadcast(message: (id: number) => ToWorker): Promise<{ rebuilt: boolean; last: Done | null }> {
    const id = ++this.nextId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { left: this.workers.length, rebuilt: false, last: null, resolve, reject });
      for (const w of this.workers) w.postMessage(message(id));
    });
  }

  /** A new image: coarse first when asked, then the scene's own size. */
  private async restart() {
    if (this.stopped) return;
    const { width, height } = this.scene;
    const c = Math.max(1, Math.floor(this.options.coarse));
    if (c > 1 && width >= 2 * c) {
      const cw = Math.ceil(width / c);
      const ch = Math.max(1, Math.round((height * cw) / width));
      await this.broadcast((id) => ({ type: "resolution", id, width: cw, height: ch }));
      this.begin(cw, ch, true, 1);
    } else {
      await this.buildCache();
      if (this.disposed) return;
      this.begin(width, height, false, this.options.passes);
    }
  }

  /**
   * Builds the light cache across the workers, unless it is current: each worker builds one part, then
   * every worker reads all the parts. Parts of a scene edited meanwhile are dropped; the edit builds
   * its own.
   */
  private async buildCache() {
    const version = this.version;
    if (this.cached === version) return;
    const n = this.workers.length;
    const parts = await Promise.all(
      this.workers.map(
        (w, part) =>
          new Promise<Uint8Array | null>((resolve) => {
            const id = ++this.nextId;
            this.parts.set(id, resolve);
            w.postMessage({ type: "cachePart", id, part, parts: n } satisfies ToWorker);
          }),
      ),
    );
    if (version !== this.version) return;
    const built = parts.filter((p): p is Uint8Array => p !== null);
    if (built.length) {
      const sizes = built.map((p) => p.length);
      const blob = new Uint8Array(sizes.reduce((a, b) => a + b, 0));
      let at = 0;
      for (const p of built) blob.set(p, (at += p.length) - p.length);
      await this.broadcast((id) => ({ type: "cacheSet", id, sizes, blob }));
    }
    if (version === this.version) this.cached = version;
  }

  private begin(width: number, height: number, coarse: boolean, passes: number) {
    this.image++;
    if (coarse) this.coarseImage = null;
    this.size = { width, height, coarse };
    this.sum = new Float32Array(width * height * STRIDE);
    this.rowPasses = new Uint32Array(height);
    const bands = Math.ceil(height / this.options.band);
    this.jobsTotal = Number.isFinite(passes) ? bands * passes : Infinity;
    this.nextJob = 0;
    this.busy = 0;
    for (const w of this.workers) this.dispatch(w);
  }

  /** Gives a worker its next band: passes in order, each pass a sweep of bands over the image. */
  private dispatch(w: Worker) {
    if (this.stopped || this.nextJob >= this.jobsTotal) return;
    const { band, maxDepth } = this.options;
    const bands = Math.ceil(this.size.height / band);
    const pass = Math.floor(this.nextJob / bands);
    const y0 = (this.nextJob % bands) * band;
    this.nextJob++;
    this.busy++;
    w.postMessage({ type: "rows", image: this.image, y0, y1: Math.min(this.size.height, y0 + band), seed: pass + 1, samples: 1, maxDepth } satisfies ToWorker);
  }

  private onMessage(w: Worker, m: FromWorker) {
    if (m.type === "cachePart") {
      this.parts.get(m.id)?.(m.data);
      this.parts.delete(m.id);
      return;
    }
    if (m.type === "error" && m.id !== null && this.parts.has(m.id)) {
      // Rendering goes on with the other workers' parts, or without a cache: a worker out of memory
      // here isn't a reason to stop
      console.error(`boa-ray worker, building the light cache: ${m.message}`);
      this.parts.get(m.id)?.(null);
      this.parts.delete(m.id);
      return;
    }
    if (m.type === "done" || (m.type === "error" && m.id !== null)) {
      const p = this.pending.get(m.id!);
      if (!p) return;
      if (m.type === "error") {
        this.pending.delete(m.id!);
        p.reject(new Error(m.message));
        return;
      }
      p.last = m;
      p.rebuilt ||= m.rebuilt;
      if (--p.left === 0) {
        this.pending.delete(m.id);
        p.resolve({ rebuilt: p.rebuilt, last: p.last });
      }
      return;
    }
    if (m.type === "error") {
      console.error(`boa-ray worker: ${m.message}`);
      // A band that failed: that worker gets no more of this image (a wasm trap would fail them all),
      // and the others finish it
      if (m.image === this.image) {
        this.busy--;
        if (this.size.coarse && this.busy === 0 && this.nextJob >= this.jobsTotal) this.afterCoarse();
      }
      return;
    }
    if (m.image !== this.image) return; // a band of an image since replaced; the worker gets new work from the edit
    this.busy--;
    const rowLen = this.size.width * STRIDE;
    for (let y = m.y0; y < m.y1; y++) {
      const off = y * rowLen;
      const src = (y - m.y0) * rowLen;
      for (let i = 0; i < rowLen; i++) this.sum[off + i] = this.sum[off + i]! + m.data[src + i]!;
      this.rowPasses[y]!++;
    }
    this.schedule();
    const finished = this.busy === 0 && this.nextJob >= this.jobsTotal;
    if (finished && this.size.coarse) {
      this.afterCoarse();
      return;
    }
    this.dispatch(w);
  }

  /** The coarse pass is done: show it, then the scene's own size, with its light cache. */
  private afterCoarse() {
    this.emit();
    const image = this.image;
    void this.broadcast((id) => ({ type: "resolution", id, width: this.scene.width, height: this.scene.height }))
      .then(() => (image === this.image ? this.buildCache() : undefined))
      .then(() => {
        if (image === this.image) this.begin(this.scene.width, this.scene.height, false, this.options.passes);
      });
  }

  private schedule() {
    this.dirty = true;
    if (this.frameRequest) return;
    const raf = globalThis.requestAnimationFrame ?? ((f: FrameRequestCallback) => setTimeout(() => f(performance.now()), 16));
    const tick = () => {
      this.frameRequest = 0;
      if (!this.dirty) return;
      // A coarse frame and the last one go out at once; the others wait their turn
      const last = this.busy === 0 && this.nextJob >= this.jobsTotal;
      if (this.size.coarse || last || performance.now() >= this.nextEmit) this.emit();
      else this.frameRequest = raf(tick) as number;
    };
    this.frameRequest = raf(tick) as number;
  }

  /** Builds the frame as it stands and hands it to the listeners. */
  private emit() {
    this.dirty = false;
    if (!this.listeners.size) return;
    const start = performance.now();
    const { width: w, height: h, coarse } = this.size;
    const n4 = 4 * w * h;
    if (this.rgba.length !== n4) [this.rgba, this.filtered, this.filterScratch] = [new Float32Array(n4), new Float32Array(n4), new Float32Array(n4)];
    const rgba = this.rgba;
    const guides = this.guides;
    const albedo = new Float32Array(guides ? 3 * w * h : 0);
    const normal = new Float32Array(guides ? 3 * w * h : 0);
    const sum = this.sum;
    let least = Infinity;
    const stand = coarse ? null : this.coarseImage;
    for (let y = 0; y < h; y++) {
      const n = this.rowPasses[y]!;
      least = Math.min(least, n);
      if (!n) {
        if (stand) {
          // The coarse pass's nearest pixel
          const cy = Math.min(stand.height - 1, Math.floor((y * stand.height) / h));
          const withGuides = guides && stand.albedo.length > 0;
          for (let x = 0; x < w; x++) {
            const i = y * w + x;
            const ci = cy * stand.width + Math.min(stand.width - 1, Math.floor((x * stand.width) / w));
            for (let c = 0; c < 4; c++) rgba[4 * i + c] = stand.rgba[4 * ci + c]!;
            if (withGuides)
              for (let c = 0; c < 3; c++) {
                albedo[3 * i + c] = stand.albedo[3 * ci + c]!;
                normal[3 * i + c] = stand.normal[3 * ci + c]!;
              }
          }
        } else rgba.fill(0, 4 * y * w, 4 * (y + 1) * w);
        continue;
      }
      const k = 1 / n;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const j = STRIDE * i;
        rgba[4 * i] = sum[j]! * k;
        rgba[4 * i + 1] = sum[j + 1]! * k;
        rgba[4 * i + 2] = sum[j + 2]! * k;
        rgba[4 * i + 3] = alphaOf(sum, j, n);
        if (guides)
          for (let c = 0; c < 3; c++) {
            albedo[3 * i + c] = sum[j + 4 + c]! * k;
            normal[3 * i + c] = sum[j + 7 + c]! * k;
          }
      }
    }
    if (coarse && least > 0) this.coarseImage = { width: w, height: h, rgba: rgba.slice(), albedo, normal };
    // The scene's filter over the finished pixels (the workers sample each pixel over its own area)
    const filtered = convolve(rgba, w, h, 4, this.kernel, this.filtered, this.filterScratch);
    const color = new Float32Array(3 * w * h);
    const alpha = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      color[3 * i] = filtered[4 * i]!;
      color[3 * i + 1] = filtered[4 * i + 1]!;
      color[3 * i + 2] = filtered[4 * i + 2]!;
      alpha[i] = filtered[4 * i + 3]!;
    }
    const passes = Number.isFinite(least) ? least : 0;
    const frame: BoaRayFrame = { width: w, height: h, passes, coarse, final: !coarse && passes >= this.options.passes, color, alpha, albedo, normal };
    for (const l of this.listeners) l(frame);
    // The listeners' time counts too: drawing the frame is main-thread time as well
    const end = performance.now();
    this.nextEmit = end + 3 * (end - start);
  }
}
