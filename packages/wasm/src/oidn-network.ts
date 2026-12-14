// OIDN's network as an ONNX model, built from its .tza weights: what ONNX Runtime runs when the
// browser has no WebGPU (denoise.ts), and what build-denoiser.ts writes ahead of time. Pure
// TypeScript, so it runs in the browser and in Node alike.
//
// OIDN ships its weights as .tza tensor archives (github.com/RenderKit/oidn-weights, Apache 2.0); the
// network is a fixed U-Net (OIDN's training/model.py and core/unet_filter.cpp), so the model is
// written here directly as ONNX protobuf: no Python, no PyTorch. Only the network is in the model;
// denoise.ts does OIDN's pre- and post-processing (autoexposure, PU transfer, padding to 16).

// --- .tza reader ---------------------------------------------------------------------------------

export type Tensor = { shape: number[]; data: Float32Array };

/** Whether `bytes` start like a .tza archive. */
export const isTza = (bytes: Uint8Array) => bytes[0] === 0xd7 && bytes[1] === 0x41;

export function readTza(bytes: Uint8Array): Map<string, Tensor> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint16(0, true) !== 0x41d7 || view.getUint8(2) !== 2) throw new Error("not a version 2 .tza file");
  let at = Number(view.getBigUint64(4, true));
  const count = view.getUint32(at, true);
  at += 4;
  const tensors = new Map<string, Tensor>();
  for (let i = 0; i < count; i++) {
    const nameLength = view.getUint16(at, true);
    const name = new TextDecoder().decode(bytes.subarray(at + 2, at + 2 + nameLength));
    at += 2 + nameLength;
    const dims = view.getUint8(at++);
    const shape: number[] = [];
    for (let d = 0; d < dims; d++, at += 4) shape.push(view.getUint32(at, true));
    at += dims; // layout ("oihw" or "x"): the order PyTorch and ONNX use
    const dtype = String.fromCharCode(view.getUint8(at++));
    const offset = Number(view.getBigUint64(at, true));
    at += 8;
    const n = shape.reduce((a, b) => a * b, 1);
    const data = new Float32Array(n);
    if (dtype === "f") data.set(new Float32Array(bytes.slice(offset, offset + 4 * n).buffer));
    else if (dtype === "h") for (let k = 0; k < n; k++) data[k] = half(view.getUint16(offset + 2 * k, true));
    else throw new Error(`${name}: unsupported tensor type ${dtype}`);
    tensors.set(name, { shape, data });
  }
  return tensors;
}

function half(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const mantissa = h & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (mantissa / 1024);
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

// --- ONNX protobuf writer (only what this model needs) ----------------------------------------------

type Field = Uint8Array;
const bytesOf = (...parts: Field[]) => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) out.set(p, (at += p.length) - p.length);
  return out;
};
const varint = (v: number | bigint) => {
  let n = BigInt(v);
  if (n < 0n) n += 1n << 64n;
  const out: number[] = [];
  do {
    let b = Number(n & 0x7fn);
    n >>= 7n;
    if (n) b |= 0x80;
    out.push(b);
  } while (n);
  return new Uint8Array(out);
};
const key = (field: number, wire: number) => varint((field << 3) | wire);
const int = (field: number, v: number) => bytesOf(key(field, 0), varint(v));
const message = (field: number, ...parts: Field[]) => {
  const body = bytesOf(...parts);
  return bytesOf(key(field, 2), varint(body.length), body);
};
const str = (field: number, s: string) => message(field, new TextEncoder().encode(s));

// AttributeProto: name 1, i 3, ints 8, type 20 (INT 2, INTS 7, STRING 3), s 4
const attrInt = (name: string, v: number) => message(5, str(1, name), int(20, 2), int(3, v));
const attrInts = (name: string, vs: number[]) => message(5, str(1, name), int(20, 7), ...vs.map((v) => int(8, v)));
const attrString = (name: string, v: string) => message(5, str(1, name), int(20, 3), str(4, v));
// NodeProto: input 1, output 2, name 3, op_type 4, attribute 5
const node = (op: string, inputs: string[], output: string, ...attributes: Field[]) =>
  message(1, ...inputs.map((i) => str(1, i)), str(2, output), str(3, output), str(4, op), ...attributes);
// TensorProto: dims 1, data_type 2 (FLOAT 1), name 8, raw_data 9
const initializer = (name: string, shape: number[], data: Float32Array) =>
  message(5, ...shape.map((d) => int(1, d)), int(2, 1), str(8, name), message(9, new Uint8Array(data.buffer, data.byteOffset, data.byteLength)));
// ValueInfoProto: name 1, type 2 → TypeProto.tensor_type 1 → elem_type 1, shape 2 → dim 1 → value 1 | param 2
const valueInfo = (field: number, name: string, dims: (number | string)[]) =>
  message(
    field,
    str(1, name),
    message(2, message(1, int(1, 1), message(2, ...dims.map((d) => message(1, typeof d === "number" ? int(1, d) : str(2, d)))))),
  );

// --- the network ---------------------------------------------------------------------------------

/** The ONNX model of the network whose weights `tza` holds (one of OIDN's RT U-Nets, base or large). */
export function onnxFromTza(tza: Uint8Array): Uint8Array {
  return onnx(readTza(tza));
}

function onnx(weights: Map<string, Tensor>): Uint8Array {
  const nodes: Field[] = [];
  const inits: Field[] = [];
  const conv = (name: string, x: string, relu = true) => {
    const w = weights.get(`${name}.weight`);
    const b = weights.get(`${name}.bias`);
    if (!w || !b) throw new Error(`missing ${name}`);
    inits.push(initializer(`${name}.weight`, w.shape, w.data), initializer(`${name}.bias`, b.shape, b.data));
    nodes.push(node("Conv", [x, `${name}.weight`, `${name}.bias`], `${name}.conv`, attrInts("kernel_shape", [3, 3]), attrInts("pads", [1, 1, 1, 1])));
    if (!relu) return `${name}.conv`;
    nodes.push(node("Relu", [`${name}.conv`], name));
    return name;
  };
  const pool = (x: string) => (nodes.push(node("MaxPool", [x], `${x}.pool`, attrInts("kernel_shape", [2, 2]), attrInts("strides", [2, 2]))), `${x}.pool`);
  inits.push(initializer("up.scales", [4], new Float32Array([1, 1, 2, 2])));
  const upConcat = (x: string, skip: string) => {
    nodes.push(node("Resize", [x, "", "up.scales"], `${x}.up`, attrString("mode", "nearest"), attrString("coordinate_transformation_mode", "asymmetric"), attrString("nearest_mode", "floor")));
    nodes.push(node("Concat", [`${x}.up`, skip], `${x}.cat`, attrInt("axis", 1)));
    return `${x}.cat`;
  };
  const large = weights.has("enc_conv1b.weight");
  let x: string;
  let pool1: string, pool2: string, pool3: string;
  if (large) {
    pool1 = x = pool(conv("enc_conv1b", conv("enc_conv1a", "input")));
    pool2 = x = pool(conv("enc_conv2b", conv("enc_conv2a", x)));
    pool3 = x = pool(conv("enc_conv3b", conv("enc_conv3a", x)));
    x = pool(conv("enc_conv4b", conv("enc_conv4a", x)));
  } else {
    pool1 = x = pool(conv("enc_conv1", conv("enc_conv0", "input")));
    pool2 = x = pool(conv("enc_conv2", x));
    pool3 = x = pool(conv("enc_conv3", x));
    x = pool(conv("enc_conv4", x));
  }
  x = conv("enc_conv5b", conv("enc_conv5a", x));
  x = conv("dec_conv4b", conv("dec_conv4a", upConcat(x, pool3)));
  x = conv("dec_conv3b", conv("dec_conv3a", upConcat(x, pool2)));
  x = conv("dec_conv2b", conv("dec_conv2a", upConcat(x, pool1)));
  x = conv("dec_conv1b", conv("dec_conv1a", upConcat(x, "input")));
  // OIDN's inference graph puts a ReLU on the last convolution too (training/model.py doesn't)
  x = conv(large ? "dec_conv1c" : "dec_conv0", x);
  nodes.push(node("Identity", [x], "output"));
  const channels = (weights.get(large ? "enc_conv1a.weight" : "enc_conv0.weight")?.shape[1] ?? 0) as number;
  const graph = message(
    7,
    ...nodes,
    str(2, "oidn"),
    ...inits,
    valueInfo(11, "input", [1, channels, "height", "width"]),
    valueInfo(12, "output", [1, 3, "height", "width"]),
  );
  // ModelProto: ir_version 1, producer_name 2, graph 7, opset_import 8 (version 2)
  return bytesOf(int(1, 8), str(2, "boa-ray build-denoiser"), graph, message(8, int(2, 17)));
}

