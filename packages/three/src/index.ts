// @boxofapps/ray-three: a three.js scene as boa-ray's input (.vrscene text, and the bitmaps and meshes it names), for
// @boxofapps/ray-wasm's BoaRayRenderer. One BoaRayExporter per scene keeps what it already encoded, so after an
// edit it hands back only the files that changed and BoaRayRenderer.update sends only those. A geometry
// is a .vrmesh file, V-Ray's proxy format: a JavaScript string ends near 512 MB, about 5 M triangles as
// text, and reading a file is most of the time reading text was.
//
// three.js is Y up in metres; a .vrscene is Z up, so every placement goes through `Z_UP` and the
// scene's units are metres (SettingsUnitsInfo). Light intensities keep three's meaning: a
// RectAreaLight's intensity is its radiance (nits), which V-Ray's default units take as they are.
import * as THREE from "three";

/** A bitmap or mesh the scene names, as BoaRayRenderer takes it. */
export type BoaRayFile = { name: string; bytes: Uint8Array };

export type ExportOptions = {
  /** The image's size in pixels; the camera's aspect follows it. */
  width: number;
  height: number;
  /** V-Ray's pixel filter (default "lanczos", V-Ray's own). */
  filter?: "lanczos" | "box";
  /** A dome to light the scene when it has no light boa-ray renders (default: white, intensity 1). */
  fallbackDome?: THREE.Color | null;
  /**
   * Whether bounces after the first come from V-Ray's light cache, as in a new V-Ray scene (default
   * true). False traces every bounce: slower to converge, but it keeps light that mirrors and glossy
   * surfaces reflect onto matte ones, which the cache misses.
   */
  lightCache?: boolean;
};

export type Exported = {
  vrscene: string;
  /** The bitmaps and meshes that are new or changed since this exporter's previous export (all on the first): what BoaRayRenderer.update needs. */
  files: BoaRayFile[];
  /** Every bitmap and mesh the scene names: what BoaRayRenderer.create needs. */
  allFiles: BoaRayFile[];
  /** What three.js has that boa-ray doesn't render yet, once per kind. */
  warnings: string[];
};

/** three's Y-up world to a .vrscene's Z-up one: (x, y, z) → (x, −z, y). */
export const Z_UP = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);

const num = (v: number) => (Number.isFinite(v) ? +v.toPrecision(7) : 0).toString();
const vec = (x: number, y: number, z: number) => `Vector(${num(x)}, ${num(y)}, ${num(z)})`;
const col = (c: THREE.Color, k = 1) => `Color(${num(c.r * k)}, ${num(c.g * k)}, ${num(c.b * k)})`;

/** A matrix as a .vrscene Transform: its X, Y and Z axes, then its position. */
function transform(m: THREE.Matrix4) {
  const e = m.elements;
  return `Transform(Matrix(${vec(e[0]!, e[1]!, e[2]!)}, ${vec(e[4]!, e[5]!, e[6]!)}, ${vec(e[8]!, e[9]!, e[10]!)}), ${vec(e[12]!, e[13]!, e[14]!)})`;
}

/** The 12 numbers BoaRayRenderer.setCamera takes, from the same matrix. */
function transform12(m: THREE.Matrix4) {
  const e = m.elements;
  return [e[0]!, e[1]!, e[2]!, e[4]!, e[5]!, e[6]!, e[8]!, e[9]!, e[10]!, e[12]!, e[13]!, e[14]!];
}

const ident = (s: string) => s.replace(/[^A-Za-z0-9_]/g, "_");

/**
 * A camera's placement, horizontal field of view and frame shift for `BoaRayRenderer.setCamera`, so a
 * camera move needs no export. `aspect` is the image's width over its height. A view offset
 * (`camera.setViewOffset`) renders part of a larger frame: the field of view narrows to that part,
 * and `shift` is how far its centre sits from the full frame's, in its own widths and heights,
 * positive right and up.
 */
export function cameraOf(camera: THREE.PerspectiveCamera, aspect: number): { transform: number[]; fov: number; shift: [number, number] } {
  camera.updateMatrixWorld();
  const vertical = THREE.MathUtils.degToRad(camera.fov);
  // Vertically as three's projection is; horizontally by the image, whose pixels are square
  let tanHalf = (Math.tan(vertical / 2) / camera.zoom) * aspect;
  let shift: [number, number] = [0, 0];
  const view = camera.view;
  if (view?.enabled && view.width > 0 && view.height > 0) {
    tanHalf *= view.height / view.fullHeight;
    shift = [(view.offsetX + view.width / 2 - view.fullWidth / 2) / view.width, -(view.offsetY + view.height / 2 - view.fullHeight / 2) / view.height];
  }
  const fov = 2 * Math.atan(tanHalf);
  return { transform: transform12(new THREE.Matrix4().multiplyMatrices(Z_UP, camera.matrixWorld)), fov, shift };
}

/**
 * A geometry as a .vrmesh file with one voxel: a header, the voxel's channels uncompressed, then the
 * table saying where the voxel is. Channels: 0 positions, 1 triangles, 4 normals (on the triangles'
 * indices), 6 each triangle's material slot, 1000 + n the map channel n.
 */
export function vrmeshOf(g: THREE.BufferGeometry): Uint8Array | null {
  const position = g.getAttribute("position");
  if (!position) return null;
  const index = g.getIndex();
  const count = Math.floor((index ? index.count : position.count) / 3);
  const faces = new Uint32Array(count * 3);
  if (index) for (let i = 0; i < faces.length; i++) faces[i] = index.getX(i);
  else for (let i = 0; i < faces.length; i++) faces[i] = i;
  const vectors = (a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute, three: boolean) => {
    const direct = three && a instanceof THREE.BufferAttribute && a.array instanceof Float32Array && a.itemSize === 3 && !a.normalized;
    if (direct) return a.array as Float32Array;
    const out = new Float32Array(a.count * 3);
    for (let i = 0; i < a.count; i++) {
      out[3 * i] = a.getX(i);
      out[3 * i + 1] = a.getY(i);
      if (three) out[3 * i + 2] = a.getZ(i);
    }
    return out;
  };
  const channels: { id: number; depends: number; flags: number; data: Float32Array | Uint32Array }[] = [
    { id: 0, depends: 1, flags: 1, data: vectors(position, true) },
    { id: 1, depends: 0, flags: 2, data: faces },
  ];
  const normal = g.getAttribute("normal");
  if (normal) channels.push({ id: 4, depends: 1, flags: 1, data: vectors(normal, true) });
  ["uv", "uv1", "uv2", "uv3"].forEach((attr, k) => {
    const uv = g.getAttribute(attr);
    if (uv) channels.push({ id: 1000 + k + 1, depends: 1, flags: 1, data: vectors(uv, false) });
  });
  if (g.groups.length) {
    const info = new Uint32Array(count * 3);
    for (let t = 0; t < count; t++) info.set([0, 7, 1], t * 3);
    for (const grp of g.groups) for (let t = Math.floor(grp.start / 3); t < Math.min(count, Math.floor((grp.start + grp.count) / 3)); t++) info[t * 3] = grp.materialIndex ?? 0;
    channels.push({ id: 6, depends: 0, flags: 8, data: info });
  }
  const headerSize = 7 + 4 + 8;
  const voxelHead = 4 + channels.length * 16;
  const body = channels.reduce((sum, c) => sum + c.data.byteLength, 0);
  const table = 4 + 8 + 24 + 4;
  const bytes = new Uint8Array(headerSize + voxelHead + body + table);
  const view = new DataView(bytes.buffer);
  bytes.set(new TextEncoder().encode("vrmesh"));
  view.setUint32(7, 0x1000, true);
  view.setBigUint64(11, BigInt(headerSize + voxelHead + body), true);
  view.setUint32(headerSize, channels.length, true);
  let at = headerSize + 4;
  for (const c of channels) {
    view.setUint32(at, 12, true);
    view.setUint32(at + 4, c.data.length / 3, true);
    view.setUint16(at + 8, c.id, true);
    view.setUint16(at + 10, c.depends, true);
    view.setUint32(at + 12, c.flags, true);
    at += 16;
  }
  for (const c of channels) {
    bytes.set(new Uint8Array(c.data.buffer, c.data.byteOffset, c.data.byteLength), at);
    at += c.data.byteLength;
  }
  g.computeBoundingBox();
  const box = g.boundingBox!;
  view.setUint32(at, 1, true);
  view.setBigUint64(at + 4, BigInt(headerSize), true);
  [box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z].forEach((v, k) => view.setFloat32(at + 12 + k * 4, v, true));
  view.setUint32(at + 36, 1, true);
  return bytes;
}

/** Radiance HDR (RGBE, flat scanlines) from linear RGB floats, top row first: how a float environment reaches boa-ray. */
export function encodeHdr(width: number, height: number, rgb: Float32Array): Uint8Array {
  const header = new TextEncoder().encode(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`);
  const out = new Uint8Array(header.length + 4 * width * height);
  out.set(header);
  let o = header.length;
  for (let i = 0; i < width * height; i++) {
    const [r, g, b] = [rgb[3 * i]!, rgb[3 * i + 1]!, rgb[3 * i + 2]!].map((v) => (Number.isFinite(v) && v > 0 ? v : 0)) as [number, number, number];
    const m = Math.max(r, g, b);
    if (m < 1e-32) {
      o += 4;
      continue;
    }
    const e = Math.ceil(Math.log2(m) + 1e-9);
    const f = 256 / 2 ** e;
    out[o] = Math.min(255, Math.floor(r * f));
    out[o + 1] = Math.min(255, Math.floor(g * f));
    out[o + 2] = Math.min(255, Math.floor(b * f));
    out[o + 3] = e + 128;
    o += 4;
  }
  return out;
}

/** Turns three.js scenes into boa-ray's input, remembering the bitmaps it has already encoded. */
export class BoaRayExporter {
  // Encoded bitmaps by texture: the version encoded and the file
  private encoded = new Map<string, { version: number; file: BoaRayFile }>();
  // Written meshes by geometry: the attributes' versions and the file
  private meshes = new Map<string, { version: number; file: BoaRayFile }>();

  async export(scene: THREE.Scene, camera: THREE.PerspectiveCamera, options: ExportOptions): Promise<Exported> {
    scene.updateMatrixWorld(true);
    const warnings = new Set<string>();
    const files: BoaRayFile[] = [];
    const allFiles: BoaRayFile[] = [];
    const use = (file: BoaRayFile) => {
      if (!allFiles.includes(file)) allFiles.push(file);
      if (!this.sent.has(file.name)) {
        files.push(file);
        this.sent.add(file.name);
      }
    };
    const out: string[] = [];
    const used = new Set<string>();
    const unique = (base: string) => {
      let name = ident(base) || "x";
      for (let k = 2; used.has(name); k++) name = `${ident(base)}_${k}`;
      used.add(name);
      return name;
    };

    const { width, height } = options;
    out.push(
      "// Written by @boxofapps/ray-three from a three.js scene: Z up, metres.",
      `SettingsUnitsInfo units { meters_scale=1; photometric_scale=1; scene_upDir=Vector(0, 0, 1); }`,
      `SettingsOutput output { img_width=${width}; img_height=${height}; }`,
      options.filter === "box" ? "FilterBox filter { size=1; }" : "FilterLanczos filter { size=2; }",
      // Brute force first, light cache after (its settings left at V-Ray's defaults)
      `SettingsGI gi { on=1; primary_engine=2; secondary_engine=${options.lightCache === false ? 2 : 3}; }`,
    );
    const cam = cameraOf(camera, width / height);
    const c = cam.transform;
    out.push(`RenderView view { transform=Transform(Matrix(${vec(c[0]!, c[1]!, c[2]!)}, ${vec(c[3]!, c[4]!, c[5]!)}, ${vec(c[6]!, c[7]!, c[8]!)}), ${vec(c[9]!, c[10]!, c[11]!)}); fov=${num(cam.fov)}; }`);
    // A view offset as V-Ray's frame shift: the opposite sign (it moves the content), both in frame widths
    if (cam.shift[0] !== 0 || cam.shift[1] !== 0)
      out.push(`CameraPhysical camera { specify_fov=1; fov=${num(cam.fov)}; horizontal_offset=${num(-cam.shift[0])}; vertical_offset=${num((-cam.shift[1] * height) / width)}; exposure=0; vignetting=0; }`);

    // Bitmaps: one TexBitmap per three texture, UV channel and multiplier (three multiplies most maps by their
    // material's value: the colour, the roughness, the emissive colour and intensity)
    const textures = new Map<string, string>();
    const buffers = new Map<string, string>();
    const encoded = new Map<THREE.Texture, BoaRayFile | null>();
    const bitmap = (tex: THREE.Texture, what: string, mult: [number, number, number] = [1, 1, 1]): string | null => {
      const key = `${tex.uuid}:${tex.channel}:${mult.join(",")}`;
      const known = textures.get(key);
      if (known) return known;
      const file = encoded.get(tex);
      if (!file) {
        warnings.add(`${what}: a texture without readable pixels (a render target or compressed texture) is left out`);
        return null;
      }
      const name = unique(`tex_${tex.name || tex.uuid.slice(0, 8)}`);
      const srgb = tex.colorSpace === THREE.SRGBColorSpace;
      const wrap = (w: THREE.Wrapping) => (w === THREE.ClampToEdgeWrapping ? 0 : w === THREE.MirroredRepeatWrapping ? 2 : 1);
      tex.updateMatrix();
      // three's UV transform (offset, repeat, rotation) as V-Ray's uvw_transform. V-Ray's v runs up from the
      // image's bottom row, as three's does for a flipped texture (the default); an unflipped one (glTF's)
      // counts v from the top, so v becomes 1 − v
      const m = tex.matrix.elements;
      const f = tex.flipY ? 1 : -1;
      const uvw = `Transform(Matrix(${vec(m[0]!, f * m[1]!, 0)}, ${vec(m[3]!, f * m[4]!, 0)}, ${vec(0, 0, 1)}), ${vec(m[6]!, tex.flipY ? m[7]! : 1 - m[7]!, 0)})`;
      // One BitmapBuffer per file and colour space, shared by the multipliers' TexBitmaps: boa-ray keeps an image per
      // BitmapBuffer, so one each decoded the same file again in every worker
      const bufferKey = `${file.name}:${srgb}`;
      let buffer = buffers.get(bufferKey);
      if (!buffer) {
        buffer = `${name}_file`;
        buffers.set(bufferKey, buffer);
        out.push(`BitmapBuffer ${buffer} { file="${file.name}"; color_space=${srgb ? 2 : 0}; filter_type=1; }`);
      }
      out.push(
        `UVWGenChannel ${name}_uv { uvw_channel=${tex.channel + 1}; uvw_transform=${uvw}; wrap_u=${wrap(tex.wrapS)}; wrap_v=${wrap(tex.wrapT)}; }`,
        `TexBitmap ${name} { bitmap=${buffer}; uvwgen=${name}_uv;${mult.every((v) => v === 1) ? "" : ` color_mult=AColor(${mult.map(num).join(", ")}, 1);`} }`,
      );
      textures.set(key, name);
      use(file);
      return name;
    };

    // Materials: one BRDFVRayMtl per three material
    const materials = new Map<string, string>();
    const material = (m: THREE.Material): string => {
      const known = materials.get(m.uuid);
      if (known) return known;
      const name = unique(`mtl_${m.name || m.uuid.slice(0, 8)}`);
      const p: string[] = [];
      const std = m as THREE.MeshStandardMaterial;
      const color = (std.color as THREE.Color | undefined) ?? new THREE.Color(0.5, 0.5, 0.5);
      // three multiplies the map by the colour (its alpha left alone, for cut-outs)
      const map = std.map ? bitmap(std.map, m.type, [color.r, color.g, color.b]) : null;
      if (map) {
        p.push(`diffuse=${map}`);
      } else {
        p.push(`diffuse=${col(color)}`);
      }
      if (m instanceof THREE.MeshStandardMaterial) {
        const physical = m as THREE.MeshPhysicalMaterial;
        const ior = physical.isMeshPhysicalMaterial ? physical.ior : 1.5;
        // three reads roughness from a map's green and metalness from its blue, each times its value
        const rough = m.roughnessMap ? bitmap(m.roughnessMap, m.type, [m.roughness, m.roughness, m.roughness]) : null;
        const metal = m.metalnessMap ? bitmap(m.metalnessMap, m.type, [m.metalness, m.metalness, m.metalness]) : null;
        p.push("reflect=Color(1, 1, 1)", "fresnel=1", `fresnel_ior=${num(ior)}`, "option_use_roughness=1", `reflect_glossiness=${rough ? `${rough}::green` : num(m.roughness)}`, `metalness=${metal ? `${metal}::blue` : num(m.metalness)}`);
        const normalMap = m.normalMap ? bitmap(m.normalMap, m.type) : null;
        if (normalMap) p.push(`bump_map=${normalMap}`, "bump_type=1", `bump_amount=${num(m.normalScale.x)}`);
        else if (m.bumpMap) {
          // A height map: three's bumpScale as V-Ray's amount (the two scale the slope differently: not matched yet)
          const bump = bitmap(m.bumpMap, m.type);
          if (bump) {
            p.push(`bump_map=${bump}`, "bump_type=0", `bump_amount=${num(m.bumpScale)}`);
            warnings.add(`${m.type}: a bump map's strength isn't matched to three's bumpScale yet`);
          }
        }
        // The map times the emissive colour and intensity, as three has it
        const e = m.emissiveIntensity;
        const emissiveMap = m.emissiveMap ? bitmap(m.emissiveMap, m.type, [m.emissive.r * e, m.emissive.g * e, m.emissive.b * e]) : null;
        if (emissiveMap) {
          p.push(`self_illumination=${emissiveMap}`, "self_illumination_gi=1");
        } else if (m.emissive.getHex() !== 0 && m.emissiveIntensity > 0) {
          p.push(`self_illumination=${col(m.emissive, m.emissiveIntensity)}`, "self_illumination_gi=1");
        }
        if (physical.isMeshPhysicalMaterial) {
          if (physical.transmission > 0) {
            const t = physical.transmission;
            // three reads the transmission map's red, times the transmission
            const tm = physical.transmissionMap ? bitmap(physical.transmissionMap, m.type, [t, t, t]) : null;
            p.push(`refract=${tm ? `${tm}::red` : `Color(${num(t)}, ${num(t)}, ${num(t)})`}`, `refract_ior=${num(ior)}`, `refract_glossiness=${num(m.roughness)}`, "refract_affect_shadows=1");
            // Dispersion as an Abbe number: three's (KHR_materials_dispersion) is 20 / V
            if (physical.dispersion > 0) p.push("dispersion_on=1", `dispersion=${num(20 / physical.dispersion)}`);
            // Thickness 0 is three's thin surface; otherwise its attenuation is V-Ray's fog
            if (physical.thickness <= 0) p.push("refract_thin_walled=1");
            else if (Number.isFinite(physical.attenuationDistance)) p.push(`fog_color=${col(physical.attenuationColor)}`, `fog_depth=${num(physical.attenuationDistance)}`, "fog_unit_scale_on=0");
          }
          if (physical.clearcoat > 0) {
            // three reads the clearcoat map's red and the roughness map's green, each times its value
            const c = physical.clearcoat;
            const r = physical.clearcoatRoughness;
            const cm = physical.clearcoatMap ? bitmap(physical.clearcoatMap, m.type, [c, c, c]) : null;
            const rm = physical.clearcoatRoughnessMap ? bitmap(physical.clearcoatRoughnessMap, m.type, [r, r, r]) : null;
            p.push(`coat_amount=${cm ? `${cm}::red` : num(c)}`, `coat_glossiness=${rm ? `${rm}::green` : num(r)}`, "coat_ior=1.5");
            if (physical.clearcoatNormalMap) warnings.add("MeshPhysicalMaterial: a clearcoat normal map is left out");
          }
          if (physical.sheen > 0) {
            // three multiplies the sheen colour map by the colour and the sheen
            const sc = physical.sheenColor;
            const k = physical.sheen;
            const sm = physical.sheenColorMap ? bitmap(physical.sheenColorMap, m.type, [sc.r * k, sc.g * k, sc.b * k]) : null;
            p.push(`sheen_color=${sm ?? col(sc, k)}`, `sheen_glossiness=${num(physical.sheenRoughness)}`);
            if (physical.sheenRoughnessMap) warnings.add("MeshPhysicalMaterial: a sheen roughness map is left out");
          }
          if (physical.iridescence > 0) {
            // three 0.187 names the range's ends; before it, a two-element range
            const named = physical as unknown as { iridescenceThicknessMinimum?: number; iridescenceThicknessMaximum?: number };
            const [from, to] =
              named.iridescenceThicknessMinimum !== undefined && named.iridescenceThicknessMaximum !== undefined
                ? [named.iridescenceThicknessMinimum, named.iridescenceThicknessMaximum]
                : physical.iridescenceThicknessRange;
            p.push("thin_film_on=1", `thin_film_ior=${num(physical.iridescenceIOR)}`, `thin_film_thickness=${num(to)}`, `thin_film_thickness_min=${num(from)}`, `thin_film_thickness_max=${num(to)}`);
            // VRayMtl's film has no weight: it covers the surface in full
            if (physical.iridescence < 1) warnings.add("MeshPhysicalMaterial: iridescence below 1 renders at full strength");
            if (physical.iridescenceMap || physical.iridescenceThicknessMap) warnings.add("MeshPhysicalMaterial: iridescence maps are left out");
          }
          // three's anisotropy runs along the UV tangents; boa-ray's follows an object axis only, so it can't be matched yet
          if (physical.anisotropy > 0) warnings.add("MeshPhysicalMaterial: anisotropy is left out (boa-ray has no anisotropy along UV tangents yet)");
        }
      } else if (!(m instanceof THREE.MeshLambertMaterial || m instanceof THREE.MeshBasicMaterial)) {
        warnings.add(`${m.type} is rendered as a diffuse material of its colour`);
      }
      // Cut-outs and decals: three reads opacity from an alpha map's green, else from the colour map's alpha
      if (m.transparent || m.alphaTest > 0) {
        const alpha = m instanceof THREE.MeshStandardMaterial || m instanceof THREE.MeshLambertMaterial ? m.alphaMap : null;
        const alphaMap = alpha ? bitmap(alpha, m.type) : null;
        const texture = alphaMap ? `${alphaMap}::green` : map ? `${map}::out_alpha` : null;
        const opacity = m.transparent ? m.opacity : 1;
        if (texture && opacity < 1) {
          // the map's alpha times the material's opacity (a colour map without alpha reads 1)
          out.push(`TexCombineFloat ${name}_alpha { value=0; texture=${texture}; texture_multiplier=${num(opacity)}; }`);
          p.push(`opacity=${name}_alpha`);
        } else if (texture) p.push(`opacity=${texture}`);
        else if (opacity < 1) p.push(`opacity=${num(opacity)}`);
        if (m.alphaTest > 0 && (alphaMap || map)) warnings.add(`${m.type}: alphaTest's hard edge renders soft, see-through by the alpha's amount`);
      }
      out.push(`BRDFVRayMtl ${name}_brdf { ${p.join("; ")}; }`, `MtlSingleBRDF ${name} { brdf=${name}_brdf; }`);
      materials.set(m.uuid, name);
      return name;
    };

    // Geometry: one proxy file per BufferGeometry, one Node per mesh (or instance) placing it
    const geometries = new Map<string, string>();
    const geometry = (g: THREE.BufferGeometry): string | null => {
      const known = geometries.get(g.uuid);
      if (known) return known;
      const version = Object.values(g.attributes).reduce((sum, a) => sum + ((a as THREE.BufferAttribute).version ?? 0), g.getIndex()?.version ?? 0);
      let written = this.meshes.get(g.uuid);
      if (!written || written.version !== version) {
        const bytes = vrmeshOf(g);
        if (!bytes) return null;
        written = { version, file: { name: `${ident(g.uuid)}_${version}.vrmesh`, bytes } };
        this.meshes.set(g.uuid, written);
      }
      const name = unique(`geom_${g.name || g.uuid.slice(0, 8)}`);
      out.push(`GeomMeshFile ${name} { file="${written.file.name}"; }`);
      use(written.file);
      geometries.set(g.uuid, name);
      return name;
    };

    let lights = 0;
    let dome: string | null = null;
    const ambient = new THREE.Color(0, 0, 0);
    const meshes: THREE.Mesh[] = [];
    scene.traverseVisible((o) => {
      if ((o as THREE.Mesh).isMesh) {
        meshes.push(o as THREE.Mesh);
      } else if ((o as THREE.RectAreaLight).isRectAreaLight) {
        const l = o as THREE.RectAreaLight;
        const m = new THREE.Matrix4().multiplyMatrices(Z_UP, l.matrixWorld);
        out.push(`LightRectangle ${unique(`light_${l.name || l.uuid.slice(0, 8)}`)} { transform=${transform(m)}; u_size=${num(l.width / 2)}; v_size=${num(l.height / 2)}; units=0; intensity=${num(l.intensity)}; color=${col(l.color)}; invisible=1; }`);
        lights++;
      } else if ((o as THREE.AmbientLight).isAmbientLight) {
        const l = o as THREE.AmbientLight;
        ambient.add(l.color.clone().multiplyScalar(l.intensity));
      } else if ((o as THREE.HemisphereLight).isHemisphereLight) {
        const l = o as THREE.HemisphereLight;
        ambient.add(l.color.clone().add(l.groundColor).multiplyScalar(l.intensity / 2));
        warnings.add("HemisphereLight is rendered as an even dome of its average colour");
      } else if ((o as THREE.PointLight).isPointLight || (o as THREE.SpotLight).isSpotLight || (o as THREE.DirectionalLight).isDirectionalLight) {
        // three's intensities carry over: candela for point and spot lights (falloff in metres), lux
        // for a directional light. Spots and directional lights shine down their −Z at their target
        const l = o as THREE.PointLight | THREE.SpotLight | THREE.DirectionalLight;
        const name = unique(`light_${l.name || l.uuid.slice(0, 8)}`);
        const at = new THREE.Vector3().setFromMatrixPosition(l.matrixWorld);
        const aim = (target: THREE.Object3D) => {
          target.updateMatrixWorld();
          const to = new THREE.Vector3().setFromMatrixPosition(target.matrixWorld);
          const up = Math.abs(to.clone().sub(at).normalize().y) > 0.999 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0);
          return new THREE.Matrix4().lookAt(at, to, up).setPosition(at);
        };
        const common = `intensity=${num(l.intensity)}; color=${col(l.color)}; units=0; shadows=1`;
        if ((l as THREE.DirectionalLight).isDirectionalLight) {
          const m = new THREE.Matrix4().multiplyMatrices(Z_UP, aim((l as THREE.DirectionalLight).target));
          out.push(`LightDirect ${name} { transform=${transform(m)}; ${common}; }`);
        } else if ((l as THREE.SpotLight).isSpotLight) {
          const s = l as THREE.SpotLight;
          const m = new THREE.Matrix4().multiplyMatrices(Z_UP, aim(s.target));
          // three fades by smoothstep from angle·(1 − penumbra) to angle (both half-angles)
          out.push(`LightSpot ${name} { transform=${transform(m)}; ${common}; decay=${num(s.decay)}; coneAngle=${num(2 * s.angle)}; penumbraAngle=${num(-s.angle * s.penumbra)}; falloffType=1; }`);
          if (s.map) warnings.add("SpotLight: a projected map is left out");
        } else {
          const p = l as THREE.PointLight;
          const m = new THREE.Matrix4().multiplyMatrices(Z_UP, new THREE.Matrix4().makeTranslation(at));
          out.push(`LightOmni ${name} { transform=${transform(m)}; ${common}; decay=${num(p.decay)}; }`);
        }
        if ((l as THREE.PointLight).distance > 0) warnings.add(`${l.type}: a cut-off distance is left out (the light reaches everywhere)`);
        lights++;
      } else if ((o as THREE.Light).isLight) {
        warnings.add(`${o.type} isn't rendered yet; left out`);
      }
    });

    // Every bitmap the meshes use, each encoded once, before anything is written: written as the
    // encodes finished, meshes sharing a material each made their own copy of it and its bitmap, and
    // the order of the nodes changed from one export to the next
    const maps = new Set<THREE.Texture>();
    for (const mesh of meshes)
      for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        const s = m as THREE.MeshPhysicalMaterial;
        for (const map of [s.map, s.normalMap, s.bumpMap, s.roughnessMap, s.metalnessMap, s.emissiveMap, s.alphaMap, s.transmissionMap, s.clearcoatMap, s.clearcoatRoughnessMap, s.sheenColorMap])
          if (map) maps.add(map);
      }
    await Promise.all([...maps].map(async (tex) => encoded.set(tex, await this.file(tex, warnings))));

    for (const mesh of meshes) {
      const geom = geometry(mesh.geometry);
      if (!geom) continue;
      let mtl: string;
      if (Array.isArray(mesh.material)) {
        const names = mesh.material.map(material);
        mtl = unique(`multi_${mesh.name || mesh.uuid.slice(0, 8)}`);
        out.push(`MtlMulti ${mtl} { mtls_list=List(${names.join(", ")}); ids_list=ListInt(${names.map((_, i) => i).join(", ")}); }`);
      } else {
        mtl = material(mesh.material);
      }
      const place = (m: THREE.Matrix4, suffix = "") =>
        out.push(`Node ${unique(`node_${mesh.name || mesh.uuid.slice(0, 8)}${suffix}`)} { transform=${transform(new THREE.Matrix4().multiplyMatrices(Z_UP, m))}; geometry=${geom}; material=${mtl}; }`);
      if ((mesh as THREE.InstancedMesh).isInstancedMesh) {
        const inst = mesh as THREE.InstancedMesh;
        const local = new THREE.Matrix4();
        for (let i = 0; i < inst.count; i++) {
          inst.getMatrixAt(i, local);
          place(new THREE.Matrix4().multiplyMatrices(inst.matrixWorld, local), `_${i}`);
        }
        if (inst.instanceColor) warnings.add("InstancedMesh: instance colours are left out");
      } else {
        place(mesh.matrixWorld);
      }
      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh || mesh.morphTargetInfluences?.some((v) => v !== 0)) {
        warnings.add("skinned and morphed meshes are rendered in their rest pose");
      }
    }

    // The environment: an equirectangular map becomes the dome
    const env = scene.environment;
    if (env && env.mapping === THREE.EquirectangularReflectionMapping) {
      const file = await this.file(env, warnings);
      if (file) {
        dome = "dome";
        // boa-ray's dome maps directions to the image as three's equirectangular lookup does, once mirrored
        // in its Y (Z_UP's −Z); three's environmentRotation turns the lookup
        const rotation = new THREE.Matrix4().makeRotationFromEuler(scene.environmentRotation);
        const toDome = new THREE.Matrix4().makeScale(1, -1, 1).multiply(Z_UP).multiply(rotation).multiply(Z_UP.clone().invert());
        const placement = toDome.clone().invert();
        const visible = scene.background === env;
        out.push(
          `BitmapBuffer dome_file { file="${file.name}"; color_space=${env.colorSpace === THREE.SRGBColorSpace ? 2 : 0}; }`,
          `UVWGenEnvironment dome_uv { mapping_type="spherical"; }`,
          `TexBitmap dome_tex { bitmap=dome_file; uvwgen=dome_uv; }`,
          `LightDome dome { transform=${transform(placement)}; use_dome_tex=1; dome_tex=dome_tex; dome_spherical=1; intensity=${num(scene.environmentIntensity)}; color=Color(1, 1, 1); invisible=${visible ? 0 : 1}; }`,
        );
        use(file);
      } else {
        warnings.add("the environment map has no readable pixels; left out");
      }
    } else if (env) {
      warnings.add("only equirectangular environment maps are rendered (a PMREM or cube map is left out)");
    }
    if (dome && ambient.getHex() !== 0) warnings.add("an ambient or hemisphere light beside an environment map is left out");
    if (!dome && ambient.getHex() !== 0) {
      // three takes an ambient light's colour as irradiance (lights_pars_begin), which the surface
      // divides by π; a dome's colour is radiance. Written as it was, the light came out π times too bright
      out.push(`LightDome dome { use_dome_tex=0; dome_spherical=1; intensity=1; color=${col(ambient.clone().multiplyScalar(1 / Math.PI))}; invisible=1; }`);
      dome = "dome";
    }
    if (!dome && lights === 0 && options.fallbackDome !== null) {
      const c = options.fallbackDome ?? new THREE.Color(1, 1, 1);
      out.push(`LightDome dome { use_dome_tex=0; dome_spherical=1; intensity=1; color=${col(c)}; invisible=1; }`);
      warnings.add("no light boa-ray renders: lit by an even white dome");
    }
    if (scene.background && !(scene.background === env && dome)) warnings.add("a background other than the environment map isn't rendered (transparent)");
    // What this scene no longer uses goes: the renderer drops a file the scene stops naming, so one that
    // comes back is sent again, and the encoded bitmaps and meshes don't pile up over a long session
    const names = new Set(allFiles.map((f) => f.name));
    for (const name of this.sent) if (!names.has(name)) this.sent.delete(name);
    for (const cache of [this.encoded, this.meshes]) for (const [key, { file }] of cache) if (!names.has(file.name)) cache.delete(key);
    return { vrscene: out.join("\n") + "\n", files, allFiles, warnings: [...warnings] };
  }

  // File names sent to the renderer already
  private sent = new Set<string>();

  /** A texture's pixels as a file boa-ray decodes: PNG for 8-bit images, Radiance HDR for float data. Cached by version. */
  private async file(tex: THREE.Texture, warnings: Set<string>): Promise<BoaRayFile | null> {
    const cached = this.encoded.get(tex.uuid);
    if (cached && cached.version === tex.version) return cached.file;
    const img = tex.image as unknown;
    let bytes: Uint8Array | null = null;
    let ext = "png";
    const data = (tex as THREE.DataTexture).isDataTexture ? (img as { data: ArrayLike<number>; width: number; height: number }) : null;
    if (data) {
      const { width, height } = data;
      const channels = data.data.length / (width * height);
      const rgb = new Float32Array(3 * width * height);
      const half = tex.type === THREE.HalfFloatType;
      const byte = tex.type === THREE.UnsignedByteType;
      // Values as stored: an sRGB texture's are decoded by boa-ray's reader, from the BitmapBuffer's color_space=2 (decoding
      // them here as well made a three.js scene's checker darker and greyer, 2026-12-12)
      for (let i = 0; i < width * height; i++)
        for (let c = 0; c < 3; c++) {
          const v = data.data[channels * i + Math.min(c, channels - 1)]!;
          rgb[3 * i + c] = half ? THREE.DataUtils.fromHalfFloat(v) : byte ? v / 255 : v;
        }
      // three's data textures are bottom row first unless flipped; a file is top row first
      const flipped = new Float32Array(rgb.length);
      const row = 3 * width;
      for (let y = 0; y < height; y++) flipped.set(rgb.subarray((tex.flipY ? y : height - 1 - y) * row, ((tex.flipY ? y : height - 1 - y) + 1) * row), y * row);
      bytes = encodeHdr(width, height, flipped);
      ext = "hdr";
    } else if (img && typeof (img as { width?: number }).width === "number") {
      const source = img as CanvasImageSource & { width: number; height: number };
      if (typeof OffscreenCanvas === "undefined") return null;
      const canvas = new OffscreenCanvas(source.width, source.height);
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      // An image texture is drawn as the file shows it (top row first): boa-ray flips as V-Ray does
      ctx.drawImage(source, 0, 0);
      bytes = new Uint8Array(await (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer());
    }
    if (!bytes) return null;
    const file = { name: `${ident(tex.uuid)}_${tex.version}.${ext}`, bytes };
    this.encoded.set(tex.uuid, { version: tex.version, file });
    return file;
  }
}
