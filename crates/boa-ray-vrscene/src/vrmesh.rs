//! Reads the geometry of V-Ray's proxy files (`.vrmesh`). The container: a header, then each voxel's
//! channels, then a table of what voxels each frame has. A voxel is a chunk of the mesh with indices of
//! its own; each channel is a list of fixed-size elements, usually zlib-compressed.

use std::io::Read;

const GEOMETRY_VOXEL: u32 = 1;
const COMPRESSED: u32 = 16;
const VERT_GEOM: u16 = 0;
const FACE_TOPO: u16 = 1;
const VERT_NORMAL: u16 = 4;
const VERT_NORMAL_TOPO: u16 = 5;
const FACE_INFO: u16 = 6;
const VERT_TEX: u16 = 1000;
const VERT_TEX_TOPO: u16 = 2000;

/// One frame's geometry, all voxels joined.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VrMesh {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// Empty when the file has none.
    pub normals: Vec<[f32; 3]>,
    pub normal_faces: Vec<[u32; 3]>,
    pub channels: Vec<MapChannel>,
    /// Each face's material ID; empty when the file has none.
    pub face_ids: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapChannel {
    pub id: u32,
    pub uvw: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or_else(|| format!("ends early at byte {}", self.at))?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(self.u32()? as u64 | (self.u32()? as u64) << 32)
    }
}

fn vectors(data: &[u8]) -> Vec<[f32; 3]> {
    data.as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            std::array::from_fn(|k| f32::from_le_bytes(c[k * 4..k * 4 + 4].try_into().unwrap()))
        })
        .collect()
}

fn triples(data: &[u8], base: u32) -> Vec<[u32; 3]> {
    data.as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            std::array::from_fn(|k| {
                u32::from_le_bytes(c[k * 4..k * 4 + 4].try_into().unwrap()) + base
            })
        })
        .collect()
}

/// The first frame's geometry.
pub fn read(bytes: &[u8]) -> Result<VrMesh, String> {
    let mut r = Reader { bytes, at: 0 };
    if r.take(7)? != b"vrmesh\0" {
        return Err("isn't a .vrmesh file".into());
    }
    let _version = r.u32()?;
    let table = r.u64()? as usize;
    let mut t = Reader {
        bytes,
        at: table.min(bytes.len()),
    };
    let voxels = t.u32()?;
    let mut mesh = VrMesh::default();
    for _ in 0..voxels {
        let offset = t.u64()? as usize;
        t.take(24)?;
        if t.u32()? & GEOMETRY_VOXEL != 0 {
            voxel(bytes, offset, &mut mesh)?;
        }
    }
    check(&mesh)?;
    Ok(mesh)
}

/// Every index lands on a point: a file that says otherwise is refused rather than read past its end.
fn check(m: &VrMesh) -> Result<(), String> {
    let within = |faces: &[[u32; 3]], len: usize, what: &str| match faces
        .iter()
        .flatten()
        .find(|&&i| i as usize >= len)
    {
        Some(i) => Err(format!("a {what} index ({i}) past the {len} it has")),
        None => Ok(()),
    };
    within(&m.faces, m.positions.len(), "triangle")?;
    if !m.normals.is_empty() {
        within(&m.normal_faces, m.normals.len(), "normal")?;
    }
    for c in &m.channels {
        within(&c.faces, c.uvw.len(), "map channel")?;
    }
    Ok(())
}

fn voxel(bytes: &[u8], offset: usize, mesh: &mut VrMesh) -> Result<(), String> {
    let mut r = Reader { bytes, at: offset };
    let count = r.u32()?;
    let mut headers = Vec::new();
    for _ in 0..count {
        let element = r.u32()? as usize;
        let elements = r.u32()? as usize;
        let id = r.u16()?;
        let depends = r.u16()?;
        let flags = r.u32()?;
        headers.push((element, elements, id, depends, flags));
    }
    let mut data = Vec::new();
    for &(element, elements, _, _, flags) in &headers {
        let size = element.saturating_mul(elements);
        let body = if flags & COMPRESSED != 0 {
            let packed = r.u32()? as usize;
            // At most what the header says, and a capacity no bigger than the file could unzip to
            let mut out = Vec::with_capacity(size.min(packed.saturating_mul(64)));
            flate2::read::ZlibDecoder::new(r.take(packed)?)
                .take(size as u64)
                .read_to_end(&mut out)
                .map_err(|e| format!("a channel doesn't unzip: {e}"))?;
            out
        } else {
            r.take(size)?.to_vec()
        };
        data.push(body);
    }
    let of = |wanted: u16| headers.iter().position(|h| h.2 == wanted).map(|i| &data[i]);
    let base = mesh.positions.len() as u32;
    let positions = of(VERT_GEOM).map(|d| vectors(d)).unwrap_or_default();
    let faces = of(FACE_TOPO).map(|d| triples(d, base)).unwrap_or_default();
    let face_base = mesh.faces.len();
    let new_faces = faces.len();
    mesh.positions.extend(positions);
    mesh.faces.extend(faces);
    if let Some(n) = of(VERT_NORMAL) {
        // Faces from before this voxel that had none would be misaligned: keep them level
        mesh.normal_faces.resize(face_base, [0; 3]);
        let normal_base = mesh.normals.len() as u32;
        mesh.normals.extend(vectors(n));
        match of(VERT_NORMAL_TOPO) {
            Some(t) => mesh.normal_faces.extend(triples(t, normal_base)),
            None => mesh.normal_faces.extend(
                mesh.faces[face_base..]
                    .iter()
                    .map(|f| f.map(|i| i - base + normal_base)),
            ),
        }
    }
    if let Some(info) = of(FACE_INFO) {
        mesh.face_ids.resize(face_base, 0);
        let element = headers
            .iter()
            .find(|h| h.2 == FACE_INFO)
            .map_or(4, |h| h.0.max(4));
        mesh.face_ids.extend(
            info.chunks_exact(element)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        );
    }
    for &(_, _, id, depends, _) in &headers {
        if !(VERT_TEX..VERT_TEX_TOPO).contains(&id) {
            continue;
        }
        let number = (id - VERT_TEX) as u32;
        let at = mesh
            .channels
            .iter()
            .position(|c| c.id == number)
            .unwrap_or_else(|| {
                mesh.channels.push(MapChannel {
                    id: number,
                    ..MapChannel::default()
                });
                mesh.channels.len() - 1
            });
        let channel = &mut mesh.channels[at];
        channel.faces.resize(face_base, [0; 3]);
        let uv_base = channel.uvw.len() as u32;
        channel
            .uvw
            .extend(of(id).map(|d| vectors(d)).unwrap_or_default());
        match of(depends).filter(|_| depends != FACE_TOPO) {
            Some(t) => channel.faces.extend(triples(t, uv_base)),
            None => channel.faces.extend(
                mesh.faces[face_base..face_base + new_faces]
                    .iter()
                    .map(|f| f.map(|i| i - base + uv_base)),
            ),
        }
    }
    Ok(())
}
