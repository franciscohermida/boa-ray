//! Geometry made finer before rendering: Catmull-Clark subdivision and displacement, to the edge length a
//! scene asks for. All of a mesh goes to one level, so nothing cracks between triangles that chose
//! differently; a mesh with a few big triangles close by costs more than V-Ray's per-edge rates would.

use std::collections::HashMap;

use boa_ray_scene::{Mesh, Refine, Scene, UvChannel};
use glam::Vec3;

use crate::texture;

/// The most triangles one mesh may grow to, so a small edge length on a big mesh doesn't take the machine:
/// fewer in the browser, where every worker refines its own copy in a 4 GB memory.
#[cfg(not(target_arch = "wasm32"))]
const MOST_TRIANGLES: u64 = 8_000_000;
#[cfg(target_arch = "wasm32")]
const MOST_TRIANGLES: u64 = 1_000_000;

/// Replaces every mesh that asks to be refined with its finer version; the render then sees plain meshes.
pub fn refine(scene: &mut Scene) {
    for m in 0..scene.meshes.len() {
        let Some(r) = scene.meshes[m].refine.clone() else {
            continue;
        };
        let (level, capped) = level_for(scene, m, &r);
        if capped {
            scene.warnings.push(format!(
                "{}: subdivided less than its edge length asks, to stay under {MOST_TRIANGLES} triangles",
                scene.meshes[m].name
            ));
        }
        let finer = refined(scene, &scene.meshes[m], &r, level);
        scene.meshes[m] = finer;
    }
}

/// How many times to halve edges, and whether the triangle budget stopped it short.
fn level_for(scene: &Scene, m: usize, r: &Refine) -> (u32, bool) {
    let mesh = &scene.meshes[m];
    let cam = &scene.camera;
    let scale = match cam.ortho_width {
        Some(width) => scene.width as f32 / width,
        None => 0.5 * scene.width as f32 / cam.tan_half_fov,
    };
    let mut longest = 0.0f32;
    // Instanced many times, its first copies decide: the cost stays with the mesh, not its copies
    for instance in scene.instances.iter().filter(|i| i.mesh == m).take(16) {
        for t in &mesh.triangles {
            let p = t.map(|i| {
                instance
                    .transform
                    .transform_point3(mesh.positions[i as usize])
            });
            let at = |k: usize| (p[k] - p[(k + 1) % 3]).length();
            let edge = at(0).max(at(1)).max(at(2));
            longest = longest.max(if r.view_dependent {
                let middle = (p[0] + p[1] + p[2]) / 3.0;
                let distance = match cam.ortho_width {
                    Some(_) => 1.0,
                    None => (middle - cam.origin).length().max(1e-3),
                };
                edge * scale / distance
            } else {
                edge
            });
        }
    }
    let wanted = match r.fixed_divisions {
        Some(d) => (d.max(1) as f32).log2().ceil() as u32,
        None => (longest / r.edge_length.max(1e-3)).max(1.0).log2().ceil() as u32,
    };
    let most = (r.max_subdivs.max(1) as f32).log2().floor() as u32;
    let wanted = wanted.min(most);
    let mut level = wanted;
    while level > 0 && (mesh.triangles.len() as u64) << (2 * level.min(30)) > MOST_TRIANGLES {
        level -= 1;
    }
    (level, level < wanted)
}

/// Triangles with everything per corner, so splitting them needs no index bookkeeping.
#[derive(Default)]
struct Soup {
    p: Vec<[Vec3; 3]>,
    n: Vec<[Vec3; 3]>,
    uv: Vec<(u32, Vec<[Vec3; 3]>)>,
    slot: Vec<u32>,
}

fn refined(scene: &Scene, mesh: &Mesh, r: &Refine, level: u32) -> Mesh {
    let mut soup = if r.catmull_clark {
        catmull_clark(mesh, level)
    } else {
        let mut s = from_mesh(mesh);
        for _ in 0..level {
            s = split(&s);
        }
        s
    };
    // Where normals aren't known, or are split but the surface must stay closed
    if r.catmull_clark || mesh.normals.is_empty() || r.keep_continuity {
        smooth_normals(&mut soup);
    }
    if let Some(d) = &r.displacement {
        displace(scene, &mut soup, d);
    }
    if r.catmull_clark || r.displacement.is_some() || mesh.normals.is_empty() {
        smooth_normals(&mut soup);
    }
    to_mesh(mesh, soup)
}

fn from_mesh(mesh: &Mesh) -> Soup {
    let mut s = Soup::default();
    let corners =
        |t: &[u32; 3], v: &[Vec3]| t.map(|i| v.get(i as usize).copied().unwrap_or(Vec3::ZERO));
    for (k, t) in mesh.triangles.iter().enumerate() {
        s.p.push(corners(t, &mesh.positions));
        s.n.push(match mesh.normal_indices.get(k) {
            Some(n) => corners(n, &mesh.normals),
            None => [Vec3::ZERO; 3],
        });
        s.slot.push(mesh.face_slots.get(k).copied().unwrap_or(0));
    }
    for c in &mesh.uv_channels {
        s.uv.push((
            c.id,
            (0..mesh.triangles.len())
                .map(|k| match c.indices.get(k) {
                    Some(i) => corners(i, &c.uvw),
                    None => [Vec3::ZERO; 3],
                })
                .collect(),
        ));
    }
    s
}

/// One triangle into four, at its edges' middles.
fn split(s: &Soup) -> Soup {
    let four = |[a, b, c]: [Vec3; 3]| {
        let (ab, bc, ca) = ((a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5);
        [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    };
    let mut out = Soup {
        p: s.p.iter().flat_map(|t| four(*t)).collect(),
        n: s.n
            .iter()
            .flat_map(|t| four(*t).map(|c| c.map(|v| v.normalize_or_zero())))
            .collect(),
        uv: Vec::new(),
        slot: s.slot.iter().flat_map(|k| [*k; 4]).collect(),
    };
    for (id, c) in &s.uv {
        out.uv
            .push((*id, c.iter().flat_map(|t| four(*t)).collect()));
    }
    out
}

/// A polygon of the cage: its corners, with what each carries per map channel.
struct Face {
    v: Vec<u32>,
    uv: Vec<Vec<Vec3>>,
    slot: u32,
}

/// The polygons the triangles came from: triangles sharing a hidden edge are one polygon, whose outline is
/// walked along the edges that aren't.
fn polygons(mesh: &Mesh) -> Vec<Face> {
    let count = mesh.triangles.len();
    let mut parent: Vec<usize> = (0..count).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut directed = HashMap::new();
    for (k, t) in mesh.triangles.iter().enumerate() {
        for e in 0..3 {
            directed.insert((t[e], t[(e + 1) % 3]), k);
        }
    }
    for (k, t) in mesh.triangles.iter().enumerate() {
        for e in 0..3 {
            if !mesh.edge_visible(k, e)
                && let Some(&other) = directed.get(&(t[(e + 1) % 3], t[e]))
            {
                let (a, b) = (root(&mut parent, k), root(&mut parent, other));
                parent[a] = b;
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for k in 0..count {
        groups.entry(root(&mut parent, k)).or_default().push(k);
    }
    let corner_uv = |k: usize, corner: usize| -> Vec<Vec3> {
        mesh.uv_channels
            .iter()
            .map(|c| {
                c.indices
                    .get(k)
                    .and_then(|i| c.uvw.get(i[corner] as usize))
                    .copied()
                    .unwrap_or(Vec3::ZERO)
            })
            .collect()
    };
    let channels = mesh.uv_channels.len();
    let one = |k: usize| {
        let t = mesh.triangles[k];
        let at: Vec<Vec<Vec3>> = (0..3).map(|c| corner_uv(k, c)).collect();
        Face {
            v: t.to_vec(),
            uv: (0..channels)
                .map(|ch| at.iter().map(|c| c[ch]).collect())
                .collect(),
            slot: mesh.face_slots.get(k).copied().unwrap_or(0),
        }
    };
    let mut keys: Vec<usize> = groups.keys().copied().collect();
    keys.sort_unstable();
    let mut faces = Vec::new();
    for key in keys {
        let group = &groups[&key];
        if group.len() == 1 {
            faces.push(one(group[0]));
            continue;
        }
        // From each corner, the outline's next corner
        let mut next = HashMap::new();
        for &k in group {
            let t = mesh.triangles[k];
            for e in 0..3 {
                if mesh.edge_visible(k, e) {
                    next.insert(t[e], (t[(e + 1) % 3], k, e));
                }
            }
        }
        let start = next.keys().copied().min();
        let mut loop_v = Vec::new();
        let mut loop_uv: Vec<Vec<Vec3>> = vec![Vec::new(); channels];
        let mut at = start;
        while let Some(v) = at {
            let Some(&(to, k, e)) = next.get(&v) else {
                break;
            };
            loop_v.push(v);
            for (ch, list) in loop_uv.iter_mut().enumerate() {
                list.push(corner_uv(k, e)[ch]);
            }
            at = (Some(to) != start && loop_v.len() <= next.len()).then_some(to);
        }
        if loop_v.len() == next.len() && loop_v.len() >= 3 {
            faces.push(Face {
                v: loop_v,
                uv: loop_uv,
                slot: mesh.face_slots.get(group[0]).copied().unwrap_or(0),
            });
        } else {
            faces.extend(group.iter().map(|&k| one(k)));
        }
    }
    faces
}

/// One step of Catmull-Clark: every polygon becomes a quad per corner.
fn catmull_clark_step(positions: &[Vec3], faces: &[Face]) -> (Vec<Vec3>, Vec<Face>) {
    let face_point: Vec<Vec3> = faces
        .iter()
        .map(|f| f.v.iter().map(|&v| positions[v as usize]).sum::<Vec3>() / f.v.len() as f32)
        .collect();
    // Each edge: the faces beside it
    let mut edges: HashMap<(u32, u32), (u32, Vec3, u32)> = HashMap::new();
    let mut next_index = positions.len() as u32;
    for (fi, f) in faces.iter().enumerate() {
        for k in 0..f.v.len() {
            let (a, b) = (f.v[k], f.v[(k + 1) % f.v.len()]);
            let e = edges.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let at = next_index;
                next_index += 1;
                (at, Vec3::ZERO, 0)
            });
            e.1 += face_point[fi];
            e.2 += 1;
        }
    }
    let mut out = vec![Vec3::ZERO; next_index as usize + faces.len()];
    // What gathers at each vertex: faces, edges' middles and, on a border, its border neighbours
    let mut around_faces = vec![(Vec3::ZERO, 0u32); positions.len()];
    let mut around_edges = vec![(Vec3::ZERO, 0u32); positions.len()];
    let mut border = vec![(Vec3::ZERO, 0u32); positions.len()];
    for (fi, f) in faces.iter().enumerate() {
        for &v in &f.v {
            let g = &mut around_faces[v as usize];
            g.0 += face_point[fi];
            g.1 += 1;
        }
    }
    for (&(a, b), &(at, sum, n)) in &edges {
        let (pa, pb) = (positions[a as usize], positions[b as usize]);
        out[at as usize] = if n >= 2 {
            (pa + pb + sum) / (2.0 + n as f32)
        } else {
            (pa + pb) * 0.5
        };
        for (v, other) in [(a, pb), (b, pa)] {
            let g = &mut around_edges[v as usize];
            g.0 += (positions[v as usize] + other) * 0.5;
            g.1 += 1;
            if n < 2 {
                let g = &mut border[v as usize];
                g.0 += other;
                g.1 += 1;
            }
        }
    }
    for (v, p) in positions.iter().enumerate() {
        let n = around_faces[v].1 as f32;
        out[v] = if border[v].1 >= 2 {
            (border[v].0 + *p * 6.0) / 8.0
        } else if n > 0.0 {
            (around_faces[v].0 / n + around_edges[v].0 / n * 2.0 + *p * (n - 3.0)) / n
        } else {
            *p
        };
    }
    let first_face = next_index as usize;
    for (fi, p) in face_point.iter().enumerate() {
        out[first_face + fi] = *p;
    }
    let mut quads = Vec::with_capacity(faces.len() * 4);
    for (fi, f) in faces.iter().enumerate() {
        let n = f.v.len();
        let middle = (first_face + fi) as u32;
        let edge_at = |k: usize| {
            let (a, b) = (f.v[k], f.v[(k + 1) % n]);
            edges[&(a.min(b), a.max(b))].0
        };
        for k in 0..n {
            let before = (k + n - 1) % n;
            quads.push(Face {
                v: vec![f.v[k], edge_at(k), middle, edge_at(before)],
                uv: f
                    .uv
                    .iter()
                    .map(|c| {
                        let avg = c.iter().sum::<Vec3>() / n as f32;
                        vec![
                            c[k],
                            (c[k] + c[(k + 1) % n]) * 0.5,
                            avg,
                            (c[before] + c[k]) * 0.5,
                        ]
                    })
                    .collect(),
                slot: f.slot,
            });
        }
    }
    (out, quads)
}

fn catmull_clark(mesh: &Mesh, level: u32) -> Soup {
    let mut positions = mesh.positions.clone();
    let mut faces = polygons(mesh);
    for _ in 0..level {
        (positions, faces) = catmull_clark_step(&positions, &faces);
    }
    let mut s = Soup {
        uv: mesh
            .uv_channels
            .iter()
            .map(|c| (c.id, Vec::new()))
            .collect(),
        ..Soup::default()
    };
    for f in &faces {
        for k in 1..f.v.len().saturating_sub(1) {
            let corners = [0, k, k + 1];
            s.p.push(corners.map(|c| positions[f.v[c] as usize]));
            s.n.push([Vec3::ZERO; 3]);
            s.slot.push(f.slot);
            for (ch, list) in f.uv.iter().enumerate() {
                s.uv[ch].1.push(corners.map(|c| list[c]));
            }
        }
    }
    s
}

fn bits(p: Vec3) -> [u32; 3] {
    [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
}

/// Normals from the surface itself: by area, over all that meet at a point.
fn smooth_normals(s: &mut Soup) {
    let mut sum: HashMap<[u32; 3], Vec3> = HashMap::with_capacity(s.p.len());
    for t in &s.p {
        let n = (t[1] - t[0]).cross(t[2] - t[0]);
        for c in t {
            *sum.entry(bits(*c)).or_insert(Vec3::ZERO) += n;
        }
    }
    for (t, n) in s.p.iter().zip(s.n.iter_mut()) {
        *n = t.map(|c| sum[&bits(c)].normalize_or(Vec3::Z));
    }
}

fn displace(scene: &Scene, s: &mut Soup, d: &boa_ray_scene::Displacement) {
    for k in 0..s.p.len() {
        for c in 0..3 {
            let (p, n) = (s.p[k][c], s.n[k][c]);
            let channels = &s.uv;
            let uv = |channel: u32| {
                if channel == boa_ray_scene::CHANNEL_OBJECT || channel == boa_ray_scene::CHANNEL_WORLD {
                    return Some(p);
                }
                channels
                    .iter()
                    .find(|(id, _)| *id == channel)
                    .map(|(_, list)| list[k][c])
            };
            let shading = texture::Shading {
                uv: &uv,
                footprint: &|_| None,
                point_footprint: None,
                object_position: p,
                object_normal: n,
                world_position: p,
                world_normal: n,
                view: n,
                barycentric: [1.0, 0.0, 0.0],
                edge_heights: [f32::INFINITY; 3],
                edge_hidden: [false; 3],
                face_id: s.slot[k],
                object_id: 0,
                camera: scene.camera.origin,
                occluded: None,
            };
            let height = texture::eval(scene, d.texture, &shading).element_sum() / 3.0;
            s.p[k][c] = p + n * (height * d.amount + d.shift);
        }
    }
}

fn to_mesh(source: &Mesh, s: Soup) -> Mesh {
    let mut index: HashMap<[u32; 3], u32> = HashMap::with_capacity(s.p.len());
    let (mut positions, mut normals) = (Vec::new(), Vec::new());
    let mut triangles = Vec::with_capacity(s.p.len());
    for (t, n) in s.p.iter().zip(&s.n) {
        let mut tri = [0u32; 3];
        for c in 0..3 {
            tri[c] = *index.entry(bits(t[c])).or_insert_with(|| {
                positions.push(t[c]);
                normals.push(n[c]);
                positions.len() as u32 - 1
            });
        }
        triangles.push(tri);
    }
    let uv_channels =
        s.uv.into_iter()
            .map(|(id, corners)| UvChannel {
                id,
                indices: (0..corners.len() as u32)
                    .map(|k| [k * 3, k * 3 + 1, k * 3 + 2])
                    .collect(),
                uvw: corners.into_iter().flatten().collect(),
            })
            .collect();
    Mesh {
        name: source.name.clone(),
        normal_indices: triangles.clone(),
        positions,
        normals,
        triangles,
        uv_channels,
        face_slots: if source.face_slots.is_empty() {
            Vec::new()
        } else {
            s.slot
        },
        edge_visibility: Vec::new(),
        refine: None,
    }
}
