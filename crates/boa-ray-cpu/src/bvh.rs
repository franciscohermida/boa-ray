//! A two-level binned-SAH bounding volume hierarchy: one tree per mesh over its triangles in object
//! space, and one tree over the scene's instances. A copy of a mesh costs one small record, not its
//! triangles again (20,000 copies of a 2,000-triangle mesh written out flat were 3.9 GB, more than a
//! browser worker can hold), and moving an object only rebuilds the top tree. The simple reference
//! implementation; the wide SIMD BVH (and Embree) replace the traversal when speed starts to matter.

use boa_ray_scene::Scene;
use glam::{Affine3A, Mat3, Vec3};
use rayon::prelude::*;
use std::cell::Cell;

thread_local! {
    /// Where the current sample is through the shutter, for instances that move. A thread renders one
    /// sample at a time, and only moving instances read it; threading a time through every ray and shadow
    /// test would cost each of the renders that have no motion blur.
    static SHUTTER: Cell<f32> = const { Cell::new(0.5) };
}

/// Sets where this thread's next rays are through the shutter, 0 to 1.
pub fn set_shutter(time: f32) {
    SHUTTER.with(|t| t.set(time));
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

/// A triangle as a hit needs it, in world space, made on demand ([`Bvh::triangle`]).
#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub v0: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub normal: Vec3,
    /// Shading normals at the three corners; the geometric normal when the mesh has none.
    pub normals: [Vec3; 3],
    pub material: u32,
    /// The scene mesh and its triangle, for looking up UVs.
    pub mesh: u32,
    pub prim: u32,
    /// Which of the scene's instances it is.
    pub instance: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    /// Which of [`Bvh`]'s instances, and which of its mesh's triangles.
    pub instance: u32,
    pub prim: u32,
    /// Barycentric coordinates of the hit: weights of the second and third corners.
    pub u: f32,
    pub v: f32,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    min: Vec3,
    max: Vec3,
    /// Leaf: first primitive; interior: index of the left child (the right one follows it).
    first: u32,
    /// Primitives in a leaf; 0 for an interior node.
    count: u32,
}

/// A triangle stored for Möller–Trumbore in its mesh's object space.
#[derive(Clone, Copy, Debug)]
struct Tri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    prim: u32,
}

/// One mesh's tree.
struct MeshTree {
    nodes: Vec<Node>,
    tris: Vec<Tri>,
}

/// One placement of a mesh.
struct Placed {
    to_world: Affine3A,
    /// Where it ends up by the end of the shutter, when it moves.
    to_world_end: Option<Affine3A>,
    to_object: Affine3A,
    /// Normals transform by the inverse transpose.
    normal_matrix: Mat3,
    /// Its transform mirrors, which turns a triangle's winding and so its edges' cross product inward.
    mirrored: bool,
    mesh: u32,
    /// The scene instance it comes from, for its materials.
    source: u32,
}

impl Placed {
    /// World to object at this thread's time through the shutter.
    #[inline]
    fn to_object_now(&self) -> Affine3A {
        match self.to_world_end {
            Some(_) => self.to_world_now().inverse(),
            None => self.to_object,
        }
    }

    #[inline]
    fn to_world_now(&self) -> Affine3A {
        match self.to_world_end {
            Some(end) => {
                let t = SHUTTER.with(Cell::get);
                let a = self.to_world;
                Affine3A {
                    matrix3: a.matrix3 + (end.matrix3 - a.matrix3) * t,
                    translation: a.translation + (end.translation - a.translation) * t,
                }
            }
            None => self.to_world,
        }
    }
}

pub struct Bvh {
    meshes: Vec<MeshTree>,
    placed: Vec<Placed>,
    top: Vec<Node>,
}

const BINS: usize = 16;
const LEAF_SIZE: usize = 4;
/// Past this depth a node splits in half by count, so no tree is deeper than this plus log₂ of its size
/// (62 for 4 billion leaves), within traversal's stacks of 64.
const MAX_SAH_DEPTH: u32 = 32;

impl Bvh {
    pub fn build(scene: &Scene) -> Bvh {
        let meshes = scene.meshes.par_iter().map(MeshTree::build).collect();
        Self::place(scene, meshes)
    }

    /// The tree for `scene` from this one, built for `previous`: a mesh that didn't change keeps its
    /// tree, and moved instances only rebuild the top. Returns whether anything changed.
    pub fn update(self, scene: &Scene, previous: &Scene) -> (Bvh, bool) {
        if scene.meshes == previous.meshes && scene.instances == previous.instances {
            return (self, false);
        }
        let mut old: Vec<Option<MeshTree>> = self.meshes.into_iter().map(Some).collect();
        let kept: Vec<Option<MeshTree>> = scene
            .meshes
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if previous.meshes.get(i) == Some(m) {
                    old.get_mut(i).and_then(Option::take)
                } else {
                    None
                }
            })
            .collect();
        let meshes = kept
            .into_par_iter()
            .zip(scene.meshes.par_iter())
            .map(|(tree, mesh)| tree.unwrap_or_else(|| MeshTree::build(mesh)))
            .collect();
        (Self::place(scene, meshes), true)
    }

    /// The top tree, over the scene's instances. An instance whose transform can't be inverted (scaled
    /// to nothing) has no surface to hit, and is left out.
    fn place(scene: &Scene, meshes: Vec<MeshTree>) -> Bvh {
        let mut placed = Vec::with_capacity(scene.instances.len());
        let mut boxes = Vec::with_capacity(scene.instances.len());
        for (source, inst) in scene.instances.iter().enumerate() {
            let Some(root) = meshes.get(inst.mesh).and_then(|m| m.nodes.first()) else {
                continue;
            };
            let linear = Mat3::from(inst.transform.matrix3);
            if linear.determinant().abs() < 1e-30 {
                continue;
            }
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for corner in 0..8 {
                let p = Vec3::new(
                    if corner & 1 == 0 {
                        root.min.x
                    } else {
                        root.max.x
                    },
                    if corner & 2 == 0 {
                        root.min.y
                    } else {
                        root.max.y
                    },
                    if corner & 4 == 0 {
                        root.min.z
                    } else {
                        root.max.z
                    },
                );
                for t in [Some(inst.transform), inst.transform_end]
                    .into_iter()
                    .flatten()
                {
                    let w = t.transform_point3(p);
                    min = min.min(w);
                    max = max.max(w);
                }
            }
            boxes.push((min, max));
            placed.push(Placed {
                to_world: inst.transform,
                to_world_end: inst.transform_end,
                to_object: inst.transform.inverse(),
                normal_matrix: linear.inverse().transpose(),
                mirrored: linear.determinant() < 0.0,
                mesh: inst.mesh as u32,
                source: source as u32,
            });
        }
        let (top, order) = build_tree(&boxes);
        let mut slots: Vec<Option<Placed>> = placed.into_iter().map(Some).collect();
        let placed = order.iter().filter_map(|&i| slots[i].take()).collect();
        Bvh {
            meshes,
            placed,
            top,
        }
    }

    /// The material at a hit, without making its triangle.
    pub fn material(&self, scene: &Scene, hit: &Hit) -> u32 {
        self.material_at(scene, hit.instance, hit.prim)
    }

    /// The material of a triangle of one of [`Bvh`]'s instances.
    pub fn material_at(&self, scene: &Scene, instance: u32, prim: u32) -> u32 {
        let placed = &self.placed[instance as usize];
        let inst = &scene.instances[placed.source as usize];
        scene.meshes[placed.mesh as usize]
            .face_slots
            .get(prim as usize)
            .and_then(|&slot| inst.slot_materials.get(slot as usize))
            .copied()
            .unwrap_or(inst.material) as u32
    }

    /// An axis of the object a hit landed on (0 x, 1 y, 2 z), in world space.
    pub fn object_axis(&self, hit: &Hit, axis: usize) -> Vec3 {
        let m = self.placed[hit.instance as usize].to_world.matrix3;
        Vec3::from([m.x_axis, m.y_axis, m.z_axis][axis.min(2)]).normalize_or(Vec3::Z)
    }

    /// The triangle a hit landed on, in world space.
    pub fn triangle(&self, scene: &Scene, hit: &Hit) -> Triangle {
        let placed = &self.placed[hit.instance as usize];
        let mesh = &scene.meshes[placed.mesh as usize];
        let k = hit.prim as usize;
        let to_world = placed.to_world_now();
        let [a, b, c] =
            mesh.triangles[k].map(|i| to_world.transform_point3(mesh.positions[i as usize]));
        let (e1, e2) = (b - a, c - a);
        let normal = e1.cross(e2).normalize_or_zero();
        let normal = if placed.mirrored { -normal } else { normal };
        let normals = match mesh.normal_indices.get(k) {
            Some(idx) => idx.map(|i| {
                mesh.normals
                    .get(i as usize)
                    .map(|n| (placed.normal_matrix * *n).normalize_or_zero())
                    .filter(|v| *v != Vec3::ZERO)
                    .unwrap_or(normal)
            }),
            None => [normal; 3],
        };
        Triangle {
            instance: placed.source,
            v0: a,
            e1,
            e2,
            normal,
            normals,
            material: self.material(scene, hit),
            mesh: placed.mesh,
            prim: hit.prim,
        }
    }

    /// The nearest hit with t in (0, t_max).
    pub fn intersect(&self, ray: &Ray, t_max: f32) -> Option<Hit> {
        if self.top.is_empty() {
            return None;
        }
        let inv = ray.dir.recip();
        let mut best: Option<Hit> = None;
        let mut t_best = t_max;
        let mut stack = [0u32; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let node = self.top[stack[sp] as usize];
            if slab(node.min, node.max, ray.origin, inv, t_best).is_none() {
                continue;
            }
            if node.count > 0 {
                for i in node.first..node.first + node.count {
                    let placed = &self.placed[i as usize];
                    // t stays the world ray's: the object-space direction isn't normalised
                    let to_object = placed.to_object_now();
                    let local = Ray {
                        origin: to_object.transform_point3(ray.origin),
                        dir: to_object.transform_vector3(ray.dir),
                    };
                    if let Some((t, prim, u, v)) =
                        self.meshes[placed.mesh as usize].intersect(&local, t_best)
                    {
                        t_best = t;
                        best = Some(Hit {
                            t,
                            instance: i,
                            prim,
                            u,
                            v,
                        });
                    }
                }
            } else {
                push_children(
                    &self.top, node.first, ray.origin, inv, t_best, &mut stack, &mut sp,
                );
            }
        }
        best
    }

    /// Whether the ray meets, before `t_max`, a surface `blocks` says stops it. Stops at the first one,
    /// in no particular order, and calls `blocks` once per surface passed through: shadow rays are most
    /// of a render's rays, and they don't need the nearest hit.
    pub fn any_hit(&self, ray: &Ray, t_max: f32, mut blocks: impl FnMut(&Hit) -> bool) -> bool {
        if self.top.is_empty() {
            return false;
        }
        let inv = ray.dir.recip();
        let mut stack = [0u32; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let node = self.top[stack[sp] as usize];
            if slab(node.min, node.max, ray.origin, inv, t_max).is_none() {
                continue;
            }
            if node.count > 0 {
                for i in node.first..node.first + node.count {
                    let placed = &self.placed[i as usize];
                    let to_object = placed.to_object_now();
                    let local = Ray {
                        origin: to_object.transform_point3(ray.origin),
                        dir: to_object.transform_vector3(ray.dir),
                    };
                    let mut on_hit = |t, prim, u, v| {
                        blocks(&Hit {
                            t,
                            instance: i,
                            prim,
                            u,
                            v,
                        })
                    };
                    if self.meshes[placed.mesh as usize].any_hit(&local, t_max, &mut on_hit) {
                        return true;
                    }
                }
            } else {
                stack[sp] = node.first;
                stack[sp + 1] = node.first + 1;
                sp += 2;
            }
        }
        false
    }
}

impl MeshTree {
    fn build(mesh: &boa_ray_scene::Mesh) -> MeshTree {
        let mut tris = Vec::with_capacity(mesh.triangles.len());
        let mut boxes = Vec::with_capacity(mesh.triangles.len());
        for (k, tri) in mesh.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|i| mesh.positions[i as usize]);
            let (e1, e2) = (b - a, c - a);
            if e1.cross(e2).length_squared() == 0.0 {
                continue;
            }
            tris.push(Tri {
                v0: a,
                e1,
                e2,
                prim: k as u32,
            });
            boxes.push((a.min(b).min(c), a.max(b).max(c)));
        }
        let (nodes, order) = build_tree(&boxes);
        let tris = order.iter().map(|&i| tris[i]).collect();
        MeshTree { nodes, tris }
    }

    fn any_hit(
        &self,
        ray: &Ray,
        t_max: f32,
        blocks: &mut impl FnMut(f32, u32, f32, f32) -> bool,
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv = ray.dir.recip();
        let mut stack = [0u32; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if slab(node.min, node.max, ray.origin, inv, t_max).is_none() {
                continue;
            }
            if node.count > 0 {
                for tri in &self.tris[node.first as usize..(node.first + node.count) as usize] {
                    if let Some((t, u, v)) = intersect_triangle(tri, ray, t_max)
                        && blocks(t, tri.prim, u, v)
                    {
                        return true;
                    }
                }
            } else {
                stack[sp] = node.first;
                stack[sp + 1] = node.first + 1;
                sp += 2;
            }
        }
        false
    }

    /// The nearest hit with t in (0, t_max): (t, triangle, u, v).
    fn intersect(&self, ray: &Ray, t_max: f32) -> Option<(f32, u32, f32, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = ray.dir.recip();
        let mut best = None;
        let mut t_best = t_max;
        let mut stack = [0u32; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if slab(node.min, node.max, ray.origin, inv, t_best).is_none() {
                continue;
            }
            if node.count > 0 {
                for tri in &self.tris[node.first as usize..(node.first + node.count) as usize] {
                    if let Some((t, u, v)) = intersect_triangle(tri, ray, t_best) {
                        t_best = t;
                        best = Some((t, tri.prim, u, v));
                    }
                }
            } else {
                push_children(
                    &self.nodes,
                    node.first,
                    ray.origin,
                    inv,
                    t_best,
                    &mut stack,
                    &mut sp,
                );
            }
        }
        best
    }
}

/// Pushes the children of an interior node the ray enters, the farther first so the nearer is visited
/// first.
#[inline]
fn push_children(
    nodes: &[Node],
    left: u32,
    origin: Vec3,
    inv: Vec3,
    t_max: f32,
    stack: &mut [u32; 64],
    sp: &mut usize,
) {
    let (l, r) = (left, left + 1);
    let tl = slab(
        nodes[l as usize].min,
        nodes[l as usize].max,
        origin,
        inv,
        t_max,
    );
    let tr = slab(
        nodes[r as usize].min,
        nodes[r as usize].max,
        origin,
        inv,
        t_max,
    );
    match (tl, tr) {
        (Some(a), Some(b)) => {
            let (near, far) = if a <= b { (l, r) } else { (r, l) };
            stack[*sp] = far;
            stack[*sp + 1] = near;
            *sp += 2;
        }
        (Some(_), None) => {
            stack[*sp] = l;
            *sp += 1;
        }
        (None, Some(_)) => {
            stack[*sp] = r;
            *sp += 1;
        }
        (None, None) => {}
    }
}

/// A tree over primitives by their boxes: the nodes, and the order the leaves' `first` and `count` index.
fn build_tree(boxes: &[(Vec3, Vec3)]) -> (Vec<Node>, Vec<usize>) {
    let mut nodes = Vec::with_capacity(boxes.len() * 2);
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    if boxes.is_empty() {
        return (nodes, order);
    }
    let centroids: Vec<Vec3> = boxes.iter().map(|(a, b)| (*a + *b) * 0.5).collect();
    let blank = Node {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
        first: 0,
        count: 0,
    };
    nodes.push(blank);
    let mut stack = vec![(0usize, 0usize, boxes.len(), 0u32)];
    while let Some((node, start, end, depth)) = stack.pop() {
        let (min, max) = bounds(boxes, &order[start..end]);
        nodes[node].min = min;
        nodes[node].max = max;
        let count = end - start;
        let split = if count <= LEAF_SIZE {
            None
        } else {
            sah_split(boxes, &centroids, &order[start..end], min, max)
        };
        let Some((axis, pos)) = split else {
            nodes[node].first = start as u32;
            nodes[node].count = count as u32;
            continue;
        };
        let slice = &mut order[start..end];
        let mut i = 0;
        for j in 0..slice.len() {
            if centroids[slice[j]][axis] < pos {
                slice.swap(i, j);
                i += 1;
            }
        }
        let mid = if i == 0 || i == count || depth >= MAX_SAH_DEPTH {
            start + count / 2
        } else {
            start + i
        };
        let left = nodes.len();
        nodes.push(blank);
        nodes.push(blank);
        nodes[node].first = left as u32;
        stack.push((left, start, mid, depth + 1));
        stack.push((left + 1, mid, end, depth + 1));
    }
    nodes.shrink_to_fit();
    (nodes, order)
}

fn bounds(boxes: &[(Vec3, Vec3)], idx: &[usize]) -> (Vec3, Vec3) {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for &i in idx {
        min = min.min(boxes[i].0);
        max = max.max(boxes[i].1);
    }
    (min, max)
}

fn area(min: Vec3, max: Vec3) -> f32 {
    let d = (max - min).max(Vec3::ZERO);
    2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
}

/// The best split plane by the surface area heuristic over binned centroids, or None when a leaf is
/// cheaper.
fn sah_split(
    boxes: &[(Vec3, Vec3)],
    centroids: &[Vec3],
    idx: &[usize],
    min: Vec3,
    max: Vec3,
) -> Option<(usize, f32)> {
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for &i in idx {
        cmin = cmin.min(centroids[i]);
        cmax = cmax.max(centroids[i]);
    }
    let mut best: Option<(f32, usize, f32)> = None;
    for axis in 0..3 {
        let extent = cmax[axis] - cmin[axis];
        if extent <= 0.0 {
            continue;
        }
        let mut bins = [(
            Vec3::splat(f32::INFINITY),
            Vec3::splat(f32::NEG_INFINITY),
            0usize,
        ); BINS];
        for &i in idx {
            let b =
                (((centroids[i][axis] - cmin[axis]) / extent * BINS as f32) as usize).min(BINS - 1);
            bins[b].0 = bins[b].0.min(boxes[i].0);
            bins[b].1 = bins[b].1.max(boxes[i].1);
            bins[b].2 += 1;
        }
        for split in 1..BINS {
            let side = |range: std::ops::Range<usize>| {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                let mut n = 0;
                for b in &bins[range] {
                    if b.2 > 0 {
                        lo = lo.min(b.0);
                        hi = hi.max(b.1);
                        n += b.2;
                    }
                }
                (area(lo, hi), n)
            };
            let (al, nl) = side(0..split);
            let (ar, nr) = side(split..BINS);
            if nl == 0 || nr == 0 {
                continue;
            }
            let cost = al * nl as f32 + ar * nr as f32;
            if best.is_none_or(|b| cost < b.0) {
                best = Some((cost, axis, cmin[axis] + extent * split as f32 / BINS as f32));
            }
        }
    }
    let (cost, axis, pos) = best?;
    // Splitting costs a traversal step; keep the leaf when that doesn't pay
    let leaf_cost = area(min, max) * idx.len() as f32;
    (cost < leaf_cost).then_some((axis, pos))
}

#[inline]
fn slab(min: Vec3, max: Vec3, origin: Vec3, inv: Vec3, t_max: f32) -> Option<f32> {
    let t0 = (min - origin) * inv;
    let t1 = (max - origin) * inv;
    let near = t0.min(t1).max_element().max(0.0);
    let far = t0.max(t1).min_element().min(t_max);
    (near <= far).then_some(near)
}

#[inline]
fn intersect_triangle(t: &Tri, ray: &Ray, t_max: f32) -> Option<(f32, f32, f32)> {
    let p = ray.dir.cross(t.e2);
    let det = t.e1.dot(p);
    // Exactly zero only: the object's own scale sets det's size, so no fixed threshold is safe
    if det == 0.0 {
        return None;
    }
    let inv = 1.0 / det;
    let s = ray.origin - t.v0;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(t.e1);
    let v = ray.dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let dist = t.e2.dot(q) * inv;
    (dist > 0.0 && dist < t_max).then_some((dist, u, v))
}
