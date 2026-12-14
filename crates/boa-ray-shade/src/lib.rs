//! boa-ray's shading maths: the core material, microfacet distributions, Fresnel and sampling.
//!
//! `no_std`, no `dyn`, no recursion, plain data in and out, so the same code can later compile for
//! the GPU backend. Directions passed to a BSDF are in its local frame: the shading
//! normal is +Z, and both directions point away from the surface.

#![no_std]

pub mod albedo;
pub mod material;
pub mod microfacet;
pub mod sampling;
pub mod sheen;
pub mod thin_film;

pub use glam::{Vec2, Vec3};
pub use material::{BsdfSample, Layering, Lobe, Material, ReflectionModel};

/// An orthonormal frame around a normal, for moving directions into and out of local space.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub t: Vec3,
    pub b: Vec3,
    pub n: Vec3,
}

impl Frame {
    /// Duff et al. 2017, "Building an Orthonormal Basis, Revisited".
    pub fn from_normal(n: Vec3) -> Frame {
        let sign = 1.0f32.copysign(n.z);
        let a = -1.0 / (sign + n.z);
        let b = n.x * n.y * a;
        Frame {
            t: Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x),
            b: Vec3::new(b, sign + n.y * n.y * a, -n.y),
            n,
        }
    }

    /// A frame whose `t` lies along `tangent`, for anisotropic reflection; `from_normal`'s if the
    /// tangent is along the normal.
    pub fn with_tangent(n: Vec3, tangent: Vec3) -> Frame {
        let t = tangent - n * n.dot(tangent);
        let len = t.length();
        if len < 1e-6 {
            return Frame::from_normal(n);
        }
        let t = t / len;
        Frame {
            t,
            b: n.cross(t),
            n,
        }
    }

    pub fn to_local(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.dot(self.t), v.dot(self.b), v.dot(self.n))
    }

    pub fn to_world(&self, v: Vec3) -> Vec3 {
        self.t * v.x + self.b * v.y + self.n * v.z
    }
}

/// Luminance of linear Rec.709 / sRGB primaries.
pub fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// `f32` maths that `core` lacks without `std`, through libm so CPU and GPU builds agree.
#[allow(dead_code)] // unused where std provides the methods (tests, glam with std)
pub(crate) trait FloatExt {
    fn sqrt(self) -> Self;
}

impl FloatExt for f32 {
    fn sqrt(self) -> f32 {
        libm::sqrtf(self)
    }
}
