//! The core material, in VRayMtl's own layering: a diffuse base under a GGX reflection that can be
//! dielectric or metal, with refraction, a sheen and a coat over it.
//!
//! The way the layers take energy from each other follows Chaos's MIT-licensed reference
//! (github.com/ChaosGroup/vraymtl_glsl, `initVRayMtlContext`): reflection dims refraction and diffuse by
//! its colour times Fresnel at the viewing angle; refraction takes its share of what's left from the
//! diffuse; a sheen dims the diffuse by its directional albedo; a coat dims everything below it once.
//! It differs from the reference in two places (see [`glossy_cos`] and `eval_lobes`).

use core::f32::consts::PI;

use glam::{Vec2, Vec3};

#[allow(unused_imports)]
use crate::FloatExt;

use crate::microfacet::{Ggx, Gtr, fresnel_conductor, fresnel_dielectric, gulbrandsen_nk2};
use crate::sampling::{cosine_hemisphere, cosine_hemisphere_pdf, uniform_hemisphere};
use crate::{sheen, thin_film};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layering {
    /// VRayMtl's default mode, as Chaos's reference implementation defines it: the specular lobe is
    /// weighted as a whole by its colour times Fresnel at the viewing angle (blended towards a
    /// conductor Fresnel by metalness), and the base is dimmed per channel by the same dielectric
    /// weight: `base × (1 − metalness) × (1 − specular_color × F(n·v))`. Shadowing is separable Smith.
    FresnelDimming,
    /// VRayMtl's OpenPBR mode (`option_shading_model` 1), as the OpenPBR 1.1 specification layers it, with
    /// its non-reciprocal albedo scaling: fuzz over coat over a base that is a metal (F82-tint Fresnel) or a
    /// dielectric whose specular reflection dims what's below it. The diffuse stays V-Ray's own
    /// Oren-Nayar (not OpenPBR's EON, which is brighter), the coat darkens and tints what's below it, and
    /// `specular_weight` modulates the dielectric's IOR.
    OpenPbr,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Diffuse albedo, linear RGB. For metals, the reflectivity at normal incidence.
    pub base_color: Vec3,
    /// Oren–Nayar roughness of the diffuse (0 is Lambert).
    pub diffuse_roughness: f32,
    /// Specular tint and weight, linear RGB (V-Ray's reflect colour). For metals, the edge tint.
    pub specular_color: Vec3,
    /// Perceptual roughness; GGX α = roughness².
    pub specular_roughness: f32,
    pub specular_ior: f32,
    /// 0 dielectric, 1 metal.
    pub metalness: f32,
    /// Stretches the reflection along the frame's tangent, −1 to 1 (V-Ray's `anisotropy`): the frame
    /// passed in must then be built on the surface's tangent.
    pub anisotropy: f32,
    /// Restore the energy single-scattering GGX loses on rough surfaces (V-Ray's GTR energy
    /// compensation), by Turquin's method.
    pub energy_compensation: bool,
    pub layering: Layering,
    /// OpenPBR's `specular_weight` (V-Ray's `reflect_weight` in that mode).
    pub specular_weight: f32,
    /// OpenPBR's `coat_darkening`: how much of the physical darkening under a coat is kept.
    pub coat_darkening: f32,
    /// OpenPBR's `fuzz_weight` (V-Ray's `sheen_amount`); `sheen_color` already includes it.
    pub sheen_weight: f32,
    /// The share of what the reflection leaves that passes through, linear RGB (V-Ray's refract colour).
    pub refraction: Vec3,
    pub refraction_roughness: f32,
    pub refraction_ior: f32,
    /// A shell with no inside: light passes without bending (V-Ray's thin-walled refraction).
    pub thin_walled: bool,
    /// Reflect on the inside of a refracting surface too (V-Ray's `option_reflect_on_back`).
    pub reflect_on_back: bool,
    pub coat_amount: f32,
    pub coat_color: Vec3,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub sheen_color: Vec3,
    pub sheen_roughness: f32,
    /// The share of the diffuse that passes through the surface to its other side (V-Ray's two-sided
    /// material's translucency).
    pub translucency: Vec3,
    pub reflection_model: ReflectionModel,
    /// The glass's Abbe number: how much less it spreads colours the higher it is. 0 is none.
    pub abbe: f32,
    /// A thin film over the reflection, in nanometres; 0 is none.
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,
    /// How much of the surface the film covers (OpenPBR's `thin_film_weight`): the reflectance is blended
    /// from the bare one by it. 1 for V-Ray's, which has no such weight.
    pub thin_film_weight: f32,
    /// How much of the surface is there, linear RGB; the rest is passed through by the integrator.
    pub opacity: Vec3,
    /// Light the surface emits, as radiance.
    pub emission: Vec3,
    /// The surface is seen from its back, so a refracting one is seen from inside. Set by the
    /// integrator from the geometric normal; not a material parameter.
    pub backside: bool,
    /// A metal's multiple-scattering factor, F̄·E_avg / (1 − F̄(1 − E_avg)), worked out once per shading point by
    /// [`Material::prepare`]: every evaluation needs it, and F̄ alone is 16 reflectance lookups (an Airy sum
    /// each under a thin film). Worked out at each evaluation, it took a large share of the render on
    /// an anodised metal. None: worked out where it's needed.
    pub metal_multiple: Option<Vec3>,
}

impl Default for Material {
    fn default() -> Material {
        Material {
            base_color: Vec3::splat(0.5),
            diffuse_roughness: 0.0,
            specular_color: Vec3::ZERO,
            specular_roughness: 0.5,
            specular_ior: 1.5,
            metalness: 0.0,
            anisotropy: 0.0,
            energy_compensation: true,
            layering: Layering::FresnelDimming,
            specular_weight: 1.0,
            coat_darkening: 1.0,
            sheen_weight: 1.0,
            refraction: Vec3::ZERO,
            refraction_roughness: 0.0,
            refraction_ior: 1.6,
            thin_walled: false,
            reflect_on_back: false,
            coat_amount: 0.0,
            coat_color: Vec3::ONE,
            coat_roughness: 0.0,
            coat_ior: 1.6,
            sheen_color: Vec3::ZERO,
            sheen_roughness: 0.2,
            translucency: Vec3::ZERO,
            reflection_model: ReflectionModel::Ggx,
            abbe: 0.0,
            thin_film_thickness: 0.0,
            thin_film_ior: 1.47,
            thin_film_weight: 1.0,
            opacity: Vec3::ONE,
            emission: Vec3::ZERO,
            backside: false,
            metal_multiple: None,
        }
    }
}

/// The shape of the reflection lobe: V-Ray's `brdf_type`, and its `gtr_gamma`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum ReflectionModel {
    #[default]
    Ggx,
    /// Generalised GGX with another tail.
    Gtr {
        gamma: f32,
    },
    Phong,
    Blinn,
    Ward,
}

/// Which lobe a sample came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lobe {
    Diffuse,
    Reflection,
    Coat,
    Sheen,
    Refraction,
}

/// A sampled direction with its BSDF value (divide by `pdf` and multiply by `|wi.z|` yourself) and its
/// density.
#[derive(Clone, Copy, Debug)]
pub struct BsdfSample {
    pub wi: Vec3,
    pub f: Vec3,
    pub pdf: f32,
    /// The BSDF's diffuse and specular parts at `wi`, for lights limited to one of them.
    pub lobes: [Vec3; 2],
    pub lobe: Lobe,
    /// True for a perfectly smooth refraction, which light sampling can't reach: `pdf` is then only the
    /// lobe's chance, and `f` holds the weight.
    pub delta: bool,
    /// The sample crossed the surface into or out of its inside (refracted, not thin-walled).
    pub crossed: bool,
}

/// What a material looks like from one viewing direction: the weights of its lobes.
struct Weights {
    base: Vec3,
    specular: Vec3,
    refraction: Vec3,
    sheen: Vec3,
    coat: f32,
    /// What the coat lets through, for the lobes below it.
    coat_dim: Vec3,
    /// What the coat lobe keeps under what's above it (fuzz, in OpenPBR).
    coat_scale: f32,
}

/// The viewing cosine the glossy Fresnel dims the diffuse with: the true one moved towards the normal
/// by roughness, most at grazing angles. At grazing views (a group shot of products sees the front
/// row's tops a few degrees above the surface) plain Fresnel dims the print too much.
fn glossy_cos(cos: f32, roughness: f32) -> f32 {
    let r = roughness.clamp(0.0, 1.0);
    let k = 0.1665 * r + 0.135 * r * r;
    (cos + k * (1.0 - cos * cos)).min(1.0)
}

/// Below this roughness a refraction is perfectly smooth.
const SMOOTH_REFRACTION: f32 = 0.01;

/// A lobe chance's floor, so that no lobe with weight goes unsampled.
const MIN_CHANCE: f32 = 0.1;

const LOBES: usize = 5;
const DIFFUSE: usize = 0;
const REFLECTION: usize = 1;
const COAT: usize = 2;
const SHEEN: usize = 3;
const REFRACTION: usize = 4;

impl Material {
    fn has_refraction(&self) -> bool {
        self.refraction.max_element() > 0.0
    }

    /// Seen from inside a refracting surface: light bends the other way. An opaque surface's back is
    /// just another front.
    fn inside(&self) -> bool {
        self.backside && self.has_refraction() && !self.thin_walled
    }

    /// The relative index of refraction crossing the surface from `wo`'s side.
    fn eta(&self) -> f32 {
        let ior = self.refraction_ior.max(1e-3);
        if self.inside() { 1.0 / ior } else { ior }
    }

    /// The cosine lobes' exponent, as V-Ray has it (vraymtl_glsl's `gloss1`).
    fn reflection_exponent(&self) -> f32 {
        let r = self.specular_roughness.clamp(1e-4, 1.0);
        (1.0 / libm::powf(r, 3.5) - 1.0).max(0.0)
    }

    /// The reflection's value without Fresnel, where the model isn't GGX (vraymtl_glsl's `vrayMtlPhong`
    /// and the rest, which leave out a 1/π).
    fn other_reflection(&self, wo: Vec3, wi: Vec3, h: Vec3) -> f32 {
        let r = self.specular_roughness.clamp(1e-4, 1.0);
        let alpha = r * r;
        match self.reflection_model {
            ReflectionModel::Ggx => 0.0,
            ReflectionModel::Gtr { gamma } => {
                let g = Gtr { alpha, gamma };
                g.d(h.z) * g.g1(wo) * g.g1(wi) / (4.0 * wo.z * wi.z)
            }
            ReflectionModel::Phong => {
                let k = self.reflection_exponent();
                let mirror = Vec3::new(-wo.x, -wo.y, wo.z);
                let cos = wi.dot(mirror).clamp(0.0, 1.0);
                libm::powf(cos, k) * (k + 1.0) * 0.5 / PI
            }
            ReflectionModel::Blinn => {
                let k = self.reflection_exponent();
                let cs = wi.dot(h).max(1e-6);
                libm::powf(h.z.clamp(0.0, 1.0), k) * (k + 1.0) * 0.125 / cs / PI
            }
            ReflectionModel::Ward => {
                if h.z <= 1e-3 {
                    return 0.0;
                }
                let tan2 = 1.0 / (h.z * h.z) - 1.0;
                libm::expf(-tan2 / alpha) / (4.0 * wo.z * alpha) / PI
            }
        }
    }

    /// A reflected direction from the reflection's own lobe.
    fn sample_reflection(&self, wo: Vec3, u: Vec2) -> Option<Vec3> {
        let r = self.specular_roughness.clamp(1e-4, 1.0);
        let alpha = r * r;
        let around = |cos: f32| {
            let s = (1.0 - cos * cos).max(0.0).sqrt();
            let phi = 2.0 * PI * u.y;
            Vec3::new(s * libm::cosf(phi), s * libm::sinf(phi), cos)
        };
        match self.reflection_model {
            ReflectionModel::Ggx => reflect_about(wo, self.ggx().sample_visible_normal(wo, u)),
            ReflectionModel::Gtr { gamma } => {
                reflect_about(wo, Gtr { alpha, gamma }.sample_normal(u))
            }
            ReflectionModel::Phong => {
                let k = self.reflection_exponent();
                let local = around(libm::powf(u.x, 1.0 / (k + 1.0)));
                let wi = crate::Frame::from_normal(Vec3::new(-wo.x, -wo.y, wo.z)).to_world(local);
                (wi.z > 0.0).then_some(wi)
            }
            ReflectionModel::Blinn => {
                let k = self.reflection_exponent();
                reflect_about(wo, around(libm::powf(u.x, 1.0 / (k + 1.0))))
            }
            ReflectionModel::Ward => {
                let k = -libm::logf((1.0 - u.x).max(1e-7));
                reflect_about(wo, around((1.0 / (alpha * k + 1.0)).sqrt()))
            }
        }
    }

    /// The density of [`Material::sample_reflection`] at `wi`.
    fn reflection_density(&self, wo: Vec3, wi: Vec3, h: Vec3) -> f32 {
        let r = self.specular_roughness.clamp(1e-4, 1.0);
        let alpha = r * r;
        let over_h = 1.0 / (4.0 * wo.dot(h).max(1e-6));
        match self.reflection_model {
            ReflectionModel::Ggx => self.ggx().reflection_pdf(wo, h),
            ReflectionModel::Gtr { gamma } => Gtr { alpha, gamma }.d(h.z) * h.z * over_h,
            ReflectionModel::Phong => {
                let k = self.reflection_exponent();
                let cos = wi.dot(Vec3::new(-wo.x, -wo.y, wo.z)).clamp(0.0, 1.0);
                (k + 1.0) / (2.0 * PI) * libm::powf(cos, k)
            }
            ReflectionModel::Blinn => {
                let k = self.reflection_exponent();
                (k + 1.0) / (2.0 * PI) * libm::powf(h.z.clamp(0.0, 1.0), k) * over_h
            }
            ReflectionModel::Ward => {
                if h.z <= 1e-3 {
                    return 0.0;
                }
                let tan2 = 1.0 / (h.z * h.z) - 1.0;
                libm::expf(-tan2 / alpha) / (PI * alpha * h.z * h.z * h.z) * over_h
            }
        }
    }

    fn ggx(&self) -> Ggx {
        let r = self.specular_roughness.clamp(0.0, 1.0);
        Ggx::anisotropic(r * r, self.anisotropy)
    }

    /// V-Ray's rough refraction is a Phong lobe around the refracted direction, not a microfacet one
    /// (vraymtl_glsl's `sampleRefractBRDF`): this is its exponent.
    fn refraction_exponent(&self) -> f32 {
        let r = self.refraction_roughness.clamp(1e-4, 1.0);
        (1.0 / libm::powf(r, 3.5) - 1.0).max(0.0)
    }

    /// Where the refraction goes from `wo`: straight on through a thin wall; bent by Snell's law; back
    /// up past the critical angle.
    fn refracted_dir(&self, wo: Vec3) -> Vec3 {
        if self.thin_walled {
            -wo
        } else {
            refract_about(wo, Vec3::Z, self.eta()).unwrap_or(Vec3::new(-wo.x, -wo.y, wo.z))
        }
    }

    /// The density of the rough refraction's lobe at `wi`.
    fn refraction_density(&self, wo: Vec3, wi: Vec3) -> f32 {
        let cos = wi.dot(self.refracted_dir(wo));
        if cos <= 0.0 {
            return 0.0;
        }
        let k = self.refraction_exponent();
        (k + 1.0) / (2.0 * PI) * libm::powf(cos, k)
    }

    /// The roughness whose energy loss an anisotropic reflection has: by its axes' mean square α. The loss
    /// grows with the longer axis.
    fn effective_roughness(&self) -> f32 {
        if self.anisotropy == 0.0 {
            return self.specular_roughness;
        }
        let g = self.ggx();
        (0.5 * (g.alpha * g.alpha + g.alpha_y * g.alpha_y))
            .sqrt()
            .sqrt()
    }

    fn coat_ggx(&self) -> Ggx {
        let r = self.coat_roughness.clamp(0.0, 1.0);
        Ggx::new(r * r)
    }

    /// Dielectric Fresnel for the reflection, through the thin film when there is one. On the inside of
    /// a refracting surface it's the internal one, total past the critical angle.
    fn dielectric_fresnel(&self, cos: f32) -> Vec3 {
        if self.inside() {
            return Vec3::splat(fresnel_dielectric(cos, 1.0 / self.refraction_ior.max(1e-3)));
        }
        let ior = if self.layering == Layering::OpenPbr {
            self.openpbr_ior()
        } else {
            self.specular_ior
        };
        let bare = Vec3::splat(fresnel_dielectric(cos, ior));
        let w = self.film_weight();
        if w > 0.0 {
            let film = thin_film::airy(
                cos,
                Vec3::splat(ior),
                Vec3::ZERO,
                self.thin_film_thickness,
                self.thin_film_ior,
            );
            return bare + (film - bare) * w;
        }
        bare
    }

    /// How much a thin film covers: 0 with none.
    fn film_weight(&self) -> f32 {
        if self.thin_film_thickness > 0.0 {
            self.thin_film_weight.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Works out once what every evaluation at this shading point shares; call it when the material is
    /// final for the point (its maps applied, its side set). Changing the material after it leaves a stale
    /// value, so a change calls it again.
    pub fn prepare(&mut self) {
        self.metal_multiple = None;
        self.metal_multiple = Some(self.metal_multiple_scattering());
    }

    /// The share of a metal's single-scattering loss its multiple scattering gives back (Kulla and Conty's
    /// coloured form); zero for a dielectric.
    fn metal_multiple_scattering(&self) -> Vec3 {
        if self.metalness <= 0.0 {
            return Vec3::ZERO;
        }
        let e_avg = crate::albedo::average_albedo(self.effective_roughness());
        let f_avg = self.average_reflectance();
        f_avg * e_avg / (Vec3::ONE - f_avg * (1.0 - e_avg)).max(Vec3::splat(1e-4))
    }

    /// The reflectance averaged over the hemisphere, cosine-weighted (F̄).
    fn average_reflectance(&self) -> Vec3 {
        const N: usize = 16;
        let mut sum = Vec3::ZERO;
        for i in 0..N {
            let mu = (i as f32 + 0.5) / N as f32;
            sum += self.reflectance(mu) * mu;
        }
        sum * (2.0 / N as f32)
    }

    /// The reflection's colour at incidence cosine `cos`: dielectric Fresnel, blended towards the
    /// conductor's by metalness. Nothing on the inside of a refracting surface unless it reflects on
    /// its back.
    fn reflectance(&self, cos: f32) -> Vec3 {
        if self.inside() && !self.reflect_on_back {
            return Vec3::ZERO;
        }
        let dielectric = self.specular_color * self.dielectric_fresnel(cos);
        let m = self.metalness.clamp(0.0, 1.0);
        if m > 0.0 {
            // OpenPBR's metal is F82-tint; under a thin film it is the conductor of that colour and edge
            // tint (Gulbrandsen) seen through the film, as in V-Ray's own mode
            let w = self.film_weight();
            let nk2 = || gulbrandsen_nk2(self.base_color, self.specular_color);
            let bare = if w >= 1.0 {
                Vec3::ZERO
            } else if self.layering == Layering::OpenPbr {
                self.f82(cos)
            } else {
                let (n, k2) = nk2();
                fresnel_conductor(cos, n, k2)
            };
            let conductor = if w > 0.0 {
                let (n, k2) = nk2();
                let film = thin_film::airy(cos, n, k2, self.thin_film_thickness, self.thin_film_ior);
                bare + (film - bare) * w
            } else {
                bare
            };
            dielectric + (conductor - dielectric) * m
        } else {
            dielectric
        }
    }

    /// OpenPBR's dielectric IOR ratio: the specular IOR against what surrounds it (the coat where it is),
    /// modulated so the reflectivity at normal incidence scales by `specular_weight`.
    fn openpbr_ior(&self) -> f32 {
        let nb = self.specular_ior.max(1e-3);
        let c = self.coat_amount.clamp(0.0, 1.0);
        let eta = nb + (nb / self.coat_ior.max(1e-3) - nb) * c;
        let fs = ((1.0 - eta) / (1.0 + eta)) * ((1.0 - eta) / (1.0 + eta));
        let eps = (eta - 1.0).signum() * (self.specular_weight.max(0.0) * fs).sqrt();
        ((1.0 + eps) / (1.0 - eps).max(1e-4)).max(1e-3)
    }

    /// OpenPBR's metallic Fresnel: Schlick from the base colour, its edge near 82° tinted by the specular
    /// colour (Kutz et al.'s F82-tint), times `specular_weight`.
    fn f82(&self, cos: f32) -> Vec3 {
        let f0 = self.base_color.clamp(Vec3::ZERO, Vec3::ONE);
        let schlick = |mu: f32| f0 + (Vec3::ONE - f0) * libm::powf((1.0 - mu).max(0.0), 5.0);
        const MU: f32 = 1.0 / 7.0;
        let edge = self.specular_color * schlick(MU);
        let mu = cos.clamp(0.0, 1.0);
        let k = mu * libm::powf(1.0 - mu, 6.0) / (MU * libm::powf(1.0 - MU, 6.0));
        (schlick(mu) - (schlick(MU) - edge) * k).clamp(Vec3::ZERO, Vec3::ONE) * self.specular_weight
    }

    /// OpenPBR's coat darkening: the base under a coat loses light to reflections inside the coat, per
    /// channel by the base's own albedo, moderated by `coat_darkening` (the specification's suggested
    /// scheme, with d'Eon's fit for the average Fresnel).
    fn coat_darkening_factor(&self, cos: f32) -> Vec3 {
        let (c, delta) = (
            self.coat_amount.clamp(0.0, 1.0),
            self.coat_darkening.clamp(0.0, 1.0),
        );
        if c * delta <= 0.0 {
            return Vec3::ONE;
        }
        let eta_c = self.coat_ior.max(1.0 + 1e-3);
        let average_fresnel = libm::logf(
            (10893.0 * eta_c - 1438.2) / (-774.4 * eta_c * eta_c + 10212.0 * eta_c + 1.0),
        );
        let k_rough = 1.0 - (1.0 - average_fresnel.clamp(0.0, 1.0)) / (eta_c * eta_c);
        let k_smooth = fresnel_dielectric(cos, eta_c);
        let r = self.specular_roughness.clamp(0.0, 1.0);
        let eta = self.openpbr_ior();
        let fs = (((1.0 - eta) / (1.0 + eta)) * ((1.0 - eta) / (1.0 + eta)) * self.specular_weight)
            .clamp(0.0, 1.0);
        let m = self.metalness.clamp(0.0, 1.0);
        let r_base = (1.0 + (r - 1.0) * fs) * (1.0 - m) + r * m;
        let k = k_smooth + (k_rough - k_smooth) * r_base;
        let dielectric = Vec3::splat(fs) + Vec3::splat(1.0 - fs) * self.base_color;
        let base_albedo = dielectric * (1.0 - m) + self.base_color * m;
        let darkened = Vec3::splat(1.0 - k)
            / (Vec3::ONE - base_albedo.clamp(Vec3::ZERO, Vec3::ONE) * k).max(Vec3::splat(1e-4));
        Vec3::ONE + (darkened - Vec3::ONE) * (c * delta)
    }

    fn openpbr_weights(&self, wo: Vec3) -> Weights {
        let cos = glossy_cos(wo.z, self.specular_roughness);
        let dielectric = if self.inside() && !self.reflect_on_back {
            Vec3::ZERO
        } else {
            self.specular_color * self.dielectric_fresnel(cos)
        };
        let m = self.metalness.clamp(0.0, 1.0);
        let specular = self.reflectance(wo.z);
        let through = (1.0 - m) * (Vec3::ONE - dielectric).max(Vec3::ZERO);
        let refraction = self.refraction * through;
        let base = self.base_color * (through - refraction);
        // The coat: its own lobe, and below it a tint (coat_color is the transmittance squared) and darkening
        let (mut coat, mut below) = (0.0, Vec3::ONE);
        if self.coat_amount > 0.0 {
            let c = self.coat_amount.clamp(0.0, 1.0);
            let f = fresnel_dielectric(
                wo.z,
                if self.inside() {
                    1.0 / self.refraction_ior.max(1e-3)
                } else {
                    self.coat_ior
                },
            );
            coat = c * f;
            below = (Vec3::splat(1.0 - c) + self.coat_color * (c * (1.0 - f)))
                * self.coat_darkening_factor(wo.z);
        }
        // Fuzz over everything, untinted: what it doesn't reflect passes on
        let mut fuzz = 1.0;
        let mut sheen_weight = Vec3::ZERO;
        if self.sheen_color.max_element() > 0.0 && self.sheen_roughness > 1e-5 {
            let albedo = sheen::directional_albedo(wo.z, self.sheen_roughness);
            fuzz = (1.0 - self.sheen_weight.clamp(0.0, 1.0) * albedo).max(0.0);
            sheen_weight = self.sheen_color;
        }
        let below = below * fuzz;
        Weights {
            base: base * below,
            specular: specular * below,
            refraction: refraction * below,
            sheen: sheen_weight,
            coat: coat * fuzz,
            coat_dim: below,
            coat_scale: fuzz,
        }
    }

    /// The lobes' weights seen from `wo`. The diffuse lobe is dimmed by the reflection at the viewing
    /// angle, softened by roughness (see [`glossy_cos`]); the specular
    /// lobe itself takes Fresnel per microfacet, in [`Material::eval_lobes`].
    fn weights(&self, wo: Vec3) -> Weights {
        if self.layering == Layering::OpenPbr {
            return self.openpbr_weights(wo);
        }
        let cos = glossy_cos(wo.z, self.specular_roughness);
        let dielectric = if self.inside() && !self.reflect_on_back {
            Vec3::ZERO
        } else {
            self.specular_color * self.dielectric_fresnel(cos)
        };
        let m = self.metalness.clamp(0.0, 1.0);
        let specular = self.reflectance(wo.z);
        let through = (1.0 - m) * (Vec3::ONE - dielectric).max(Vec3::ZERO);
        let refraction = self.refraction * through;
        let left = through - refraction;
        let mut base = self.base_color * left;
        let mut sheen_weight = Vec3::ZERO;
        if self.sheen_color.max_element() > 0.0 && self.sheen_roughness > 1e-5 {
            let albedo = sheen::directional_albedo(wo.z, self.sheen_roughness);
            base *= Vec3::ONE - self.sheen_color * albedo;
            sheen_weight = self.sheen_color * left;
        }
        let (mut coat, mut coat_dim) = (0.0, Vec3::ONE);
        if self.coat_amount > 0.0 {
            let f = fresnel_dielectric(
                wo.z,
                if self.inside() {
                    1.0 / self.refraction_ior.max(1e-3)
                } else {
                    self.coat_ior
                },
            );
            coat = self.coat_amount * f;
            coat_dim = Vec3::splat(1.0 - self.coat_amount)
                + self.coat_color * (self.coat_amount * (1.0 - f));
        }
        Weights {
            base: base * coat_dim,
            specular: specular * coat_dim,
            refraction: refraction * coat_dim,
            sheen: sheen_weight * coat_dim,
            coat,
            coat_dim,
            coat_scale: 1.0,
        }
    }

    /// The chance of sampling each lobe: by weight, none under [`MIN_CHANCE`] if it has any.
    fn chances(&self, wo: Vec3, w: &Weights) -> [f32; LOBES] {
        let mut p = [0.0f32; LOBES];
        p[DIFFUSE] = crate::luminance(w.base);
        p[REFLECTION] = crate::luminance(w.specular);
        p[COAT] = w.coat;
        p[SHEEN] =
            crate::luminance(w.sheen) * sheen::directional_albedo(wo.z, self.sheen_roughness);
        p[REFRACTION] = crate::luminance(w.refraction);
        let total: f32 = p.iter().sum();
        if total <= 0.0 {
            return p;
        }
        let mut raised = 0.0;
        let mut large = 0.0;
        for v in &mut p {
            *v /= total;
            if *v > 0.0 && *v < MIN_CHANCE {
                *v = MIN_CHANCE;
                raised += MIN_CHANCE;
            } else if *v > 0.0 {
                large += *v;
            }
        }
        // What the small ones took comes from the large ones
        if raised > 0.0 && large > 0.0 {
            let scale = (1.0 - raised) / large;
            for v in &mut p {
                if *v > MIN_CHANCE {
                    *v *= scale;
                }
            }
        }
        p
    }

    /// The BSDF for light arriving from `wi` and leaving towards `wo` (local frame).
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let [diffuse, specular] = self.eval_lobes(wo, wi);
        diffuse + specular
    }

    /// The diffuse lobe's colour seen from `wo`: base colour less metalness and the layers over it
    /// (V-Ray's Diffuse Filter render element).
    pub fn diffuse_albedo(&self, wo: Vec3) -> Vec3 {
        self.weights(wo).base
    }

    /// V-Ray's reflection and refraction filter elements: what those lobes pass on, seen from `wo`.
    pub fn reflection_and_refraction_filters(&self, wo: Vec3) -> (Vec3, Vec3) {
        let w = self.weights(wo);
        (w.specular + w.sheen + Vec3::splat(w.coat), w.refraction)
    }

    /// Everything the surface reflects seen from `wo`, diffuse and specular, refraction included: the
    /// albedo guide a denoiser takes.
    pub fn albedo(&self, wo: Vec3) -> Vec3 {
        let w = self.weights(wo);
        (w.base + w.specular + w.refraction + w.sheen + Vec3::splat(w.coat)).min(Vec3::ONE)
    }

    /// Light passes straight on: a smooth refraction with no bending to speak of is still a surface
    /// here. What the surface passes on to what's behind it, for a transparent shadow: the refraction's
    /// colour, seen head on.
    pub fn shadow_transmittance(&self) -> Vec3 {
        self.weights(Vec3::Z).refraction
    }

    /// A direction through the surface (the refraction lobe alone), and what it passes on: for paths
    /// that stand for light going on through glass, like the light cache's.
    pub fn sample_through(&self, wo: Vec3, u: Vec2) -> Option<BsdfSample> {
        if wo.z <= 0.0 {
            return None;
        }
        let w = self.weights(wo);
        let mut p = [0.0; LOBES];
        p[REFRACTION] = 1.0;
        let mut s = self.sample_refraction(wo, &w, &p, u)?;
        // Its value over its density is the weight (and shadowing near 1)
        s.f = w.refraction / s.wi.z.abs().max(1e-6);
        s.pdf = 1.0;
        Some(s)
    }

    /// The Oren–Nayar factor on the diffuse (V-Ray's `vrayMtlDiffuseRoughness`).
    fn oren_nayar(&self, wo: Vec3, wi: Vec3) -> f32 {
        if self.diffuse_roughness <= 1e-6 {
            return 1.0;
        }
        let s = self.diffuse_roughness * self.diffuse_roughness;
        let a = 1.0 - 0.5 * s / (s + 0.33);
        let b = 0.45 * s / (s + 0.09);
        let (sin_o, sin_i) = (
            (1.0 - wo.z * wo.z).max(0.0).sqrt(),
            (1.0 - wi.z * wi.z).max(0.0).sqrt(),
        );
        let cos_phi = if sin_o * sin_i < 1e-6 {
            1.0
        } else {
            ((wo.x * wi.x + wo.y * wi.y) / (sin_o * sin_i)).max(0.0)
        };
        // sin(max θ) tan(min θ): the larger angle has the smaller cosine
        let (sin_alpha, tan_beta) = if wo.z < wi.z {
            (sin_o, sin_i / wi.z.max(1e-6))
        } else {
            (sin_i, sin_o / wo.z.max(1e-6))
        };
        a + b * cos_phi * sin_alpha * tan_beta
    }

    /// The BSDF's diffuse and specular lobes separately, for lights that affect only one of them. The
    /// specular part holds everything but the diffuse: reflection, coat, sheen and refraction.
    pub fn eval_lobes(&self, wo: Vec3, wi: Vec3) -> [Vec3; 2] {
        if wo.z <= 0.0 {
            return [Vec3::ZERO; 2];
        }
        let w = self.weights(wo);
        // The rough refraction, on either side of the surface: its value over its density is its weight
        let refracted =
            if w.refraction.max_element() > 0.0 && self.refraction_roughness >= SMOOTH_REFRACTION {
                w.refraction * (self.refraction_density(wo, wi) / wi.z.abs().max(1e-6))
            } else {
                Vec3::ZERO
            };
        if wi.z <= 0.0 {
            return [w.base * self.translucency / PI, refracted];
        }
        let mut f = w.base * (Vec3::ONE - self.translucency) / PI;
        if self.diffuse_roughness > 0.0 {
            f *= self.oren_nayar(wo, wi);
        }
        let mut specular = refracted;
        if w.specular.max_element() > 0.0 {
            let h = (wo + wi).normalize();
            let ggx = self.ggx();
            // Fresnel at the microfacet (wo·h): at grazing views it stays moderate when the light is
            // high above
            let fresnel = self.reflectance(wo.dot(h).clamp(0.0, 1.0)) * w.coat_dim;
            let mut lobe = fresnel
                * if self.reflection_model == ReflectionModel::Ggx {
                    ggx.d(h) * ggx.g1(wo) * ggx.g1(wi) / (4.0 * wo.z * wi.z)
                } else {
                    self.other_reflection(wo, wi, h)
                };
            if self.energy_compensation && self.reflection_model == ReflectionModel::Ggx {
                let e = crate::albedo::albedo(self.effective_roughness(), wo.z).max(1e-3);
                // The single-scattering loss restored in full on a dielectric (1 / E, not Turquin's
                // Fresnel-weighted form). On a metal each bounce between microfacets keeps only F̄ of what it
                // carries, so of the loss F̄·E_avg / (1 − F̄(1 − E_avg)) comes back (Kulla and Conty's coloured
                // form): all of it at F̄ = 1, less as the colour deepens, with F̄ the reflectance's average
                // over the hemisphere rather than F0 alone
                let m = self.metalness.clamp(0.0, 1.0);
                let multiple = self
                    .metal_multiple
                    .unwrap_or_else(|| self.metal_multiple_scattering());
                lobe *= Vec3::splat((1.0 - m) / e) + (Vec3::ONE + multiple * ((1.0 - e) / e)) * m;
            }
            specular += lobe;
        }
        if w.coat > 0.0 {
            let h = (wo + wi).normalize();
            let ggx = self.coat_ggx();
            let fresnel = self.coat_amount
                * w.coat_scale
                * fresnel_dielectric(wo.dot(h).clamp(0.0, 1.0), self.coat_ior);
            // The coat is a dielectric: its single-scattering loss restored in full, as the reflection's is
            let compensation = if self.energy_compensation {
                1.0 / crate::albedo::albedo(self.coat_roughness, wo.z).max(1e-3)
            } else {
                1.0
            };
            specular += Vec3::splat(
                fresnel * compensation * ggx.d(h) * ggx.g1(wo) * ggx.g1(wi) / (4.0 * wo.z * wi.z),
            );
        }
        if w.sheen.max_element() > 0.0 {
            // V-Ray's sheen dims the diffuse by its albedo towards the light as well
            if self.layering != Layering::OpenPbr {
                f *= sheen::light_dim(self.sheen_color, wi.z, self.sheen_roughness);
            }
            specular += w.sheen * sheen::brdf(wo, wi, self.sheen_roughness);
        }
        [f, specular]
    }

    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        if wo.z <= 0.0 {
            return 0.0;
        }
        let w = self.weights(wo);
        let p = self.chances(wo, &w);
        p[DIFFUSE] * self.diffuse_pdf(wi) + self.non_diffuse_pdf(wo, wi, &p)
    }

    /// The diffuse lobe's chance of passing through the surface.
    fn through_chance(&self) -> f32 {
        crate::luminance(self.translucency).clamp(0.0, 1.0)
    }

    fn diffuse_pdf(&self, wi: Vec3) -> f32 {
        let through = self.through_chance();
        if wi.z > 0.0 {
            (1.0 - through) * cosine_hemisphere_pdf(wi.z)
        } else {
            through * cosine_hemisphere_pdf(-wi.z)
        }
    }

    /// The density of the lobes other than the diffuse, each at its chance.
    fn non_diffuse_pdf(&self, wo: Vec3, wi: Vec3, p: &[f32; LOBES]) -> f32 {
        let mut pdf = 0.0;
        if wi.z > 0.0 {
            let h = (wo + wi).normalize();
            if p[REFLECTION] > 0.0 {
                pdf += p[REFLECTION] * self.reflection_density(wo, wi, h);
            }
            if p[COAT] > 0.0 {
                pdf += p[COAT] * self.coat_ggx().reflection_pdf(wo, h);
            }
            if p[SHEEN] > 0.0 {
                pdf += p[SHEEN] / (2.0 * PI);
            }
        }
        if p[REFRACTION] > 0.0 && self.refraction_roughness >= SMOOTH_REFRACTION {
            pdf += p[REFRACTION] * self.refraction_density(wo, wi);
        }
        pdf
    }

    /// The chance [`Material::sample`] picks a lobe other than the diffuse at `wo`.
    pub fn specular_share(&self, wo: Vec3) -> f32 {
        if wo.z <= 0.0 {
            return 0.0;
        }
        let w = self.weights(wo);
        let p = self.chances(wo, &w);
        p[REFLECTION] + p[COAT] + p[SHEEN] + p[REFRACTION]
    }

    /// The pdf of `wi` when sampling the lobes other than the diffuse.
    pub fn specular_pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        if wo.z <= 0.0 {
            return 0.0;
        }
        let w = self.weights(wo);
        let p = self.chances(wo, &w);
        let share = p[REFLECTION] + p[COAT] + p[SHEEN] + p[REFRACTION];
        if share <= 0.0 {
            return 0.0;
        }
        self.non_diffuse_pdf(wo, wi, &p) / share
    }

    /// A direction from the lobes other than the diffuse: `u_lobe` picks among them. The sample's `f`
    /// and `pdf` hold those lobes alone.
    pub fn sample_specular(&self, wo: Vec3, u_lobe: f32, u: Vec2) -> Option<BsdfSample> {
        if wo.z <= 0.0 {
            return None;
        }
        let w = self.weights(wo);
        let p = self.chances(wo, &w);
        let share = p[REFLECTION] + p[COAT] + p[SHEEN] + p[REFRACTION];
        if share <= 0.0 {
            return None;
        }
        let mut s = self.sample_lobe(wo, &w, &p, (u_lobe * share).min(share * 0.99999), u)?;
        if !s.delta {
            s.lobes = self.eval_lobes(wo, s.wi);
            s.f = s.lobes[1];
            s.pdf = self.non_diffuse_pdf(wo, s.wi, &p) / share;
        } else {
            s.pdf /= share;
        }
        (s.pdf > 0.0).then_some(s)
    }

    pub fn sample(&self, wo: Vec3, u_lobe: f32, u: Vec2) -> Option<BsdfSample> {
        if wo.z <= 0.0 {
            return None;
        }
        let w = self.weights(wo);
        let p = self.chances(wo, &w);
        self.sample_lobe(wo, &w, &p, u_lobe, u)
    }

    fn sample_lobe(
        &self,
        wo: Vec3,
        w: &Weights,
        p: &[f32; LOBES],
        u_lobe: f32,
        u: Vec2,
    ) -> Option<BsdfSample> {
        // The old order: reflection first, so a surface of base and reflection samples as it did
        let to_coat = p[REFLECTION] + p[COAT];
        let to_sheen = to_coat + p[SHEEN];
        let at = to_sheen + p[REFRACTION];
        let (wi, lobe) = if u_lobe < p[REFLECTION] {
            (self.sample_reflection(wo, u)?, Lobe::Reflection)
        } else if u_lobe < to_coat {
            (
                reflect_about(wo, self.coat_ggx().sample_visible_normal(wo, u))?,
                Lobe::Coat,
            )
        } else if u_lobe < to_sheen {
            (uniform_hemisphere(u), Lobe::Sheen)
        } else if u_lobe < at {
            return self.sample_refraction(wo, w, p, u);
        } else {
            // The diffuse lobe's own choice of side, from what's left of the lobe's random number
            let d = cosine_hemisphere(u);
            let through = self.through_chance();
            let left = (u_lobe - at) / (1.0 - at).max(1e-6);
            if through > 0.0 && left < through {
                (Vec3::new(d.x, d.y, -d.z), Lobe::Diffuse)
            } else {
                (d, Lobe::Diffuse)
            }
        };
        let pdf = p[DIFFUSE] * self.diffuse_pdf(wi) + self.non_diffuse_pdf(wo, wi, p);
        if pdf <= 0.0 {
            return None;
        }
        let lobes = self.eval_lobes(wo, wi);
        Some(BsdfSample {
            wi,
            f: lobes[0] + lobes[1],
            pdf,
            lobes,
            lobe,
            delta: false,
            crossed: false,
        })
    }

    fn sample_refraction(
        &self,
        wo: Vec3,
        w: &Weights,
        p: &[f32; LOBES],
        u: Vec2,
    ) -> Option<BsdfSample> {
        let smooth = self.refraction_roughness < SMOOTH_REFRACTION;
        let base = self.refracted_dir(wo);
        let wi = if smooth {
            base
        } else {
            let cos = libm::powf(u.x.max(1e-9), 1.0 / (self.refraction_exponent() + 1.0));
            let sin = (1.0 - cos * cos).max(0.0).sqrt();
            let phi = 2.0 * PI * u.y;
            let frame = crate::Frame::from_normal(base);
            frame.to_world(Vec3::new(sin * libm::cosf(phi), sin * libm::sinf(phi), cos))
        };
        if wi.z == 0.0 {
            return None;
        }
        // Past the critical angle the ray stays on this side
        let crossed = wi.z < 0.0 && !self.thin_walled;
        if smooth {
            let f = w.refraction / wi.z.abs().max(1e-6);
            return Some(BsdfSample {
                wi,
                f,
                pdf: p[REFRACTION],
                lobes: [Vec3::ZERO, f],
                lobe: Lobe::Refraction,
                delta: true,
                crossed,
            });
        }
        let pdf = p[DIFFUSE] * self.diffuse_pdf(wi) + self.non_diffuse_pdf(wo, wi, p);
        if pdf <= 0.0 {
            return None;
        }
        let lobes = self.eval_lobes(wo, wi);
        Some(BsdfSample {
            wi,
            f: lobes[0] + lobes[1],
            pdf,
            lobes,
            lobe: Lobe::Refraction,
            delta: false,
            crossed,
        })
    }
}

fn reflect_about(wo: Vec3, h: Vec3) -> Option<Vec3> {
    let wi = -wo + 2.0 * wo.dot(h) * h;
    (wi.z > 0.0).then_some(wi)
}

/// `wo` refracted through a microfacet of normal `h`, relative index `eta` (n below over n above); None
/// past the critical angle.
fn refract_about(wo: Vec3, h: Vec3, eta: f32) -> Option<Vec3> {
    let cos_i = wo.dot(h);
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some((h * (cos_i / eta - cos_t) - wo / eta).normalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glass(roughness: f32) -> Material {
        Material {
            base_color: Vec3::ZERO,
            specular_color: Vec3::ONE,
            specular_roughness: roughness,
            specular_ior: 1.5,
            refraction: Vec3::ONE,
            refraction_roughness: roughness,
            refraction_ior: 1.5,
            ..Material::default()
        }
    }

    /// `pdf` must be the density `sample` draws from, for every lobe: every sample's f/pdf rests on it.
    /// A mismatch shows as a total that isn't 1 for a density, or a weight beyond the lobes' sum.
    #[test]
    fn sampling_density_integrates_to_one() {
        let wo = Vec3::new(0.5, 0.2, 0.8).normalize();
        let mats = [
            Material {
                specular_color: Vec3::ONE,
                ..Material::default()
            },
            glass(0.4),
            Material {
                backside: true,
                ..glass(0.4)
            },
            Material {
                thin_walled: true,
                ..glass(0.4)
            },
            Material {
                coat_amount: 1.0,
                coat_roughness: 0.2,
                specular_color: Vec3::ONE,
                ..Material::default()
            },
            Material {
                sheen_color: Vec3::ONE,
                ..Material::default()
            },
        ];
        for m in mats {
            // ∫ pdf over the sphere by a fine grid in the cylindrical (equal-area) map
            let (nz, nphi) = (1500, 1500);
            let mut total = 0.0f64;
            for iz in 0..nz {
                for iphi in 0..nphi {
                    let z = -1.0 + 2.0 * (iz as f32 + 0.5) / nz as f32;
                    let phi = 2.0 * PI * (iphi as f32 + 0.5) / nphi as f32;
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let wi = Vec3::new(r * libm::cosf(phi), r * libm::sinf(phi), z);
                    total += m.pdf(wo, wi) as f64;
                }
            }
            total *= 4.0 * PI as f64 / (nz * nphi) as f64;
            assert!(total > 0.9 && total < 1.02, "{m:?}: {total}");
        }
    }

    /// Refracting into glass and out again leaves the direction as it was.
    #[test]
    fn refraction_is_reciprocal() {
        let wo = Vec3::new(0.3, 0.4, 0.8).normalize();
        let wi = refract_about(wo, Vec3::Z, 1.5).unwrap();
        assert!(wi.z < 0.0);
        let back = refract_about(wi, -Vec3::Z, 1.0 / 1.5).unwrap();
        assert!((back - wo).length() < 1e-5, "{back} {wo}");
    }

    /// A smooth glass surface passes what the reflection leaves.
    #[test]
    fn smooth_refraction_weight() {
        let m = glass(0.0);
        let wo = Vec3::Z;
        // Past the reflection's chance: the refraction lobe
        let s = m.sample(wo, 0.99, Vec2::new(0.5, 0.5)).unwrap();
        assert!(s.delta && s.crossed);
        let f0 = ((1.5 - 1.0f32) / (1.5 + 1.0)).powi(2);
        let weight = s.f.x * s.wi.z.abs();
        assert!((weight - (1.0 - f0)).abs() < 1e-3, "{weight}");
    }
}
