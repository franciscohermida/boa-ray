//! The path tracer: one pixel's samples, a path through the scene, and what a sample records beside
//! its radiance (the denoiser's guides, the beauty's parts, a shadow catcher's terms).

use super::*;

/// How often a pixel checks its noise once past `min_samples`.
pub(crate) const NOISE_CHECK_EVERY: u32 = 8;

/// A sample's value for the noise estimate: its luminance after exposure, clamped to [0, 1] and put
/// through a square root, a cheap stand-in for display encoding so dark and bright pixels are judged
/// alike. The noise is the standard error of the mean of these values.
pub(crate) fn noise_value(scene: &Scene, l: Vec3) -> f32 {
    boa_ray_shade::luminance(l * scene.exposure)
        .clamp(0.0, 1.0)
        .sqrt()
}

/// What a camera ray sees first, beyond its colour: the guides for render elements and denoising.
#[derive(Clone, Copy, Default)]
pub(crate) struct First {
    /// The diffuse colour (V-Ray's Diffuse Filter).
    pub(crate) diffuse_filter: Vec3,
    /// Everything the surface reflects, diffuse and specular.
    pub(crate) albedo: Vec3,
    /// The shading normal, world space; zero where the ray hits nothing.
    pub(crate) normal: Vec3,
    /// The radiance split as V-Ray's component elements, by the first surface's lobe and whether the
    /// light arrived directly: Lighting, GI, Reflection, Specular (see [`Part`]).
    pub(crate) parts: [Vec3; PARTS],
    /// Where the camera sees a shadow catcher: its shadow's terms, for the pixel to divide once.
    pub(crate) shadow: Shadow,
    /// The rest are for render elements. How far from the camera a surface is seen, and how much of the
    /// pixel has one, to tell it from what's beyond.
    pub(crate) depth: f32,
    pub(crate) covered: f32,
    /// As V-Ray's normals elements have them ([`view_normal`]), before and after bump.
    pub(crate) smooth_normal: Vec3,
    pub(crate) bump_normal: Vec3,
    pub(crate) reflection_filter: Vec3,
    pub(crate) refraction_filter: Vec3,
    /// Pixels per frame.
    pub(crate) velocity: Vec3,
    /// Instance and material of the first sample to see something: not averaged.
    pub(crate) hit: Option<(u32, u32)>,
    /// The extra-texture elements' textures here.
    pub(crate) extra: [Vec3; MAX_EXTRA],
}

/// A matte point's shadow, before dividing: the direct light it gets, all the direct light it would
/// get without the scene, and the bounced light it gets (in the same units). The shadow is
/// 1 − (lit + bounced) / total. Summed over a pixel's samples and divided once ([`pixel`]), the noise
/// of each term averages out first; dividing and clamping each sample to 0..1 before averaging biased
/// shadows dark wherever bounced light lightens them, since noisy samples past 0 were clipped there.
#[derive(Clone, Copy, Default)]
pub(crate) struct Shadow {
    pub(crate) lit: f32,
    pub(crate) total: f32,
    pub(crate) bounced: f32,
    /// The matte's shadow brightness, and how many samples these are (0 or 1 per sample)
    pub(crate) brightness: f32,
    pub(crate) hits: f32,
}

/// A pixel's alpha in parts: the alpha of its samples off a shadow catcher and the share of samples on
/// one, both filter-weighted, and the catcher's summed shadow terms. Alpha = rest + catcher × the
/// shadow ([`alpha_from_parts`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct AlphaParts {
    pub(crate) rest: f32,
    pub(crate) catcher: f32,
    pub(crate) shadow: Shadow,
}

/// The alpha of pixel parts summed over `passes` passes of [`render_rows`] (its floats 10 to 16).
pub fn alpha_from_parts(parts: &[f32], passes: f32) -> f32 {
    let [rest, catcher, lit, total, bounced, brightness, hits] = parts[..7] else {
        return 0.0;
    };
    let shadow = Shadow {
        lit,
        total,
        bounced,
        brightness,
        hits,
    };
    let amount = if hits > 0.0 {
        shadow.amount() * brightness / hits
    } else {
        0.0
    };
    (rest + catcher * amount) / passes.max(1.0)
}

impl Shadow {
    fn amount(&self) -> f32 {
        if self.total <= 0.0 {
            return 0.0;
        }
        (1.0 - (self.lit + self.bounced) / self.total).clamp(0.0, 1.0)
    }

    fn scaled(self, w: f32) -> Shadow {
        Shadow {
            lit: self.lit * w,
            total: self.total * w,
            bounced: self.bounced * w,
            brightness: self.brightness * w,
            hits: self.hits * w,
        }
    }

    fn add(&mut self, o: Shadow) {
        self.lit += o.lit;
        self.total += o.total;
        self.bounced += o.bounced;
        self.brightness += o.brightness;
        self.hits += o.hits;
    }
}

/// The component elements, indexing [`First::parts`]; they add up to the beauty.
#[derive(Clone, Copy)]
pub enum Part {
    /// Direct light through the diffuse lobe (VRayLighting).
    Lighting,
    /// Bounced light through the diffuse lobe (VRayGlobalIllumination).
    Gi,
    /// Bounced light through the specular lobe (VRayReflection).
    Reflection,
    /// Direct light through the specular lobe: highlights (VRaySpecular).
    Specular,
    /// What came through the first surface's refraction (VRayRefraction).
    Refraction,
    /// What the first surface emits, or the light the camera sees (VRaySelfIllumination).
    SelfIllumination,
    /// What the camera sees past everything (VRayBackground).
    Background,
}

/// How many extra-texture elements a render can hold.
pub const MAX_EXTRA: usize = boa_ray_scene::MAX_EXTRA_TEXTURES;

/// How many component elements there are.
pub const PARTS: usize = 7;

impl Part {
    pub const ALL: [Part; PARTS] = [
        Part::Lighting,
        Part::Gi,
        Part::Reflection,
        Part::Specular,
        Part::Refraction,
        Part::SelfIllumination,
        Part::Background,
    ];
    pub fn vray_name(self) -> &'static str {
        match self {
            Part::Lighting => "VRayLighting",
            Part::Gi => "VRayGlobalIllumination",
            Part::Reflection => "VRayReflection",
            Part::Specular => "VRaySpecular",
            Part::Refraction => "VRayRefraction",
            Part::SelfIllumination => "VRaySelfIllumination",
            Part::Background => "VRayBackground",
        }
    }
}

impl std::ops::Mul<f32> for First {
    type Output = First;
    fn mul(self, w: f32) -> First {
        First {
            diffuse_filter: self.diffuse_filter * w,
            albedo: self.albedo * w,
            normal: self.normal * w,
            parts: self.parts.map(|p| p * w),
            shadow: self.shadow.scaled(w),
            depth: self.depth * w,
            covered: self.covered * w,
            smooth_normal: self.smooth_normal * w,
            bump_normal: self.bump_normal * w,
            reflection_filter: self.reflection_filter * w,
            refraction_filter: self.refraction_filter * w,
            velocity: self.velocity * w,
            hit: self.hit,
            extra: self.extra.map(|e| e * w),
        }
    }
}

impl std::ops::AddAssign for First {
    fn add_assign(&mut self, o: First) {
        self.diffuse_filter += o.diffuse_filter;
        self.albedo += o.albedo;
        self.normal += o.normal;
        for (a, b) in self.parts.iter_mut().zip(o.parts) {
            *a += b;
        }
        self.shadow.add(o.shadow);
        self.depth += o.depth;
        self.covered += o.covered;
        self.smooth_normal += o.smooth_normal;
        self.bump_normal += o.bump_normal;
        self.reflection_filter += o.reflection_filter;
        self.refraction_filter += o.refraction_filter;
        self.velocity += o.velocity;
        self.hit = self.hit.or(o.hit);
        for (a, b) in self.extra.iter_mut().zip(o.extra) {
            *a += b;
        }
    }
}

/// One pixel: the mean of samples spread over its area (the scene's filter comes afterwards, as a
/// [`PixelKernel`]). `lights` receives each light's share (empty when not wanted). Returns the pixel,
/// how many samples it took, and what it sees first.
pub(crate) fn pixel(
    scene: &Scene,
    prepared: &Prepared,
    settings: Settings,
    x: usize,
    y: usize,
    lights: &mut [Vec3],
    mut coverage: Option<&mut Coverage>,
) -> ([f32; 4], u32, First, AlphaParts) {
    let mut scratch = vec![Vec3::ZERO; lights.len()];
    // Radiance and each light's share; the noise values and alpha for the error (a shadow catcher's
    // shadows live in alpha while its colour stays black)
    let mut sum = Vec3::ZERO;
    // Alpha of the samples that didn't land on a shadow catcher, and how many did; the catcher's
    // shadow terms over all of them, divided once at the end ([`Shadow`])
    let mut alpha = 0.0f32;
    let mut catcher = 0.0f32;
    let mut shadow = Shadow::default();
    let mut per_light = vec![Vec3::ZERO; lights.len()];
    let (mut noise, mut noise_a) = (Spread::default(), Spread::default());
    let mut first = First::default();
    let mut n = 0u32;
    let mut taken = 0;
    for s in 0..settings.samples_per_pixel {
        if let Some(threshold) = settings.noise_threshold
            && n >= settings.min_samples
            && (n - settings.min_samples).is_multiple_of(NOISE_CHECK_EVERY)
        {
            let stderr = noise.variance().max(noise_a.variance()).sqrt();
            if stderr < threshold as f64 {
                break;
            }
        }
        taken = s + 1;
        let mut rng = Rng::new(
            settings.sampler,
            (y * scene.width as usize + x) as u64 ^ settings.seed.rotate_left(40),
            s,
        );
        crate::texture::seed_textures(
            ((y as u32).wrapping_mul(scene.width).wrapping_add(x as u32))
                .wrapping_mul(0x9E37_79B1)
                .wrapping_add(s),
        );
        let (u, v) = rng.next_2d();
        let (px, py) = (x as f32 + u, y as f32 + v);
        // Where in the shutter this sample is, when anything moves
        let camera = if scene.motion_blur {
            let time = rng.next();
            bvh::set_shutter(time);
            scene.camera.at(time)
        } else {
            scene.camera
        };
        let mut ray = camera_ray(&camera, scene.width, scene.height, px, py);
        // The rays one pixel right and one down, for texture filtering
        let differentials = [(px + 1.0, py), (px, py + 1.0)]
            .map(|(qx, qy)| camera_ray(&camera, scene.width, scene.height, qx, qy).dir);
        // cos⁴ of the angle off the axis, by how much of it the camera takes
        let vignette = if camera.vignetting > 0.0 {
            let cos = ray.dir.dot(camera.forward);
            1.0 - camera.vignetting * (1.0 - cos * cos * cos * cos)
        } else {
            1.0
        };
        if let Some(lens) = &camera.lens {
            let (a, b) = rng.next_2d();
            ray = lens_ray(&camera, lens, ray, a, b);
        }
        scratch.fill(Vec3::ZERO);
        let (l, a, mut seen) = trace(
            scene,
            prepared,
            ray,
            settings.max_depth,
            &mut rng,
            &mut scratch,
            Some(differentials),
        );
        let mut l = l * vignette;
        let mut scale = Vec3::splat(vignette);
        if let Some(level) = scene.sample_clamp {
            // the render elements and light selects scaled with it, so they still add up to the beauty
            let clamped = l.min(Vec3::splat(level) / scene.exposure.max(Vec3::splat(1e-9)));
            scale *= Vec3::select(l.cmpgt(Vec3::ZERO), clamped / l, Vec3::ONE);
            l = clamped;
        }
        if scale != Vec3::ONE {
            for part in &mut seen.parts {
                *part *= scale;
            }
            for c in &mut scratch {
                *c *= scale;
            }
        }
        // A non-finite sample is a numerical failure somewhere in the path; drop it rather than let it
        // poison the pixel
        if !l.is_finite() {
            continue;
        }
        n += 1;
        noise.add(noise_value(scene, l) as f64);
        noise_a.add(a as f64);
        sum += l;
        if seen.shadow.hits > 0.0 {
            catcher += seen.shadow.hits;
            shadow.add(seen.shadow);
        } else {
            alpha += a;
        }
        if let (Some(list), Some((instance, material))) = (coverage.as_deref_mut(), seen.hit) {
            match list.iter_mut().find(|c| c.0 == instance && c.1 == material) {
                Some(c) => c.2 += 1.0,
                None => list.push((instance, material, 1.0)),
            }
        }
        first += seen;
        for (acc, c) in per_light.iter_mut().zip(&scratch) {
            *acc += *c;
        }
    }
    if n == 0 {
        lights.fill(Vec3::ZERO);
        return ([0.0; 4], taken, First::default(), AlphaParts::default());
    }
    let k = 1.0 / n as f32;
    let c = sum * k;
    for (acc, l) in lights.iter_mut().zip(&per_light) {
        *acc = *l * k;
    }
    let mut first = first * k;
    first.normal = first.normal.normalize_or_zero();
    if let Some(list) = coverage {
        for c in list.iter_mut() {
            c.2 *= k;
        }
    }
    let catcher_alpha = if shadow.hits > 0.0 {
        shadow.amount() * shadow.brightness / shadow.hits
    } else {
        0.0
    };
    let parts = AlphaParts {
        rest: alpha * k,
        catcher: catcher * k,
        shadow,
    };
    let a = parts.rest + parts.catcher * catcher_alpha;
    ([c.x, c.y, c.z, a], taken, first, parts)
}

/// What a pixel saw, for Cryptomatte: instance, material and how much of the pixel it is.
pub(crate) type Coverage = Vec<(u32, u32, f32)>;

/// The spread of a pixel's samples, for adaptive sampling.
#[derive(Default)]
pub(crate) struct Spread {
    pub(crate) n: f64,
    pub(crate) sum: f64,
    pub(crate) squares: f64,
}

impl Spread {
    fn add(&mut self, v: f64) {
        self.n += 1.0;
        self.sum += v;
        self.squares += v * v;
    }

    /// The variance of the pixel's mean (infinite until there are two samples).
    fn variance(&self) -> f64 {
        let n = self.n;
        if n < 2.0 {
            return f64::INFINITY;
        }
        let mean = self.sum / n;
        (self.squares / n - mean * mean).max(0.0) / (n - 1.0)
    }
}

/// Rougher than this, a surface's reflection is blurred enough for the denoiser to treat as its own.
pub(crate) const MIRROR_ROUGHNESS: f32 = 0.02;

/// The denoiser's guides where the camera sees a mirror: OIDN wants a mirror's albedo and normal to be
/// those of the first rough surface its reflection shows, tinted by the mirror's reflectance, so that
/// the guides carry the reflected image's edges. With the mirror's own flat colour as the guide, OIDN
/// takes the reflection for noise and blurs it, or keeps its noise. A mirror is a surface this smooth
/// that reflects far more than it diffuses (chrome, polished metal); varnish over a diffuse colour
/// keeps its own guide. The reflection is followed along its perfect direction, not the path's sampled
/// one, so every pass gives the same guide; up to four mirrors deep. `None` keeps the surface's own:
/// not a mirror, or a reflection into the background or onto a matte.
pub(crate) fn mirror_guide(
    scene: &Scene,
    bvh: &Bvh,
    mut p: Vec3,
    mut n: Vec3,
    mut ns: Vec3,
    mut towards_eye: Vec3,
    material: &boa_ray_shade::Material,
) -> Option<(Vec3, Vec3)> {
    let mut material = *material;
    let mut tint = Vec3::ONE;
    for bounce in 0..=4 {
        let wo = Frame::from_normal(ns).to_local(towards_eye);
        let albedo = material.albedo(wo);
        let diffuse = material.diffuse_albedo(wo);
        let specular = (albedo - diffuse).max(Vec3::ZERO);
        let mirror = material.specular_roughness <= MIRROR_ROUGHNESS
            && boa_ray_shade::luminance(diffuse) < 0.1 * boa_ray_shade::luminance(specular);
        if !mirror {
            return (bounce > 0).then_some((tint * albedo, ns));
        }
        if bounce == 4 {
            return None;
        }
        tint *= specular;
        let dir = 2.0 * ns.dot(towards_eye) * ns - towards_eye;
        let ray = Ray {
            origin: offset(p, n),
            dir,
        };
        // What a reflection sees: objects hidden from reflections aren't there, and a light in front
        // of the surface shows as it does to the camera
        let hit = visible_hit(scene, bvh, &ray, false);
        let t = hit.map_or(f32::INFINITY, |h| h.t);
        if scene.lights.iter().any(|l| hit_light(l, &ray, t).is_some()) {
            return Some((tint, -dir));
        }
        let hit = hit?;
        let tri = &bvh.triangle(scene, &hit);
        if scene.materials[tri.material as usize].matte.is_some() {
            return None;
        }
        p = tri.v0 + tri.e1 * hit.u + tri.e2 * hit.v;
        let flip = tri.normal.dot(dir) > 0.0;
        n = if flip { -tri.normal } else { tri.normal };
        let w0 = 1.0 - hit.u - hit.v;
        let interpolated = (tri.normals[0] * w0 + tri.normals[1] * hit.u + tri.normals[2] * hit.v)
            .normalize_or(tri.normal);
        ns = if flip { -interpolated } else { interpolated };
        towards_eye = -dir;
        if ns.dot(towards_eye) <= 0.0 {
            ns = n;
        }
        material = shading_material(scene, tri, hit.u, hit.v, &ShadeAt::default());
    }
    None
}

/// Radiance along the ray, and whether the camera ray hit something (alpha).
/// `per_light` receives each light's share of the radiance (when it isn't empty).
pub(crate) fn trace(
    scene: &Scene,
    prepared: &Prepared,
    ray: Ray,
    max_depth: u32,
    rng: &mut Rng,
    per_light: &mut [Vec3],
    differentials: Option<[Vec3; 2]>,
) -> (Vec3, f32, First) {
    trace_from(
        scene,
        prepared,
        ray,
        0,
        max_depth,
        rng,
        per_light,
        differentials,
    )
}

/// What a path carries as it goes: its throughput, the light it has gathered and how that light is
/// split for the render elements.
struct PathState {
    radiance: Vec3,
    beta: Vec3,
    /// A shadow catcher's bounced light leaves out caustics: on its path (the one leaving the matte,
    /// `start` > 0), light from a light that reaches a surface's diffuse lobe by way of a specular
    /// reflection doesn't count, as in V-Ray: with it, a chrome sphere lightens the matte's shadow around
    /// it. Everywhere else V-Ray keeps those caustics, and so does boa-ray. `diffuse_beta` is the part of
    /// beta that has bounced off a diffuse lobe (all of it, leaving the matte), `caustic` the part of it
    /// whose last bounce was specular.
    no_caustics: bool,
    diffuse_beta: Vec3,
    caustic: Vec3,
    alpha: f32,
    bsdf_pdf: f32,
    /// The last bounce was a perfectly smooth refraction: light sampling couldn't have found its way.
    last_delta: bool,
    /// The path has only passed perfectly smooth surfaces so far: what it sees, the camera sees.
    from_eye: bool,
    /// It passed glass after a surface that sampled the lights, and that glass lets shadow rays through
    /// (V-Ray's `refract_affect_shadows`): light straight ahead was already counted through it.
    light_counted: bool,
    /// The diffuse and specular parts of the last bounce's BSDF value, for lights limited to one lobe
    last_lobes: [Vec3; 2],
    /// The specular lobe's share of the first bounce, per channel: splits later light into the parts
    spec_share: Vec3,
    /// The path went through the first surface by its refraction.
    refracted: bool,
    /// Every bounce since the camera was a refraction: an invisible light stays hidden, as it does from
    /// the camera (V-Ray's `invisible` covers refractions; reflections see it by `affectReflections`).
    through_refraction: bool,
    /// The camera ray has only refracted through surfaces that pass alpha: the pixel's alpha waits on what
    /// it reaches (1 for a surface, 1 − what got through for the background).
    alpha_open: bool,
    /// The last bounce was diffuse: what V-Ray's GI rays are, which an override material answers.
    after_diffuse: bool,
    /// The colour it carries after passing through dispersive glass, and the wavelength that bends it.
    channel: Option<(usize, f32)>,
    /// Throughput after the first bounce: what a secondary ray's radiance is multiplied by
    secondary: Vec3,
    first: First,
    media: Media,
}

impl PathState {
    /// V-Ray's max ray intensity caps the radiance a secondary ray brings back. Direct light at the
    /// first hit isn't a secondary bounce, so it's left alone (contributions from depth 0's light
    /// sampling, and from depth 1 emission, which is depth 0's BSDF-sampled direct light).
    fn clamp(&self, scene: &Scene, c: Vec3) -> Vec3 {
        match scene.indirect_clamp {
            Some(max) => {
                let carried = (c / self.secondary.max(Vec3::splat(1e-8))).max_element();
                if carried > max {
                    c * (max / carried)
                } else {
                    c
                }
            }
            None => c,
        }
    }

    /// Light arriving directly at the first surface: splits by that surface's diffuse and whole value.
    fn direct_part(&mut self, c: Vec3, diffuse: Vec3, whole: Vec3) {
        if self.refracted {
            self.first.parts[Part::Refraction as usize] += c;
            return;
        }
        let share = diffuse / whole.max(Vec3::splat(1e-12));
        self.first.parts[Part::Lighting as usize] += c * share;
        self.first.parts[Part::Specular as usize] += c * (Vec3::ONE - share);
    }

    /// Light from the environment at the first surface: V-Ray counts it as bounced, a reflection in the
    /// specular lobe and GI in the diffuse one.
    fn environment_part(&mut self, c: Vec3, diffuse: Vec3, whole: Vec3) {
        if self.refracted {
            self.first.parts[Part::Refraction as usize] += c;
            return;
        }
        let share = diffuse / whole.max(Vec3::splat(1e-12));
        self.first.parts[Part::Gi as usize] += c * share;
        self.first.parts[Part::Reflection as usize] += c * (Vec3::ONE - share);
    }

    /// How much of what is behind the glass shows through it, for alpha: the throughput's luminance; after
    /// dispersion picked one channel (three times its weight), that channel's own share, so the clamp to 1
    /// doesn't close the path's alpha by the colour it happened to pick.
    fn see_through(&self) -> f32 {
        let t = match self.channel {
            Some((c, _)) => self.beta[c] / 3.0,
            None => boa_ray_shade::luminance(self.beta),
        };
        t.clamp(0.0, 1.0)
    }

    /// Light arriving after the first bounce.
    fn bounced_part(&mut self, c: Vec3) {
        if self.refracted {
            self.first.parts[Part::Refraction as usize] += c;
            return;
        }
        self.first.parts[Part::Reflection as usize] += c * self.spec_share;
        self.first.parts[Part::Gi as usize] += c * (Vec3::ONE - self.spec_share);
    }
}

/// The media a path is inside, innermost last, by material (a liquid in a bottle: two). A surface it
/// enters is pushed, one it leaves is removed.
#[derive(Clone, Copy, Default)]
pub(crate) struct Media {
    entered: [u32; 4],
    count: usize,
}

impl Media {
    pub(crate) fn enter(&mut self, material: u32) {
        if self.count < self.entered.len() {
            self.entered[self.count] = material;
            self.count += 1;
        }
    }

    pub(crate) fn leave(&mut self, material: u32) {
        if let Some(i) = self.entered[..self.count]
            .iter()
            .rposition(|&m| m == material)
        {
            self.entered.copy_within(i + 1..self.count, i);
            self.count -= 1;
        }
    }

    pub(crate) fn current<'a>(&self, scene: &'a Scene) -> Option<&'a boa_ray_scene::Medium> {
        let m = *self.entered[..self.count].last()?;
        scene.materials[m as usize].medium.as_ref()
    }
}

/// What a medium lets through over distance `t`.
pub(crate) fn beer(medium: &boa_ray_scene::Medium, t: f32) -> Vec3 {
    if t.is_finite() {
        Vec3::new(
            (-medium.absorption.x * t).exp(),
            (-medium.absorption.y * t).exp(),
            (-medium.absorption.z * t).exp(),
        )
    } else {
        // Out through an open mesh: only what doesn't absorb gets anywhere
        Vec3::select(medium.absorption.cmpgt(Vec3::ZERO), Vec3::ZERO, Vec3::ONE)
    }
}

/// Henyey–Greenstein direction around `dir`.
fn henyey_greenstein(dir: Vec3, g: f32, a: f32, b: f32) -> Vec3 {
    let cos = if g.abs() < 1e-3 {
        1.0 - 2.0 * a
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * a);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let phi = std::f32::consts::TAU * b;
    Frame::from_normal(dir).to_world(Vec3::new(sin * phi.cos(), sin * phi.sin(), cos))
}

/// How many surfaces a ray may pass for free in one sample (V-Ray's `mtl_transpMaxLevels` is 50).
const MAX_PASSES: u32 = 50;

/// A path from `start` bounces in. Started past the camera (`start` > 0), the ray is a secondary one
/// whose direct light was already sampled: lights it reaches add nothing.
#[allow(clippy::too_many_arguments)] // the path state a camera sample and a matte's bounce each start from
pub(crate) fn trace_from(
    scene: &Scene,
    prepared: &Prepared,
    mut ray: Ray,
    start: u32,
    max_depth: u32,
    rng: &mut Rng,
    per_light: &mut [Vec3],
    differentials: Option<[Vec3; 2]>,
) -> (Vec3, f32, First) {
    let bvh = &prepared.bvh;
    let no_caustics = start > 0;
    let mut path = PathState {
        radiance: Vec3::ZERO,
        beta: Vec3::ONE,
        no_caustics,
        diffuse_beta: if no_caustics { Vec3::ONE } else { Vec3::ZERO },
        caustic: Vec3::ZERO,
        alpha: 0.0,
        bsdf_pdf: 0.0,
        last_delta: false,
        from_eye: start == 0,
        light_counted: false,
        last_lobes: [Vec3::ZERO, Vec3::ONE],
        spec_share: Vec3::ZERO,
        refracted: false,
        through_refraction: start == 0,
        alpha_open: false,
        // A matte's bounce is a GI ray
        after_diffuse: start > 0,
        channel: None,
        secondary: Vec3::ONE,
        first: First::default(),
        media: Media::default(),
    };
    let mut depth = start;
    // Smooth refractions don't use up the path's depth: a bottle is four of them before anything is
    // lit, and V-Ray counts refraction depth apart from GI depth
    let mut depth_limit = max_depth;
    let mut passes = 0;
    while depth < depth_limit {
        let hit = visible_hit(scene, bvh, &ray, depth == 0);
        let t_geom = hit.map_or(f32::INFINITY, |h| h.t);

        // Fog along the way, and scattering in it
        if let Some(medium) = path.media.current(scene) {
            let sigma_t = medium.absorption + medium.scattering;
            if medium.scattering.max_element() > 0.0 {
                // By one channel's distance, weighted over all three
                let channel = ((rng.next() * 3.0) as usize).min(2);
                let t = -(1.0 - rng.next()).ln() / sigma_t[channel].max(1e-8);
                let dist = t.min(t_geom);
                let tr = Vec3::new(
                    (-sigma_t.x * dist).exp(),
                    (-sigma_t.y * dist).exp(),
                    (-sigma_t.z * dist).exp(),
                );
                if t < t_geom {
                    let pdf = (sigma_t * tr).element_sum() / 3.0;
                    path.beta *= medium.scattering * tr / pdf.max(1e-12);
                    let (a, b) = rng.next_2d();
                    ray = Ray {
                        origin: ray.origin + ray.dir * t,
                        dir: henyey_greenstein(ray.dir, medium.anisotropy, a, b),
                    };
                    path.from_eye = false;
                    path.through_refraction = false;
                    path.light_counted = false;
                    path.last_delta = true;
                    depth += 1;
                    if depth >= 3 {
                        let q = path.beta.max_element().min(0.95);
                        if rng.next() >= q {
                            break;
                        }
                        path.beta /= q;
                    }
                    continue;
                }
                let pdf = tr.element_sum() / 3.0;
                path.beta *= tr / pdf.max(1e-12);
            } else {
                path.beta *= beer(medium, t_geom);
            }
            if path.beta.max_element() <= 0.0 {
                break;
            }
        }

        let light_hit = lights_on_ray(scene, &ray, t_geom, depth, &mut path, per_light);
        // A light the camera sees is a surface: it hides what's behind it. After a bounce a light isn't
        // geometry in V-Ray: the ray takes its light and goes on to whatever is behind it (in a product shot seen
        // from behind, a box top reflects the backdrop past a light; stopping there lost most of that reflection)
        if light_hit && depth == 0 {
            path.alpha = 1.0;
            path.first.albedo = Vec3::ONE;
            path.first.normal = -ray.dir;
            break;
        }
        let Some(hit) = hit else {
            if path.alpha_open {
                // The background's alpha is 0 (a dome counted in alpha, 1): what comes through the glass is
                // what isn't covered
                let behind = match &scene.dome {
                    Some(d) if d.in_alpha && d.visible_to_camera => 1.0,
                    _ => 0.0,
                };
                path.alpha = 1.0 - path.see_through() * (1.0 - behind);
                path.alpha_open = false;
            }
            dome_on_escape(scene, &ray, depth, &mut path);
            break;
        };

        let mut hit_triangle = bvh.triangle(scene, &hit);
        let named_material = hit_triangle.material;
        // Which of the surface's materials this hit shows; a blend's pick tints what comes through
        if !scene.materials[hit_triangle.material as usize].is_plain() {
            let flip = hit_triangle.normal.dot(ray.dir) > 0.0;
            path.beta *= resolve_material(
                scene,
                &mut hit_triangle,
                hit.u,
                hit.v,
                flip,
                path.after_diffuse,
                rng,
            );
        }
        let tri = &hit_triangle;
        let surface = &scene.materials[tri.material as usize];
        // From the triangle, not origin + t·dir: far from the camera (a product shot's camera may sit tens of metres back) the
        // ray's rounding puts points under the surface, and they shadow themselves in stripes
        let p = tri.v0 + tri.e1 * hit.u + tri.e2 * hit.v;

        // Seen through glass that passes alpha, a surface leaves its own alpha behind it: a product shot's backdrop,
        // hidden from the camera with an alpha contribution of −1, keeps the background transparent
        if path.alpha_open && surface.alpha_contribution < 1.0 {
            let behind = surface.alpha_contribution.max(0.0);
            path.alpha = 1.0 - path.see_through() * (1.0 - behind);
            path.alpha_open = false;
        }
        // A matte shows the background with the shadows it receives: black, with the shadow in alpha
        if let Some(matte) = surface.matte.filter(|m| depth == 0 || m.for_secondary_rays) {
            if depth == 0 {
                path.alpha = 1.0;
            }
            let n = if tri.normal.dot(ray.dir) < 0.0 {
                tri.normal
            } else {
                -tri.normal
            };
            let terms = if matte.shadows {
                matte_shadow(scene, prepared, p, n, max_depth, rng)
            } else {
                Shadow::default()
            };
            let shadow = terms.amount();
            let base = if matte.alpha_contribution < 0.0 {
                0.0
            } else {
                matte.alpha_contribution
            };
            if depth == 0 {
                path.alpha = if matte.shadows_in_alpha {
                    base.max(shadow * matte.shadow_brightness)
                } else {
                    base
                };
                // The pixel divides the summed terms instead (where the alpha is the shadow alone)
                if matte.shadows && matte.shadows_in_alpha && base <= 0.0 {
                    path.first.shadow = Shadow {
                        brightness: matte.shadow_brightness,
                        hits: 1.0,
                        ..terms
                    };
                }
            }
            path.radiance += path.beta * matte.shadow_tint * shadow;
            break;
        }

        // Where the camera sees the point: how it moves one pixel over, from the neighbouring
        // pixels' rays meeting the triangle's plane (ray differentials)
        let footprint = differentials.filter(|_| depth == 0).and_then(|[dx, dy]| {
            let at = |d: Vec3| {
                let den = d.dot(tri.normal);
                let t = (p - ray.origin).dot(tri.normal) / den;
                (den.abs() > 1e-8 && t > 0.0 && t.is_finite()).then(|| ray.origin + d * t - p)
            };
            Some([at(dx)?, at(dy)?])
        });
        let dirt = |from: Vec3, dir: Vec3, radius: f32| {
            let origin = offset(from, tri.normal * tri.normal.dot(dir).signum());
            bvh.any_hit(&Ray { origin, dir }, radius, |_| true)
        };
        let shade_at = ShadeAt {
            footprint,
            view: Some(-ray.dir),
            occluded: Some(&dirt),
        };
        let mut material = shading_material(scene, tri, hit.u, hit.v, &shade_at);
        // Dispersive glass bends each colour its own way: a colour is picked for what passes through
        let dispersed = (material.abbe > 0.0).then(|| {
            let (channel, nm) = path.channel.unwrap_or_else(|| {
                let channel = ((rng.next() * 3.0) as usize).min(2);
                (channel, crate::spectrum::wavelength(channel, rng.next()))
            });
            material.refraction_ior = dispersed_ior(material.refraction_ior, material.abbe, nm);
            (channel, nm)
        });
        // Double-sided: shade the side the ray came from. The geometric normal decides the side and
        // offsets new rays; the interpolated normal shades.
        let flip = tri.normal.dot(ray.dir) > 0.0;
        material.backside = flip;
        material.prepare();
        let n = if flip { -tri.normal } else { tri.normal };

        // Opacity: the ray passes the part of the surface that isn't there, unbent and uncounted. By
        // its luminance as a chance, so a coloured opacity tints what passes
        if material.opacity != Vec3::ONE && passes < MAX_PASSES {
            let there = boa_ray_shade::luminance(material.opacity).clamp(0.0, 1.0);
            if rng.next() >= there {
                passes += 1;
                path.beta *= (Vec3::ONE - material.opacity) / (1.0 - there).max(1e-4);
                ray.origin = offset(p, -n);
                continue;
            }
            path.beta *= material.opacity / there.max(1e-4);
        }
        if depth == 0 {
            if surface.refraction_in_alpha {
                path.alpha_open = true;
            } else {
                // MtlWrapper's alpha contribution: 0 leaves no alpha, −1 cuts a hole in it
                path.alpha = surface.alpha_contribution.clamp(0.0, 1.0);
            }
        } else if path.alpha_open && !surface.refraction_in_alpha {
            path.alpha = 1.0;
            path.alpha_open = false;
        }

        let w0 = 1.0 - hit.u - hit.v;
        let interpolated = (tri.normals[0] * w0 + tri.normals[1] * hit.u + tri.normals[2] * hit.v)
            .normalize_or(tri.normal);
        let mut ns = if flip { -interpolated } else { interpolated };
        let unbumped = ns;
        // Bump only where the camera sees the surface: it costs four texture lookups per hit (a large share
        // of a textured product shot's time) and its tilt is lost in reflections and bounced light
        if depth == 0 {
            ns = bumped(scene, tri, hit.u, hit.v, ns);
        }
        // Keep the shading normal on the viewer's side of the surface
        if ns.dot(-ray.dir) <= 0.0 {
            ns = n;
        }
        let frame = match surface.anisotropy.filter(|_| material.anisotropy != 0.0) {
            Some(a) => Frame::with_tangent(ns, anisotropy_tangent(bvh, &hit, ns, a)),
            None => Frame::from_normal(ns),
        };
        let wo = frame.to_local(-ray.dir);
        if depth == 0 {
            let (albedo, normal) = mirror_guide(scene, bvh, p, n, ns, -ray.dir, &material)
                .unwrap_or((material.albedo(wo), ns));
            let (reflection_filter, refraction_filter) =
                material.reflection_and_refraction_filters(wo);
            path.first = First {
                diffuse_filter: material.diffuse_albedo(wo),
                albedo,
                normal,
                depth: (p - scene.camera.origin).length(),
                covered: 1.0,
                smooth_normal: view_normal(scene, ray.dir, unbumped),
                bump_normal: view_normal(scene, ray.dir, ns),
                reflection_filter,
                refraction_filter,
                velocity: pixel_velocity(scene, tri.instance, p),
                extra: extra_textures(scene, tri, hit.u, hit.v, &shade_at),
                hit: Some((tri.instance, named_material)),
                ..path.first
            };
        }

        // What the surface emits (V-Ray's self-illumination, which GI sees unless told otherwise),
        // weighed against having been sampled directly
        if material.emission != Vec3::ZERO
            && (depth == 0 || surface.emission_gi)
            && (!flip || surface.emission_two_sided)
        {
            let sampled =
                surface.emission_gi && scene.materials[named_material as usize].is_plain();
            let w = match prepared.emitters.as_ref().filter(|_| sampled) {
                _ if depth == 0 => 1.0,
                Some(_) if path.light_counted => 0.0,
                Some(_) if path.last_delta => 1.0,
                Some(e) => power_heuristic(
                    path.bsdf_pdf,
                    e.pdf(surface, hit.t, ray.dir.dot(tri.normal).abs()),
                ),
                None => 1.0,
            };
            // Only the lobes a light affects carry its light
            let lobes = match surface.light {
                Some(l) if depth > 0 => {
                    lobes_by(l.affects_diffuse, l.affects_specular, path.last_lobes)
                }
                _ => path.last_lobes[0] + path.last_lobes[1],
            };
            let share = if depth == 0 {
                Vec3::ONE
            } else {
                lobes / (path.last_lobes[0] + path.last_lobes[1]).max(Vec3::splat(1e-12))
            };
            let c = path.beta * share * material.emission * w;
            let c = if depth >= 2 { path.clamp(scene, c) } else { c };
            path.radiance += c;
            if depth == 0 {
                path.first.parts[Part::SelfIllumination as usize] += c;
            } else if depth == 1 {
                let specular = match surface.light {
                    Some(l) if !l.affects_specular => Vec3::ZERO,
                    _ => path.last_lobes[1],
                };
                path.direct_part(c, lobes - specular, lobes);
            } else if depth >= 2 {
                path.bounced_part(c);
            }
            if let Some(l) = surface.light
                && let Some(acc) = per_light.get_mut(l.index)
            {
                *acc += c;
            }
        }
        // A light isn't an object: the camera sees it as it sees any surface, and after a bounce the ray
        // takes its light and goes on, as with a rectangle light
        if surface.light.is_some() {
            if depth == 0 {
                path.first.albedo = Vec3::ONE;
                path.first.normal = -ray.dir;
                break;
            }
            if passes >= MAX_PASSES {
                break;
            }
            passes += 1;
            ray.origin = offset(p, -n);
            continue;
        }

        // From the first bounce on, the light cache stands for the diffuse lobe: what this point
        // reflects diffusely of the irradiance cached there, direct light included (V-Ray's light
        // cache with store_direct_light). The specular lobe goes on as before, its lights sampled and its
        // reflection traced: in a product shot a glossy backdrop's reflection of the softboxes is light the
        // products get, and dropping it left them visibly darker. A first
        // bounce landing near where it left is traced in full instead (V-Ray's retrace), or the cell's
        // blur leaks light into corners and contact shadows: within 4 cells per unit of V-Ray's
        // `retrace_threshold`, so 8 at its default of 2. Fewer cells left a shadow catcher's floor
        // beside a box and a chrome sphere dark; 8 makes renders take only slightly longer
        let mut diffuse_cached = false;
        let retrace = 4.0 * scene.light_cache.map_or(0.0, |s| s.retrace);
        let cache = prepared
            .cache
            .as_ref()
            .filter(|c| depth >= 2 || depth == 1 && hit.t > retrace * light_cache::cell_size(c, p))
            // It holds what lands on a surface's front, and a translucent one is lit from both sides
            .filter(|_| material.translucency == Vec3::ZERO);
        // Each light's share into a buffer on the stack (on the heap past 64 lights)
        let mut on_stack = [Vec3::ZERO; 64];
        let mut on_heap: Vec<Vec3>;
        let e_l: &mut [Vec3] = match cache {
            Some(c) if c.lights > on_stack.len() => {
                on_heap = vec![Vec3::ZERO; c.lights];
                &mut on_heap
            }
            Some(c) => &mut on_stack[..c.lights],
            None => &mut on_stack[..0],
        };
        if let Some(e) = cache.and_then(|c| light_cache::lookup(c, p, n, e_l)) {
            let reflect = path.beta * material.diffuse_albedo(wo) * std::f32::consts::FRAC_1_PI;
            let full = reflect * e;
            let c = path.clamp(scene, full);
            // The clamp's share, for each light's part
            let kept = if full.max_element() > 0.0 {
                c.max_element() / full.max_element()
            } else {
                1.0
            };
            path.radiance += c;
            path.bounced_part(c);
            for (acc, share) in per_light.iter_mut().zip(e_l.iter()) {
                *acc += reflect * *share * kept;
            }
            diffuse_cached = true;
        }

        // The pdf the path's own continuation would pick `wi` with, for weighing light samples
        // against it: the specular lobe alone, at its share, where the diffuse lobe is cached
        let specular_share = if diffuse_cached {
            material.specular_share(wo)
        } else {
            0.0
        };
        // Where the diffuse lobe is traced and the path guide has learned this cell, part of the
        // bounce aims where light arrives from: the diffuse lobe's share of half the bounce
        let guided = prepared
            .guide
            .as_ref()
            .filter(|_| !diffuse_cached)
            .and_then(|g| g.at(p, n));
        let guide_share = if guided.is_some() {
            guide::GUIDE_SHARE * (1.0 - material.specular_share(wo))
        } else {
            0.0
        };
        let bsdf_strategy_pdf = |wi: Vec3| {
            if diffuse_cached {
                specular_share * material.specular_pdf(wo, wi)
            } else {
                let bsdf = material.pdf(wo, wi);
                match guided {
                    Some(g) => (1.0 - guide_share) * bsdf + guide_share * g.pdf(frame.to_world(wi)),
                    None => bsdf,
                }
            }
        };

        let at = Shading {
            p,
            n,
            frame: &frame,
            wo,
            material: &material,
            diffuse_cached,
            strategy_pdf: &bsdf_strategy_pdf,
            // As with a path going on through it (see below)
            no_through: !path.from_eye && surface.affects_shadows,
        };
        next_event(scene, prepared, &at, depth, rng, &mut path, per_light);

        // Continue the path by sampling the BSDF. Where the diffuse lobe is cached only the specular
        // lobe is left: the path follows it with the chance the material gives it, sampled alone, and
        // otherwise ends here (followed with the mixture's diffuse picks, a cached path cost about
        // what a traced one does)
        let lobe = rng.next();
        let (u, v) = rng.next_2d();
        let sampled = if diffuse_cached {
            if lobe >= specular_share {
                break;
            }
            material
                .sample_specular(wo, lobe / specular_share, Vec2::new(u, v))
                .map(|mut s| {
                    s.pdf *= specular_share;
                    s.lobes[0] = Vec3::ZERO;
                    s.f = s.lobes[1];
                    s
                })
        } else if let Some(g) = guided.filter(|_| lobe < guide_share) {
            let wi = frame.to_local(g.sample(u, v).0);
            if wi.z <= 0.0 {
                break;
            }
            let lobes = material.eval_lobes(wo, wi);
            Some(boa_ray_shade::BsdfSample {
                wi,
                f: lobes[0] + lobes[1],
                pdf: bsdf_strategy_pdf(wi),
                lobes,
                lobe: boa_ray_shade::Lobe::Diffuse,
                delta: false,
                crossed: false,
            })
        } else {
            // The lobe choice's remainder picks the BSDF's own lobe
            let lobe = (lobe - guide_share) / (1.0 - guide_share);
            material.sample(wo, lobe, Vec2::new(u, v)).map(|mut s| {
                if let (Some(g), false) = (guided, s.delta) {
                    s.pdf = (1.0 - guide_share) * s.pdf + guide_share * g.pdf(frame.to_world(s.wi));
                }
                s
            })
        };
        let Some(mut s) = sampled else {
            break;
        };
        if s.pdf <= 0.0 {
            break;
        }
        // Past the depth this material traces to, a reflection goes on to nothing (its exit colour, black). A
        // refraction returns its exit colour when that is on, and otherwise carries on straight, unbent:
        // a backdrop shows through any number of thin panes then, where ending in black left a small bottle
        // dark behind its glass and liquid
        let mut straight = false;
        let traced_to = if s.lobe == boa_ray_shade::Lobe::Refraction {
            surface.refract_depth
        } else if s.lobe == boa_ray_shade::Lobe::Diffuse {
            u32::MAX
        } else {
            surface.reflect_depth
        };
        if depth >= traced_to {
            match (s.lobe, surface.refract_exit) {
                (boa_ray_shade::Lobe::Refraction, None) => straight = true,
                (boa_ray_shade::Lobe::Refraction, Some(exit)) => {
                    path.radiance += path.beta * s.f * (s.wi.z.abs() / s.pdf) * exit;
                    break;
                }
                _ => break,
            }
        }
        path.last_lobes = s.lobes;
        path.after_diffuse = s.lobe == boa_ray_shade::Lobe::Diffuse;
        if depth == 0 {
            path.refracted = s.lobe == boa_ray_shade::Lobe::Refraction;
        }
        path.through_refraction &= s.lobe == boa_ray_shade::Lobe::Refraction;
        // A reflection or the diffuse lobe stands for what covers the background: with the refraction chosen
        // by its share, 1 − (its weight over that share) averages to 1 − the refraction's weight
        // Total internal reflection is sampled as the refraction staying on its side: it covers the background as
        // a reflection does (V-Ray keeps glass seen edge-on opaque in alpha)
        let reflected_inside = s.lobe == boa_ray_shade::Lobe::Refraction && s.wi.z > 0.0 && !straight;
        if path.alpha_open && (s.lobe != boa_ray_shade::Lobe::Refraction || reflected_inside) {
            path.alpha = 1.0;
            path.alpha_open = false;
        }
        let k = s.wi.z.abs() / s.pdf;
        if path.no_caustics {
            path.caustic = path.diffuse_beta * s.lobes[1] * k;
            path.diffuse_beta = path.beta * s.lobes[0] * k + path.caustic;
        }
        path.beta *= s.f * k;
        if let Some((channel, nm)) =
            dispersed.filter(|_| s.lobe == boa_ray_shade::Lobe::Refraction && path.channel.is_none())
        {
            let mut only = Vec3::ZERO;
            only[channel] = 3.0;
            path.beta *= only;
            path.diffuse_beta *= only;
            path.caustic *= only;
            path.channel = Some((channel, nm));
        }
        if path.beta.max_element() <= 0.0 {
            break;
        }
        path.bsdf_pdf = s.pdf;
        // carried on straight, the ray is no sampled direction: what it reaches takes no MIS weight
        path.last_delta = s.delta || straight;
        if depth == 0 {
            path.secondary = path.beta;
            path.spec_share = s.lobes[1] / (s.lobes[0] + s.lobes[1]).max(Vec3::splat(1e-12));
        }
        // Through glass that lets shadows through, on a path that has already sampled the lights: the
        // light straight ahead was counted by those shadow rays, and counting it again as a caustic
        // made a bright rim under a glass ball
        if s.lobe == boa_ray_shade::Lobe::Refraction {
            if !path.from_eye && surface.affects_shadows {
                path.light_counted = true;
            }
        } else {
            path.light_counted = false;
        }
        if s.delta {
            depth_limit = (depth_limit + 1).min(max_depth + MAX_PASSES);
        } else {
            path.from_eye = false;
        }
        // A refraction carried on straight goes through, even one sampled as total internal reflection
        if straight {
            s.wi = -wo;
            s.crossed = true;
        }
        if s.crossed {
            if flip {
                path.media.leave(named_material);
            } else if surface.medium.is_some() {
                path.media.enter(named_material);
            }
        }
        let dir = frame.to_world(s.wi);
        ray = Ray {
            origin: offset(p, if s.wi.z < 0.0 { -n } else { n }),
            dir,
        };

        if depth >= 3 {
            let q = path.beta.max_element().min(0.95);
            if rng.next() >= q {
                break;
            }
            path.beta /= q;
            path.diffuse_beta /= q;
            path.caustic /= q;
        }
        depth += 1;
    }
    // Ended inside the glass (its depth, or nothing more to sample): as a surface
    if path.alpha_open {
        path.alpha = 1.0;
    }
    (path.radiance, path.alpha, path.first)
}

/// The index of refraction at a wavelength, by Abbe number: OpenPBR's form of Cauchy's equation.
fn dispersed_ior(ior: f32, abbe: f32, nm: f32) -> f32 {
    ior + (ior - 1.0) / abbe * (523_655.0 / (nm * nm) - 1.5168)
}

/// What the extra-texture elements show at a hit.
fn extra_textures(
    scene: &Scene,
    tri: &Triangle,
    u: f32,
    v: f32,
    at: &ShadeAt,
) -> [Vec3; MAX_EXTRA] {
    let mut out = [Vec3::ZERO; MAX_EXTRA];
    if !scene.extra_textures.is_empty() {
        with_shading(scene, tri, u, v, at, |s| {
            for (slot, &t) in out.iter_mut().zip(&scene.extra_textures) {
                *slot = crate::texture::eval(scene, t, s);
            }
        });
    }
    out
}

/// A normal in the frame V-Ray's normals elements use: towards the viewer along the pixel's own ray,
/// not the camera's axis; up as near the camera's as that allows; and the third axis pointing left.
fn view_normal(scene: &Scene, dir: Vec3, n: Vec3) -> Vec3 {
    if scene.elements.is_empty() {
        return Vec3::ZERO;
    }
    let z = -dir;
    let y = (scene.camera.up - z * scene.camera.up.dot(z)).normalize_or(scene.camera.up);
    Vec3::new(-n.dot(y.cross(z)), n.dot(y), n.dot(z))
}

/// How far a point the camera sees moves across the image in a frame, in pixels, when its object is
/// animated.
fn pixel_velocity(scene: &Scene, instance_index: u32, p: Vec3) -> Vec3 {
    if !scene.wants_velocity() {
        return Vec3::ZERO;
    }
    let instance = &scene.instances[instance_index as usize];
    let Some(next) = instance.transform_next else {
        return Vec3::ZERO;
    };
    let later = next.transform_point3(instance.transform.inverse().transform_point3(p));
    let cam = &scene.camera;
    let pixel = |q: Vec3| {
        let d = q - cam.origin;
        let z = d.dot(cam.forward).max(1e-6);
        let s = 0.5 * scene.width as f32 / cam.tan_half_fov;
        Vec3::new(d.dot(cam.right) / z * s, d.dot(cam.up) / z * s, 0.0)
    };
    pixel(later) - pixel(p)
}

/// The light from every rectangle the ray reaches before the geometry; returns whether it reached one.
/// Camera rays see only visible lights; light reached by a BSDF sample is weighted against having
/// sampled it directly.
fn lights_on_ray(
    scene: &Scene,
    ray: &Ray,
    t_geom: f32,
    depth: u32,
    path: &mut PathState,
    per_light: &mut [Vec3],
) -> bool {
    let mut light_hit = false;
    for (li, light) in scene.lights.iter().enumerate() {
        // V-Ray's affectReflections leaves glossy highlights alone: they count as direct light. boa-ray
        // has no mirror-sharp lobe yet, so after a reflection every light stays visible. An invisible
        // light is hidden through glass as well: otherwise a glass jar seen from behind showed the softbox
        // beyond it through its wall
        let visible = light.visible_to_camera || depth > 0 && !path.through_refraction;
        if !visible || path.light_counted {
            continue;
        }
        if let Some((_, geometry, s, t)) = hit_light(light, ray, t_geom) {
            // The pdf next-event estimation would have sampled this point with, for MIS
            let solid = solid_angle_sampled(light, ray.origin)
                .then(|| spherical::SphericalRect::new(light.corner, light.u, light.v, ray.origin))
                .flatten();
            let light_pdf = match solid {
                Some(sr) => 1.0 / sr.solid_angle,
                None => geometry * light_area_pdf(scene, li, s, t),
            };
            // Seen directly a light shows its radiance; what it lights follows its spread
            let spread = if depth == 0 {
                1.0
            } else {
                light.spread(ray.dir.dot(light.normal).abs())
            };
            let w = if depth == 0 || path.last_delta {
                1.0
            } else {
                power_heuristic(path.bsdf_pdf, light_pdf)
            };
            // After a bounce, only the lobes this light affects carry its light
            let share = if depth == 0 {
                Vec3::ONE
            } else {
                let total = (path.last_lobes[0] + path.last_lobes[1]).max(Vec3::splat(1e-12));
                lobes_for(light, path.last_lobes) / total
            };
            let through = if light.affects_specular {
                path.beta * share - path.caustic
            } else {
                path.beta * share
            };
            let c = through * light_radiance(scene, light, s, t) * (w * spread);
            let c = if depth >= 2 { path.clamp(scene, c) } else { c };
            path.radiance += c;
            if depth == 0 {
                path.first.parts[Part::SelfIllumination as usize] += c;
            }
            if depth == 1 {
                // Direct light reached through the first bounce: split by the lobes this light uses
                let lobes = lobes_for(light, path.last_lobes).max(Vec3::splat(1e-12));
                let specular = if light.affects_specular {
                    path.last_lobes[1]
                } else {
                    Vec3::ZERO
                };
                path.direct_part(c, lobes - specular, lobes);
            } else if depth >= 2 {
                path.bounced_part(c);
            }
            if let Some(p) = per_light.get_mut(li) {
                *p += c;
            }
            light_hit = true;
        }
    }
    light_hit
}

/// Out of the scene: the dome, if there is one. The camera sees it without alpha (as V-Ray: the dome is
/// background); after a bounce its light is weighed against having been sampled directly.
fn dome_on_escape(scene: &Scene, ray: &Ray, depth: u32, path: &mut PathState) {
    let Some(dome) = &scene.dome else {
        return;
    };
    if depth == 0 {
        if dome.visible_to_camera {
            if dome.in_alpha {
                path.alpha = 1.0;
            }
            let c = crate::lights::dome_background(scene, dome, ray.dir);
            path.radiance += c;
            path.first.parts[Part::Background as usize] += c;
        }
        return;
    }
    if path.light_counted {
        return;
    }
    // With an environment of its own for reflections and refractions, the specular share of the last
    // bounce sees it at full weight (light sampling leaves it out), and the diffuse share sees the dome,
    // weighed against the dome sampled for the diffuse lobe alone
    if let Some(b) = dome.reflection.as_ref() {
        let total = (path.last_lobes[0] + path.last_lobes[1]).max(Vec3::splat(1e-12));
        let specular = path.beta * path.last_lobes[1] / total;
        let c = specular * crate::lights::backdrop(scene, dome, b, ray.dir);
        let c = if depth >= 2 { path.clamp(scene, c) } else { c };
        path.radiance += c;
        if depth == 1 {
            path.environment_part(c, Vec3::ZERO, Vec3::ONE);
        } else {
            path.bounced_part(c);
        }
        let diffuse = path.beta * path.last_lobes[0] / total;
        if dome.affects_diffuse && diffuse.max_element() > 0.0 {
            let w = if path.last_delta {
                1.0
            } else {
                power_heuristic(path.bsdf_pdf, dome_pdf(scene, dome, ray.dir))
            };
            let c = diffuse * dome_light(scene, dome, ray.dir) * w;
            let c = if depth >= 2 { path.clamp(scene, c) } else { c };
            path.radiance += c;
            if depth == 1 {
                if dome.environment {
                    path.environment_part(c, Vec3::ONE, Vec3::ONE);
                } else {
                    path.direct_part(c, Vec3::ONE, Vec3::ONE);
                }
            } else {
                path.bounced_part(c);
            }
        }
        return;
    }
    let w = if path.last_delta {
        1.0
    } else {
        power_heuristic(path.bsdf_pdf, dome_pdf(scene, dome, ray.dir))
    };
    let total = (path.last_lobes[0] + path.last_lobes[1]).max(Vec3::splat(1e-12));
    let lobes = lobes_by(dome.affects_diffuse, dome.affects_specular, path.last_lobes);
    let through = if dome.affects_specular {
        path.beta * lobes / total - path.caustic
    } else {
        path.beta * lobes / total
    };
    let c = through * dome_light(scene, dome, ray.dir) * w;
    let c = if depth >= 2 { path.clamp(scene, c) } else { c };
    path.radiance += c;
    if depth == 1 {
        let specular = if dome.affects_specular {
            path.last_lobes[1]
        } else {
            Vec3::ZERO
        };
        if dome.environment {
            path.environment_part(c, lobes - specular, lobes);
        } else {
            path.direct_part(c, lobes - specular, lobes);
        }
    } else {
        path.bounced_part(c);
    }
}

/// A surface point as next-event estimation needs it.
struct Shading<'a> {
    p: Vec3,
    n: Vec3,
    frame: &'a Frame,
    wo: Vec3,
    material: &'a boa_ray_shade::Material,
    diffuse_cached: bool,
    strategy_pdf: &'a dyn Fn(Vec3) -> f32,
    /// Light from below the surface doesn't count.
    no_through: bool,
}

impl Shading<'_> {
    /// The BSDF towards a light, without the diffuse lobe where the cache stands for it.
    fn lobes(&self, wi_local: Vec3) -> [Vec3; 2] {
        let mut lobes = self.material.eval_lobes(self.wo, wi_local);
        if self.no_through && wi_local.z < 0.0 {
            lobes[1] = Vec3::ZERO;
        }
        if self.diffuse_cached {
            [Vec3::ZERO, lobes[1]]
        } else {
            lobes
        }
    }

    /// A shadow ray towards `wi`, from the side of the surface it leaves: the shading frame's side, as
    /// with a bounce, so that a smooth normal's light past the geometry's horizon stays as it was.
    fn shadow_ray(&self, wi: Vec3, wi_local: Vec3) -> Ray {
        Ray {
            origin: offset(self.p, if wi_local.z < 0.0 { -self.n } else { self.n }),
            dir: wi,
        }
    }
}

/// Next-event estimation: one sample on every light. More where the camera sees didn't pay in a product
/// shot: two per light cut the direct light's noise, but the extra shadow rays cost as much time as that
/// saved, so noise per second stayed the same.
fn next_event(
    scene: &Scene,
    prepared: &Prepared,
    at: &Shading,
    depth: u32,
    rng: &mut Rng,
    path: &mut PathState,
    per_light: &mut [Vec3],
) {
    let (p, frame) = (at.p, at.frame);
    let bvh = &prepared.bvh;
    // One sample of everything emissive
    if let Some(sample) = prepared
        .emitters
        .as_ref()
        .and_then(|e| e.sample(scene, p, rng))
    {
        let wi_local = frame.to_local(sample.wi);
        let (affects_diffuse, affects_specular) = sample
            .surface
            .light
            .map_or((true, true), |l| (l.affects_diffuse, l.affects_specular));
        let lobes = at.lobes(wi_local);
        let f = lobes_by(affects_diffuse, affects_specular, lobes);
        if f.max_element() > 0.0
            && let Some(tr) = shadow_transmittance(
                scene,
                bvh,
                &at.shadow_ray(sample.wi, wi_local),
                sample.dist * (1.0 - 1e-3),
            )
        {
            let w = power_heuristic(sample.pdf, (at.strategy_pdf)(wi_local));
            let caustic_f = if affects_specular {
                lobes[1]
            } else {
                Vec3::ZERO
            };
            let weighted = (path.beta * f - path.diffuse_beta * caustic_f) * w;
            let c = weighted * tr * wi_local.z.abs() * sample.radiance / sample.pdf;
            let c = if depth >= 1 { path.clamp(scene, c) } else { c };
            path.radiance += c;
            if depth == 0 {
                let diffuse = if affects_diffuse {
                    lobes[0]
                } else {
                    Vec3::ZERO
                };
                path.direct_part(c, diffuse, f);
            } else {
                path.bounced_part(c);
            }
            if let Some(l) = sample.surface.light
                && let Some(acc) = per_light.get_mut(l.index)
            {
                *acc += c;
            }
        }
    }
    for (li, light) in scene.lights.iter().enumerate() {
        if !light.affects_diffuse && !light.affects_specular {
            continue;
        }
        let (a, b) = rng.next_2d();
        let solid = solid_angle_sampled(light, p)
            .then(|| spherical::SphericalRect::new(light.corner, light.u, light.v, p))
            .flatten();
        let (q, ls, lt, area_pdf) = match &solid {
            Some(sr) => {
                let q = sr.sample(a, b);
                let d = q - light.corner;
                let (ls, lt) = (
                    d.dot(light.u) / light.u.length_squared(),
                    d.dot(light.v) / light.v.length_squared(),
                );
                (q, ls, lt, 0.0)
            }
            None => sample_light(scene, li, a, b),
        };
        if !light.contains(ls, lt) {
            continue;
        }
        let to = q - p;
        let dist2 = to.length_squared();
        let dist = dist2.sqrt();
        let wi = to / dist;
        let cos_light = -wi.dot(light.normal);
        let cos_light = if light.two_sided {
            cos_light.abs()
        } else {
            cos_light
        };
        if cos_light <= 0.0 {
            continue;
        }
        let wi_local = frame.to_local(wi);
        let lobes = at.lobes(wi_local);
        let f = lobes_for(light, lobes);
        if f.max_element() <= 0.0 {
            continue;
        }
        let Some(tr) = shadow_transmittance(
            scene,
            bvh,
            &at.shadow_ray(wi, wi_local),
            dist * (1.0 - 1e-4),
        ) else {
            continue;
        };
        let light_pdf = match &solid {
            Some(sr) => 1.0 / sr.solid_angle,
            None => dist2 * area_pdf / cos_light,
        };
        let w = power_heuristic(light_pdf, (at.strategy_pdf)(wi_local));
        let caustic_f = if light.affects_specular {
            lobes[1]
        } else {
            Vec3::ZERO
        };
        let weighted = (path.beta * f - path.diffuse_beta * caustic_f) * w;
        let c = weighted
            * tr
            * wi_local.z.abs()
            * light_radiance(scene, light, ls, lt)
            * (light.spread(cos_light) / light_pdf);
        let c = if depth >= 1 { path.clamp(scene, c) } else { c };
        path.radiance += c;
        if depth == 0 {
            let diffuse = if light.affects_diffuse {
                lobes[0]
            } else {
                Vec3::ZERO
            };
            path.direct_part(c, diffuse, f);
        } else {
            path.bounced_part(c);
        }
        if let Some(p) = per_light.get_mut(li) {
            *p += c;
        }
    }
    // Point, spot and directional lights: one shadow ray each, no MIS (nothing else can reach them)
    for (k, light) in scene.point_lights.iter().enumerate() {
        if !light.affects_diffuse && !light.affects_specular {
            continue;
        }
        let Some((wi, dist, e)) = light.towards_sampled(p, || rng.next_2d()) else {
            continue;
        };
        let wi_local = frame.to_local(wi);
        let lobes = at.lobes(wi_local);
        let f = lobes_by(light.affects_diffuse, light.affects_specular, lobes);
        if f.max_element() <= 0.0 {
            continue;
        }
        let tr = if light.shadows {
            let t_max = if dist.is_finite() {
                dist * (1.0 - 1e-4)
            } else {
                f32::INFINITY
            };
            let Some(tr) = shadow_transmittance(scene, bvh, &at.shadow_ray(wi, wi_local), t_max)
            else {
                continue;
            };
            tr
        } else {
            Vec3::ONE
        };
        let caustic_f = if light.affects_specular {
            lobes[1]
        } else {
            Vec3::ZERO
        };
        let c = (path.beta * f - path.diffuse_beta * caustic_f) * tr * wi_local.z.abs() * e;
        let c = if depth >= 1 { path.clamp(scene, c) } else { c };
        path.radiance += c;
        if depth == 0 {
            let diffuse = if light.affects_diffuse {
                lobes[0]
            } else {
                Vec3::ZERO
            };
            path.direct_part(c, diffuse, f);
        } else {
            path.bounced_part(c);
        }
        if let Some(p) = per_light.get_mut(scene.lights.len() + k) {
            *p += c;
        }
    }
    // And one sample of the dome
    if let Some(dome) = scene
        .dome
        .as_ref()
        .filter(|d| d.affects_diffuse || d.affects_specular)
    {
        let (a, b) = rng.next_2d();
        let (wi, pdf) = dome_sample(scene, dome, a, b);
        let wi_local = frame.to_local(wi);
        if pdf > 0.0 {
            let lobes = at.lobes(wi_local);
            // With an environment of its own for reflections, the dome's light reaches the diffuse alone
            let specular = dome.affects_specular && dome.reflection.is_none();
            let f = lobes_by(dome.affects_diffuse, specular, lobes);
            if f.max_element() > 0.0
                && let Some(tr) =
                    shadow_transmittance(scene, bvh, &at.shadow_ray(wi, wi_local), f32::INFINITY)
            {
                let w = power_heuristic(pdf, (at.strategy_pdf)(wi_local));
                let caustic_f = if dome.affects_specular {
                    lobes[1]
                } else {
                    Vec3::ZERO
                };
                let weighted = (path.beta * f - path.diffuse_beta * caustic_f) * w;
                let c = weighted * tr * wi_local.z.abs() * dome_light(scene, dome, wi) / pdf;
                let c = if depth >= 1 { path.clamp(scene, c) } else { c };
                path.radiance += c;
                if depth == 0 {
                    let diffuse = if dome.affects_diffuse {
                        lobes[0]
                    } else {
                        Vec3::ZERO
                    };
                    if dome.environment {
                        path.environment_part(c, diffuse, f);
                    } else {
                        path.direct_part(c, diffuse, f);
                    }
                } else {
                    path.bounced_part(c);
                }
            }
        }
    }
}

/// How much of the direct light reaching a matte point is blocked: 1 − shadowed / unshadowed
/// irradiance, from a few samples on every light.
/// How much of the light a matte would get on its own it loses to the scene: 1 is full shadow. Bounced
/// light counts as received, so it lightens shadows next to lit objects. That is V-Ray with GI on.
pub(crate) fn matte_shadow(
    scene: &Scene,
    prepared: &Prepared,
    p: Vec3,
    n: Vec3,
    max_depth: u32,
    rng: &mut Rng,
) -> Shadow {
    const SAMPLES: u32 = 4;
    let bvh = &prepared.bvh;
    let (mut lit, mut total) = (0.0f32, 0.0f32);
    // Only lights that light the diffuse: a specular-only light casts no matte shadow in V-Ray
    for (li, light) in scene
        .lights
        .iter()
        .enumerate()
        .filter(|(_, l)| l.affects_diffuse)
    {
        for _ in 0..SAMPLES {
            let (a, b) = rng.next_2d();
            let (q, ls, lt, area_pdf) = sample_light(scene, li, a, b);
            if !light.contains(ls, lt) {
                continue;
            }
            let to = q - p;
            let dist2 = to.length_squared();
            let dist = dist2.sqrt();
            let wi = to / dist;
            let cos_surface = wi.dot(n);
            let cos_light = if light.two_sided {
                wi.dot(light.normal).abs()
            } else {
                -wi.dot(light.normal)
            };
            if cos_surface <= 0.0 || cos_light <= 0.0 {
                continue;
            }
            // What this point of the light sends here: its texture and its directional spread count, or a
            // light aimed away (a product shot's back lights) would shadow the floor in front of the products
            let power = boa_ray_shade::luminance(light_radiance(scene, light, ls, lt)) / area_pdf;
            let e = power * light.spread(cos_light) * cos_surface * cos_light / dist2;
            total += e;
            if !occluded_except_mattes(
                scene,
                bvh,
                &Ray {
                    origin: offset(p, n),
                    dir: wi,
                },
                dist * (1.0 - 1e-4),
                true,
            ) {
                lit += e;
            }
        }
    }
    // Point, spot and directional lights: one ray each, weighted as the SAMPLES rays of a light above
    for light in scene
        .point_lights
        .iter()
        .filter(|l| l.affects_diffuse && l.shadows)
    {
        let Some((wi, dist, e)) = light.towards(p) else {
            continue;
        };
        let cos_surface = wi.dot(n);
        if cos_surface <= 0.0 {
            continue;
        }
        let e = SAMPLES as f32 * boa_ray_shade::luminance(e) * cos_surface;
        total += e;
        let ray = Ray {
            origin: offset(p, n),
            dir: wi,
        };
        let t_max = if dist.is_finite() {
            dist * (1.0 - 1e-4)
        } else {
            f32::INFINITY
        };
        if !occluded_except_mattes(scene, bvh, &ray, t_max, true) {
            lit += e;
        }
    }
    // Mesh and sphere lights and glowing surfaces: SAMPLES points chosen by power
    if let Some(emitters) = prepared.emitters.as_ref() {
        for _ in 0..SAMPLES {
            let Some(s) = emitters.sample(scene, p, rng) else {
                continue;
            };
            let cos_surface = s.wi.dot(n);
            if cos_surface <= 0.0 || s.surface.light.is_some_and(|l| !l.affects_diffuse) {
                continue;
            }
            let e = boa_ray_shade::luminance(s.radiance) * cos_surface / s.pdf;
            total += e;
            let ray = Ray {
                origin: offset(p, n),
                dir: s.wi,
            };
            if !occluded_except_mattes(scene, bvh, &ray, s.dist * (1.0 - 1e-4), true) {
                lit += e;
            }
        }
    }
    // The dome, by cosine-weighted directions: irradiance needs the whole sky, and the cosine is what
    // weighs it. Each sample is π × radiance of irradiance, the same units as the lights' terms above
    if let Some(dome) = scene.dome.as_ref().filter(|d| d.affects_diffuse) {
        let frame = Frame::from_normal(n);
        for _ in 0..SAMPLES {
            let (a, b) = rng.next_2d();
            let wi = frame.to_world(cosine_hemisphere(Vec2::new(a, b)));
            let e = std::f32::consts::PI * boa_ray_shade::luminance(dome_radiance(scene, dome, wi));
            if e <= 0.0 {
                continue;
            }
            total += e;
            let ray = Ray {
                origin: offset(p, n),
                dir: wi,
            };
            if !occluded_except_mattes(scene, bvh, &ray, f32::INFINITY, true) {
                lit += e;
            }
        }
    }
    if total <= 0.0 {
        return Shadow::default();
    }
    // One bounced-light sample, cosine-weighted, so the irradiance is pi times the radiance; the path
    // starts past the camera, so lights it reaches directly (counted above) add nothing
    let (u, v) = rng.next_2d();
    let wi = Frame::from_normal(n).to_world(cosine_hemisphere(Vec2::new(u, v)));
    let ray = Ray {
        origin: offset(p, n),
        dir: wi,
    };
    let (bounced, _, _) = trace_from(scene, prepared, ray, 1, max_depth, rng, &mut [], None);
    let gi = std::f32::consts::PI * boa_ray_shade::luminance(bounced);
    Shadow {
        lit,
        total,
        bounced: gi * SAMPLES as f32,
        ..Shadow::default()
    }
}
