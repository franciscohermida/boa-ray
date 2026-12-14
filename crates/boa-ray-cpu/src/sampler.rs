//! The numbers a camera sample's path draws.
//!
//! Sobol (the default): each dimension, or pair of dimensions, of a path takes a point of the 2D Sobol
//! sequence. The point's index is shuffled and its coordinates Owen-scrambled, both by hashes of the
//! pixel and the dimension (Burley, "Practical Hash-based Owen Scrambling", JCGT 9(4), 2020, with
//! Vegdahl's improved hash; PBRT-v4's padded Sobol sampler). A pixel's samples then cover each 2D
//! integrand (the pixel footprint, a light's area, a BSDF lobe) evenly at any sample count, where
//! independent random numbers clump: lower error for the same samples, most of all in soft shadows
//! and glossy highlights. Pixels stay decorrelated from each other.
//!
//! Random: PCG32, independent numbers, kept to measure what Sobol buys.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SamplerKind {
    #[default]
    Sobol,
    Random,
}

/// The sampler for one camera sample of one pixel; deterministic in (pixel, sample).
pub struct Sampler {
    kind: SamplerKind,
    pixel: u64,
    index: u32,
    dim: u32,
    pcg: Pcg,
}

impl Sampler {
    pub fn new(kind: SamplerKind, pixel: u64, sample: u32) -> Sampler {
        Sampler {
            kind,
            pixel,
            index: sample,
            dim: 0,
            pcg: Pcg::new(pixel, sample as u64),
        }
    }

    /// Uniform in [0, 1).
    pub fn next(&mut self) -> f32 {
        match self.kind {
            SamplerKind::Random => self.pcg.next(),
            SamplerKind::Sobol => {
                let h = self.hash();
                self.dim += 1;
                let i = scramble_index(self.index, h as u32);
                to_unit(owen_scramble(i.reverse_bits(), (h >> 32) as u32))
            }
        }
    }

    /// A point uniform in [0, 1)²: the two coordinates are stratified together.
    pub fn next_2d(&mut self) -> (f32, f32) {
        match self.kind {
            SamplerKind::Random => (self.pcg.next(), self.pcg.next()),
            SamplerKind::Sobol => {
                let h = self.hash();
                self.dim += 2;
                let i = scramble_index(self.index, h as u32);
                let h2 = mix64(h);
                (
                    to_unit(owen_scramble(i.reverse_bits(), (h >> 32) as u32)),
                    to_unit(owen_scramble(sobol_second(i), h2 as u32)),
                )
            }
        }
    }

    fn hash(&self) -> u64 {
        mix64(
            self.pixel
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((self.dim as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
        )
    }
}

/// The second dimension of the Sobol sequence (primitive polynomial x + 1): its direction numbers are
/// v₀ = 2³¹, vᵢ = vᵢ₋₁ ⊕ (vᵢ₋₁ >> 1). The first dimension is the index's bits reversed.
fn sobol_second(index: u32) -> u32 {
    const V: [u32; 32] = {
        let mut v = [0u32; 32];
        v[0] = 1 << 31;
        let mut i = 1;
        while i < 32 {
            v[i] = v[i - 1] ^ (v[i - 1] >> 1);
            i += 1;
        }
        v
    };
    let mut x = 0u32;
    let mut i = index;
    while i != 0 {
        x ^= V[i.trailing_zeros() as usize];
        i &= i - 1;
    }
    x
}

/// Owen scrambling of a 32-bit fixed-point value: each bit flipped by a hash of the bits above it.
fn owen_scramble(x: u32, seed: u32) -> u32 {
    laine_karras(x.reverse_bits(), seed).reverse_bits()
}

/// Shuffles the sample index the same way, so each pixel and dimension visits the sequence in its own
/// order while every power-of-two prefix keeps its stratification.
fn scramble_index(index: u32, seed: u32) -> u32 {
    owen_scramble(index, seed)
}

/// Laine-Karras style permutation, Vegdahl's constants: each bit depends only on the bits below it.
fn laine_karras(mut x: u32, seed: u32) -> u32 {
    x ^= x.wrapping_mul(0x3d20_adea);
    x = x.wrapping_add(seed);
    x = x.wrapping_mul((seed >> 16) | 1);
    x ^= x.wrapping_mul(0x0552_6c56);
    x ^= x.wrapping_mul(0x53a2_2864);
    x
}

fn to_unit(x: u32) -> f32 {
    (x >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// SplitMix64's finaliser.
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// PCG32 seeded per pixel and sample.
struct Pcg {
    state: u64,
    inc: u64,
}

impl Pcg {
    fn new(pixel: u64, sample: u64) -> Pcg {
        let mut r = Pcg {
            state: 0,
            inc: (pixel << 1) | 1,
        };
        r.step();
        r.state = r
            .state
            .wrapping_add(sample.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        r.step();
        r
    }

    fn step(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    fn next(&mut self) -> f32 {
        (self.step() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first 2^k samples of a pixel put exactly one point in each of the 2^k strata along x, and
    /// along y, for any dimension pair: what the shuffle and scrambles must preserve.
    #[test]
    fn prefixes_stay_stratified() {
        for k in [2u32, 4, 6] {
            let n = 1u32 << k;
            for pixel in [0u64, 7, 12345] {
                let (mut xs, mut ys) = (vec![0; n as usize], vec![0; n as usize]);
                for s in 0..n {
                    let mut sm = Sampler::new(SamplerKind::Sobol, pixel, s);
                    sm.next_2d();
                    let (x, y) = sm.next_2d();
                    xs[(x * n as f32) as usize] += 1;
                    ys[(y * n as f32) as usize] += 1;
                }
                assert!(xs.iter().all(|&c| c == 1), "x strata {xs:?}");
                assert!(ys.iter().all(|&c| c == 1), "y strata {ys:?}");
            }
        }
    }
}
