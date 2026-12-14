//! The scene's pixel filter, applied over finished pixels.

use super::*;

/// The scene's pixel filter as a convolution over finished pixels. Pixels are sampled over their own
/// area (a box one pixel wide); sampled per pixel instead, a filter that reaches into the neighbours
/// (V-Ray's Lanczos, for one) turned the neighbours' differences into noise: on a product shot's printed
/// artwork that was most of boa-ray's noise, many times what a box filter leaves, whatever the lights'
/// sampling.
///
/// Each neighbour's weight is the filter integrated over that neighbour's pixel, normalised to sum to
/// 1 (separable, one axis here). Lanczos of width 2 (V-Ray's default) becomes [−0.044, 1.089, −0.044]
/// per axis. That is the filter's shape convolved with the pixel's box, a little softer than the
/// filter over point samples: small highlights peak slightly lower.
pub struct PixelKernel {
    weights: Vec<f32>,
}

impl PixelKernel {
    pub fn new(filter: boa_ray_scene::PixelFilter) -> PixelKernel {
        let r = filter.radius();
        // The neighbours whose pixel [d − ½, d + ½] overlaps the support: none for a 1-pixel box
        let reach = ((r + 0.5).ceil() as i32 - 1).max(0);
        let mut weights = Vec::new();
        for d in -reach..=reach {
            // ∫ over the neighbour's pixel [d − ½, d + ½], clipped to the filter's support
            let (a, b) = ((d as f32 - 0.5).max(-r), (d as f32 + 0.5).min(r));
            let mut sum = 0.0;
            if b > a {
                const STEPS: usize = 64;
                for k in 0..STEPS {
                    let x = a + (b - a) * (k as f32 + 0.5) / STEPS as f32;
                    sum += filter.weight(x) * (b - a) / STEPS as f32;
                }
            }
            weights.push(sum);
        }
        let total: f32 = weights.iter().sum();
        for w in &mut weights {
            *w /= total;
        }
        PixelKernel { weights }
    }

    /// The weights along one axis, centre in the middle.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    fn is_identity(&self) -> bool {
        self.weights.len() == 1
    }

    /// Convolves an image of `N` channels in place, rows then columns, holding the edge pixels.
    pub fn apply<const N: usize>(&self, w: usize, h: usize, image: &mut [[f32; N]]) {
        if self.is_identity() || image.len() != w * h {
            return;
        }
        let reach = (self.weights.len() / 2) as i64;
        let pass = |src: &[[f32; N]], horizontal: bool| -> Vec<[f32; N]> {
            (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % w) as i64, (i / w) as i64);
                    let mut acc = [0.0f32; N];
                    for (k, wt) in self.weights.iter().enumerate() {
                        let d = k as i64 - reach;
                        let (sx, sy) = if horizontal {
                            ((x + d).clamp(0, w as i64 - 1), y)
                        } else {
                            (x, (y + d).clamp(0, h as i64 - 1))
                        };
                        let p = src[(sy * w as i64 + sx) as usize];
                        for c in 0..N {
                            acc[c] += p[c] * wt;
                        }
                    }
                    acc
                })
                .collect()
        };
        let across = pass(image, true);
        let down = pass(&across, false);
        image.copy_from_slice(&down);
    }
}
