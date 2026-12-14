//! Wavelengths for dispersion in an RGB renderer, the way MuTracer does it (MIT): a path carries one
//! RGB channel, and its wavelength is drawn from that channel's response, so glass spreads colours into
//! gradients instead of three separate images.

use std::sync::OnceLock;

const FROM: f32 = 400.0;
const STEP: f32 = 5.0;
const BINS: usize = 60;

/// A lobe of Wyman, Sloan and Shirley's fit of the CIE 1931 matching functions (JCGT 2(2), 2013).
fn lobe(nm: f32, mean: f32, below: f32, above: f32) -> f32 {
    let t = (nm - mean) / if nm < mean { below } else { above };
    (-0.5 * t * t).exp()
}

/// Linear sRGB's response at a wavelength, negatives clamped.
fn response(nm: f32) -> [f32; 3] {
    let x = 1.056 * lobe(nm, 599.8, 37.9, 31.0) + 0.362 * lobe(nm, 442.0, 16.0, 26.7)
        - 0.065 * lobe(nm, 501.1, 20.4, 26.2);
    let y = 0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1);
    let z = 1.217 * lobe(nm, 437.0, 11.8, 36.0) + 0.681 * lobe(nm, 459.0, 26.0, 13.8);
    [
        (3.2406 * x - 1.5372 * y - 0.4986 * z).max(0.0),
        (-0.9689 * x + 1.8758 * y + 0.0415 * z).max(0.0),
        (0.0557 * x - 0.2040 * y + 1.0570 * z).max(0.0),
    ]
}

/// Each channel's share of the spectrum so far, per bin.
fn tables() -> &'static [[f32; BINS + 1]; 3] {
    static TABLES: OnceLock<[[f32; BINS + 1]; 3]> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut cdf = [[0.0; BINS + 1]; 3];
        for bin in 0..BINS {
            let r = response(FROM + (bin as f32 + 0.5) * STEP);
            for c in 0..3 {
                cdf[c][bin + 1] = cdf[c][bin] + r[c];
            }
        }
        for table in &mut cdf {
            let total = table[BINS].max(1e-6);
            for v in table.iter_mut() {
                *v /= total;
            }
        }
        cdf
    })
}

/// A wavelength in nanometres for a channel (0 red, 1 green, 2 blue), from a random number.
pub(crate) fn wavelength(channel: usize, u: f32) -> f32 {
    let table = &tables()[channel];
    let bin = table.partition_point(|&v| v <= u).clamp(1, BINS) - 1;
    let span = (table[bin + 1] - table[bin]).max(1e-6);
    FROM + (bin as f32 + ((u - table[bin]) / span).clamp(0.0, 1.0)) * STEP
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_lie_where_their_colours_are() {
        let middle = |c| wavelength(c, 0.5);
        assert!(middle(2) < middle(1) && middle(1) < middle(0));
        assert!((430.0..480.0).contains(&middle(2)));
        assert!((520.0..570.0).contains(&middle(1)));
        assert!((590.0..640.0).contains(&middle(0)));
    }
}
