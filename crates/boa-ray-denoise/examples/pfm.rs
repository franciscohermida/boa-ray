//! Denoises PFM images with native OIDN, for checking the browser denoiser against it:
//!
//!   cargo run --release -p boa-ray-denoise --example pfm -- color.pfm albedo.pfm normal.pfm out.pfm [balanced]
//!
//! OIDN's high quality (the large network) unless `balanced` is given (the base network).

use std::fs;

fn read(path: &str) -> (usize, usize, Vec<[f32; 3]>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    // "PF\n<w> <h>\n<scale>\n": three text lines, then rows bottom to top, little-endian when scale < 0
    let mut lines = 0;
    let mut at = 0;
    while lines < 3 {
        if bytes[at] == b'\n' {
            lines += 1;
        }
        at += 1;
    }
    let header = String::from_utf8_lossy(&bytes[..at]);
    let mut words = header.split_whitespace().skip(1);
    let mut next = || {
        words
            .next()
            .and_then(|w| w.parse::<f32>().ok())
            .expect("PFM header")
    };
    let (w, h) = (next() as usize, next() as usize);
    let data: Vec<f32> = bytes[at..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let mut px = vec![[0.0; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let k = 3 * ((h - 1 - y) * w + x);
            px[y * w + x] = [data[k], data[k + 1], data[k + 2]];
        }
    }
    (w, h, px)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (color, albedo, normal, out, quality) = match &args[..] {
        [c, a, n, o] => (c, a, n, o, boa_ray_denoise::Quality::High),
        [c, a, n, o, q] if q == "balanced" => (c, a, n, o, boa_ray_denoise::Quality::Balanced),
        _ => panic!("usage: pfm color.pfm albedo.pfm normal.pfm out.pfm [balanced]"),
    };
    let (w, h, c) = read(color);
    let (_, _, a) = read(albedo);
    let (_, _, n) = read(normal);
    let d = boa_ray_denoise::denoise_at(quality, w, h, &c, Some(&a), Some(&n)).expect("denoise");
    let mut bytes = format!("PF\n{w} {h}\n-1.0\n").into_bytes();
    for y in (0..h).rev() {
        for p in &d[y * w..(y + 1) * w] {
            for v in p {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    fs::write(out, bytes).unwrap();
}
