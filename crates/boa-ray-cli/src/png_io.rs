//! PNG reading and writing shared by the commands.

use std::path::Path;

use anyhow::{Result, bail};

/// An 8-bit RGBA PNG from RGB in 0..1, with alpha when given.
pub fn write_png(
    path: &Path,
    w: usize,
    h: usize,
    rgb: &[[f32; 3]],
    alpha: Option<&[f32]>,
) -> Result<()> {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let data: Vec<u8> = rgb
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [q(p[0]), q(p[1]), q(p[2]), alpha.map_or(255, |a| q(a[i]))])
        .collect();
    let mut enc = png::Encoder::new(
        std::io::BufWriter::new(std::fs::File::create(path)?),
        w as u32,
        h as u32,
    );
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&data)?;
    Ok(())
}

/// A PNG as RGB floats in 0..1, whatever its bit depth.
pub fn read_png(path: &Path) -> Result<(usize, usize, Vec<[f32; 3]>)> {
    let decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?));
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0; reader.output_buffer_size().unwrap_or(0)];
    let info = reader.next_frame(&mut buf)?;
    let (w, h) = (info.width as usize, info.height as usize);
    let channels = info.color_type.samples();
    let wide = info.bit_depth == png::BitDepth::Sixteen;
    let max = if wide { 65535.0 } else { 255.0 };
    let sample = |i: usize| -> f32 {
        if wide {
            u16::from_be_bytes([buf[2 * i], buf[2 * i + 1]]) as f32 / max
        } else {
            buf[i] as f32 / max
        }
    };
    if channels < 3 {
        bail!("{}: expected an RGB PNG", path.display());
    }
    let px = (0..w * h)
        .map(|p| {
            [
                sample(p * channels),
                sample(p * channels + 1),
                sample(p * channels + 2),
            ]
        })
        .collect();
    Ok((w, h, px))
}

