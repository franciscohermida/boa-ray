//! The binary list encodings inside `ListIntHex("...")` and friends.
//!
//! A payload is either plain hex (two digits per byte, a little-endian memory dump), or a
//! compressed block: `ZIPC` or `ZIPB`, the uncompressed and compressed byte counts as 8 hex digits
//! each (little-endian `u32`), then the zlib stream, base64 for `ZIPC` and hex for `ZIPB`.

use std::io::Read;

use base64::Engine;

use crate::value::Transform;

pub fn payload(s: &str) -> Result<Vec<u8>, String> {
    let Some(kind) = s.get(..4).filter(|k| *k == "ZIPC" || *k == "ZIPB") else {
        return hex(s);
    };
    if s.len() < 20 {
        return Err(format!("{kind} block too short"));
    }
    let size = le_u32(&hex(&s[4..12])?) as usize;
    let packed = le_u32(&hex(&s[12..20])?) as usize;
    let body = &s[20..];
    let zipped = if kind == "ZIPC" {
        base64::engine::general_purpose::STANDARD
            .decode(body)
            .map_err(|e| format!("ZIPC base64: {e}"))?
    } else {
        hex(body).map_err(|e| {
            format!("ZIPB payload is not hex ({e}); this ZIPB variant isn't supported yet")
        })?
    };
    if zipped.len() != packed {
        return Err(format!(
            "{kind} says {packed} compressed bytes, found {}",
            zipped.len()
        ));
    }
    let mut out = Vec::with_capacity(size);
    flate2::read::ZlibDecoder::new(&zipped[..])
        .read_to_end(&mut out)
        .map_err(|e| format!("{kind} zlib: {e}"))?;
    if out.len() != size {
        return Err(format!(
            "{kind} says {size} bytes, decompressed {}",
            out.len()
        ));
    }
    Ok(out)
}

fn hex(s: &str) -> Result<Vec<u8>, String> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) {
        return Err("odd number of hex digits".into());
    }
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|[hi, lo]| Ok((digit(*hi)? << 4) | digit(*lo)?))
        .collect()
}

fn digit(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("not a hex digit: {:?}", c as char)),
    }
}

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn words<const N: usize>(bytes: &[u8], what: &str) -> Result<Vec<[u8; N]>, String> {
    if !bytes.len().is_multiple_of(N) {
        return Err(format!(
            "{what}: {} bytes is not a whole number of {N}-byte items",
            bytes.len()
        ));
    }
    Ok(bytes.as_chunks::<N>().0.to_vec())
}

pub fn ints(bytes: &[u8]) -> Result<Vec<i32>, String> {
    Ok(words::<4>(bytes, "ListIntHex")?
        .into_iter()
        .map(i32::from_le_bytes)
        .collect())
}

pub fn floats(bytes: &[u8]) -> Result<Vec<f32>, String> {
    Ok(words::<4>(bytes, "ListFloatHex")?
        .into_iter()
        .map(f32::from_le_bytes)
        .collect())
}

pub fn vectors(bytes: &[u8]) -> Result<Vec<[f32; 3]>, String> {
    Ok(words::<12>(bytes, "ListVectorHex")?
        .into_iter()
        .map(|w| {
            let f = |i: usize| f32::from_le_bytes(w[i * 4..i * 4 + 4].try_into().unwrap());
            [f(0), f(1), f(2)]
        })
        .collect())
}

/// 64 bytes: nine `f32` (columns x, y, z), four bytes of padding, three `f64` offsets.
/// 48 bytes: twelve `f32`, the older all-float layout.
pub fn transform(bytes: &[u8]) -> Result<Transform, String> {
    let f32_at = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    let matrix = [
        [f32_at(0), f32_at(1), f32_at(2)],
        [f32_at(3), f32_at(4), f32_at(5)],
        [f32_at(6), f32_at(7), f32_at(8)],
    ];
    match bytes.len() {
        64 => {
            let f64_at = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
            Ok(Transform {
                matrix,
                offset: [f64_at(40), f64_at(48), f64_at(56)],
            })
        }
        48 => Ok(Transform {
            matrix,
            offset: [f32_at(9) as f64, f32_at(10) as f64, f32_at(11) as f64],
        }),
        n => Err(format!("TransformHex: expected 64 or 48 bytes, found {n}")),
    }
}
