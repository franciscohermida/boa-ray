//! `boa-ray`: render and inspect .vrscene files.

mod image;
mod png_io;
mod render;
mod tools;

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use boa_ray_vrscene::{Scene, Value};

#[derive(Parser)]
#[command(
    name = "boa-ray",
    version,
    about = "boa-ray: render and inspect .vrscene files"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render a .vrscene with the CPU path tracer to EXR (and an sRGB PNG with --png)
    Render {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        png: Option<PathBuf>,
        /// Samples per pixel; with --noise, the most any pixel takes
        #[arg(long, default_value_t = 64)]
        spp: u32,
        /// Adaptive sampling: stop each pixel once its noise is below this (e.g. 0.015)
        #[arg(long)]
        noise: Option<f32>,
        /// Fewest samples a pixel takes when sampling adaptively
        #[arg(long, default_value_t = 16)]
        min_spp: u32,
        #[arg(long, default_value_t = 8)]
        max_depth: u32,
        /// Also write the render's time and settings as JSON
        #[arg(long)]
        stats: Option<PathBuf>,
        /// Where samples go: sobol (Owen-scrambled Sobol, the default) or random (independent numbers)
        #[arg(long, default_value = "sobol")]
        sampler: String,
        /// Varies the noise: renders with different seeds are independent
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Denoise with Open Image Denoise: the PNG gets the denoised image, the EXR a Denoised element
        #[arg(long)]
        denoise: bool,
        /// Also write V-Ray's component elements: VRayLighting, VRayGlobalIllumination, VRayReflection, VRaySpecular
        #[arg(long)]
        elements: bool,
        /// Trace every bounce, even where the scene asks for V-Ray's light cache (used by default)
        #[arg(long)]
        no_light_cache: bool,
        /// Path guiding: learn where light arrives from before the render and aim diffuse bounces
        /// there (for rooms lit through small openings)
        #[arg(long)]
        guiding: bool,
        /// Render on the GPU (wgpu): brute force, no light cache, the beauty and the denoiser's guides; a
        /// scene using what the GPU kernel doesn't do yet is refused, naming it
        #[arg(long)]
        gpu: bool,
    },
    /// Summarise a .vrscene: plugins by type, and each mesh's size; --plugin prints plugins in full
    Vrscene {
        file: PathBuf,
        /// Print the plugins whose name or type contains this, with their lists decoded
        #[arg(long)]
        plugin: Option<String>,
    },
    /// Convert an image to a multilayer EXR
    Exr { input: PathBuf, output: PathBuf },
    /// Compare the beauty of two images: mean, RMSE, worst pixel
    Compare {
        a: PathBuf,
        b: PathBuf,
        /// Also write |a - b| as a PNG, scaled up so small differences show
        #[arg(long)]
        diff: Option<PathBuf>,
        /// Compare a render element of a instead of its beauty (e.g. DiffuseFilter)
        #[arg(long)]
        a_element: Option<String>,
        /// Compare a render element of b instead of its beauty (e.g. REM_DiffuseFilter)
        #[arg(long)]
        b_element: Option<String>,
        /// Also print the ratio of a's to b's mean luminance in each cell of an N x N grid
        #[arg(long)]
        grid: Option<usize>,
        /// Only pixels where this PNG is light (red above half), e.g. faces picked by their normals
        #[arg(long)]
        mask: Option<PathBuf>,
    },
    /// Write an image's beauty, one element, or the sum of its light selects as an sRGB PNG (no grading)
    Display {
        input: PathBuf,
        output: PathBuf,
        /// A render element instead of the beauty
        #[arg(long)]
        element: Option<String>,
        /// The sum of the light selects: the raw render, before LightMix (an image's RGB may already be mixed)
        #[arg(long)]
        light_sum: bool,
    },
    /// Print the mean linear RGB of a small window around each point (x,y in pixels from the top left)
    Probe {
        image: PathBuf,
        /// Points as x,y; several allowed
        #[arg(required = true)]
        at: Vec<String>,
        /// Half-width of the averaged window
        #[arg(long, default_value_t = 2)]
        radius: usize,
        /// A render element instead of the beauty (its name, e.g. REM_DiffuseFilter)
        #[arg(long)]
        element: Option<String>,
    },
    /// Development aid: how far two images' Cryptomatte layer agrees (top ID, coverage)
    #[command(hide = true)]
    CryptoCheck {
        a: PathBuf,
        b: PathBuf,
        element: String,
    },
    /// Development aid: what a camera ray through a pixel hits (mesh, triangle, material slot, UVs)
    #[command(hide = true)]
    Pick { file: PathBuf, x: f32, y: f32 },
    /// Development aid: each mesh's UV range per material slot and map channel
    #[command(hide = true)]
    MeshUv { file: PathBuf },
    // The commands tools.rs adds (none in this build)
    #[command(flatten)]
    Tool(tools::Tool),
}


fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Render {
            input,
            output,
            png,
            spp,
            noise,
            min_spp,
            max_depth,
            stats,
            sampler,
            seed,
            denoise,
            elements,
            no_light_cache,
            guiding,
            gpu,
        } => render::render(
            &input,
            &output,
            png.as_deref(),
            stats.as_deref(),
            denoise,
            elements,
            gpu,
            boa_ray_cpu::Settings {
                samples_per_pixel: spp,
                max_depth,
                noise_threshold: noise,
                min_samples: min_spp,
                sampler: match sampler.as_str() {
                    "sobol" => boa_ray_cpu::SamplerKind::Sobol,
                    "random" => boa_ray_cpu::SamplerKind::Random,
                    other => anyhow::bail!("--sampler is sobol or random, not {other}"),
                },
                seed,
                light_cache: !no_light_cache,
                guiding,
            },
        ),
        Command::Vrscene { file, plugin } => vrscene(file, plugin.as_deref()),
        Command::Exr { input, output } => {
            let img = image::Layers::open(&input)?;
            img.write_exr(&output)?;
            println!(
                "wrote {} ({} channels)",
                output.display(),
                img.channels.len()
            );
            Ok(())
        }
        Command::Compare {
            a,
            b,
            diff,
            a_element,
            b_element,
            grid,
            mask,
        } => compare(
            a,
            b,
            diff,
            a_element.as_deref(),
            b_element.as_deref(),
            grid,
            mask,
        ),
        Command::Display {
            input,
            output,
            element,
            light_sum,
        } => display(input, output, element.as_deref(), light_sum),
        Command::Probe {
            image,
            at,
            radius,
            element,
        } => probe(image, &at, radius, element.as_deref()),
        Command::MeshUv { file } => mesh_uv(file),
        Command::CryptoCheck { a, b, element } => {
            let (a, b) = (image::Layers::open(&a)?, image::Layers::open(&b)?);
            let get = |l: &image::Layers, c: &str| {
                l.get(&format!("{element}00.{c}"))
                    .map(<[f32]>::to_vec)
                    .with_context(|| format!("no {element}00.{c}"))
            };
            let (ia, ca, ib, cb) = (get(&a, "R")?, get(&a, "G")?, get(&b, "R")?, get(&b, "G")?);
            let same = ia
                .iter()
                .zip(&ib)
                .filter(|(x, y)| x.to_bits() == y.to_bits())
                .count();
            let error: f32 = ca.iter().zip(&cb).map(|(x, y)| (x - y).abs()).sum();
            println!(
                "{element}: same top ID on {:.2}% of pixels, mean coverage difference {:.4}",
                100.0 * same as f64 / ia.len() as f64,
                error / ia.len() as f32
            );
            Ok(())
        }
        Command::Pick { file, x, y } => {
            let scene = boa_ray_import::translate(&Scene::load(&file)?);
            match boa_ray_cpu::pick(&scene, x + 0.5, y + 0.5) {
                Some((mesh, prim, material, uvs)) => {
                    let m = &scene.meshes[mesh];
                    let [p0, p1, p2] = m.triangles[prim].map(|i| m.positions[i as usize]);
                    println!(
                        "  corners {p0} {p1} {p2}, object normal {}",
                        (p1 - p0).cross(p2 - p0).normalize_or_zero()
                    );
                    if let Some(idx) = m.normal_indices.get(prim) {
                        println!(
                            "  shading normals {:?}",
                            idx.map(|i| m.normals.get(i as usize).copied())
                        );
                    }
                    println!(
                        "{} triangle {prim} (face slot {:?}), material {material}, uvw {uvs:?}",
                        m.name,
                        m.face_slots.get(prim)
                    );
                }
                None => println!("nothing"),
            }
            for line in boa_ray_cpu::reflection_report(&scene, x + 0.5, y + 0.5) {
                println!("  {line}");
            }
            for (light, blocked, by) in boa_ray_cpu::shadow_report(&scene, x + 0.5, y + 0.5) {
                println!(
                    "  {light}: {:.0}% blocked{}",
                    blocked * 100.0,
                    by.map(|b| format!(", first by {b}")).unwrap_or_default()
                );
            }
            for (t, mesh, prim) in boa_ray_cpu::pierce(&scene, x + 0.5, y + 0.5) {
                println!(
                    "  passes {} triangle {prim} at {t:.6}",
                    scene.meshes[mesh].name
                );
            }
            Ok(())
        }
        Command::Tool(tool) => tools::run(tool),
    }
}

fn mesh_uv(file: PathBuf) -> Result<()> {
    let scene = boa_ray_import::translate(&Scene::load(&file)?);
    for m in &scene.meshes {
        println!(
            "{}: {} triangles, channels {:?}",
            m.name,
            m.triangles.len(),
            m.uv_channels.iter().map(|c| c.id).collect::<Vec<_>>()
        );
        // (slot and facing, channel) -> (UV min, UV max, triangles)
        type Range = ([f32; 2], [f32; 2], usize);
        let mut ranges: BTreeMap<(u32, u32), Range> = BTreeMap::new();
        for ch in &m.uv_channels {
            for (k, idx) in ch.indices.iter().enumerate() {
                let slot = m.face_slots.get(k).copied().unwrap_or(0);
                // and which way the triangle faces, as 0..5 for +X -X +Y -Y +Z -Z
                let [p0, p1, p2] = m.triangles[k].map(|i| m.positions[i as usize]);
                let n = (p1 - p0).cross(p2 - p0);
                let a = n.abs();
                let axis = if a.x >= a.y && a.x >= a.z {
                    0
                } else if a.y >= a.z {
                    2
                } else {
                    4
                };
                let slot = slot * 10 + axis as u32 + if n[axis / 2] < 0.0 { 1 } else { 0 };
                let e = ranges
                    .entry((slot, ch.id))
                    .or_insert(([f32::MAX; 2], [f32::MIN; 2], 0));
                e.2 += 1;
                for &i in idx {
                    let p = ch.uvw[i as usize];
                    e.0 = [e.0[0].min(p.x), e.0[1].min(p.y)];
                    e.1 = [e.1[0].max(p.x), e.1[1].max(p.y)];
                }
            }
        }
        // Triangles whose UVs span more than a quarter of the texture: seams and squeezed maps
        for ch in &m.uv_channels {
            for (k, idx) in ch.indices.iter().enumerate() {
                let uv = idx.map(|i| ch.uvw[i as usize]);
                let span = |a: usize| {
                    uv.iter().map(|p| p[a]).fold(f32::MIN, f32::max)
                        - uv.iter().map(|p| p[a]).fold(f32::MAX, f32::min)
                };
                if span(0) > 0.25 || span(1) > 0.25 {
                    let slot = m.face_slots.get(k).copied().unwrap_or(0);
                    let [p0, p1, p2] = m.triangles[k].map(|i| m.positions[i as usize]);
                    println!(
                        "  wide tri {k} slot {slot}: uv {:?} pos {:?}",
                        uv.map(|p| [p.x, p.y]),
                        [p0, p1, p2].map(|p| [p.x, p.y, p.z])
                    );
                }
            }
        }
        for ((slot, ch), (lo, hi, n)) in ranges {
            println!(
                "  slot {} facing {} channel {ch}: {n} tris, u {:.3}..{:.3}, v {:.3}..{:.3}",
                slot / 10,
                ["+X", "-X", "+Y", "-Y", "+Z", "-Z"][(slot % 10) as usize],
                lo[0],
                hi[0],
                lo[1],
                hi[1]
            );
        }
    }
    Ok(())
}

fn probe(path: PathBuf, at: &[String], radius: usize, element: Option<&str>) -> Result<()> {
    let img = image::Layers::open(&path)?;
    let rgb = rgb_of(&img, element)?;
    for p in at {
        let (x, y) = p
            .split_once(',')
            .and_then(|(x, y)| {
                Some((
                    x.trim().parse::<usize>().ok()?,
                    y.trim().parse::<usize>().ok()?,
                ))
            })
            .with_context(|| format!("{p} isn't x,y"))?;
        let mut sum = [0.0f64; 3];
        let mut n = 0.0;
        for yy in y.saturating_sub(radius)..=(y + radius).min(img.height - 1) {
            for xx in x.saturating_sub(radius)..=(x + radius).min(img.width - 1) {
                let i = (yy * img.width + xx) * 3;
                for k in 0..3 {
                    sum[k] += rgb[i + k] as f64;
                }
                n += 1.0;
            }
        }
        println!(
            "{x},{y}: {:.5} {:.5} {:.5}",
            sum[0] / n,
            sum[1] / n,
            sum[2] / n
        );
    }
    Ok(())
}

fn vrscene(file: PathBuf, plugin: Option<&str>) -> Result<()> {
    let scene = Scene::load(&file)?;
    if let Some(filter) = plugin {
        for p in scene
            .plugins
            .values()
            .filter(|p| p.name.contains(filter) || p.kind == filter)
        {
            println!("{} {} {{", p.kind, p.name);
            for (k, v) in &p.params {
                let text = format!("{v:?}");
                let text = if text.len() > 400 {
                    format!("{}…", &text[..400])
                } else {
                    text
                };
                println!("  {k} = {text}");
            }
            println!("}}");
        }
        return Ok(());
    }
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for p in scene.plugins.values() {
        *kinds.entry(&p.kind).or_default() += 1;
    }
    println!("{}: {} plugins", file.display(), scene.plugins.len());
    for (kind, n) in &kinds {
        println!("  {n:>5}  {kind}");
    }
    let meshes: Vec<_> = scene.of_kind("GeomStaticMesh").collect();
    if !meshes.is_empty() {
        println!("meshes:");
        for m in meshes {
            let count = |p: &str, per: usize| match m.get(p).map(Value::first) {
                Some(Value::ListVector(v)) => v.len() / per,
                Some(Value::ListInt(v)) => v.len() / per,
                _ => 0,
            };
            println!(
                "  {}: {} vertices, {} triangles",
                m.name,
                count("vertices", 1),
                count("faces", 3)
            );
        }
    }
    Ok(())
}


fn display(input: PathBuf, output: PathBuf, element: Option<&str>, light_sum: bool) -> Result<()> {
    let img = image::Layers::open(&input)?;
    let rgb = if light_sum {
        anyhow::ensure!(
            !img.light_selects.is_empty(),
            "{} has no light selects",
            input.display()
        );
        let mut sum = vec![0.0f32; img.width * img.height * 3];
        for name in &img.light_selects {
            for (s, v) in sum.iter_mut().zip(rgb_of(&img, Some(name))?) {
                *s += v;
            }
        }
        sum
    } else {
        rgb_of(&img, element)?
    };
    let srgb = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    };
    let px: Vec<[f32; 3]> = rgb.as_chunks::<3>().0.iter().map(|p| p.map(srgb)).collect();
    // Colour keeps the image's alpha, so it compares with a transparent render
    let alpha = if element.is_some_and(|e| img.get(e).is_some()) {
        None
    } else {
        img.get("A")
    };
    png_io::write_png(&output, img.width, img.height, &px, alpha)
}

/// An image's beauty, or one of its elements, as interleaved RGB.
fn rgb_of(img: &image::Layers, element: Option<&str>) -> Result<Vec<f32>> {
    let Some(e) = element else {
        return img.beauty();
    };
    // A single channel (alpha is plain A) shows in all three
    if let Some(c) = img.get(e) {
        return Ok(c.iter().flat_map(|v| [*v; 3]).collect());
    }
    // One V-Ray wrote as a single value
    if let Some(c) = img.get(&format!("{e}.Y")) {
        return Ok(c.iter().flat_map(|v| [*v; 3]).collect());
    }
    let ch = |c: &str| {
        img.get(&format!("{e}.{c}"))
            .with_context(|| format!("no channel {e}.{c}"))
    };
    let (r, g, b) = (ch("R")?, ch("G")?, ch("B")?);
    Ok(r.iter()
        .zip(g)
        .zip(b)
        .flat_map(|((r, g), b)| [*r, *g, *b])
        .collect())
}

fn compare(
    a: PathBuf,
    b: PathBuf,
    diff: Option<PathBuf>,
    a_element: Option<&str>,
    b_element: Option<&str>,
    grid: Option<usize>,
    mask: Option<PathBuf>,
) -> Result<()> {
    let (la, lb) = (image::Layers::open(&a)?, image::Layers::open(&b)?);
    let keep: Option<Vec<bool>> = match &mask {
        Some(m) => {
            let (w, h, px) = png_io::read_png(m)?;
            anyhow::ensure!((w, h) == (la.width, la.height), "the mask is {w}x{h}");
            Some(px.iter().map(|p| p[0] > 0.5).collect())
        }
        None => None,
    };
    anyhow::ensure!(
        (la.width, la.height) == (lb.width, lb.height),
        "sizes differ: {}x{} and {}x{}",
        la.width,
        la.height,
        lb.width,
        lb.height
    );
    let (mut ra, mut rb) = (rgb_of(&la, a_element)?, rgb_of(&lb, b_element)?);
    if let Some(keep) = &keep {
        let pick = |v: &[f32]| -> Vec<f32> {
            v.as_chunks::<3>()
                .0
                .iter()
                .zip(keep)
                .filter(|(_, k)| **k)
                .flat_map(|(p, _)| *p)
                .collect()
        };
        ra = pick(&ra);
        rb = pick(&rb);
        anyhow::ensure!(
            grid.is_none() && diff.is_none(),
            "--mask doesn't combine with --grid or --diff"
        );
        println!("pixels    {}", ra.len() / 3);
        // How much each image varies over the mask (per channel standard deviation), comparable
        // across spaces: a flat face's bump normals spread by the bump's strength, whatever space
        let spread = |v: &[f32]| -> [f64; 3] {
            let px = v.as_chunks::<3>().0;
            let n = px.len().max(1) as f64;
            std::array::from_fn(|k| {
                let m = px.iter().map(|p| p[k] as f64).sum::<f64>() / n;
                (px.iter().map(|p| (p[k] as f64 - m).powi(2)).sum::<f64>() / n).sqrt()
            })
        };
        let (sa, sb) = (spread(&ra), spread(&rb));
        println!(
            "spread    {:.5} {:.5} {:.5}  {:.5} {:.5} {:.5}",
            sa[0], sa[1], sa[2], sb[0], sb[1], sb[2]
        );
    }
    let n = ra.len() as f64;
    let (mut sum_a, mut sum_b, mut sq, mut worst, mut worst_at) = (0.0, 0.0, 0.0, 0.0f64, 0);
    for (i, (x, y)) in ra.iter().zip(&rb).enumerate() {
        let (x, y) = (*x as f64, *y as f64);
        sum_a += x;
        sum_b += y;
        sq += (x - y) * (x - y);
        if (x - y).abs() > worst {
            worst = (x - y).abs();
            worst_at = i / 3;
        }
    }
    let w = la.width;
    if let Some(path) = &diff {
        let px: Vec<[f32; 3]> = ra
            .as_chunks::<3>()
            .0
            .iter()
            .zip(rb.as_chunks::<3>().0)
            .map(|(x, y)| std::array::from_fn(|k| ((x[k] - y[k]).abs() * 8.0).min(1.0)))
            .collect();
        png_io::write_png(path, la.width, la.height, &px, None)?;
    }
    println!("mean      {:.6}  {:.6}", sum_a / n, sum_b / n);
    if let Some(g) = grid {
        let mut cells = vec![(0.0f64, 0.0f64); g * g];
        for (i, (x, y)) in ra
            .as_chunks::<3>()
            .0
            .iter()
            .zip(rb.as_chunks::<3>().0)
            .enumerate()
        {
            let (px, py) = (i % la.width, i / la.width);
            let c = &mut cells[(py * g / la.height) * g + px * g / la.width];
            c.0 += (x[0] + x[1] + x[2]) as f64;
            c.1 += (y[0] + y[1] + y[2]) as f64;
        }
        for row in cells.chunks(g) {
            let line: Vec<String> = row
                .iter()
                .map(|(a, b)| {
                    if *b > 1e-3 * (la.width * la.height / (g * g)) as f64 {
                        format!("{:5.2}", a / b)
                    } else {
                        "    .".into()
                    }
                })
                .collect();
            println!("  {}", line.join(" "));
        }
    }
    println!("rmse      {:.6}", (sq / n).sqrt());
    println!(
        "max diff  {:.6} at pixel ({}, {})",
        worst,
        worst_at % w,
        worst_at / w
    );
    Ok(())
}
