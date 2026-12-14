//! `boa-ray render`: a .vrscene through the CPU path tracer to EXR, and optionally an sRGB PNG.

use std::path::Path;

use anyhow::Result;
use boa_ray_vrscene::Scene;

use crate::image::Layers;

#[allow(clippy::too_many_arguments)] // the command's options, passed through
pub fn render(
    input: &Path,
    output: &Path,
    png: Option<&Path>,
    stats: Option<&Path>,
    denoise: bool,
    elements: bool,
    gpu: bool,
    settings: boa_ray_cpu::Settings,
) -> Result<()> {
    let vr = Scene::load(input)?;
    let mut scene =
        boa_ray_import::translate_at(&vr, input.parent().unwrap_or(std::path::Path::new(".")));
    boa_ray_cpu::refine(&mut scene);
    for w in &scene.warnings {
        eprintln!("warning: {w}");
    }
    eprintln!(
        "{}x{}, {} meshes, {} instances, {} lights; {} samples per pixel",
        scene.width,
        scene.height,
        scene.meshes.len(),
        scene.instances.len(),
        scene.lights.len(),
        settings.samples_per_pixel
    );
    let img = if gpu {
        // The GPU renders the beauty and the denoiser's guides only: the scene's own elements and light selects are
        // left out, said so, rather than written empty
        anyhow::ensure!(
            !elements,
            "the GPU renders the beauty and the denoiser's guides only, not V-Ray's component elements; render without --gpu for them"
        );
        if !scene.light_selects.is_empty() || !scene.elements.is_empty() {
            eprintln!(
                "note: the GPU renders the beauty and the denoiser's guides only; the scene's {} render elements and {} light selects are left out",
                scene.elements.len(),
                scene.light_selects.len()
            );
            scene.elements.clear();
            scene.light_selects.clear();
        }
        if scene.light_cache.is_some() {
            eprintln!(
                "note: the GPU traces every bounce; the light cache the scene asks for is the CPU's (V-Ray's look can differ slightly)"
            );
        }
        let (img, stats) = boa_ray_gpu::render(
            &scene,
            settings.samples_per_pixel,
            settings.max_depth,
            settings.seed as u32,
        )
        .map_err(anyhow::Error::msg)?;
        eprintln!(
            "GPU: {}; scene uploaded in {:.2} s, traced in {:.2} s",
            stats.adapter, stats.build_seconds, stats.render_seconds
        );
        img
    } else {
        boa_ray_cpu::render(&scene, settings)
    };
    eprintln!(
        "rendered in {:.2} s, {:.1} samples per pixel on average",
        img.seconds, img.mean_samples
    );
    let (w, h) = (img.width as usize, img.height as usize);
    let plane = |k: usize| img.rgba.iter().map(|p| p[k]).collect::<Vec<f32>>();
    let mut channels = vec![
        ("R".into(), plane(0)),
        ("G".into(), plane(1)),
        ("B".into(), plane(2)),
        ("A".into(), plane(3)),
    ];
    // The diffuse filter, and the guides a denoiser takes (the frame buffer's Denoiser layer reads them)
    for (name, px) in [
        ("DiffuseFilter", &img.diffuse_filter),
        ("Albedo", &img.albedo),
        ("Normal", &img.normal),
    ] {
        for (k, suffix) in ["R", "G", "B"].into_iter().enumerate() {
            channels.push((
                format!("{name}.{suffix}"),
                px.iter().map(|p| p[k]).collect(),
            ));
        }
    }
    // V-Ray's component elements, on request: they add twelve channels
    if elements {
        for part in boa_ray_cpu::Part::ALL {
            let px = &img.parts[part as usize];
            for (k, suffix) in ["R", "G", "B"].into_iter().enumerate() {
                channels.push((
                    format!("{}.{suffix}", part.vray_name()),
                    px.iter().map(|p| p[k]).collect(),
                ));
            }
        }
    }
    // What the scene asks for, by the names it gives them
    let mut attributes = Vec::new();
    for element in &scene.elements {
        channels.extend(boa_ray_cpu::element_channels(&scene, &img, element));
        if let boa_ray_cpu::ElementKind::Cryptomatte { by, .. } = element.kind {
            let manifest: serde_json::Map<String, serde_json::Value> =
                boa_ray_cpu::cryptomatte_names(&scene, by)
                    .into_iter()
                    .map(|(name, hash)| (name, format!("{hash:08x}").into()))
                    .collect();
            let key = format!("{:07x}", boa_ray_cpu::cryptomatte_hash(&element.name) >> 4);
            for (field, value) in [
                ("name", element.name.clone()),
                ("hash", boa_ray_cpu::CRYPTOMATTE_HASH.to_string()),
                ("conversion", boa_ray_cpu::CRYPTOMATTE_CONVERSION.to_string()),
                ("manifest", serde_json::Value::Object(manifest).to_string()),
            ] {
                attributes.push((format!("cryptomatte/{key}/{field}"), value));
            }
        }
    }
    // Denoised, the beauty goes to the PNG and to a Denoised element beside the noisy one. The
    // denoiser takes the filtered pixels, as V-Ray's does (its filter is applied while sampling)
    let rgb: Vec<[f32; 3]> = img.rgba.iter().map(|p| [p[0], p[1], p[2]]).collect();
    let mut denoise_seconds = None;
    let denoised = if denoise {
        let start = std::time::Instant::now();
        let d = boa_ray_denoise::denoise(w, h, &rgb, Some(&img.albedo), Some(&img.normal))
            .map_err(anyhow::Error::msg)?;
        let t = start.elapsed().as_secs_f64();
        denoise_seconds = Some(t);
        eprintln!("denoised in {t:.2} s");
        for (k, suffix) in ["R", "G", "B"].into_iter().enumerate() {
            channels.push((
                format!("Denoised.{suffix}"),
                d.iter().map(|p| p[k]).collect(),
            ));
        }
        Some(d)
    } else {
        None
    };
    // Light selects: each the sum of its lights' images, as V-Ray's light select elements
    let mut light_selects = Vec::new();
    for select in &scene.light_selects {
        let mut sum = vec![[0.0f32; 3]; w * h];
        for &l in &select.lights {
            for (s, c) in sum.iter_mut().zip(&img.light_rgb[l]) {
                for k in 0..3 {
                    s[k] += c[k];
                }
            }
        }
        for (k, suffix) in ["R", "G", "B"].into_iter().enumerate() {
            channels.push((
                format!("{}.{suffix}", select.name),
                sum.iter().map(|p| p[k]).collect(),
            ));
        }
        light_selects.push(select.name.clone());
    }
    if let Some(stats) = stats {
        let json = serde_json::json!({
            "renderer": if gpu { "boa-ray GPU" } else { "boa-ray CPU" },
            // Wall-clock to the finished image: denoising included
            "seconds": img.seconds + denoise_seconds.unwrap_or(0.0),
            "denoise_seconds": denoise_seconds,
            "samples_per_pixel": img.mean_samples,
            "max_samples_per_pixel": settings.samples_per_pixel,
            "noise_threshold": settings.noise_threshold,
            "max_depth": settings.max_depth,
            "sampler": format!("{:?}", settings.sampler),
            "threads": img.threads,
        });
        std::fs::write(stats, serde_json::to_string_pretty(&json)?)?;
    }

    // An element the scene asks for may also be one --elements writes
    let mut names = std::collections::HashSet::new();
    channels.retain(|(name, _)| names.insert(name.clone()));

    let layers = Layers {
        width: w,
        height: h,
        channels,
        light_selects,
        attributes,
    };
    layers.write_exr(output)?;
    if let Some(png) = png {
        let srgb = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            if v <= 0.003_130_8 {
                12.92 * v
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            }
        };
        let rgb: Vec<[f32; 3]> = match &denoised {
            Some(d) => d.iter().map(|p| p.map(srgb)).collect(),
            None => img
                .rgba
                .iter()
                .map(|p| [p[0], p[1], p[2]].map(srgb))
                .collect(),
        };
        let alpha: Vec<f32> = img.rgba.iter().map(|p| p[3]).collect();
        crate::png_io::write_png(png, w, h, &rgb, Some(&alpha))?;
    }
    Ok(())
}
