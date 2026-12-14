//! Images as named float channels, read from EXR or PNG, written to EXR.

use std::path::Path;

use anyhow::{Context, Result, bail};
use exr::prelude::*;

/// EXR header attribute boa-ray writes to say which elements are light selects (`;`-separated names).
const LIGHT_SELECTS: &str = "boa-ray.lightSelects";

/// Channels are named the EXR way: `R`, `G`, `B`, `A` for the beauty, `<element>.R` and so on for
/// render elements.
pub struct Layers {
    pub width: usize,
    pub height: usize,
    pub channels: Vec<(String, Vec<f32>)>,
    /// Elements that are LightMix light selects.
    pub light_selects: Vec<String>,
    /// Text attributes for the file's header (Cryptomatte's manifests).
    pub attributes: Vec<(String, String)>,
}

impl Layers {
    pub fn open(path: &Path) -> Result<Layers> {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        {
            return Self::from_png(path).with_context(|| path.display().to_string());
        }
        if let Some(layers) = crate::tools::read_image(path) {
            return layers.with_context(|| path.display().to_string());
        }
        {
            Self::from_exr(path)
        }
        .with_context(|| path.display().to_string())
    }

    /// A PNG as display-encoded floats in 0..1 (no transfer function is undone).
    fn from_png(path: &Path) -> Result<Layers> {
        let (w, h, px) = crate::png_io::read_png(path)?;
        let plane = |k: usize| px.iter().map(|p| p[k]).collect::<Vec<f32>>();
        Ok(Layers {
            width: w,
            height: h,
            light_selects: Vec::new(),
            attributes: Vec::new(),
            channels: vec![
                ("R".into(), plane(0)),
                ("G".into(), plane(1)),
                ("B".into(), plane(2)),
            ],
        })
    }

    fn from_exr(path: &Path) -> Result<Layers> {
        let image = read_all_flat_layers_from_file(path)?;
        let size = image.attributes.display_window.size;
        let mut channels = Vec::new();
        let mut light_selects = Vec::new();
        for layer in &image.layer_data {
            if let Some(AttributeValue::Text(t)) =
                layer.attributes.other.get(&Text::from(LIGHT_SELECTS))
            {
                light_selects.extend(
                    t.to_string()
                        .split(';')
                        .filter(|s| !s.is_empty())
                        .map(String::from),
                );
            }
            if layer.size != size {
                bail!("layers with their own size aren't supported yet");
            }
            let prefix = layer
                .attributes
                .layer_name
                .as_ref()
                .map(|n| format!("{n}."))
                .unwrap_or_default();
            for ch in &layer.channel_data.list {
                let values: Vec<f32> = ch.sample_data.values_as_f32().collect();
                channels.push((format!("{prefix}{}", ch.name), values));
            }
        }
        Ok(Layers {
            light_selects,
            attributes: Vec::new(),
            width: size.0,
            height: size.1,
            channels,
        })
    }

    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.channels
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }

    /// The beauty as interleaved RGB.
    pub fn beauty(&self) -> Result<Vec<f32>> {
        let (Some(r), Some(g), Some(b)) = (self.get("R"), self.get("G"), self.get("B")) else {
            bail!("no R, G, B channels");
        };
        Ok(r.iter()
            .zip(g)
            .zip(b)
            .flat_map(|((r, g), b)| [*r, *g, *b])
            .collect())
    }

    pub fn write_exr(&self, path: &Path) -> Result<()> {
        let list: Vec<AnyChannel<FlatSamples>> = self
            .channels
            .iter()
            .map(|(name, v)| AnyChannel::new(name.as_str(), FlatSamples::F32(v.clone())))
            .collect();
        let mut attributes = LayerAttributes::default();
        if !self.light_selects.is_empty() {
            attributes.other.insert(
                Text::from(LIGHT_SELECTS),
                AttributeValue::Text(Text::from(self.light_selects.join(";").as_str())),
            );
        }
        for (name, value) in &self.attributes {
            attributes.other.insert(
                Text::from(name.as_str()),
                AttributeValue::Text(Text::from(value.as_str())),
            );
        }
        let layer = Layer::new(
            (self.width, self.height),
            attributes,
            Encoding::SMALL_LOSSLESS,
            AnyChannels::sort(list.into()),
        );
        Image::from_layer(layer).write().to_file(path)?;
        Ok(())
    }
}
