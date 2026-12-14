//! Where a build adds commands and image formats of its own. This one adds none.

use std::path::Path;

use anyhow::Result;
use clap::Subcommand;

use crate::image::Layers;

#[derive(Subcommand)]
pub enum Tool {}

pub fn run(tool: Tool) -> Result<()> {
    match tool {}
}

/// Image formats beyond EXR and PNG; None when the path isn't one of them.
pub fn read_image(_path: &Path) -> Option<Result<Layers>> {
    None
}
