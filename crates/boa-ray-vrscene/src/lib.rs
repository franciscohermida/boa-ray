//! Reads V-Ray `.vrscene` files into plugins and their parameter values.
//!
//! The format is V-Ray's text scene description: `PluginType name { param=value; ... }` blocks, where
//! a later block with the same name adds or overrides parameters. Lists can be written out, dumped
//! as little-endian hex (`ListIntHex("...")`), or zlib-compressed (`ZIPC` = base64, `ZIPB` = hex).
//! `TransformHex` is nine `f32` matrix values, four bytes of padding and three `f64` offsets, as
//! V-Ray 7 writes it. Animated values come from `interpolate((t, v), ...)` and `#time t`.
//!
//! This crate only reads the file. What a plugin means is the translator's job.

mod decode;
mod lexer;
mod parser;
mod value;
pub mod vrmesh;

use std::path::{Path, PathBuf};

use indexmap::IndexMap;

pub use value::{Key, PluginRef, Transform, Value};

/// A plugin instance: its V-Ray type (`BRDFVRayMtl`), its name, and the parameters the file set.
/// Parameters the file leaves out take the plugin's default, which this crate doesn't know.
#[derive(Debug, Clone, PartialEq)]
pub struct Plugin {
    pub kind: String,
    pub name: String,
    pub params: IndexMap<String, Value>,
}

impl Plugin {
    pub fn get(&self, param: &str) -> Option<&Value> {
        self.params.get(param)
    }
}

/// Every plugin in a file, in the order each first appeared.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    pub plugins: IndexMap<String, Plugin>,
}

impl Scene {
    /// Parses one file's text. `#include` is an error here; use [`Scene::load`] for files that have it.
    pub fn parse(src: &str) -> Result<Scene, Error> {
        let mut scene = Scene::default();
        parser::parse_into(&mut scene, src, None)?;
        Ok(scene)
    }

    /// Reads a file and the files it `#include`s, resolved against the including file's folder.
    pub fn load(path: impl AsRef<Path>) -> Result<Scene, Error> {
        let mut scene = Scene::default();
        load_into(&mut scene, path.as_ref())?;
        Ok(scene)
    }

    pub fn get(&self, name: &str) -> Option<&Plugin> {
        self.plugins.get(name)
    }

    /// The plugins of one type, e.g. every `Node`.
    pub fn of_kind<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a Plugin> + 'a {
        self.plugins.values().filter(move |p| p.kind == kind)
    }
}

pub(crate) fn load_into(scene: &mut Scene, path: &Path) -> Result<(), Error> {
    let src = std::fs::read_to_string(path).map_err(|e| Error::Io(path.to_path_buf(), e))?;
    parser::parse_into(scene, &src, Some(path))
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(PathBuf, std::io::Error),
    #[error("{file}line {line}, column {column}: {message}")]
    Syntax {
        file: String,
        line: usize,
        column: usize,
        message: String,
    },
}

#[cfg(test)]
mod tests;
