//! MaterialX: a material from a `.mtlx` file, boa-ray's second way in beside the `.vrscene`. The surface is an
//! `open_pbr_surface`, read into the same OpenPBR material V-Ray's OpenPBR mode becomes (constants through
//! [`Translator::vray_mtl`]), and every input a node graph drives becomes a texture
//! slot reading the graph ([`boa_ray_scene::Texture::Graph`]), which the renderer evaluates at each shading point
//! by MaterialX 1.39's standard library. Node inputs left out take MaterialX's defaults, as MuTracer 0.4's
//! `materialGraph/nodes.ts` lists them (MIT, Yi Shen).

use std::collections::HashMap;

use boa_ray_scene::{
    BumpMap, MapSlot, MaterialMap, SurfaceMaterial, Texture,
    mtlx::{MxGraph, MxInput, MxNode, MxOp, MxSelect},
};

use crate::Translator;

// ------------------------------------------------------------------------------------------------- XML

struct Element {
    tag: String,
    attrs: Vec<(String, String)>,
    children: Vec<usize>,
    parent: Option<usize>,
}

impl Element {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// The elements of an XML document (element 0 is the document itself); text and comments are dropped.
struct Doc {
    els: Vec<Element>,
}

fn decode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        match after.find(';') {
            Some(j) => {
                let entity = &after[..j];
                let ch = match entity {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    e if e.starts_with("#x") || e.starts_with("#X") => {
                        u32::from_str_radix(&e[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    e if e.starts_with('#') => e[1..].parse().ok().and_then(char::from_u32),
                    _ => None,
                };
                match ch {
                    Some(c) => out.push(c),
                    None => out.push_str(&rest[i..i + 2 + j]),
                }
                rest = &after[j + 1..];
            }
            None => {
                out.push_str(&rest[i..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

fn parse_xml(text: &str) -> Result<Doc, String> {
    let mut els = vec![Element {
        tag: "#document".into(),
        attrs: Vec::new(),
        children: Vec::new(),
        parent: None,
    }];
    let mut current = 0usize;
    let mut rest = text;
    while let Some(i) = rest.find('<') {
        rest = &rest[i..];
        for (open, close) in [
            ("<!--", "-->"),
            ("<?", "?>"),
            ("<![CDATA[", "]]>"),
            ("<!", ">"),
        ] {
            if rest.starts_with(open) {
                let end = rest
                    .find(close)
                    .ok_or("an unclosed comment or declaration")?;
                rest = &rest[end + close.len()..];
                break;
            }
        }
        if !rest.starts_with('<') || rest.starts_with("<!") || rest.starts_with("<?") {
            continue;
        }
        let end = rest.find('>').ok_or("an unclosed tag")?;
        let tag = &rest[1..end];
        rest = &rest[end + 1..];
        if let Some(name) = tag.strip_prefix('/') {
            if els[current].tag != name.trim() {
                return Err(format!("unexpected </{}>", name.trim()));
            }
            current = els[current].parent.ok_or("too many closing tags")?;
            continue;
        }
        let self_closing = tag.ends_with('/');
        let tag = tag.trim_end_matches('/');
        let name_end = tag.find(|c: char| c.is_whitespace()).unwrap_or(tag.len());
        let mut attrs = Vec::new();
        let mut a = &tag[name_end..];
        while let Some(eq) = a.find('=') {
            let name = a[..eq].trim().to_string();
            let after = a[eq + 1..].trim_start();
            let quote = after.chars().next().ok_or("an attribute without a value")?;
            if quote != '"' && quote != '\'' {
                return Err(format!("the attribute {name} isn't quoted"));
            }
            let close = after[1..]
                .find(quote)
                .ok_or("an unclosed attribute value")?;
            attrs.push((name, decode(&after[1..1 + close])));
            a = &after[close + 2..];
        }
        els.push(Element {
            tag: tag[..name_end].to_string(),
            attrs,
            children: Vec::new(),
            parent: Some(current),
        });
        let index = els.len() - 1;
        els[current].children.push(index);
        if !self_closing {
            current = index;
        }
    }
    if current != 0 {
        return Err(format!("<{}> is not closed", els[current].tag));
    }
    Ok(Doc { els })
}

// ----------------------------------------------------------------------------------------------- types

fn width_of(ty: &str) -> u8 {
    match ty {
        "vector2" => 2,
        "color3" | "vector3" => 3,
        "color4" | "vector4" => 4,
        _ => 1,
    }
}

fn op_of(category: &str) -> Option<MxOp> {
    use MxOp::*;
    Some(match category {
        "constant" => Constant,
        "dot" | "separate2" | "separate3" | "separate4" => Pass,
        "convert" => Convert,
        "abs" | "absval" => Abs,
        "floor" => Floor,
        "ceil" => Ceil,
        "round" => Round,
        "sign" => Sign,
        "sqrt" => Sqrt,
        "exp" => Exp,
        "ln" => Ln,
        "sin" => Sin,
        "cos" => Cos,
        "tan" => Tan,
        "asin" => Asin,
        "acos" => Acos,
        "normalize" => Normalize,
        "magnitude" => Magnitude,
        "add" => Add,
        "subtract" => Subtract,
        "multiply" => Multiply,
        "divide" => Divide,
        "modulo" => Modulo,
        "power" => Power,
        "min" => Min,
        "max" => Max,
        "dotproduct" => DotProduct,
        "crossproduct" => CrossProduct,
        "atan2" => Atan2,
        "mix" => Mix,
        "clamp" => Clamp,
        "smoothstep" => Smoothstep,
        "remap" => Remap,
        "range" => Range,
        "invert" => Invert,
        "contrast" => Contrast,
        "luminance" => Luminance,
        "combine2" | "combine3" | "combine4" => Combine,
        "extract" => Extract,
        "ifgreater" => IfGreater,
        "ifgreatereq" => IfGreaterEq,
        "ifequal" => IfEqual,
        "burn" => Burn,
        "dodge" => Dodge,
        "screen" => Screen,
        "overlay" => Overlay,
        "difference" => Difference,
        "plus" => Plus,
        "minus" => Minus,
        "splitlr" => SplitLr,
        "splittb" => SplitTb,
        "ramplr" => RampLr,
        "ramptb" => RampTb,
        "ramp4" => Ramp4,
        "place2d" => Place2d,
        "rotate2d" => Rotate2d,
        "rotate3d" => Rotate3d,
        "rgbtohsv" => RgbToHsv,
        "hsvtorgb" => HsvToRgb,
        "hsvadjust" => HsvAdjust,
        "transformpoint" => TransformPoint,
        "transformvector" => TransformVector,
        "transformnormal" => TransformNormal,
        "noise2d" => Noise2d,
        "noise3d" => Noise3d,
        "fractal3d" => Fractal3d,
        "cellnoise2d" => CellNoise2d,
        "cellnoise3d" => CellNoise3d,
        "worleynoise2d" => WorleyNoise2d,
        "worleynoise3d" => WorleyNoise3d,
        "image" | "tiledimage" => Image,
        "texcoord" => Texcoord,
        "position" => Position,
        "normal" => Normal,
        "tangent" => Tangent,
        "bitangent" => Bitangent,
        "normalmap" => NormalMap,
        _ => return None,
    })
}

/// What a left-out input takes: a constant, or the shading point's geometry.
enum Default {
    Value(Vec<f32>),
    Geometry(MxOp),
}

/// MaterialX 1.39's defaults (stdlib_defs.mtlx), as MuTracer lists them. `w` is the node's width.
fn default_input(op: MxOp, port: &str, w: u8) -> Default {
    use MxOp::*;
    let same = |x: f32| Default::Value(vec![x; w as usize]);
    let v = |x: &[f32]| Default::Value(x.to_vec());
    match (op, port) {
        (_, "texcoord") => Default::Geometry(Texcoord),
        (_, "position") => Default::Geometry(Position),
        (NormalMap, "normal") => Default::Geometry(Normal),
        (NormalMap, "tangent") => Default::Geometry(Tangent),
        (NormalMap, "bitangent") => Default::Geometry(Bitangent),
        (NormalMap, "in") => v(&[0.5, 0.5, 1.0]),
        (NormalMap, "scale") => v(&[1.0]),
        (Noise2d | Noise3d | Fractal3d, "amplitude") => same(1.0),
        (Fractal3d, "octaves") => v(&[3.0]),
        (Fractal3d, "lacunarity") => v(&[2.0]),
        (Fractal3d, "diminish") => v(&[0.5]),
        (WorleyNoise2d | WorleyNoise3d, "jitter") => v(&[1.0]),
        (SplitLr | SplitTb, "center") => v(&[0.5]),
        (Burn | Dodge | Screen | Overlay | Difference | Plus | Minus, "mix") => v(&[1.0]),
        (Invert, "amount") => same(1.0),
        (Remap | Range, "inhigh" | "outhigh") => same(1.0),
        (Range, "gamma") => same(1.0),
        (Contrast, "amount") => same(1.0),
        (Contrast, "pivot") => same(0.5),
        (Luminance, "lumacoeffs") => v(&[0.272_228_7, 0.674_081_8, 0.053_689_5]),
        (Rotate3d, "axis") => v(&[0.0, 1.0, 0.0]),
        (Atan2, "inx") => same(1.0),
        (TransformNormal, "in") => v(&[0.0, 0.0, 1.0]),
        (TransformPoint | TransformVector | TransformNormal, "fromspace" | "tospace") => v(&[-1.0]),
        (Place2d, "scale") => v(&[1.0, 1.0]),
        (Multiply | Divide | Power | Modulo, "in2") => same(1.0),
        (Clamp | Smoothstep, "high") => same(1.0),
        (IfGreater | IfGreaterEq, "value1") => v(&[1.0]),
        (HsvAdjust, "amount") => v(&[0.0, 1.0, 1.0]),
        (Image, "default") => same(0.0),
        (Combine, _) => v(&[0.0]),
        _ => same(0.0),
    }
}

/// A value from an attribute: numbers, booleans, and the spaces and strings nodes read.
fn parse_value(text: &str) -> Vec<f32> {
    match text.trim() {
        "true" => vec![1.0],
        "false" => vec![0.0],
        "world" => vec![1.0],
        "object" | "model" => vec![0.0],
        "" => vec![-1.0],
        t => t.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
    }
}

fn value_input(v: &[f32]) -> MxInput {
    let mut out = [0.0; 4];
    let w = v.len().clamp(1, 4);
    out[..w.min(v.len())].copy_from_slice(&v[..w.min(v.len())]);
    MxInput::Value(out, w as u8)
}

fn select_of(output: Option<&str>) -> MxSelect {
    match output {
        None | Some("out") | Some("") => MxSelect::All,
        Some("outcolor") => MxSelect::Rgb,
        Some(o) => match o.strip_prefix("out").and_then(|c| "xyzwrgba".find(c)) {
            Some(i) => MxSelect::Component((i % 4) as u8),
            None => MxSelect::All,
        },
    }
}

// ---------------------------------------------------------------------------------------------- reader

/// An input's source once read: a constant, or a node of the graph.
#[derive(Clone, Copy)]
enum Source {
    Value([f32; 4], u8),
    Node(u32, MxSelect),
}

struct Reader<'d> {
    doc: &'d Doc,
    /// The <materialx> element.
    root: usize,
    graph: MxGraph,
    done: HashMap<usize, u32>,
    /// Nodes whose inputs are being read: met again, the graph loops.
    reading: std::collections::HashSet<usize>,
    warnings: Vec<String>,
    /// Image files the graph reads, with how they're decoded: (node input to fill, path, BitmapBuffer
    /// parameters for the colour space).
    images: Vec<(u32, String, String)>,
}

impl<'d> Reader<'d> {
    fn el(&self, i: usize) -> &'d Element {
        &self.doc.els[i]
    }

    fn child(&self, scope: usize, name: &str) -> Option<usize> {
        self.el(scope).children.iter().copied().find(|&c| {
            self.el(c).attr("name") == Some(name)
                && !matches!(self.el(c).tag.as_str(), "input" | "output")
        })
    }

    /// A node by name, in the scope or the ones around it.
    fn find(&self, scope: usize, name: &str) -> Option<usize> {
        let mut at = Some(scope);
        while let Some(s) = at {
            if let Some(c) = self.child(s, name) {
                return Some(c);
            }
            at = self.el(s).parent;
        }
        None
    }

    fn input_of(&self, node: usize, name: &str) -> Option<usize> {
        self.el(node)
            .children
            .iter()
            .copied()
            .find(|&c| self.el(c).tag == "input" && self.el(c).attr("name") == Some(name))
    }

    /// The input holding a string's value: itself, or the nodegraph input its `interfacename` names.
    fn text_of(&self, input: usize) -> Option<usize> {
        let mut at = input;
        for _ in 0..16 {
            let e = self.el(at);
            let Some(interface) = e.attr("interfacename") else {
                return Some(at);
            };
            let graph = e.parent.and_then(|p| self.el(p).parent)?;
            at = self.input_of(graph, interface)?;
        }
        None
    }

    /// An attribute on an element or the nearest element around it.
    fn inherited(&self, el: usize, name: &str) -> Option<&'d str> {
        let mut at = Some(el);
        while let Some(i) = at {
            if let Some(v) = self.el(i).attr(name) {
                return Some(v);
            }
            at = self.el(i).parent;
        }
        None
    }

    fn push(&mut self, op: MxOp, width: u8, inputs: Vec<MxInput>) -> u32 {
        self.graph.nodes.push(MxNode { op, width, inputs });
        self.graph.nodes.len() as u32 - 1
    }

    /// Where an `<input>` (or `<output>`) element's value comes from.
    fn source(&mut self, input: usize) -> Source {
        let e = self.el(input);
        let scope = e
            .parent
            .and_then(|p| self.el(p).parent)
            .unwrap_or(self.root);
        if let Some(name) = e.attr("nodename") {
            // An output of a nodegraph names nodes inside that graph; a node's input, nodes beside it
            let at = if e.tag == "output" {
                e.parent.unwrap_or(0)
            } else {
                scope
            };
            return match self.find(at, name) {
                Some(n) => Source::Node(self.node(n), select_of(e.attr("output"))),
                None => {
                    self.warnings.push(format!("MaterialX: no node {name}"));
                    Source::Value([0.0; 4], 1)
                }
            };
        }
        if let Some(graph) = e.attr("nodegraph") {
            let Some(g) = self.child(self.root, graph) else {
                self.warnings
                    .push(format!("MaterialX: no nodegraph {graph}"));
                return Source::Value([0.0; 4], 1);
            };
            let wanted = e.attr("output");
            let out = self.el(g).children.iter().copied().find(|&c| {
                self.el(c).tag == "output"
                    && wanted.is_none_or(|w| self.el(c).attr("name") == Some(w))
            });
            return match out {
                Some(o) => self.source(o),
                None => Source::Value([0.0; 4], 1),
            };
        }
        if let Some(interface) = e.attr("interfacename") {
            // The nodegraph's own input of that name, with its value or its connection
            let graph = scope;
            if let Some(i) = self.input_of(graph, interface) {
                return self.source(i);
            }
            self.warnings
                .push(format!("MaterialX: no interface input {interface}"));
            return Source::Value([0.0; 4], 1);
        }
        let ty = e.attr("type").unwrap_or("float");
        let v = parse_value(e.attr("value").unwrap_or(""));
        let w = if ty == "string" || ty == "filename" || ty == "integer" || ty == "boolean" {
            1
        } else {
            width_of(ty)
        };
        let mut out = [0.0; 4];
        for (i, x) in out.iter_mut().enumerate().take(w as usize) {
            *x = v.get(i).or(v.first()).copied().unwrap_or(0.0);
        }
        Source::Value(out, w)
    }

    fn to_input(&self, s: Source) -> MxInput {
        match s {
            Source::Value(v, w) => MxInput::Value(v, w),
            Source::Node(node, select) => MxInput::Node { node, select },
        }
    }

    /// A node element as a node of the graph (once, however many inputs read it).
    fn node(&mut self, el: usize) -> u32 {
        if let Some(&n) = self.done.get(&el) {
            return n;
        }
        let e = self.el(el);
        if !self.reading.insert(el) {
            let name = e.attr("name").unwrap_or(&e.tag);
            self.warnings
                .push(format!("MaterialX: the graph loops through {name}; it gives 0"));
            return self.push(MxOp::Constant, 1, vec![value_input(&[0.0])]);
        }
        let category = e.tag.clone();
        let ty = e.attr("type").unwrap_or("float");
        let width = if ty == "multioutput" {
            self.input_of(el, "in")
                .and_then(|i| self.el(i).attr("type"))
                .map_or(3, width_of)
        } else {
            width_of(ty)
        };
        let Some(op) = op_of(&category) else {
            self.warnings.push(format!(
                "MaterialX node {category} isn't supported yet; it gives 0"
            ));
            let n = self.push(MxOp::Constant, width, vec![value_input(&[0.0])]);
            self.done.insert(el, n);
            self.reading.remove(&el);
            return n;
        };
        let mut inputs = Vec::with_capacity(op.ports().len());
        let mut file = None;
        for &port in op.ports() {
            if op == MxOp::Image && port == "file" {
                file = self.input_of(el, "file").and_then(|i| self.text_of(i));
                inputs.push(MxInput::Value([0.0; 4], 1));
                continue;
            }
            if op == MxOp::Image && port.ends_with("addressmode") {
                // tiledimage always repeats
                let mode = match self.input_of(el, port).and_then(|i| self.text_of(i)) {
                    _ if category == "tiledimage" => 2.0,
                    Some(i) => match self.el(i).attr("value") {
                        Some("constant") => 0.0,
                        Some("clamp") => 1.0,
                        Some("mirror") => 3.0,
                        _ => 2.0,
                    },
                    None => 2.0,
                };
                inputs.push(value_input(&[mode]));
                continue;
            }
            let input = match self.input_of(el, port) {
                Some(i) => {
                    let s = self.source(i);
                    self.to_input(s)
                }
                None => match default_input(op, port, width) {
                    Default::Value(v) => value_input(&v),
                    Default::Geometry(g) => {
                        let (w, arg) = match g {
                            MxOp::Texcoord => (2, 0.0),
                            // MaterialX's defaults: object space for noise positions, world for a normal map's frame
                            MxOp::Position => (3, 0.0),
                            _ => (3, 1.0),
                        };
                        let n = self.push(g, w, vec![value_input(&[arg])]);
                        MxInput::Node {
                            node: n,
                            select: MxSelect::All,
                        }
                    }
                },
            };
            inputs.push(input);
        }
        // tiledimage: its tiling and offset folded into the coordinates it reads
        if category == "tiledimage" {
            let get = |r: &mut Reader, name: &str, d: [f32; 2]| match r.input_of(el, name) {
                Some(i) => {
                    let s = r.source(i);
                    r.to_input(s)
                }
                None => value_input(&d),
            };
            let tiling = get(self, "uvtiling", [1.0, 1.0]);
            let offset = get(self, "uvoffset", [0.0, 0.0]);
            let tiled = self.push(MxOp::Multiply, 2, vec![inputs[2], tiling]);
            let shifted = self.push(
                MxOp::Subtract,
                2,
                vec![
                    MxInput::Node {
                        node: tiled,
                        select: MxSelect::All,
                    },
                    offset,
                ],
            );
            inputs[2] = MxInput::Node {
                node: shifted,
                select: MxSelect::All,
            };
        }
        let n = self.push(op, width, inputs);
        if let Some(f) = file {
            let fe = self.el(f);
            let prefix = self.inherited(f, "fileprefix").unwrap_or("");
            let path = format!("{prefix}{}", fe.attr("value").unwrap_or(""));
            // The colour space on the image's file input, its node, or the nearest element around the value;
            // a colour image that names none is sRGB, as MuTracer and most exporters take it
            let own = self.input_of(el, "file").and_then(|i| self.el(i).attr("colorspace"));
            let space = own
                .or(e.attr("colorspace"))
                .or(self.inherited(f, "colorspace"))
                .unwrap_or("")
                .to_lowercase();
            let decode = match space.as_str() {
                "srgb_texture" | "srgb_displayp3" => "color_space=2;".to_string(),
                "g22_rec709" | "g22_ap1" | "adobergb" => format!("color_space=1; gamma={};", 1.0 / 2.2),
                "g18_rec709" => format!("color_space=1; gamma={};", 1.0 / 1.8),
                "" if ty.starts_with("color") => "color_space=2;".to_string(),
                "" | "raw" | "acescg" | "lin_ap1" | "lin_rec709" | "lin_srgb" | "lin_adobergb"
                | "lin_displayp3" => "color_space=0;".to_string(),
                other => {
                    self.warnings.push(format!(
                        "MaterialX: colour space {other} isn't known; the image is read as sRGB"
                    ));
                    "color_space=2;".to_string()
                }
            };
            self.images.push((n, path, decode));
        }
        self.done.insert(el, n);
        self.reading.remove(&el);
        n
    }
}

// --------------------------------------------------------------------------------------------- surface

impl Translator<'_> {
    /// The material `name` (or the first) of a `.mtlx` document, `folder` being where its images are.
    pub(crate) fn material_x(
        &mut self,
        text: &str,
        name: Option<&str>,
        folder: &str,
    ) -> Option<SurfaceMaterial> {
        let doc = match parse_xml(text) {
            Ok(d) => d,
            Err(e) => {
                self.warn(format!("MaterialX: {e}"));
                return None;
            }
        };
        let root = doc.els[0].children.first().copied()?;
        let materials: Vec<usize> = doc.els[root]
            .children
            .iter()
            .copied()
            .filter(|&c| doc.els[c].tag == "surfacematerial")
            .collect();
        let material = match name {
            Some(n) => materials
                .iter()
                .copied()
                .find(|&m| doc.els[m].attr("name") == Some(n)),
            None => materials.first().copied(),
        };
        let Some(material) = material else {
            self.warn(format!(
                "MaterialX: no surfacematerial{}",
                name.map(|n| format!(" {n}")).unwrap_or_default()
            ));
            return None;
        };
        let mut r = Reader {
            root,
            doc: &doc,
            graph: MxGraph::default(),
            done: HashMap::new(),
            reading: std::collections::HashSet::new(),
            warnings: Vec::new(),
            images: Vec::new(),
        };
        let shader = r
            .input_of(material, "surfaceshader")
            .and_then(|i| doc.els[i].attr("nodename"))
            .and_then(|n| r.find(root, n));
        let Some(shader) = shader else {
            self.warn("MaterialX: the material has no surface shader".into());
            return None;
        };
        if doc.els[shader].tag != "open_pbr_surface" {
            self.warn(format!(
                "MaterialX surface {} isn't supported yet (open_pbr_surface is)",
                doc.els[shader].tag
            ));
            return None;
        }
        // Each OpenPBR input: a constant, or a node of the graph
        let mut read = |name: &str, d: &[f32]| -> Source {
            match r.input_of(shader, name) {
                Some(i) => r.source(i),
                None => {
                    let mut v = [0.0; 4];
                    v[..d.len()].copy_from_slice(d);
                    Source::Value(v, d.len() as u8)
                }
            }
        };
        let base_weight = read("base_weight", &[1.0]);
        let base_color = read("base_color", &[0.8, 0.8, 0.8]);
        let roughness = read("base_diffuse_roughness", &[0.0]);
        let metalness = read("base_metalness", &[0.0]);
        let specular_weight = read("specular_weight", &[1.0]);
        let specular_color = read("specular_color", &[1.0, 1.0, 1.0]);
        let specular_roughness = read("specular_roughness", &[0.3]);
        let specular_ior = read("specular_ior", &[1.5]);
        let anisotropy = read("specular_roughness_anisotropy", &[0.0]);
        let transmission_weight = read("transmission_weight", &[0.0]);
        let transmission_color = read("transmission_color", &[1.0, 1.0, 1.0]);
        let transmission_depth = read("transmission_depth", &[0.0]);
        let coat_weight = read("coat_weight", &[0.0]);
        let coat_color = read("coat_color", &[1.0, 1.0, 1.0]);
        let coat_roughness = read("coat_roughness", &[0.0]);
        let coat_ior = read("coat_ior", &[1.6]);
        let coat_darkening = read("coat_darkening", &[1.0]);
        let fuzz_weight = read("fuzz_weight", &[0.0]);
        let fuzz_color = read("fuzz_color", &[1.0, 1.0, 1.0]);
        let fuzz_roughness = read("fuzz_roughness", &[0.5]);
        let film_weight = read("thin_film_weight", &[0.0]);
        let film_thickness = read("thin_film_thickness", &[0.5]);
        let film_ior = read("thin_film_ior", &[1.4]);
        let emission_luminance = read("emission_luminance", &[0.0]);
        let emission_color = read("emission_color", &[1.0, 1.0, 1.0]);
        let opacity = read("geometry_opacity", &[1.0]);
        let thin_walled = read("geometry_thin_walled", &[0.0]);
        let subsurface = read("subsurface_weight", &[0.0]);
        let normal = r.input_of(shader, "geometry_normal").map(|i| r.source(i));

        // A product of two inputs (base weight × colour, …): a constant when both are, else a node
        let product = |r: &mut Reader, a: Source, b: Source, w: u8| -> Source {
            match (a, b) {
                (Source::Value(x, wx), Source::Value(y, wy)) => {
                    let mut v = [0.0; 4];
                    for (i, out) in v.iter_mut().enumerate() {
                        *out = x[i % wx.max(1) as usize] * y[i % wy.max(1) as usize];
                    }
                    Source::Value(v, wx.max(wy))
                }
                _ => {
                    let (ia, ib) = (r.to_input(a), r.to_input(b));
                    Source::Node(r.push(MxOp::Multiply, w, vec![ia, ib]), MxSelect::All)
                }
            }
        };
        let diffuse = product(&mut r, base_color, base_weight, 3);
        let film = product(&mut r, film_thickness, film_weight, 1);
        let refract = product(&mut r, transmission_color, transmission_weight, 3);
        let sheen = product(&mut r, fuzz_color, fuzz_weight, 3);
        let emission = product(&mut r, emission_color, emission_luminance, 3);

        let (warnings, images, graph) = (
            std::mem::take(&mut r.warnings),
            std::mem::take(&mut r.images),
            std::mem::take(&mut r.graph),
        );
        let graph_index = self.graphs.len();
        for w in warnings {
            self.warn(w);
        }
        let mut graph = graph;
        for (node, path, decode) in images {
            if path.is_empty() {
                self.warn("MaterialX: an image node names no file; it gives its default".into());
                continue;
            }
            // Beside the .mtlx where the scene says it is, else as written from the scene (a .mtlx from
            // another machine, found beside the scene by name)
            let mut tries = vec![path.clone()];
            if !folder.is_empty() && !std::path::Path::new(&path).is_absolute() {
                tries.insert(0, format!("{folder}/{path}"));
            }
            let mut image = None;
            // a place it wasn't found isn't worth a warning when the next one has it
            let warned = self.warnings.len();
            for full in tries {
                let full = full.replace('\\', "/");
                let buffer = format!("BitmapBuffer mtlx_image {{ file=\"{full}\"; {decode} }}\n");
                let parsed = boa_ray_vrscene::Scene::parse(&buffer).ok();
                // Images are cached by plugin name: each file and decoding is one of its own
                image = parsed
                    .as_ref()
                    .and_then(|s| s.get("mtlx_image"))
                    .and_then(|b| {
                        let mut b = b.clone();
                        b.name = format!("mtlx_image {full} {decode}");
                        self.image(&b)
                    });
                if image.is_some() {
                    self.warnings.truncate(warned);
                    break;
                }
            }
            match image {
                Some(i) => graph.nodes[node as usize].inputs[0] = MxInput::Image(i),
                None => self.warn(format!(
                    "MaterialX: image {path} not found; the node gives its default"
                )),
            }
        }
        self.graphs.push(graph);

        // The constants, as an OpenPBR-mode VRayMtl
        let num = |s: Source| match s {
            Source::Value(v, _) => v[0],
            Source::Node(..) => f32::NAN,
        };
        let col = |s: Source| match s {
            Source::Value(v, w) => {
                let c = |i: usize| v[i % w.max(1) as usize];
                format!("Color({}, {}, {})", c(0), c(1), c(2))
            }
            Source::Node(..) => "Color(1, 1, 1)".into(),
        };
        let or = |x: f32, d: f32| if x.is_nan() { d } else { x };
        let mut warned = Vec::new();
        let constant = |s: Source, what: &str, d: f32, warned: &mut Vec<String>| {
            if matches!(s, Source::Node(..)) {
                warned.push(format!(
                    "MaterialX: a textured {what} isn't supported yet; it takes {d}"
                ));
            }
            or(num(s), d)
        };
        let depth = constant(transmission_depth, "transmission_depth", 0.0, &mut warned);
        // A thin film the graph drives: its thickness times its weight per point (none where the weight is 0)
        let film_driven =
            matches!(film_weight, Source::Node(..)) || matches!(film_thickness, Source::Node(..));
        let film_on = film_driven || or(num(film_weight), 0.0) > 0.0;
        let film_nm = or(num(film_thickness), 0.5) * 1000.0;
        if constant(subsurface, "subsurface_weight", 0.0, &mut warned) > 0.0 {
            warned.push("MaterialX: subsurface isn't supported yet".into());
        }
        let ior = constant(specular_ior, "specular_ior", 1.5, &mut warned);
        let mut text = format!(
            "BRDFVRayMtl mtlx {{ option_shading_model=1; option_use_roughness=1; option_energy_mode=1; brdf_type=4; gtr_energy_compensation=2; \
             diffuse={}; roughness={}; metalness={}; reflect={}; reflect_weight={}; reflect_glossiness={}; refract_glossiness={}; \
             fresnel=1; fresnel_ior={ior}; refract_ior={ior}; anisotropy={}; refract={}; refract_affect_shadows=1; \
             coat_amount={}; coat_color={}; coat_glossiness={}; coat_ior={}; coat_darkening={}; \
             sheen_amount={}; sheen_color={}; sheen_glossiness={}; self_illumination={}; opacity={}; refract_thin_walled={}; ",
            col(diffuse),
            or(num(roughness), 0.0),
            or(num(metalness), 0.0),
            col(specular_color),
            constant(specular_weight, "specular_weight", 1.0, &mut warned),
            or(num(specular_roughness), 0.3),
            or(num(specular_roughness), 0.3),
            or(num(anisotropy), 0.0),
            if depth > 0.0 {
                col(transmission_weight)
            } else {
                col(refract)
            },
            or(num(coat_weight), 0.0),
            col(coat_color),
            or(num(coat_roughness), 0.0),
            constant(coat_ior, "coat_ior", 1.6, &mut warned),
            constant(coat_darkening, "coat_darkening", 1.0, &mut warned),
            // the fuzz's weight dims what is under it; a driven weight goes into the colour's slot, and dims as 1
            or(num(fuzz_weight), 1.0),
            if num(fuzz_weight).is_nan() { col(sheen) } else { col(fuzz_color) },
            or(num(fuzz_roughness), 0.5),
            col(emission),
            or(num(opacity), 1.0),
            (constant(thin_walled, "geometry_thin_walled", 0.0, &mut warned) != 0.0) as u8,
        );
        if depth > 0.0 {
            text += &format!(
                "fog_color={}; fog_depth={depth}; fog_unit_scale_on=0; ",
                col(transmission_color)
            );
        }
        if film_on {
            let film_ior = constant(film_ior, "thin_film_ior", 1.4, &mut warned);
            text += &format!(
                "thin_film_on=1; thin_film_thickness=0; thin_film_thickness_min={film_nm}; thin_film_thickness_max={film_nm}; thin_film_ior={film_ior}; "
            );
        }
        text += "}\n";
        for w in warned {
            self.warn(w);
        }
        let parsed = boa_ray_vrscene::Scene::parse(&text).ok()?;
        let mut m = self.vray_mtl(parsed.get("mtlx")?);
        // A constant film weight blends the film's reflectance in; a driven one thins the film instead (below)
        if film_on && !film_driven {
            m.constants.thin_film_weight = or(num(film_weight), 1.0).clamp(0.0, 1.0);
        }

        // Every input a graph drives, as a texture slot reading it
        let slot = |t: &mut Self, s: Source, slot: MapSlot, maps: &mut Vec<MaterialMap>| {
            if let Source::Node(node, select) = s {
                let texture = t.textures.len();
                t.textures.push(Texture::Graph {
                    graph: graph_index,
                    node,
                    select,
                });
                maps.push(MaterialMap { slot, texture });
            }
        };
        let mut maps = std::mem::take(&mut m.maps);
        slot(self, diffuse, MapSlot::BaseColor, &mut maps);
        slot(self, roughness, MapSlot::DiffuseRoughness, &mut maps);
        slot(self, metalness, MapSlot::Metalness, &mut maps);
        slot(self, specular_color, MapSlot::SpecularColor, &mut maps);
        slot(
            self,
            specular_roughness,
            MapSlot::SpecularRoughness,
            &mut maps,
        );
        slot(
            self,
            specular_roughness,
            MapSlot::RefractionRoughness,
            &mut maps,
        );
        slot(self, anisotropy, MapSlot::Anisotropy, &mut maps);
        if depth <= 0.0 {
            slot(self, refract, MapSlot::Refraction, &mut maps);
        } else {
            slot(self, transmission_weight, MapSlot::Refraction, &mut maps);
        }
        slot(self, coat_weight, MapSlot::CoatAmount, &mut maps);
        slot(self, coat_color, MapSlot::CoatColor, &mut maps);
        slot(self, coat_roughness, MapSlot::CoatRoughness, &mut maps);
        slot(self, sheen, MapSlot::SheenColor, &mut maps);
        slot(self, fuzz_roughness, MapSlot::SheenRoughness, &mut maps);
        slot(self, emission, MapSlot::Emission, &mut maps);
        slot(self, opacity, MapSlot::Opacity, &mut maps);
        if film_driven {
            slot(self, film, MapSlot::ThinFilmThickness, &mut maps);
        }
        m.maps = maps;

        // The normal: a normalmap node's tangent-space input becomes boa-ray's normal map (in the surface's own
        // tangent frame), any other graph output the shading normal itself, in world space
        if let Some(Source::Node(node, select)) = normal {
            let nm = &self.graphs[graph_index].nodes[node as usize];
            let direct = (nm.op == MxOp::NormalMap)
                .then(|| match (nm.inputs.first(), nm.inputs.get(1)) {
                    (Some(&MxInput::Node { node, select }), scale) => Some((
                        node,
                        select,
                        match scale {
                            Some(MxInput::Value(v, _)) => v[0],
                            _ => 1.0,
                        },
                    )),
                    _ => None,
                })
                .flatten();
            let (node, select, amount, normal_map, world) = match direct {
                Some((n, s, scale)) => (n, s, scale, true, false),
                None => (node, select, 1.0, false, true),
            };
            self.textures.push(Texture::Graph {
                graph: graph_index,
                node,
                select,
            });
            m.bump = Some(BumpMap {
                texture: self.textures.len() - 1,
                amount,
                normal_map,
                world,
            });
        }
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_xml() {
        let doc = parse_xml(r#"<?xml version="1.0"?><!-- c --><materialx version="1.39"><input name="a" value="1, 2" /><x>t</x></materialx>"#).unwrap();
        let root = doc.els[0].children[0];
        assert_eq!(doc.els[root].tag, "materialx");
        assert_eq!(
            doc.els[doc.els[root].children[0]].attr("value"),
            Some("1, 2")
        );
        assert_eq!(parse_value("1, 2"), vec![1.0, 2.0]);
    }
}
