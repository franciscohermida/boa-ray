//! MaterialX node graphs, as a scene holds them: the nodes of one material's graph in an order where each
//! reads only nodes before it, evaluated at a shading point by MaterialX 1.39's standard library semantics.
//! A [`crate::Texture::Graph`] reads one node's output, so any textured material parameter can come from a
//! graph. Values are up to four components; a float is one.

/// A node's operation: MaterialX's node category, with its inputs in [`MxOp::ports`]' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxOp {
    Constant,
    /// Passes its input on: MaterialX's `dot`, `convert` and `separate` nodes (an output picks a part).
    Pass,
    Convert,
    Abs,
    Floor,
    Ceil,
    Round,
    Sign,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Normalize,
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    Power,
    Min,
    Max,
    DotProduct,
    CrossProduct,
    Atan2,
    Magnitude,
    Mix,
    Clamp,
    Smoothstep,
    Remap,
    Range,
    Invert,
    Contrast,
    Luminance,
    Combine,
    Extract,
    IfGreater,
    IfGreaterEq,
    IfEqual,
    Burn,
    Dodge,
    Screen,
    Overlay,
    Difference,
    Plus,
    Minus,
    SplitLr,
    SplitTb,
    RampLr,
    RampTb,
    Ramp4,
    Place2d,
    Rotate2d,
    Rotate3d,
    RgbToHsv,
    HsvToRgb,
    HsvAdjust,
    /// Object to world or back, for a point, a vector or a normal; the same space passes unchanged.
    TransformPoint,
    TransformVector,
    TransformNormal,
    Noise2d,
    Noise3d,
    Fractal3d,
    CellNoise2d,
    CellNoise3d,
    WorleyNoise2d,
    WorleyNoise3d,
    /// An image at texture coordinates: `image` and `tiledimage` (whose tiling is folded into its
    /// coordinates when the graph is read).
    Image,
    Texcoord,
    Position,
    Normal,
    Tangent,
    Bitangent,
    /// MaterialX's `normalmap`: a tangent-space normal turned into a world-space one.
    NormalMap,
}

impl MxOp {
    /// The inputs the node reads, in order. A missing one takes its default when the graph is read.
    pub fn ports(self) -> &'static [&'static str] {
        use MxOp::*;
        match self {
            Constant => &["value"],
            Pass | Convert | Abs | Floor | Ceil | Round | Sign | Sqrt | Exp | Ln | Sin | Cos
            | Tan | Asin | Acos | Normalize | Magnitude | RgbToHsv | HsvToRgb => &["in"],
            Add | Subtract | Multiply | Divide | Modulo | Power | Min | Max | DotProduct
            | CrossProduct => &["in1", "in2"],
            Atan2 => &["iny", "inx"],
            Mix => &["bg", "fg", "mix"],
            Clamp | Smoothstep => &["in", "low", "high"],
            Remap => &["in", "inlow", "inhigh", "outlow", "outhigh"],
            Range => &[
                "in", "inlow", "inhigh", "outlow", "outhigh", "gamma", "doclamp",
            ],
            Invert => &["in", "amount"],
            Contrast => &["in", "amount", "pivot"],
            Luminance => &["in", "lumacoeffs"],
            Combine => &["in1", "in2", "in3", "in4"],
            Extract => &["in", "index"],
            IfGreater | IfGreaterEq | IfEqual => &["value1", "value2", "in1", "in2"],
            Burn | Dodge | Screen | Overlay | Difference | Plus | Minus => &["fg", "bg", "mix"],
            SplitLr => &["texcoord", "center", "valuel", "valuer"],
            SplitTb => &["texcoord", "center", "valuet", "valueb"],
            RampLr => &["texcoord", "valuel", "valuer"],
            RampTb => &["texcoord", "valuet", "valueb"],
            Ramp4 => &["texcoord", "valuetl", "valuetr", "valuebl", "valuebr"],
            Place2d => &[
                "texcoord",
                "pivot",
                "scale",
                "rotate",
                "offset",
                "operationorder",
            ],
            Rotate2d => &["in", "amount"],
            Rotate3d => &["in", "amount", "axis"],
            HsvAdjust => &["in", "amount"],
            TransformPoint | TransformVector | TransformNormal => &["in", "fromspace", "tospace"],
            Noise2d => &["texcoord", "amplitude", "pivot"],
            Noise3d => &["position", "amplitude", "pivot"],
            Fractal3d => &["position", "amplitude", "octaves", "lacunarity", "diminish"],
            CellNoise2d => &["texcoord"],
            CellNoise3d => &["position"],
            WorleyNoise2d => &["texcoord", "jitter", "style"],
            WorleyNoise3d => &["position", "jitter", "style"],
            // address modes: 0 constant (the default outside 0..1), 1 clamp, 2 periodic, 3 mirror
            Image => &["file", "default", "texcoord", "uaddressmode", "vaddressmode"],
            Texcoord => &["index"],
            Position | Normal | Tangent | Bitangent => &["space"],
            NormalMap => &["in", "scale", "normal", "tangent", "bitangent"],
        }
    }
}

/// Which part of a node's value an input reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MxSelect {
    /// The whole value (`out`).
    All,
    /// One component (`outx`, `outr`, …).
    Component(u8),
    /// The colour of a colour with alpha (`outcolor`).
    Rgb,
}

/// Where an input's value comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MxInput {
    /// A constant of `width` components.
    Value([f32; 4], u8),
    /// An earlier node's output.
    Node { node: u32, select: MxSelect },
    /// An image of the scene's, for an `Image` node's `file`.
    Image(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MxNode {
    pub op: MxOp,
    /// Components of its value: 1 float, 2 vector2, 3 color3 or vector3, 4 color4 or vector4.
    pub width: u8,
    pub inputs: Vec<MxInput>,
}

/// One material's graph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MxGraph {
    pub nodes: Vec<MxNode>,
}
