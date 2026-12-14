/// A parameter value as the file wrote it, with hex and compressed lists already decoded.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Vector([f32; 3]),
    Color([f32; 3]),
    AColor([f32; 4]),
    /// Three column vectors: the x, y and z axes.
    Matrix([[f32; 3]; 3]),
    Transform(Transform),
    ListInt(Vec<i32>),
    ListFloat(Vec<f32>),
    ListVector(Vec<[f32; 3]>),
    ListColor(Vec<[f32; 3]>),
    ListString(Vec<String>),
    /// `List(...)`: mixed values, e.g. a mesh's map channels.
    List(Vec<Value>),
    /// Another plugin, or one of its outputs (`tex::out_alpha`).
    Ref(PluginRef),
    /// Keyframes from `interpolate(...)` or `#time` blocks, sorted by time.
    Animated(Vec<Key>),
}

/// A placement: the matrix's columns are the x, y and z axes; the offset is in double precision,
/// as V-Ray stores it for large-world accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub matrix: [[f32; 3]; 3],
    pub offset: [f64; 3],
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        offset: [0.0; 3],
    };
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PluginRef {
    pub plugin: String,
    pub output: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Key {
    pub time: f64,
    pub value: Value,
}

impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Bool(v) => Some(f64::from(u8::from(*v))),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            Value::Bool(v) => Some(i64::from(*v)),
            Value::Float(v) if v.fract() == 0.0 => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        self.as_i64().map(|v| v != 0)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_ref(&self) -> Option<&PluginRef> {
        match self {
            Value::Ref(r) => Some(r),
            _ => None,
        }
    }

    /// The value at the first keyframe when animated, the value itself otherwise.
    pub fn first(&self) -> &Value {
        match self {
            Value::Animated(keys) if !keys.is_empty() => keys[0].value.first(),
            v => v,
        }
    }

    /// A short type name for reports.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Bool(_) => "bool",
            Value::String(_) => "string",
            Value::Vector(_) => "Vector",
            Value::Color(_) => "Color",
            Value::AColor(_) => "AColor",
            Value::Matrix(_) => "Matrix",
            Value::Transform(_) => "Transform",
            Value::ListInt(_) => "ListInt",
            Value::ListFloat(_) => "ListFloat",
            Value::ListVector(_) => "ListVector",
            Value::ListColor(_) => "ListColor",
            Value::ListString(_) => "ListString",
            Value::List(_) => "List",
            Value::Ref(_) => "plugin",
            Value::Animated(_) => "animated",
        }
    }
}
