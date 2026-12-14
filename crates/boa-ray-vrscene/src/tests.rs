use super::*;

#[test]
fn later_blocks_override_and_time_blocks_animate() {
    let scene = Scene::parse(
        "Node n { visible=1; geometry=g::out; }\n\
         #time 0\n Node n { scale=1.5; }\n\
         #time 2\n Node n { scale=-2e1; }\n",
    )
    .unwrap();
    let n = scene.get("n").unwrap();
    assert_eq!(n.get("visible"), Some(&Value::Int(1)));
    assert_eq!(
        n.get("geometry"),
        Some(&Value::Ref(PluginRef {
            plugin: "g".into(),
            output: Some("out".into())
        }))
    );
    let Some(Value::Animated(keys)) = n.get("scale") else {
        panic!()
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[1].value, Value::Float(-20.0));
}

#[test]
fn raw_strings_keep_windows_paths() {
    let scene =
        Scene::parse(r#"SettingsOutput o { img_dir="renders\out\"; json='{"a":"b"}'; }"#).unwrap();
    let o = scene.get("o").unwrap();
    assert_eq!(
        o.get("img_dir").and_then(Value::as_str),
        Some(r"renders\out\")
    );
    assert_eq!(o.get("json").and_then(Value::as_str), Some(r#"{"a":"b"}"#));
}

#[test]
fn errors_say_where() {
    let err = Scene::parse("Node n {\n  visible=;\n}")
        .unwrap_err()
        .to_string();
    assert!(err.contains("line 2"), "{err}");
}
