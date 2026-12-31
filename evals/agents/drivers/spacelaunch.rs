//! SpaceLaunch's own loop with a model: a step in an app with a picture of it, its result, an answer that is stopped, and the
//! next request. A script stands in for its hands. Runs as an example of its package.
use serde_json::{Value, json};
use spacelaunch::agent::{Model, Use, chat, run};
use std::cell::Cell;

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::new();
    for three in bytes.chunks(3) {
        let bits = (0..3).fold(0, |bits, i| bits << 8 | u32::from(*three.get(i).unwrap_or(&0)));
        for i in 0..4 {
            let letter = LETTERS[(bits >> (18 - 6 * i) & 63) as usize] as char;
            text.push(if i > three.len() { '=' } else { letter });
        }
    }
    text
}

fn main() {
    let server = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    let file = std::path::Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg");
    let picture = format!("data:image/jpeg;base64,{}", base64(&std::fs::read(file).unwrap()));
    let model = Model { url: format!("{server}/v1"), name: "test".into(), key: None, think: false, thousandths: true };
    let images = Cell::new(true);
    let mut ask = chat(&model, &images, false).unwrap();
    let mut messages = vec![
        json!({ "role": "system", "content": "You use a computer." }),
        json!({ "role": "user", "content": [
            { "type": "text", "text": "Export it." },
            { "type": "image_url", "image_url": { "url": picture } },
        ] }),
    ];
    let mut did = Vec::new();
    let said = run(&mut messages, true, |messages| ask(&json!(messages)), |what| {
        match what {
            Use::Lines(app, lines) => {
                assert_eq!(app, "Editor");
                did.extend(lines);
            }
            Use::Tool(name, args) => panic!("{name} {args}"),
        }
        Ok(vec![json!({ "type": "text", "text": "ok: click Export" })])
    });
    println!("{did:?} {said:?}");
    assert_eq!(did, ["click Export", "wait 1"]);
    assert_eq!(said.unwrap(), "Exported.");
    println!("--- stopped after the first words");
    messages.push(json!({ "role": "user", "content": "Count." }));
    drop(ask(&Value::from(messages.clone())).unwrap());
    println!("--- something else");
    messages.pop();
    messages.push(json!({ "role": "user", "content": "Go on." }));
    let said = run(&mut messages, true, |messages| ask(&json!(messages)), |_| panic!("nothing to do"));
    assert_eq!(said.unwrap(), "Hello.");
    assert!(images.get(), "it went on without pictures");
    println!("FINISHED");
}
