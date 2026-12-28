//! Mikuda's own requests to a server of the user's: a step, its result, a reply that is stopped, and the next question.
#![allow(dead_code)]
mod brain {
    pub mod chat;
    pub mod messages;
}
mod openpersist;

use base64::{Engine, engine::general_purpose::STANDARD};
use brain::messages::{Got, Secret, Server, Talks, ask};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};

fn end(replies: std::sync::mpsc::Receiver<Got>) -> Vec<Value> {
    for got in replies {
        println!("{got:?}");
        if let Got::End(all) = got {
            return all.unwrap();
        }
    }
    panic!("it did not end");
}

fn main() {
    let address = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    let file = std::path::Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg");
    let picture = STANDARD.encode(std::fs::read(file).unwrap());
    let server = Arc::new(Server {
        name: "Your server",
        talks: Talks::Chat,
        extra: json!({}),
        session: None,
        url: format!("{address}/v1/chat/completions"),
        key: Secret::new("key"),
        cloud: false,
        limit: Duration::from_secs(60),
    });
    let place = json!({ "type": "object", "properties": { "x": { "type": "number" }, "y": { "type": "number" } } });
    let tools = json!([{ "name": "click", "description": "Click.", "input_schema": place }]);
    let screen = json!({ "type": "image", "source": { "type": "base64", "media_type": "image/jpeg", "data": picture } });
    let mut said = vec![json!({ "role": "user", "content": [screen, { "type": "text", "text": "Export it." }] })];
    let body = |said: &[Value]| json!({ "model": "test", "system": "You use a computer.", "messages": said, "tools": tools });
    let step = end(ask(&server, body(&said)));
    let call = step.iter().find(|part| part["type"] == "tool_use").unwrap();
    assert_eq!(call["input"], json!({ "x": 530, "y": 506 }));
    let result = json!({ "type": "tool_result", "tool_use_id": call["id"], "content": "Clicked." });
    said.push(json!({ "role": "assistant", "content": step }));
    said.push(json!({ "role": "user", "content": [result] }));
    let done = end(ask(&server, body(&said)));
    assert_eq!(done[0]["text"], "Exported.");
    println!("--- stopped after the first words");
    let mut other = said.clone();
    other.push(json!({ "role": "assistant", "content": done }));
    other.push(json!({ "role": "user", "content": [{ "type": "text", "text": "Count." }] }));
    println!("{:?}", ask(&server, body(&other)).recv());
    println!("--- something else");
    other.pop();
    other.push(json!({ "role": "user", "content": [{ "type": "text", "text": "Go on." }] }));
    assert_eq!(end(ask(&server, body(&other)))[0]["text"], "Hello.");
    println!("FINISHED");
}
