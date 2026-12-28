//! Open Skydive's own live call: a typed request and a spoken one, with its real session loop.
#![allow(dead_code, unused)]
mod config;
mod realtime;
mod redact;
mod apps {
    pub fn vocabulary(_: usize) -> Vec<String> { vec![] }
}
mod llm {
    #[derive(Debug, Clone, PartialEq)]
    pub struct ToolCall { pub id: String, pub name: String, pub args: serde_json::Value }
    #[derive(Debug, Clone)]
    pub struct ToolSpec { pub name: &'static str, pub description: &'static str, pub parameters: serde_json::Value }
}

use realtime::{Input, Output};
use std::{fs, path::Path, time::Duration};

fn main() {
    let files = std::env::var("FILES").unwrap();
    let files = Path::new(&files);
    let settings: config::Config = toml::from_str("[realtime]\nenabled = true\nprovider = \"openai\"").unwrap();
    let click = llm::ToolSpec {
        name: "click",
        description: "Click.",
        parameters: serde_json::json!({"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}}),
    };
    let (input, output) = realtime::connect(&settings.realtime, "You use a computer.", &[click]).unwrap();
    let speech: Vec<f32> = fs::read(files.join("speech16.pcm"))
        .unwrap()
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();
    for spoken in [false, true] {
        println!("--- {}", if spoken { "spoken" } else { "typed" });
        input.send(Input::Frame(fs::read(files.join("frame.jpg")).unwrap())).unwrap();
        if spoken {
            for part in speech.chunks(1600) {
                input.send(Input::Audio(part.to_vec(), 16_000)).unwrap();
                std::thread::sleep(Duration::from_millis(40));
            }
        } else {
            input.send(Input::Text("Press the export button".into())).unwrap();
        }
        let mut said = false;
        loop {
            let event = output.recv_timeout(Duration::from_secs(15)).unwrap();
            println!("{event:?}");
            match event {
                Output::ToolCall(call) => {
                    let result = Input::ToolResult { call_id: call.id, name: call.name, output: "{\"ok\":true}".into() };
                    input.send(result).unwrap();
                }
                Output::ModelTranscript { done: true, .. } => said = true,
                Output::TurnComplete if said => break,
                Output::Error(_) | Output::Closed => std::process::exit(1),
                _ => {}
            }
        }
    }
    input.send(Input::Close).unwrap();
    println!("FINISHED");
}
