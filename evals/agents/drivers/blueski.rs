//! Blueski's own live connection on Windows: a typed task, then a spoken one.
#![allow(dead_code, unused_imports)]
mod core {
    #[path = "SOURCE/core/command.rs"]
    pub mod command;
    #[path = "SOURCE/core/keys.rs"]
    pub mod keys;
    #[path = "SOURCE/core/plan.rs"]
    pub mod plan;
    #[path = "SOURCE/core/redact.rs"]
    pub mod redact;
    #[path = "SOURCE/core/safety.rs"]
    pub mod safety;
    #[path = "SOURCE/core/visit.rs"]
    pub mod visit;
}
#[path = "SOURCE/tools.rs"]
mod tools;
mod voice {
    #[path = "SOURCE/voice/live.rs"]
    pub mod live;
    pub fn encode(bytes: &[u8]) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }
}
mod settings {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum LiveProvider { Gemini, OpenAi, OpenRouter }
    impl LiveProvider {
        pub fn default_model(self) -> &'static str { "gpt-realtime-2.1" }
    }
}
mod win {
    pub mod filetools {
        pub const OPS: &[&str] = &["screenshot", "list"];
    }
}

use std::{sync::Arc, time::Duration};
use tokio::{sync::mpsc, time::{sleep, timeout}};
use tokio_util::sync::CancellationToken;
use tools::{Call, Fut, ToolResult, Tools};
use voice::live::{run, Config, Host, In, Out};

struct Screen { picture: Vec<u8>, out: mpsc::UnboundedSender<Out> }
impl Host for Screen {
    fn out(&self, event: Out) { let _ = self.out.send(event); }
    fn frame(&self, force: bool) -> Fut<Option<Vec<u8>>> {
        let picture = self.picture.clone();
        Box::pin(async move { force.then_some(picture) })
    }
    fn just_acted(&self) -> bool { false }
    fn rtc_offer(&self) -> Fut<Option<String>> { Box::pin(async { None }) }
    fn rtc_answer(&self, _: &str) {}
    fn rtc_send(&self, _: &serde_json::Value) {}
    fn rtc_frame(&self, _: &[u8]) {}
}
struct Hands(Vec<u8>);
impl Tools for Hands {
    fn call(&self, call: Call, _: CancellationToken) -> Fut<ToolResult> {
        if let Call::Desktop(steps, _) = call { println!("does {} {}", steps[0].action, steps[0].argument); }
        let image = Some(self.0.clone());
        Box::pin(async move { ToolResult { ok: true, text: "ok".into(), image } })
    }
}

#[tokio::main]
async fn main() {
    let files = std::env::var("FILES").unwrap();
    let picture = std::fs::read(format!("{files}/frame.jpg")).unwrap();
    let speech = std::fs::read(format!("{files}/speech24.pcm")).unwrap();
    for typed in [true, false] {
        println!("--- {}", if typed { "typed" } else { "spoken" });
        let (out, mut events) = mpsc::unbounded_channel();
        let (input, inputs) = mpsc::channel(200);
        let cancel = CancellationToken::new();
        let model = settings::LiveProvider::OpenAi.default_model().into();
        // With WebRTC it asks the page for an offer first. This page has none, so it sends the sound itself.
        let config = Config { provider: settings::LiveProvider::OpenAi, key: "key".into(), model, preferences: String::new(), endpoint: None, webrtc: !typed, typed };
        let host = Arc::new(Screen { picture: picture.clone(), out });
        let task = tokio::spawn(run(config, inputs, host, Arc::new(Hands(picture.clone())), cancel.clone()));
        let mut said = String::new();
        while let Some(event) = timeout(Duration::from_secs(15), events.recv()).await.expect("it stopped too early") {
            println!("{event:?}");
            match event {
                Out::Ready if typed => input.send(In::Text("Press Export".into())).await.unwrap(),
                Out::Ready => {
                    let (input, speech) = (input.clone(), speech.clone());
                    tokio::spawn(async move {
                        for part in speech.chunks(4800) {
                            let _ = input.send(In::Audio(voice::encode(part))).await;
                            sleep(Duration::from_millis(40)).await;
                        }
                    });
                }
                Out::Said(text) => said += &text,
                Out::TurnDone if !said.is_empty() => break,
                _ => {}
            }
        }
        cancel.cancel();
        println!("{:?}", task.await.unwrap());
    }
    println!("FINISHED");
}
