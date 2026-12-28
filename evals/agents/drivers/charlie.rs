//! Charlie's own questions to a model on this computer: a step with its result, one that the user leaves, and a plan.
#![allow(dead_code, unused_imports)]
mod openpersist;
mod draw {
    pub mod draw_ops;
}
mod brain {
    use crate::draw::draw_ops::{self, RawDrawOp};
    use serde::Deserialize;
    use serde_json::{Value, json};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    mod local_tools;
    include!("taken.rs");

    fn round_content_with(_: &mut crate::frame_gate::FrameGate, fresh: &crate::act::ActResult, _: bool, _: bool, _: bool) -> Vec<Value> {
        vec![json!({ "type": "text", "text": fresh.report }), json!({ "type": "image_url", "image_url": { "url": crate::picture() } })]
    }

    async fn ask(base: &str, said: &str, leaves: bool) -> Vec<Line> {
        let list = "[7] button \"Export\"";
        let picture = json!({ "type": "image_url", "image_url": { "url": crate::picture() } });
        let messages = vec![
            json!({ "role": "system", "content": local_tools::PROMPT }),
            json!({ "role": "user", "content": [{ "type": "text", "text": format!("{said}\n{list}") }, picture] }),
        ];
        let session = local_tools::Session {
            base, model: "test", key: Some("key".into()), messages, goal: said, list: list.into(), pointer: false, read_only: false,
        };
        let (live, mut lines) = (AtomicBool::new(true), vec![]);
        let act = async |steps: Vec<Value>| {
            println!("{steps:?}");
            assert_eq!(steps[0]["name"], "Export");
            crate::act::ActResult { report: "Clicked. Items (point at\n[7] button \"Export\"".into(), outcome: None, screen: None }
        };
        let mut gate = crate::frame_gate::FrameGate;
        let run = session.run(&mut gate, || live.load(Relaxed), |steps| act(steps), |line| lines.push(line));
        let leave = async {
            if leaves {
                tokio::time::sleep(std::time::Duration::from_millis(700)).await;
                live.store(false, Relaxed);
            }
        };
        let (ended, ()) = tokio::join!(run, leave);
        println!("{ended:?} {lines:?}");
        lines
    }

    pub async fn all(base: &str) {
        assert_eq!(ask(base, "Export it.", false).await[0].say, "It is exported.");
        println!("--- the user leaves");
        assert!(ask(base, "Count.", true).await.is_empty());
        println!("--- a plan");
        let plan = plan_compatible(base, "test", Some("key".into()), true, "Export it.").await.unwrap();
        assert_eq!(plan, "{\"steps\": [], \"completes\": true}");
    }
}

// Stand-ins for the parts of the app around it.
mod act {
    pub struct ActResult { pub report: String, pub outcome: Option<()>, pub screen: Option<Screen> }
    pub struct Screen { pub items: () }
    pub fn gate_success_speech(say: &str, _: Option<()>) -> String { say.into() }
}
mod executor {
    #[derive(Debug, Clone, PartialEq)]
    pub struct TaskSpec;
    impl TaskSpec {
        pub fn parse(_: &serde_json::Value) -> Result<Self, ()> { Err(()) }
    }
}
mod frame_gate {
    pub struct FrameGate;
    pub fn screen_list(_: &()) -> String { String::new() }
}
mod tts_text {
    pub fn strip_code(text: &str) -> String { text.into() }
    pub fn asked_question(_: &str) -> bool { false }
}
fn lock_recovering<T>(what: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    what.lock().unwrap_or_else(|e| e.into_inner())
}
fn picture() -> String {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let file = std::path::Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg");
    format!("data:image/jpeg;base64,{}", STANDARD.encode(std::fs::read(file).unwrap()))
}

#[tokio::main]
async fn main() {
    let server = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    brain::all(&format!("{server}/v1")).await;
    println!("FINISHED");
}
