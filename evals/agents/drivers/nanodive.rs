//! Nanodive's own requests to its model: a streamed reply, one that is stopped, and one in a single piece.
#![allow(dead_code)]
mod config;
mod openpersist;
mod providers;
mod cli {
    pub async fn chat(_: &str, _: &str, _: &str, _: &str, _: &str, _: Option<&[u8]>) -> Result<String, String> {
        unreachable!()
    }
}

use base64::{engine::general_purpose::STANDARD, Engine};
use std::time::Duration;

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let server = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    let file = std::path::Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg");
    let picture = STANDARD.encode(std::fs::read(file).unwrap());
    let saved = config::ProviderCfg { api_key: "key".into(), base_url: format!("{server}/v1"), model: "test".into() };
    let model = providers::resolve_with(providers::find("custom").unwrap(), &saved).unwrap();
    let (http, rules) = (reqwest::Client::new(), "You use a computer.");
    let mut grew = vec![];
    let reply = providers::chat_stream(&http, &model, rules, "Export it.", Some(&picture), |text| grew.push(text.to_string()));
    let reply = reply.await.unwrap();
    println!("{reply:?} {grew:?}");
    assert!(reply == "click 530 506" && grew.len() == 2);
    println!("--- stopped after the first words");
    let mut said = String::new();
    let story = providers::chat_stream(&http, &model, rules, "Count.", None, |text| said = text.to_string());
    assert!(tokio::time::timeout(Duration::from_millis(700), story).await.is_err());
    println!("{said:?}");
    println!("--- in one piece");
    let reply = providers::chat(&http, &model, rules, "Go on.", None).await.unwrap();
    println!("{reply:?}");
    assert_eq!(reply, "Exported.");
    println!("FINISHED");
}
