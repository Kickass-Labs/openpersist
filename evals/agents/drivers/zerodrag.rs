//! ZeroDrag's own client for any server that answers as OpenAI does. Runs as an example of its zerodrag-llm package.
use futures_util::StreamExt;
use std::path::Path;
use zerodrag_llm::{ProviderKind, openai_compat::{ChatMessage, OpenAiCompatClient, SseChunkEvent}};

#[tokio::main]
async fn main() {
    let picture = std::fs::read(Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg")).unwrap();
    let server = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    let client = OpenAiCompatClient::new(ProviderKind::OpenAiCompatible, Some("key".into()), "test")
        .unwrap()
        .with_base_url(format!("{server}/v1"));
    let rules = "You use a computer.";
    let (mut stream, usage) =
        client.stream_line_with_image_with_usage(rules, "Export it.", &picture, 200).await.unwrap();
    let mut line = String::new();
    while let Some(event) = stream.next().await {
        if let SseChunkEvent::ContentDelta(text) = event.unwrap() {
            line += &text;
        }
    }
    println!("{line:?} {:?}", usage.lock().unwrap());
    assert_eq!(line, "click 530 506");
    println!("{}", client.complete_line_with_image(rules, "Export it. It is done.", &[]).await.unwrap());
    println!("--- stopped after the first words");
    let mut stream = client.stream_line_with_image(rules, "Count.", &[]).await.unwrap();
    println!("{:?}", stream.next().await);
    drop(stream);
    println!("--- in one piece");
    let words = client.complete_chat(vec![ChatMessage::system(rules), ChatMessage::user("Go on.")]).await.unwrap();
    println!("{words:?}");
    println!("FINISHED");
}
