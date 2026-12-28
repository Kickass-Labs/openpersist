//! Paraglide's own client: a streamed plan, one it leaves early, and one in a single piece.
#![allow(dead_code)]
mod llm;
mod openpersist;
mod app {
    pub mod settings {
        pub fn key_saved(_: &str) -> bool {
            false
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let server = std::env::var("OPENPERSIST_SERVER")?.replacen("ws", "http", 1);
    unsafe {
        std::env::set_var("PARAGLIDE_BASE_URL", format!("{server}/v1"));
        std::env::set_var("LOCAL_API_KEY", "key");
    }
    let picture = std::fs::read(std::path::Path::new(&std::env::var("FILES")?).join("frame.jpg"))?;
    let (client, spec) = (llm::Client::new()?, llm::Spec::parse("local:test")?);
    let (give, mut take) = tokio::sync::mpsc::unbounded_channel();
    let rules = "You use a computer.";
    let reply = client.chat_stream(&spec, rules, "Export it.", Some(&picture), Some(give)).await?;
    let mut lines = vec![];
    while let Some(line) = take.recv().await {
        lines.push(line);
    }
    println!("{lines:?} {:?}", reply.text);
    assert_eq!(lines, ["click 530 506", "done"]);
    println!("--- stopped after the first line");
    let (give, mut take) = tokio::sync::mpsc::unbounded_channel();
    tokio::select! {
        _ = client.chat_stream(&spec, rules, "Count.", None, Some(give)) => panic!("it should not end"),
        line = take.recv() => println!("{line:?}"),
    }
    println!("--- in one piece");
    let reply = client.chat(&spec, rules, "Go on.", None).await?;
    println!("{:?} {} {}", reply.text, reply.tokens_in, reply.tokens_out);
    assert!(reply.text == "Exported." && reply.tokens_in > 0);
    println!("FINISHED");
    Ok(())
}
