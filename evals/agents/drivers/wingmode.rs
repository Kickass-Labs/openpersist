//! Wingmode's own provider for a server with a key: plans line by line. Runs as an example of its wingmode-models package.
use std::{path::Path, sync::Mutex, time::Duration};
use wingmode_core::{PlanRequest, Provider};
use wingmode_models::{OpenAiCompat, OpenAiCompatConfig};

fn request(user: &str, picture: Option<Vec<u8>>) -> PlanRequest {
    PlanRequest { system: "You use a computer.".into(), user: user.into(), image_jpeg: picture, max_tokens: 500 }
}

#[tokio::main]
async fn main() {
    let picture = std::fs::read(Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg")).unwrap();
    let server = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    let provider = OpenAiCompat::new(OpenAiCompatConfig {
        name: "openpersist".into(),
        base_url: format!("{server}/v1"),
        api_key: Some("key".into()),
        model: "test".into(),
        effort: "low".into(),
        timeout: Duration::from_secs(30),
    })
    .unwrap();
    for (user, picture) in [("Export it.", Some(picture)), ("Export it.\nIt is done.", None)] {
        let lines = Mutex::new(vec![]);
        let reply = provider
            .plan_streaming(&request(user, picture), &|line| lines.lock().unwrap().push(line.to_owned()))
            .await
            .unwrap();
        println!("{reply:?} {:?}", lines.lock().unwrap());
        assert!(reply.usage.input_tokens > 0 && !lines.lock().unwrap().is_empty());
    }
    println!("--- stopped after the first line");
    let first = tokio::sync::Notify::new();
    let (count, on_line) = (request("Count.", None), |_: &str| first.notify_one());
    tokio::select! {
        reply = provider.plan_streaming(&count, &on_line) => panic!("{reply:?}"),
        () = first.notified() => {}
    }
    println!("--- in one piece");
    let reply = provider.plan(&request("Go on.", None)).await.unwrap();
    println!("{reply:?}");
    assert_eq!(reply.text, "done Exported.");
    println!("FINISHED");
}
