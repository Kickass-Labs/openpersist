//! OpenSkyDrive's own engine. Runs as an example of its osd-engine package.
use osd_engine::{protocol::*, realtime::*, *};
use std::{path::Path, time::Duration};
use tokio::{sync::mpsc::unbounded_channel, time::{sleep, timeout}};

#[tokio::main]
async fn main() {
    let files = std::env::var("FILES").unwrap();
    let picture = std::fs::read(Path::new(&files).join("frame.jpg")).unwrap();
    let speech: Vec<i16> = std::fs::read(Path::new(&files).join("speech24.pcm")).unwrap()
        .chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    let settings = SessionSettings { instructions: "Drive.".into(), voice: "marin".into(), is_text_only: false, tools: vec![] };
    let config = RealtimeConfig { api_key: ApiKey::new("key"), model: "test".into(), max_session: None, settings };
    let (input, inputs) = unbounded_channel();
    let (output, mut events) = unbounded_channel();
    tokio::spawn(run(config, inputs, output));
    let mut answers = 0;
    while let Ok(Some(event)) = timeout(Duration::from_secs(15), events.recv()).await {
        println!("{event:?}");
        match event {
            EngineEvent::Ready => {
                println!("--- typed");
                input.send(EngineInput::Picture(picture.clone())).unwrap();
                input.send(EngineInput::Text("Press the export button".into())).unwrap();
            }
            EngineEvent::CallFinished { call_id, .. } => input
                .send(EngineInput::CallResult { call_id, report: "ok".into(), picture: Some(picture.clone()), zoom: None, should_reply: true })
                .unwrap(),
            EngineEvent::SpeechStopped { .. } => {
                input.send(EngineInput::Picture(picture.clone())).unwrap();
                input.send(EngineInput::Reply).unwrap();
            }
            EngineEvent::AssistantText(_) if answers == 0 => {
                answers = 1;
                println!("--- spoken");
                let (input, speech) = (input.clone(), speech.clone());
                tokio::spawn(async move {
                    for part in speech.chunks(2400) {
                        let _ = input.send(EngineInput::Audio(part.to_vec()));
                        sleep(Duration::from_millis(40)).await;
                    }
                });
            }
            EngineEvent::AssistantText(_) => {
                println!("--- stopped just after the answer ended");
                sleep(Duration::from_millis(300)).await;
                input.send(EngineInput::Cancel).unwrap();
                sleep(Duration::from_millis(500)).await;
                println!("FINISHED");
                return;
            }
            _ => {}
        }
    }
    panic!("it stopped too early");
}
