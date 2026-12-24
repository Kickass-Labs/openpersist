//! DeskDive's own live client, with nothing but its settings changed. Runs as one of its tests.
use std::{path::Path, sync::Arc, time::Duration};

use deskdive::{
    config::{AppConfig, EnvFileStore},
    control::{Evidence, ExecutionMode, ResultMsg},
    desktop::{Observation, Rect},
    models::{BrainEvent, BrainInput, Catalog, Ctx, RoutePlan, SessionMeter, Verdict},
};
use futures::{StreamExt, channel::mpsc::unbounded};
use tokio::time::{Instant, sleep, timeout};

/// A new picture of a small screen; each has another colour, because equal ones are not sent.
fn picture(id: u64) -> BrainInput {
    let colour = image::Rgba([(id * 9) as u8; 4]);
    let observation = Observation {
        observation_id: id,
        captured_at: Instant::now(),
        bounds: Rect { x: 0, y: 0, width: 32, height: 24 },
        frame: Arc::new(image::RgbaImage::from_pixel(32, 24, colour)),
        monitors: vec![],
        active_window: None,
        pointer: None,
    };
    BrainInput::Observation { scene_revision: 4, observation }
}

#[tokio::test]
async fn openpersist() {
    let address = std::env::var("ADDRESS").unwrap();
    let app = AppConfig::from_toml_str(&format!(
        r#"
        version = 1
        [routing]
        brain = "openpersist"
        speech = "passthrough"
        [providers.openpersist]
        kind = "openai"
        protocol = "openai-realtime"
        endpoint = "{address}"
        model = "test"
        api_key_env = "CARGO_PKG_NAME" # any variable that is set; the stand checks no key
        "#
    ))
    .unwrap();
    let home = tempfile::tempdir().unwrap();
    let models = RoutePlan::resolve(&app, &Catalog::builtin())
        .unwrap()
        .bind(&app, &EnvFileStore::new(home.path().join("env")), Some(SessionMeter::new(None)))
        .unwrap();
    let context = Ctx {
        budget: None,
        memory: Default::default(),
        execution_mode: ExecutionMode::Standard,
        command_origin: None,
        session_id: "openpersist".into(),
        generation_id: 1,
        deadline: Instant::now() + Duration::from_secs(50),
        cancellation_token: Default::default(),
    };
    let speech: Vec<i16> = std::fs::read(Path::new(&std::env::var("FILES").unwrap()).join("speech16.pcm"))
        .unwrap()
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    let (input, inputs) = unbounded();
    let mut events = models.brain.open(context, inputs.boxed());
    let mut id = 1;
    for spoken in [false, true] {
        println!("--- {}", if spoken { "spoken" } else { "typed" });
        id += 1;
        input.unbounded_send(picture(id)).unwrap();
        if spoken {
            let input = input.clone();
            let speech = speech.clone();
            tokio::spawn(async move {
                for part in speech.chunks(1600) {
                    let _ = input.unbounded_send(BrainInput::Audio(part.to_vec()));
                    sleep(Duration::from_millis(40)).await;
                }
            });
        } else {
            input.unbounded_send(BrainInput::Text("Press the export button".into())).unwrap();
        }
        loop {
            let event = timeout(Duration::from_secs(15), events.next()).await.unwrap().unwrap().unwrap();
            println!("{event:?}");
            match event {
                BrainEvent::Update { envelope, .. } => {
                    id += 1;
                    let result = ResultMsg::Verified(Evidence {
                        observation_id: id,
                        verdict: Verdict::Confirmed { reason: "applied".into() },
                        elapsed: Duration::ZERO,
                    });
                    input.unbounded_send(BrainInput::ToolResult { command_id: envelope.command_id, result }).unwrap();
                    input.unbounded_send(picture(id)).unwrap();
                }
                BrainEvent::Finished => break,
                _ => {}
            }
        }
    }
    println!("FINISHED");
}
