//! Opendive's own questions to a model. Runs as an example of its opendive-model package.
use opendive_core::{Ask, Display, Frame, Model, Point, Size};
use opendive_model::{ChatModel, Config};
use std::path::Path;

fn main() {
    let server = std::env::var("OPENPERSIST_SERVER").unwrap().replacen("ws", "http", 1);
    let config = Config::from_env(|name| match name {
        "OPENDIVE_BASE_URL" => Some(format!("{server}/v1")),
        "OPENDIVE_MODEL" => Some("test".into()),
        "OPENDIVE_API_KEY" => Some("key".into()),
        _ => None,
    })
    .unwrap();
    println!("{config:?}");
    let file = Path::new(&std::env::var("FILES").unwrap()).join("frame.jpg");
    let image = image::open(file).unwrap().into_rgba8();
    let size = Size::new(image.width(), image.height());
    let display = Display { id: 1, origin: Point::new(0, 0), size, primary: true };
    let picture = Frame::new(display, size, image.into_raw()).unwrap();
    let mut model = ChatModel::over_http(config).with_spent(|spent| println!("{spent:?}"));
    for goal in ["Export it", "Export it again"] {
        let reply = model.next(&Ask { goal, picture: &picture, controls: "", past: &[] }).unwrap();
        println!("{reply:?}");
        assert!(reply.contains("ok"));
    }
    println!("FINISHED");
}
