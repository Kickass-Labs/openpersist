//! A live connection to openpersist under an agent that asks with reqwest. `openpersist connect` puts this file into it,
//! beside chat.rs. What does not go to the chat completions of our server passes by.
#![allow(dead_code, clippy::all, clippy::pedantic)]

#[path = "openpersist_chat.rs"]
mod chat;
#[path = "openpersist_tls.rs"]
mod tls;

use bytes::Bytes;
use chat::{Answer, Failed};
use http_body::Frame;
use reqwest::{Body, Client, Request, RequestBuilder, Response};
use std::pin::Pin;
use std::task::{Context, Poll};

/// Takes the place of `request.send()`.
pub async fn send(request: RequestBuilder) -> reqwest::Result<Response> {
    let (client, request) = request.build_split();
    execute(&client, request?).await
}

/// Takes the place of `client.execute(request)`.
pub async fn execute(client: &Client, request: Request) -> reqwest::Result<Response> {
    let body = request.body().and_then(Body::as_bytes);
    let body = body.filter(|_| chat::ours(request.method().as_str(), request.url().as_str()));
    let Some(asked) = body.and_then(|body| serde_json::from_slice(body).ok()) else {
        return client.execute(request).await;
    };
    let key = request.headers().get("Authorization").and_then(|key| key.to_str().ok()).unwrap_or_default();
    let kind = chat::kind(&asked);
    tls::ready();
    let answer = Answer::ask(asked, key.trim_start_matches("Bearer "));
    // So that a refusal has its status.
    let (status, body) = match std::future::poll_fn(|context| answer.poll_next(context)).await {
        Some(Ok(first)) => (200, Body::wrap(Rest { first: Some(first), answer })),
        Some(Err(failed)) => (failed.status, Body::from(failed.body())),
        None => (503, Body::from("")),
    };
    let mut response = tungstenite::http::Response::new(body);
    response.headers_mut().insert("Content-Type", kind);
    *response.status_mut() = tungstenite::http::StatusCode::from_u16(status).unwrap_or_default();
    Ok(response.into())
}

struct Rest {
    first: Option<Vec<u8>>,
    answer: Answer,
}

#[derive(Debug)]
struct Broke(Failed);

impl std::fmt::Display for Broke {
    fn fmt(&self, to: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        to.write_str(&self.0.message)
    }
}

impl std::error::Error for Broke {}

impl http_body::Body for Rest {
    type Data = Bytes;
    type Error = Broke;

    fn poll_frame(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Broke>>> {
        let piece = match self.first.take() {
            Some(first) => Poll::Ready(Some(Ok(first))),
            None => self.answer.poll_next(context),
        };
        piece.map(|piece| piece.map(|piece| piece.map(|piece| Frame::data(piece.into())).map_err(Broke)))
    }
}
