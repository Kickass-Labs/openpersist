//! A live connection to openpersist under an agent that asks with ureq. `openpersist connect` puts this file into it,
//! beside chat.rs. What does not go to the chat completions of our server passes by.
#![allow(dead_code, clippy::all, clippy::pedantic)]

#[path = "openpersist_chat.rs"]
mod chat;
#[path = "openpersist_tls.rs"]
mod tls;

use chat::Answer;
use std::io::{Cursor, Error, Read};
use ureq::http::{Response, StatusCode};
use ureq::typestate::WithBody;
use ureq::{Body, RequestBuilder};

/// Takes the place of `request.send(body)`.
pub fn send(request: RequestBuilder<WithBody>, body: &[u8]) -> Result<Response<Body>, ureq::Error> {
    let method = request.method_ref().map(|method| method.as_str()).unwrap_or_default();
    let url = request.uri_ref().map(|url| url.to_string()).unwrap_or_default();
    let asked = Some(body).filter(|_| chat::ours(method, &url)).and_then(|body| serde_json::from_slice(body).ok());
    let Some(asked) = asked else { return request.send(body) };
    let headers = request.headers_ref();
    let key = headers.and_then(|headers| headers.get("Authorization")).and_then(|key| key.to_str().ok());
    let kind = chat::kind(&asked);
    tls::ready();
    let mut answer = Answer::ask(asked, key.unwrap_or_default().trim_start_matches("Bearer "));
    // So that a refusal has its status.
    let (status, body) = match answer.next() {
        Some(Ok(first)) => (200, Body::builder().reader(Rest { piece: Cursor::new(first), answer })),
        Some(Err(failed)) => (failed.status, Body::builder().data(failed.body())),
        None => (503, Body::builder().data("")),
    };
    let mut response = Response::new(body);
    response.headers_mut().insert("Content-Type", kind);
    *response.status_mut() = StatusCode::from_u16(status).unwrap_or_default();
    Ok(response)
}

struct Rest {
    piece: Cursor<Vec<u8>>,
    answer: Answer,
}

impl Read for Rest {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.piece.read(to) {
                Ok(0) if !to.is_empty() => match self.answer.next() {
                    Some(piece) => self.piece = Cursor::new(piece.map_err(|failed| Error::other(failed.message))?),
                    None => return Ok(0),
                },
                read => return read,
            }
        }
    }
}
