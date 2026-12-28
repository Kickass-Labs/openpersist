//! For chat.rs in an agent whose encryption is rustls, which has to be told once which of its two kinds to use.
#[allow(deprecated)]
pub fn ready() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}
