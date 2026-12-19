//! A single engine owns scheduling. Each output stream has one writer.
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

mod history;
mod llm;
mod sampling;
mod server;

pub use sampling::SamplingParams;
pub use server::{ServeOptions, serve};
pub use vllm_server::ParserSelection;

/// All calls run on the same blocking thread. A step error stops the server.
pub trait Engine: Send + 'static {
    fn submit(&mut self, request: Request, reply: Responder);
    /// Advance the engine once. With no waiting or running requests the
    /// driver parks until the next submission.
    fn step(&mut self) -> anyhow::Result<Metrics>;
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Metrics {
    pub running: u64,
    pub waiting: u64,
    /// Fraction of the KV pool occupied, from zero to one.
    pub kv_cache_usage: f64,
}

#[derive(Debug)]
pub struct Request {
    pub prompt: Arc<[u32]>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    pub min_tokens: usize,
    pub eos: Option<u32>,
    pub stop_tokens: Arc<[u32]>,
    /// Estimated chat prefix before the generation prompt, when enabled.
    pub history_tokens: Option<usize>,
}

impl Request {
    /// Pass the number of tokens generated *before* this token. Emit the
    /// matching token too, so the frontend can apply its decoding policy.
    pub fn stop_reason(&self, token: u32, generated: usize) -> Option<FinishReason> {
        if generated >= self.min_tokens {
            if self.eos == Some(token) {
                return Some(FinishReason::Eos);
            }
            if self.stop_tokens.contains(&token) {
                return Some(FinishReason::Token(token));
            }
        }
        (generated + 1 >= self.max_tokens).then_some(FinishReason::Length)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FinishReason {
    Eos,
    Token(u32),
    Length,
}

#[derive(Debug)]
pub enum EngineError {
    InvalidRequest(String),
    Failed(String),
}

enum Event {
    Tokens(Vec<u32>),
    Finish(FinishReason),
    Fail(EngineError),
}

/// The sole writer for one sample. Dropping it without a terminal event
/// fails a still-connected reader. A cancelled writer can simply be dropped.
#[must_use]
pub struct Responder {
    tx: mpsc::UnboundedSender<Event>,
    cancel: CancellationToken,
}

impl Responder {
    pub fn is_cancelled(&self) -> bool {
        self.tx.is_closed() || self.cancel.is_cancelled()
    }
    pub fn tokens(&mut self, tokens: &[u32]) {
        if !tokens.is_empty() {
            let _ = self.tx.send(Event::Tokens(tokens.to_vec()));
        }
    }
    pub fn finish(self, reason: FinishReason) {
        let _ = self.tx.send(Event::Finish(reason));
    }
    pub fn fail(self, error: EngineError) {
        let _ = self.tx.send(Event::Fail(error));
    }
}
