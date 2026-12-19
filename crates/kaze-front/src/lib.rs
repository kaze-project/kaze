//! The caller owns scheduling. Each sample has one writer.
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

mod history;
mod llm;
mod sampling;
mod server;

pub use sampling::SamplingParams;
pub use server::{ServeOptions, Server};
pub use vllm_server::ParserSelection;

#[derive(Default, Debug, Clone, Copy)]
pub struct Metrics {
    pub running: u64,
    pub waiting: u64,
    /// Fraction of the KV pool occupied, from zero to one.
    pub kv_cache_usage: f64,
}

/// One sample. Dropping an unfinished request fails a still-connected reader.
#[must_use]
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
    generated: usize,
    tx: Option<mpsc::UnboundedSender<Event>>,
    cancel: CancellationToken,
}

impl Request {
    pub fn done(&self) -> bool {
        self.tx
            .as_ref()
            .is_none_or(mpsc::UnboundedSender::is_closed)
            || self.cancel.is_cancelled()
    }

    pub fn generated(&self) -> usize {
        self.generated
    }

    fn stop_reason(&self, token: u32) -> Option<FinishReason> {
        if self.generated >= self.min_tokens {
            if self.eos == Some(token) {
                return Some(FinishReason::Eos);
            }
            if self.stop_tokens.contains(&token) {
                return Some(FinishReason::Token(token));
            }
        }
        (self.generated + 1 >= self.max_tokens).then_some(FinishReason::Length)
    }

    /// Send a token and automatically finish on EOS, a stop ID or the length limit.
    pub fn emit(&mut self, token: u32) {
        self.emit_many(&[token]);
    }

    /// Send through the first stopping token, ignoring any suffix.
    pub fn emit_many(&mut self, tokens: &[u32]) {
        let start = self.generated;
        let mut reason = None;
        for &token in tokens {
            reason = self.stop_reason(token);
            self.generated += 1;
            if reason.is_some() {
                break;
            }
        }
        let event = match &tokens[..self.generated - start] {
            [] => return,
            [id] => Event::Token(*id, reason),
            ids => Event::Tokens(ids.to_vec(), reason),
        };
        let _ = self
            .tx
            .as_ref()
            .expect("request already finished")
            .send(event);
        if reason.is_some() {
            self.tx = None;
        }
    }

    /// End generation explicitly, for example when the engine exhausts its input.
    pub fn finish(&mut self, reason: FinishReason) {
        self.end(Event::Tokens(Vec::new(), Some(reason)));
    }

    pub fn fail(&mut self, error: EngineError) {
        self.end(Event::Fail(error));
    }

    fn end(&mut self, event: Event) {
        let _ = self
            .tx
            .take()
            .expect("request already finished")
            .send(event);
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
    Token(u32, Option<FinishReason>),
    Tokens(Vec<u32>, Option<FinishReason>),
    Fail(EngineError),
}
