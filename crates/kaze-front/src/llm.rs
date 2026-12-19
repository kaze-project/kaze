use crate::{
    Engine, EngineError, Event, FinishReason as End, Request, Responder, SamplingParams,
    history::GENERATION_PROMPT_TOKENS,
};
use std::{
    collections::HashMap,
    num::NonZeroU32,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use vllm_engine_core_client::protocol::{output::StopReason, sampling::EngineCoreSamplingParams};
use vllm_llm::{
    AuxOutputRows, BoxGenerateOutputStream, Error, FinishReason, GenerateOutput,
    GeneratePromptInfo, GenerateRequest, GenerationTask, Llm, LlmInfo, NotReady, PromptCacheUsage,
    RequestTimestamps, Result, WeightVersions,
};

enum Command {
    Submit(Request, Responder),
    Probe(oneshot::Sender<()>),
}

// One cancellation token per external ID. Only submission, abort and the
// last stream drop touch this index. Tokens travel directly to each reader.
type Cancellations = Arc<Mutex<HashMap<String, (CancellationToken, usize)>>>;
struct Group {
    id: String,
    cancel: CancellationToken,
    active: Cancellations,
}
impl Drop for Group {
    fn drop(&mut self) {
        let mut active = self.active.lock().unwrap();
        let (_, count) = active.get_mut(&self.id).expect("registered request");
        *count -= 1;
        if *count == 0 {
            active.remove(&self.id);
        }
    }
}

struct Sample {
    group: Arc<Group>,
    prompt: Option<Arc<[u32]>>,
    rx: mpsc::UnboundedReceiver<Event>,
}

impl Sample {
    fn stream(self) -> BoxGenerateOutputStream {
        Box::pin(futures::stream::unfold(Some(self), |state| async move {
            let mut sample = state?;
            let result = sample.next().await;
            let more = result.as_ref().is_ok_and(|output| !output.finished());
            Some((result, more.then_some(sample)))
        }))
    }

    async fn next(&mut self) -> Result<GenerateOutput> {
        let event = tokio::select! {
            biased;
            () = self.group.cancel.cancelled() => None,
            event = self.rx.recv() => Some(event.ok_or_else(|| Error::Unavailable {
                message: "engine dropped an unfinished response".into(),
            })?),
        };
        let (token_ids, finish_reason) = match event {
            None => (vec![], Some(FinishReason::Abort)),
            Some(Event::Tokens(ids)) => (ids, None),
            Some(Event::Finish(reason)) => (
                vec![],
                Some(match reason {
                    End::Length => FinishReason::Length,
                    End::Eos => FinishReason::Stop(None),
                    End::Token(id) => FinishReason::Stop(Some(StopReason::TokenId(id))),
                }),
            ),
            Some(Event::Fail(EngineError::InvalidRequest(message))) => {
                return Err(Error::RemoteInvalidRequest { message });
            }
            Some(Event::Fail(EngineError::Failed(message))) => {
                return Err(Error::Remote { message });
            }
        };
        Ok(GenerateOutput {
            request_id: self.group.id.clone(),
            prompt_info: self.prompt.take().map(|prompt_token_ids| {
                Box::new(GeneratePromptInfo {
                    prompt_token_ids,
                    prompt_logprobs: None,
                    prompt_token_id_logprobs: None,
                })
            }),
            weight_versions: WeightVersions::new(None, token_ids.len()),
            token_ids,
            finish_reason,
            prompt_cache_usage: PromptCacheUsage::default(),
            logprobs: None,
            kv_transfer_params: None,
            ec_transfer_params: None,
            sampling_mask: None,
            spec_decode_metrics: None,
            routed_experts: AuxOutputRows::default(),
            aux_objects: None,
            timestamps: RequestTimestamps::default(),
        })
    }
}

pub(super) struct Local {
    info: LlmInfo,
    submit: mpsc::UnboundedSender<Command>,
    health: watch::Receiver<bool>,
    active: Cancellations,
    sampling: bool,
}

impl Local {
    pub(super) fn start(
        mut engine: impl Engine,
        model: &str,
        max_model_len: u32,
        sampling: bool,
    ) -> (Self, tokio::task::JoinHandle<anyhow::Result<()>>) {
        let (submit, mut rx) = mpsc::unbounded_channel();
        let (health_tx, health) = watch::channel(true);
        let metrics = vllm_metrics::METRICS.scheduler.resolve_handles(
            model,
            0,
            vllm_metrics::SchedulerSeriesConfig::default(),
        );
        let driver = tokio::task::spawn_blocking(move || {
            let _exit = HealthGuard(health_tx);
            let mut idle = true;
            loop {
                let mut next = idle.then(|| rx.blocking_recv()).flatten();
                if rx.is_closed() {
                    return Ok(());
                }
                // Bound the intake so new arrivals cannot starve decode.
                for _ in 0..256 {
                    match next.take().or_else(|| rx.try_recv().ok()) {
                        Some(Command::Submit(request, reply)) => {
                            if !reply.is_cancelled() {
                                engine.submit(request, reply);
                                idle = false;
                            }
                        }
                        Some(Command::Probe(ack)) => {
                            let _ = ack.send(());
                        }
                        None => break,
                    }
                }
                if !idle {
                    let m = engine.step()?;
                    metrics.state.record(
                        m.running,
                        m.waiting,
                        0,
                        &vllm_metrics::KvFetchReqsByStage::default(),
                        m.kv_cache_usage,
                        0,
                    );
                    idle = m.running == 0 && m.waiting == 0;
                }
            }
        });
        let info = LlmInfo {
            max_model_len,
            model_dtype: None,
            supports_lora: false,
            allow_missing_mm_embeddings: false,
            is_kv_consumer: false,
            writes_aux_objects: false,
            vllm_version: "kaze".into(),
            fingerprint: None,
            supported_tasks: vec![GenerationTask::Generate.into()],
            pooling_task: None,
        };
        (
            Self {
                info,
                submit,
                health,
                active: Cancellations::default(),
                sampling,
            },
            driver,
        )
    }
}

struct HealthGuard(watch::Sender<bool>);
impl Drop for HealthGuard {
    fn drop(&mut self) {
        self.0.send_replace(false);
    }
}

#[async_trait::async_trait]
impl Llm for Local {
    fn info(&self) -> &LlmInfo {
        &self.info
    }
    fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.health.clone()
    }
    fn subscribe_readiness(&self) -> watch::Receiver<bool> {
        self.health.clone()
    }
    async fn check_health_generate(&self, timeout: Duration) -> std::result::Result<(), NotReady> {
        let (ack, rx) = oneshot::channel();
        self.submit
            .send(Command::Probe(ack))
            .map_err(|_| NotReady::EngineDead)?;
        tokio::time::timeout(timeout, rx)
            .await
            .map_err(|_| NotReady::ProbeTimeout {
                engine_ranks: vec![0],
                timeout,
            })?
            .map_err(|_| NotReady::EngineDead)
    }
    async fn generate_n(
        &self,
        r: GenerateRequest,
        n: NonZeroU32,
    ) -> Result<Vec<BoxGenerateOutputStream>> {
        if r.cache_salt.is_some()
            || r.priority != 0
            || r.lora_request.is_some()
            || r.mm_features.is_some()
        {
            return Err(Error::RemoteInvalidRequest {
                message: "cache salt, priority, LoRA and multimodal inputs are unsupported".into(),
            });
        }
        let p = r.sampling_params;
        validate(&p)?;
        let prompt: Arc<[u32]> = r.prompt_token_ids.into();
        if prompt.is_empty() {
            return Err(Error::EmptyPromptTokenIds {
                request_id: r.request_id,
            });
        }
        let history_tokens = p
            .extra_args
            .as_ref()
            .and_then(|a| a.get(GENERATION_PROMPT_TOKENS))
            .and_then(serde_json::Value::as_u64)
            .and_then(|t| prompt.len().checked_sub(t as usize));
        let mut sampling = SamplingParams {
            temperature: p.temperature,
            top_k: if p.top_k == 0 {
                -1
            } else {
                i32::try_from(p.top_k).unwrap_or(i32::MAX)
            },
            top_p: p.top_p,
            min_p: p.min_p,
            seed: None,
        };
        if !self.sampling && !sampling.is_greedy() {
            return Err(Error::RemoteInvalidRequest {
                message: "engine requires greedy decoding".into(),
            });
        }
        let cancel = {
            let mut active = self.active.lock().unwrap();
            let (cancel, count) = active.entry(r.request_id.clone()).or_default();
            *count += 1;
            cancel.clone()
        };
        let group = Arc::new(Group {
            id: r.request_id,
            cancel,
            active: self.active.clone(),
        });
        let stop_tokens: Arc<[u32]> = p.stop_token_ids.into();
        (0..n.get())
            .map(|i| {
                sampling.seed = p
                    .seed
                    .filter(|&seed| seed != -1)
                    .map(|seed| seed.wrapping_add(i64::from(i)) as u64);
                let request = Request {
                    prompt: prompt.clone(),
                    sampling,
                    history_tokens,
                    eos: p.eos_token_id,
                    stop_tokens: stop_tokens.clone(),
                    max_tokens: p.max_tokens as usize,
                    min_tokens: p.min_tokens as usize,
                };
                let (tx, rx) = mpsc::unbounded_channel();
                let reply = Responder {
                    tx,
                    cancel: group.cancel.clone(),
                };
                self.submit
                    .send(Command::Submit(request, reply))
                    .map_err(|_| Error::Unavailable {
                        message: "engine stopped".into(),
                    })?;
                Ok(Sample {
                    group: group.clone(),
                    rx,
                    prompt: Some(prompt.clone()),
                }
                .stream())
            })
            .collect()
    }
    async fn abort(&self, ids: &[String]) -> Result<()> {
        for (id, (cancel, _)) in self.active.lock().unwrap().iter() {
            if ids.is_empty() || ids.contains(id) {
                cancel.cancel();
            }
        }
        Ok(())
    }
    async fn shutdown(self: Box<Self>) -> Result<()> {
        self.abort(&[]).await
    }
}

#[allow(clippy::float_cmp)]
fn validate(p: &EngineCoreSamplingParams) -> Result<()> {
    let unsupported = [
        (
            "logprobs",
            p.logprobs.is_some() || p.logprob_token_ids.is_some(),
        ),
        (
            "prompt_logprobs",
            p.prompt_logprobs.is_some() || p.prompt_logprob_token_ids.is_some(),
        ),
        ("frequency_penalty", p.frequency_penalty != 0.0),
        ("presence_penalty", p.presence_penalty != 0.0),
        ("repetition_penalty", p.repetition_penalty != 1.0),
        ("min_p", !(0.0..1.0).contains(&p.min_p)),
        (
            "logit_bias",
            p.logit_bias.as_ref().is_some_and(|v| !v.is_empty()),
        ),
        ("allowed_token_ids", p.allowed_token_ids.is_some()),
        ("bad_words", p.bad_words_token_ids.is_some()),
        ("structured_outputs", p.structured_outputs.is_some()),
        ("repetition_detection", p.repetition_detection.is_some()),
        ("thinking_token_budget", p.thinking_token_budget.is_some()),
        (
            "cache transfer",
            p.extra_args.as_ref().is_some_and(|a| {
                a.contains_key("kv_transfer_params") || a.contains_key("ec_transfer_params")
            }),
        ),
    ];
    if let Some((field, _)) = unsupported.into_iter().find(|(_, asked)| *asked) {
        return Err(Error::RemoteInvalidRequest {
            message: format!("unsupported {field}"),
        });
    }
    Ok(())
}
