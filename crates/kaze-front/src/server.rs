use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::time::Duration;

use anyhow::Result;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;
use vllm_chat::LoadModelBackendsOptions;
use vllm_chat::ModelRegistry;
use vllm_chat::load_model_backends;
use vllm_chat::multimodal::MediaAccess;
use vllm_chat::register_builtin_models;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_server::AccessLogConfig;
use vllm_server::ApiServerOptions;
use vllm_server::ChatTemplateContentFormatOption;
use vllm_server::CorsConfig;
use vllm_server::DEFAULT_KEEP_ALIVE_TIMEOUT;
use vllm_server::FingerprintMode;
use vllm_server::GenerationConfigMode;
use vllm_server::HttpListenerMode;
use vllm_server::LlmSource;
use vllm_server::RendererSelection;
use vllm_server::ServerConfig;
use vllm_text::backend::hf::HfOverrides;

use crate::{
    Metrics, ParserSelection, Request, history,
    llm::{Command, Local},
};

pub struct ServeOptions {
    pub model: String,
    /// Total context limit including the prompt and generated tokens.
    pub max_model_len: u32,
    pub served_model_names: Vec<String>,
    pub host: String,
    pub port: u16,
    pub tool_call_parser: ParserSelection,
    /// Enable non-greedy draws. Otherwise default to greedy and refuse sampling.
    pub sampling: bool,
    /// Estimate the reusable chat prefix for stateful engines.
    pub history_boundary: bool,
}

impl ServeOptions {
    pub fn new(model: impl Into<String>, max_model_len: u32) -> Self {
        Self {
            model: model.into(),
            max_model_len,
            served_model_names: Vec::new(),
            tool_call_parser: ParserSelection::Auto,
            host: "127.0.0.1".to_owned(),
            port: 8000,
            sampling: false,
            history_boundary: false,
        }
    }
}

/// Synchronous pull interface. Owns a background Tokio runtime for HTTP.
/// Create, wait and shut down on a thread outside an async runtime.
pub struct Server {
    rx: mpsc::UnboundedReceiver<Command>,
    metrics: vllm_metrics::SchedulerStateHandles,
    shutdown: CancellationToken,
    task: tokio::task::JoinHandle<Result<()>>,
    runtime: tokio::runtime::Runtime,
}

impl Server {
    /// Start loading the model and binding the listener. Shutdown reports startup errors.
    pub fn start(options: ServeOptions) -> Result<Self> {
        anyhow::ensure!(options.max_model_len > 0, "max_model_len must be positive");
        let runtime = tokio::runtime::Runtime::new()?;
        let shutdown = CancellationToken::new();
        let (submit, rx) = mpsc::unbounded_channel();
        let (health, status) = watch::channel(true);
        let llm = Local::new(submit, status, options.max_model_len, options.sampling);
        let model = options.served_model_names.first().unwrap_or(&options.model);
        let metrics = vllm_metrics::METRICS
            .scheduler
            .resolve_handles(model, 0, vllm_metrics::SchedulerSeriesConfig::default())
            .state;
        let signal = shutdown.clone();
        let task = runtime.spawn(async move {
            let result = serve(llm, options, signal).await;
            health.send_replace(false);
            result
        });
        Ok(Self {
            rx,
            metrics,
            shutdown,
            task,
            runtime,
        })
    }

    pub fn shutdown_token(&self) -> CancellationToken {
        self.shutdown.clone()
    }

    /// Stop accepting traffic on Ctrl-C. In-flight requests can still drain.
    pub fn shutdown_on_ctrl_c(&self) {
        let shutdown = self.shutdown_token();
        self.runtime.spawn(async move {
            tokio::signal::ctrl_c()
                .await
                .expect("install SIGINT handler");
            shutdown.cancel();
        });
    }

    pub fn running(&self) -> bool {
        !self.task.is_finished()
    }

    /// Block until a live request arrives or the frontend exits.
    pub fn wait(&mut self) -> Option<Request> {
        self.receive(true)
    }

    /// Try to dequeue a live request without blocking.
    pub fn poll(&mut self) -> Option<Request> {
        self.receive(false)
    }

    fn receive(&mut self, block: bool) -> Option<Request> {
        loop {
            let command = if block {
                self.rx.blocking_recv()?
            } else {
                self.rx.try_recv().ok()?
            };
            match command {
                Command::Submit(request) if !request.done() => return Some(request),
                Command::Submit(_) => (),
                Command::Probe(ack) => {
                    let _ = ack.send(());
                }
            }
        }
    }

    /// Publish gauges without changing when the engine runs.
    pub fn report(&self, m: Metrics) {
        self.metrics.record(
            m.running,
            m.waiting,
            0,
            &vllm_metrics::KvFetchReqsByStage::default(),
            m.kv_cache_usage,
            0,
        );
    }

    /// Stop accepting requests and propagate the frontend's result.
    pub fn shutdown(self) -> Result<()> {
        self.shutdown.cancel();
        drop(self.rx);
        self.runtime.block_on(self.task)?
    }
}

async fn serve(llm: Local, options: ServeOptions, shutdown: CancellationToken) -> Result<()> {
    let ServeOptions {
        model: model_id,
        served_model_names,
        host,
        port,
        tool_call_parser,
        sampling,
        history_boundary,
        ..
    } = options;

    let mut registry = ModelRegistry::new();
    registry.register(register_builtin_models);
    let boundary = if history_boundary {
        let backends = load_model_backends(
            &model_id,
            LoadModelBackendsOptions {
                language_model_only: true,
                ..Default::default()
            },
            &registry,
        )
        .await?;
        Some(history::Boundary::new(&backends))
    } else {
        None
    };
    let mut override_generation_config = serde_json::Map::new();
    if !sampling {
        override_generation_config.insert("temperature".into(), serde_json::json!(0.0));
    }
    let server_config = ServerConfig {
        model: model_id,
        revision: None,
        tokenizer: None,
        hf_config: None,
        skip_tokenizer_init: false,
        hf_token: None,
        hf_overrides: HfOverrides::default(),
        generation_config: GenerationConfigMode::Auto,
        override_generation_config,
        served_model_name: served_model_names,
        listener_mode: HttpListenerMode::BindTcp { host, port },
        grpc_listener_mode: None,
        tool_call_parser,
        reasoning_parser: ParserSelection::default(),
        tool_strict_level: None,
        structured_outputs_backend: StructuredOutputBackend::default(),
        renderer: RendererSelection::default(),
        language_model_only: true,
        chat_template: None,
        decisions_read_strategy: None,
        default_chat_template_kwargs: None,
        reasoning_effort_map: HashMap::new(),
        trust_request_chat_template: false,
        exclude_tools_when_tool_choice_none: false,
        limit_mm_per_prompt: HashMap::new(),
        mm_processor_kwargs: HashMap::new(),
        media_access: MediaAccess::default(),
        media_concurrency: NonZeroUsize::MIN,
        chat_template_content_format: ChatTemplateContentFormatOption::default(),
        max_logprobs: None,
        api_server_options: ApiServerOptions {
            enable_log_requests: true,
            enable_prompt_tokens_details: true,
            ..ApiServerOptions::default()
        },
        fingerprint_mode: FingerprintMode::default(),
        cors: CorsConfig::default(),
        access_log: AccessLogConfig::default(),
        tls: None,
        root_path: None,
        api_keys: Vec::new(),
        shutdown_timeout: Duration::from_secs(10),
        keep_alive_on_engine_death: false,
        keep_alive_timeout: DEFAULT_KEEP_ALIVE_TIMEOUT,
    };

    Box::pin(
        vllm_server::Server::new(server_config, LlmSource::Provided(Box::new(llm)), registry)
            .router_extension(move |router| match boundary {
                Some(boundary) => history::attach(router, boundary),
                None => router,
            })
            .serve(shutdown),
    )
    .await
}
