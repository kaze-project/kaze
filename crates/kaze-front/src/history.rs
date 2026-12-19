//! Estimate the chat prefix reusable on the next turn. For templates with
//! an appended generation prompt, rendering only the final message with and
//! without that suffix also accounts for tokens crossing the boundary.
use serde::de::DeserializeOwned;
use serde_json::Value;
use serde_json::json;
use vllm_chat::AssistantContentBlock;
use vllm_chat::AssistantToolCall;
use vllm_chat::ChatContent;
use vllm_chat::ChatMessage;
use vllm_chat::ChatOptions;
use vllm_chat::ChatRequest;
use vllm_chat::ChatTool;
use vllm_chat::DynChatRenderer;
use vllm_chat::GenerationPromptMode;
use vllm_chat::LoadedModelBackends;
use vllm_chat::ResolvedToolContext;
use vllm_chat::SamplingParams;
use vllm_text::Prompt;
use vllm_text::TextDecodeOptions;
use vllm_text::tokenizer::DynTokenizer;

pub(crate) const GENERATION_PROMPT_TOKENS: &str = "generation_prompt_tokens";
/// The route's renderer and tokenizer, held to measure one message at a time.
pub(crate) struct Boundary {
    renderer: DynChatRenderer,
    tokenizer: DynTokenizer,
}

impl Boundary {
    pub(super) fn new(backends: &LoadedModelBackends) -> Self {
        Self {
            renderer: backends.chat_backend.chat_renderer(),
            tokenizer: backends.text_backend.tokenizer(),
        }
    }
    /// The generation prompt's token count for one chat body, or `None` when
    /// the body does not render.
    fn generation_prompt_tokens(&self, body: &Value) -> Option<usize> {
        let options = chat_options(body);
        if !options.add_generation_prompt() {
            return Some(0);
        }
        let message = message(body.get("messages")?.as_array()?.last()?)?;
        let with = self.tokens(&message, options.clone())?;
        let without = self.tokens(
            &message,
            ChatOptions {
                generation_prompt_mode: GenerationPromptMode::NoGenerationPrompt,
                ..options
            },
        )?;
        let shared = with
            .iter()
            .zip(&without)
            .take_while(|(a, b)| a == b)
            .count();
        Some(with.len() - shared)
    }

    fn tokens(&self, message: &ChatMessage, chat_options: ChatOptions) -> Option<Vec<u32>> {
        let rendered = self
            .renderer
            .render(&probe_request(message.clone(), chat_options))
            .ok()?;
        match rendered.prompt {
            Prompt::TokenIds(ids) => Some(ids),
            Prompt::Text(text) => self.tokenizer.encode(&text, false).ok(),
        }
    }
}

/// The template controls the route itself resolves from the body, so the
/// probe renders under the same mode, template and kwargs as the prompt.
fn chat_options(body: &Value) -> ChatOptions {
    let add_generation_prompt = body.get("add_generation_prompt").and_then(Value::as_bool);
    let continue_final_message = body
        .get("continue_final_message")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let generation_prompt_mode = match (add_generation_prompt, continue_final_message) {
        (_, true) => GenerationPromptMode::ContinueFinalAssistant,
        (Some(false), false) => GenerationPromptMode::NoGenerationPrompt,
        (None | Some(true), false) => GenerationPromptMode::StartNewAssistant,
    };
    ChatOptions {
        generation_prompt_mode,
        chat_template: field(body, "chat_template"),
        reasoning_effort: field(body, "reasoning_effort"),
        response_format: None,
        template_kwargs: field(body, "chat_template_kwargs").unwrap_or_default(),
    }
}

fn field<T: DeserializeOwned>(body: &Value, key: &str) -> Option<T> {
    serde_json::from_value(body.get(key)?.clone()).ok()
}

fn message(message: &Value) -> Option<ChatMessage> {
    let role = message.get("role")?.as_str()?;
    let content = match message.get("content") {
        None | Some(Value::Null) => ChatContent::Text(String::new()),
        Some(Value::String(text)) => ChatContent::Text(text.clone()),
        Some(parts) => serde_json::from_value(parts.clone()).ok()?,
    };
    Some(match role {
        "system" => ChatMessage::system(content),
        "developer" => {
            let tools = tools(message.get("tools"))?;
            ChatMessage::developer(content, (!tools.is_empty()).then_some(tools))
        }
        "user" => ChatMessage::user(content),
        "assistant" => assistant(message)?,
        "tool" => ChatMessage::tool_response(
            content,
            message
                .get("tool_call_id")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        ),
        custom => ChatMessage::custom(custom, content),
    })
}

/// An assistant message as the route reads one: its reasoning, its text and
/// its tool calls, in that order, every one of which a template may render
/// into the history.
fn assistant(message: &Value) -> Option<ChatMessage> {
    let reasoning = ["reasoning", "reasoning_content", "thinking"]
        .into_iter()
        .find_map(|key| message.get(key)?.as_str())
        .filter(|text| !text.is_empty())
        .map(|text| AssistantContentBlock::Reasoning {
            text: text.to_string(),
        });
    let text = match message.get("content") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => vec![AssistantContentBlock::Text { text: text.clone() }],
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| match part.get("type")?.as_str()? {
                "text" => Some(AssistantContentBlock::Text {
                    text: part.get("text")?.as_str()?.to_string(),
                }),
                _ => None,
            })
            .collect::<Option<_>>()?,
        Some(_) => return None,
    };
    let calls = match message.get("tool_calls") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(calls)) => calls.iter().map(tool_call).collect::<Option<_>>()?,
        Some(_) => return None,
    };
    let blocks: Vec<_> = reasoning.into_iter().chain(text).chain(calls).collect();
    (!blocks.is_empty()).then(|| ChatMessage::assistant_blocks(blocks))
}

fn tool_call(call: &Value) -> Option<AssistantContentBlock> {
    let function = call.get("function")?;
    (call.get("type")?.as_str()? == "function").then(|| {
        Some(AssistantContentBlock::ToolCall(AssistantToolCall {
            id: call.get("id")?.as_str()?.to_string(),
            name: function.get("name")?.as_str()?.to_string(),
            arguments: function
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}")
                .to_string(),
        }))
    })?
}

/// Request-level or message-scoped function tools; `None` when any does not
/// read.
fn tools(tools: Option<&Value>) -> Option<Vec<ChatTool>> {
    match tools {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::Array(tools)) => tools.iter().map(tool).collect(),
        Some(_) => None,
    }
}

fn tool(tool: &Value) -> Option<ChatTool> {
    let kind = tool.get("type").map_or(Some("function"), Value::as_str)?;
    let function = tool.get("function")?;
    let flag = |value: &Value, key| value.get(key).and_then(Value::as_bool);
    (kind == "function").then(|| {
        Some(ChatTool {
            name: function.get("name")?.as_str()?.to_string(),
            description: function
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            parameters: function.get("parameters").cloned().unwrap_or_default(),
            strict: flag(function, "strict"),
            defer_loading: flag(function, "defer_loading").or(flag(tool, "defer_loading")),
        })
    })?
}

fn probe_request(message: ChatMessage, chat_options: ChatOptions) -> ChatRequest {
    ChatRequest {
        request_id: "history-boundary-probe".to_string(),
        messages: vec![message],
        sampling_params: SamplingParams::default(),
        chat_options,
        tool_context: ResolvedToolContext::default(),
        decode_options: TextDecodeOptions::default(),
        intermediate: false,
        prompt_truncation: None,
        priority: 0,
        documents: None,
        cache_salt: None,
        add_special_tokens: false,
        data_parallel_rank: None,
        session_id: None,
        lora_request: None,
        return_prompt_text: false,
        attach_logprobs_to_blocks: false,
    }
}
fn mark(value: &mut Value, boundary: &Boundary) -> Option<()> {
    let tokens = boundary.generation_prompt_tokens(value)?;
    let xargs = value
        .as_object_mut()?
        .entry("vllm_xargs")
        .or_insert_with(|| json!({}))
        .as_object_mut()?;
    xargs.insert(GENERATION_PROMPT_TOKENS.to_string(), json!(tokens));
    Some(())
}

pub(super) fn attach(router: axum::Router, boundary: Boundary) -> axum::Router {
    router.layer(axum::middleware::from_fn_with_state(
        std::sync::Arc::new(boundary),
        measure,
    ))
}

async fn measure(
    axum::extract::State(boundary): axum::extract::State<std::sync::Arc<Boundary>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::body::{Body, to_bytes};
    use axum::http::{Method, StatusCode, header::CONTENT_LENGTH};
    use axum::response::IntoResponse;
    if request.method() != Method::POST || request.uri().path() != "/v1/chat/completions" {
        return next.run(request).await;
    }
    let (mut parts, body) = request.into_parts();
    let Ok(bytes) = to_bytes(body, vllm_server::DEFAULT_REQUEST_BODY_LIMIT_BYTES).await else {
        return StatusCode::PAYLOAD_TOO_LARGE.into_response();
    };
    let body = tokio::task::spawn_blocking(move || {
        let Ok(mut value) = serde_json::from_slice::<Value>(&bytes) else {
            return bytes;
        };
        if let Some(args) = value.get_mut("vllm_xargs").and_then(Value::as_object_mut) {
            args.remove(GENERATION_PROMPT_TOKENS);
        }
        mark(&mut value, &boundary);
        serde_json::to_vec(&value).expect("valid JSON").into()
    })
    .await
    .expect("history measurement panicked");
    parts.headers.insert(CONTENT_LENGTH, body.len().into());
    next.run(axum::extract::Request::from_parts(parts, Body::from(body)))
        .await
}
