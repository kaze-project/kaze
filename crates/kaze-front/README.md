# kaze-front

Serve a Rust inference engine through vLLM's OpenAI-compatible HTTP frontend.
The engine owns batching, KV storage and execution. vLLM renders chat templates,
tokenizes prompts, decodes output and streams responses.

## Run the example

The [echo engine](examples/echo-server/engine.rs) returns one prompt token per step.
It uses a small local tokenizer and needs no GPU or weights. Install the pinned
Rust toolchain and `protoc`, then run

```sh
cargo run -p kaze-front --example echo-server
```

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"echo","prompt":"hello, kaze","max_tokens":64,"stream":true}'
```

## Implement an engine

```rust
pub trait Engine: Send + 'static {
    fn submit(&mut self, request: Request, reply: Responder);
    fn step(&mut self) -> anyhow::Result<Metrics>;
}
```

Call `kaze_front::serve(engine, options, shutdown).await` in a Tokio runtime.
Use `ServeOptions::new(model, max_model_len)` with the engine's total context
limit. The server defaults to localhost port 8000 and greedy decoding.
Enable `sampling` for an engine that implements the sampling parameters.
Each sample of an `n`-way draw gets its own responder and shares the prompt.
For an explicit seed, sample `i` uses `seed + i`. Greedy requests require
`n = 1`.

The driver calls both methods on one blocking thread. Store the responder
alongside the engine's sequence state or answer directly in `submit`.
After each step, report the counts of running and waiting requests and the
fraction of KV storage in use. **Zero running and zero waiting parks the
driver** until a new request arrives. Include all work that needs another step.

- Send token slices with `reply.tokens(&ids)`. For each generated token,
  `request.stop_reason(token, previous_count)` checks EOS, explicit stop IDs
  and the generation limit. Include the matching token in the output.
- Consume the writer with `reply.finish(reason)` or `reply.fail(error)`.
  Dropping an unfinished writer fails a connected reader. Returning an error
  from `step` terminates the server.
- Check `reply.is_cancelled()` before spending more work on a sample. Release
  its resources and drop the writer when cancelled. A disconnected stream
  cancels that sample. An explicit abort by external ID cancels all its samples.
- Cancel the supplied `CancellationToken` to stop serving. The driver exits
  after the frontend drops the submission channel. A blocking step must return
  before shutdown can complete.

## Scope

The adapter implements vLLM's `Llm` through `LlmSource::Provided`. Each
sample writes to an unbounded in-process channel. Slow consumers can retain
queued tokens. The cancellation index is only used at request boundaries.

For stateful prefix caching, enable `history_boundary` to estimate the length
of the conversation before the generation prompt. This loads a second chat
renderer and tokenizer. It assumes the template appends a suffix independent
of earlier messages. Treat `history_tokens` as an optional snapshot hint.

The frontend serves text generation. Logprobs, penalties, structured decoding
and KV transfer are unsupported. EngineCore management routes and its request
latency histograms are unavailable. The driver reports running, waiting and
KV usage gauges. `/health_generate` waits for the driver to respond between
steps without invoking the model.
