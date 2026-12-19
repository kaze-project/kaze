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

See also the [C++23 and Python echo servers](../kaze-front-c/).

## Implement an engine

Start `Server::start(ServeOptions::new(model, max_model_len))` on a synchronous
thread. The context limit includes prompt and output. The server owns a Tokio
runtime for HTTP. Loading and binding run in the background. Call
`server.shutdown()` on exit to join the frontend and return startup or serving
errors.

- Use `wait()` when idle and `poll()` when you have work. Both return one
  request or `None`. Only `wait()` blocks. Both answer `/health_generate` probes.
  Limit intake per iteration so arrivals cannot starve active requests.
- Keep each `Request` with its sequence state. `emit(id)` and `emit_many(&ids)`
  stop at EOS, a stop ID or the generation limit, including the matching token.
  `generated()` counts accepted tokens. Use `finish(reason)` for an explicit
  ending and `fail(error)` for a request error.
- Check `done()` before decoding. Release finished or cancelled requests without
  sending further events. Dropping an unfinished request fails a connected
  reader. A disconnect cancels that sample. An abort by external ID cancels
  all its samples.
- `report(metrics)` updates running, waiting and KV usage gauges. It never
  schedules work. Use `shutdown_on_ctrl_c()` or cancel `shutdown_token()` to
  stop accepting traffic. Continue serving in-flight work while `running()`.

The server listens on localhost port 8000 by default. Explicit sampling fields
in the HTTP request override the model's `generation_config.json` field by
field. vLLM supplies defaults for missing values, including temperature 1.0.
Send `temperature: 0` for greedy decoding. The engine applies `request.sampling`.

Each sample of an
`n`-way draw gets its own request and shares the prompt. For an explicit seed,
sample `i` uses `seed + i`. Greedy requests require `n = 1`.

## Scope

The adapter implements vLLM's `Llm` through `LlmSource::Provided`. Each
sample writes to an unbounded in-process channel. Slow consumers can retain
queued tokens. A single token travels inline. The reader combines up to 32
already queued single tokens into one vLLM output without waiting for more.
An explicit token batch is copied once and moved into its own output.

For stateful prefix caching, enable `history_boundary` to estimate the length
of the conversation before the generation prompt. This loads a second chat
renderer and tokenizer. It assumes the template appends a suffix independent
of earlier messages. Treat `history_tokens` as an optional snapshot hint.

The frontend serves text generation. Logprobs, penalties, structured decoding
and KV transfer are unsupported. EngineCore management routes and its request
latency histograms are unavailable.
