# Coding session replay

Start the Rust echo server from the workspace root with
`cargo run -p kaze-front --example echo-server`. In another terminal, run

```sh
uv run bench/bench.py --model echo --clients 1 --sessions 1 --no-delay --max-tokens 16
```

For a real model, supply its served name and the server root URL.

```sh
uv run bench/bench.py http://127.0.0.1:8000 --model MODEL --clients 1 --sessions 4 --no-delay
```

Each client takes the next available session and replays it from turn 0.
Every turn sends the recorded history and tools. Generated answers are discarded.
No tools execute. The next turn waits for the recorded gap after the response.
`--no-delay` sends it immediately. The default output limit is 16,384 tokens.
Sampling and EOS follow the server defaults.

## Results

Every turn counts, including the initial prefill. The CLI reports the mean
and nearest-rank P50, P95 and P99 across requests. Wall time excludes loading
the data. Restart the server between runs to compare from the same cache state.

Each completed request appends one line to `results/<timestamp>/requests.jsonl`
in completion order. Use `--out DIR` to choose the directory. Existing logs
are never overwritten. The log omits prompt and response text.

- `session` and `turn` are zero-based. `start_s` and `end_s` are relative to
  the start of replay. `e2e_s` measures HTTP dispatch through SSE `[DONE]`.
- `chunk_offsets_ms` records elapsed milliseconds from dispatch to each SSE
  event carrying text, reasoning or tool calls. `ttft_ms` is the first offset.
- `tpot_ms` is the last offset minus the first, divided by `output_tokens - 1`.
  A one-token response has null TPOT and is excluded from TPOT statistics.
  Multiple tokens delivered together in one chunk yield zero observed TPOT.
  The client cannot measure the time between tokens within that chunk.
- `input_tokens` and `output_tokens` come from server usage. Capped counts
  responses with `finish_reason` set to `length`.

## Data

The bundled [workload](data/sessions.jsonl.xz) contains 32 complete Claude Code
sessions on SWE-bench from [Exgentic Agent LLM Traces v2](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2/tree/a66623128fe567c67c3cc467642c671a465f8fc2/data/train).
It uses the session selection from inference-zero Natural, with the full histories
and tool definitions converted to OpenAI chat format. Each JSONL record holds
a session index, the gap in seconds, messages and tools. The data is distributed
under [CDLA-Permissive-2.0](data/CDLA-Permissive-2.0.txt).
