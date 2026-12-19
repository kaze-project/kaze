# kaze

A workspace of independent Rust crates for building inference engines.

- [kaze-front](crates/kaze-front/) serves a Rust engine through vLLM's OpenAI-compatible HTTP frontend.

Run the echo example from the workspace root with the pinned Rust toolchain and `protoc` installed.

```sh
cargo run -p kaze-front --example echo-server
```

## Checks

`cargo x lint` runs formatting, Clippy and cargo-deny. `cargo x test` runs
the workspace tests, including HTTP integration tests with a local echo engine.
See [AGENTS.md](AGENTS.md) for contribution conventions.

Apache-2.0.
