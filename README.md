# kaze

A workspace of independent Rust crates for building inference engines.

- [kaze-front](crates/kaze-front/) serves a Rust engine through vLLM's OpenAI-compatible HTTP frontend.
- [kaze-front-c](crates/kaze-front-c/) exposes the same request queue to C++ and [Python](crates/kaze-front-c/examples/echo.py) engines.

Run the echo example from the workspace root with the pinned Rust toolchain and `protoc` installed.

```sh
cargo run -p kaze-front --example echo-server
```

Replay a [coding session](bench/) against the Rust echo server or an OpenAI-compatible model.

## CUDA development

Build the [development image](docker/Dockerfile) and start a disposable workspace.

```sh
docker build -t kaze-dev docker
docker run --rm -it --gpus device=0 -v kaze-sccache:/cache/sccache kaze-dev bash
```

Clone your project into `/workspace` inside the container. The shell runs as root.
Mount model weights read-only and copy out any results before exiting. Only the
compiler cache persists across runs.

CMake defaults to C++23 for C++ and CUDA via `CXXFLAGS` and `CUDAFLAGS`.
Clang 22 uses libstdc++ 14 and compiles the host side of CUDA code. Pass
`-std=c++23` when invoking `clang++` or `nvcc` directly. Clang and Cargo link
with mold. Cargo and CMake use sccache. Run `sccache --show-stats` to inspect hits.

The image includes Rust 1.95, Python, uv, DuckDB CLI and CUDA 13.5 development
tools. Install inference frameworks per project.

Use `perf stat -e task-clock -- true` to check CPU profiling access. Host kernel
policy and Docker permissions can block sampling even with perf installed.
On a dedicated host, add `--cap-add=PERFMON` to `docker run` if needed. This
capability can expose performance data from other workloads on the host.

## Checks

`cargo x lint` runs formatting, Clippy and cargo-deny. `cargo x test` runs
the workspace tests, including HTTP integration tests with a local echo engine.
See [AGENTS.md](AGENTS.md) for contribution conventions.

Apache-2.0.
