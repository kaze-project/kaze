# kaze-front-c

The [C++ header](include/kaze/front.hpp) and Rust shared library implement
the [kaze-front pull API](../kaze-front/). Build them from the same revision.

## Run the C++23 echo server

From the workspace root on Linux, run

```sh
cargo build -p kaze-front-c
clang++ -std=c++23 -Icrates/kaze-front-c/include crates/kaze-front-c/examples/echo.cpp \
  -Ltarget/debug -lkaze_front_c -Wl,-rpath,'$ORIGIN' -o target/debug/echo-cpp
target/debug/echo-cpp
```

From a second terminal, run

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"echo","prompt":"hello, kaze","max_tokens":64,"stream":true}'
```

The [example](examples/echo.cpp) owns the main thread. It waits when idle,
polls for up to 256 new samples per iteration and echoes one token per active
sample. Press Ctrl-C to stop. Return `server.shutdown()` to propagate failures.

## Ownership

Use one thread to pull from the server. Check the result of `wait()` or
`poll()` before using it. Each move-only request owns one opaque Rust handle.
The prompt span borrows its storage until the request is destroyed. Move
the request with its sequence state and give it a single writer.

Use `request.sampling()` to read the sampling parameters resolved by vLLM.
Request fields override model defaults. Send `temperature: 0` for greedy decoding.

Use `emit(token)` or `emit(span)` for automatic stop handling. Check `done()`
before further work. Call `finish()` for an explicit length finish or
`fail(message)` to fail the request. The server and request handles are
released automatically on scope exit.
