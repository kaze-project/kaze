# kaze-front-c

The [C++ header](include/kaze/front.hpp) and [Python example](examples/echo.py)
use the same Rust shared library. Build it from the same revision as the caller.

## Run an echo server

From the workspace root on Linux, build the shared library and choose one server.

The Python example uses only the standard library. It waits for one request,
echoes its prompt one token at a time and releases the handle in `finally`.

```sh
cargo build -p kaze-front-c
uv run --no-project python crates/kaze-front-c/examples/echo.py
```

The [C++23 example](examples/echo.cpp) waits when idle, polls for up to 256
new samples per iteration and echoes one token per active sample.

```sh
cargo build -p kaze-front-c
clang++ -std=c++23 -Icrates/kaze-front-c/include crates/kaze-front-c/examples/echo.cpp \
  -Ltarget/debug -lkaze_front_c -Wl,-rpath,'$ORIGIN' -o target/debug/echo-cpp
target/debug/echo-cpp
```

From a second terminal, run the same request against either server.
Press Ctrl-C in the server terminal to stop.

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"echo","prompt":"hello, kaze","max_tokens":64,"stream":true}'
```

## C++ ownership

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
