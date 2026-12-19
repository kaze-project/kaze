use std::time::Duration;

use kaze_front::{Request, ServeOptions, Server as Frontend};
use serde_json::{Value, json};
use tokio::sync::mpsc;

fn stream_engine(
    mut server: Frontend,
    cancelled: &mpsc::UnboundedSender<()>,
) -> anyhow::Result<()> {
    let mut active = Vec::<Request>::new();
    while server.running() {
        let next = if active.is_empty() {
            server.wait()
        } else {
            server.poll()
        };
        if let Some(mut request) = next {
            // A missing seed exercises the unfinished writer path.
            if let Some(seed) = request.sampling.seed {
                assert_eq!(request.history_tokens, Some(request.prompt.len()));
                assert_eq!(seed, 41 + active.len() as u64);
                let prompt = request.prompt.clone();
                request.emit_many(&prompt);
                active.push(request);
            }
        }
        active.retain(|request| {
            if request.done() {
                cancelled.send(()).unwrap();
                false
            } else {
                true
            }
        });
        anyhow::ensure!(!cancelled.is_closed(), "engine failure");
        std::thread::sleep(Duration::from_millis(1));
    }
    server.shutdown()
}

#[path = "../examples/echo-server/engine.rs"]
mod engine;

struct Server {
    client: reqwest::Client,
    url: String,
    shutdown: tokio_util::sync::DropGuard,
    task: tokio::task::JoinHandle<anyhow::Result<()>>,
}

impl Server {
    async fn start(
        engine: impl FnOnce(Frontend) -> anyhow::Result<()> + Send + 'static,
    ) -> anyhow::Result<Self> {
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let options = ServeOptions {
            port,
            history_boundary: true,
            served_model_names: vec!["test".into()],
            ..ServeOptions::new(
                concat!(env!("CARGO_MANIFEST_DIR"), "/examples/echo-model"),
                4096,
            )
        };

        let frontend = tokio::task::spawn_blocking(|| Frontend::start(options)).await??;
        let shutdown = frontend.shutdown_token().drop_guard();
        let task = tokio::task::spawn_blocking(move || engine(frontend));
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;
        let url = format!("http://127.0.0.1:{port}");
        tokio::time::timeout(Duration::from_secs(10), async {
            while !task.is_finished() {
                if let Ok(response) = client.get(format!("{url}/health_generate")).send().await {
                    assert!(response.status().is_success());
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            panic!("server exited at startup");
        })
        .await?;

        Ok(Self {
            client,
            url,
            shutdown,
            task,
        })
    }

    fn post(&self, route: &str, body: &Value) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{}/v1/{route}", self.url))
            .json(body)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_lifecycle() -> anyhow::Result<()> {
    let (cancelled, mut events) = mpsc::unbounded_channel();
    let server = Server::start(move |server| stream_engine(server, &cancelled)).await?;
    let chat = |body: &Value| server.post("chat/completions", body);
    let mut body =
        json!({"model":"test","messages":[{"role":"user","content":"hello"}],"max_tokens":32});
    assert!(chat(&body).send().await?.status().is_server_error());
    body["n"] = json!(3);
    body["stream"] = json!(true);
    body["temperature"] = json!(0.8);
    body["seed"] = json!(41);
    let mut stream = chat(&body).send().await?.error_for_status()?;
    let mut data = Vec::new();
    // Disconnect only after the engine has started all three samples.
    while String::from_utf8_lossy(&data).matches("hello").count() < 3 {
        data.extend(stream.chunk().await?.expect("stream ended prematurely"));
    }
    drop(stream);
    for _ in 0..3 {
        tokio::time::timeout(Duration::from_secs(3), events.recv())
            .await?
            .expect("engine exited");
    }
    drop(events);
    // Wake the engine blocked in wait().
    let _ = chat(&body).send().await;
    let error = tokio::time::timeout(Duration::from_secs(15), server.task)
        .await??
        .unwrap_err();
    assert_eq!(error.to_string(), "engine failure");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn echo() -> anyhow::Result<()> {
    let server = Server::start(engine::run).await?;
    let prompt = json!({"model":"test","prompt":"hello, kaze","max_tokens":64});
    for (min, reason) in [(0, "stop"), (32, "length")] {
        let mut body = prompt.clone();
        body["min_tokens"] = json!(min);
        let reply = server
            .post("completions", &body)
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await?;
        assert_eq!(reply["choices"][0]["text"], "hello, kaze");
        assert_eq!(reply["choices"][0]["finish_reason"], reason);
    }

    let mut chat = json!({"model":"test","max_tokens":64,"messages":[
        {"role":"user","content":"hello, "},
        {"role":"assistant","content":"ka"},
        {"role":"user","content":"ze"}]});
    let reply = server
        .post("chat/completions", &chat)
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    assert_eq!(reply["choices"][0]["message"]["content"], "hello, kaze");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");

    chat["stream"] = json!(true);
    for (limit, text, reason) in [(64, "hello, kaze", "stop"), (1, "h", "length")] {
        chat["max_tokens"] = json!(limit);
        chat["min_tokens"] = json!(1);
        let sse = server
            .post("chat/completions", &chat)
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        let mut output = String::new();
        let mut finish = None;
        assert!(sse.trim_end().ends_with("data: [DONE]"));
        for line in sse
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .take_while(|line| *line != "[DONE]")
        {
            let chunk: Value = serde_json::from_str(line)?;
            for choice in chunk["choices"].as_array().expect("SSE choices") {
                if let Some(content) = choice["delta"]["content"].as_str() {
                    output.push_str(content);
                }
                if !choice["finish_reason"].is_null() {
                    finish = Some(choice["finish_reason"].clone());
                }
            }
        }
        assert_eq!(output, text);
        assert_eq!(finish, Some(json!(reason)));
    }

    for (field, value) in [
        ("frequency_penalty", json!(0.5)),
        ("min_tokens", json!(65)),
        ("logprobs", json!(0)),
    ] {
        let mut invalid = prompt.clone();
        invalid[field] = value;
        let response = server.post("completions", &invalid).send().await?;
        assert_eq!(response.status(), 400, "{field}");
    }
    drop(server.shutdown);
    tokio::time::timeout(Duration::from_secs(5), server.task).await???;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_stops_at_limit() -> anyhow::Result<()> {
    let server = Server::start(|mut server| {
        while let Some(mut request) = server.wait() {
            let prompt = request.prompt.clone();
            request.emit_many(&prompt);
            assert!(request.done());
            assert_eq!(request.generated(), 3);
        }
        server.shutdown()
    })
    .await?;
    let body = json!({"model":"test", "prompt":"hello", "max_tokens":3});
    let response = server
        .post("completions", &body)
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    assert_eq!(response["choices"][0]["text"], "hel");
    assert_eq!(response["choices"][0]["finish_reason"], "length");
    drop(server.shutdown);
    tokio::time::timeout(Duration::from_secs(5), server.task).await???;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sampling_defaults() -> anyhow::Result<()> {
    let server = Server::start(|mut server| {
        for temperature in [0.6, 0.8, 0.0] {
            let mut request = server.wait().expect("expected chat request");
            let params = request.sampling;
            assert_eq!(
                (params.temperature, params.top_p, params.top_k),
                (temperature, 0.9, 20)
            );
            request.emit(request.prompt[0]);
        }
        server.shutdown()
    })
    .await?;
    let mut body =
        json!({"model":"test","messages":[{"role":"user","content":"hello"}],"max_tokens":1});
    for temperature in [None, Some(0.8), Some(0.0)] {
        if let Some(t) = temperature {
            body["temperature"] = json!(t);
        }
        server
            .post("chat/completions", &body)
            .send()
            .await?
            .error_for_status()?;
    }
    tokio::time::timeout(Duration::from_secs(5), server.task).await???;
    Ok(())
}
