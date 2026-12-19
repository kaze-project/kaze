//! Echo one prompt token per step. No model weights or GPU required.
use clap::Parser;
use kaze_front::ServeOptions;
mod engine;
use engine::Echo;
use tokio_util::sync::CancellationToken;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 8000)]
    port: u16,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let options = ServeOptions {
        served_model_names: vec!["echo".into()],
        port: Args::parse().port,
        history_boundary: true,
        ..ServeOptions::new(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/echo-model"),
            4096,
        )
    };
    let shutdown = CancellationToken::new();
    let signal = shutdown.clone();
    tokio::spawn(async move {
        tokio::signal::ctrl_c()
            .await
            .expect("install SIGINT handler");
        signal.cancel();
    });
    kaze_front::serve(Echo::default(), options, shutdown).await
}
