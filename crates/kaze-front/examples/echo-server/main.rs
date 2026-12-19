use clap::Parser;
use kaze_front::{ParserSelection, ServeOptions, Server};
mod engine;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 8000)]
    port: u16,
}

fn main() -> anyhow::Result<()> {
    let options = ServeOptions {
        served_model_names: vec!["echo".into()],
        port: Args::parse().port,
        history_boundary: true,
        tool_call_parser: ParserSelection::Explicit("hermes".into()),
        ..ServeOptions::new(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/echo-model"),
            524_288,
        )
    };
    let server = Server::start(options)?;
    server.shutdown_on_ctrl_c();
    engine::run(server)
}
