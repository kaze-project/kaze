use kaze_front::{FinishReason, Metrics, Request, Server};

pub(crate) fn run(mut server: Server) -> anyhow::Result<()> {
    let mut running = Vec::<Request>::new();
    while server.running() {
        // Bound intake so a stream of new prompts cannot starve decode.
        for _ in 0..256 {
            let next = if running.is_empty() {
                server.wait()
            } else {
                server.poll()
            };
            let Some(request) = next else { break };
            running.push(request);
        }

        running.retain_mut(|request| {
            if request.done() {
                return false;
            }
            let pos = request.generated();
            if let Some(token) = request.prompt.get(pos).copied().or(request.eos) {
                request.emit(token);
            }
            if pos == request.prompt.len() && !request.done() {
                request.finish(FinishReason::Length);
            }
            !request.done()
        });
        server.report(Metrics {
            running: running.len() as u64,
            ..Metrics::default()
        });
    }
    server.shutdown()
}
