use kaze_front::{Engine, FinishReason, Metrics, Request, Responder};
#[derive(Default)]
pub(super) struct Echo {
    running: Vec<(Request, Responder, usize)>,
}

impl Engine for Echo {
    fn submit(&mut self, request: Request, reply: Responder) {
        self.running.push((request, reply, 0));
    }

    fn step(&mut self) -> anyhow::Result<Metrics> {
        let mut i = 0;
        while i < self.running.len() {
            let (request, reply, pos) = &mut self.running[i];
            if reply.is_cancelled() {
                drop(self.running.swap_remove(i));
                continue;
            }
            let token = request.prompt.get(*pos).copied().or(request.eos);
            let finish = if let Some(token) = token {
                reply.tokens(&[token]);
                request.stop_reason(token, *pos)
            } else {
                Some(FinishReason::Length)
            };
            if let Some(reason) =
                finish.or_else(|| (*pos == request.prompt.len()).then_some(FinishReason::Length))
            {
                let (_, reply, _) = self.running.swap_remove(i);
                reply.finish(reason);
            } else {
                *pos += 1;
                i += 1;
            }
        }
        Ok(Metrics {
            running: self.running.len() as u64,
            ..Metrics::default()
        })
    }
}
