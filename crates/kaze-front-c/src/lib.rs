//! Private ABI for include/kaze/front.hpp. Each Box is an owning opaque pointer.
use kaze_front::{EngineError, FinishReason, Metrics, Request, ServeOptions, Server};
use std::ffi::{CStr, c_char};

#[unsafe(no_mangle)]
extern "C" fn kaze_start(
    model: *const c_char,
    name: *const c_char,
    max_len: u32,
    port: u16,
    sampling: bool,
) -> Option<Box<Server>> {
    // SAFETY: the C++ constructor passes null-terminated strings valid for this call.
    let (model, name) = unsafe { (CStr::from_ptr(model), CStr::from_ptr(name)) };
    let mut options = ServeOptions::new(model.to_str().ok()?, max_len);
    if !name.is_empty() {
        options
            .served_model_names
            .push(name.to_str().ok()?.to_owned());
    }
    options.port = port;
    options.sampling = sampling;
    match Server::start(options) {
        Ok(server) => Some(Box::new(server)),
        Err(error) => {
            eprintln!("{error:#}");
            None
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn kaze_ctrl_c(server: &Server) {
    server.shutdown_on_ctrl_c();
}

#[unsafe(no_mangle)]
extern "C" fn kaze_running(server: &Server) -> bool {
    server.running()
}

#[unsafe(no_mangle)]
extern "C" fn kaze_report(server: &Server, running: u64, waiting: u64, kv_cache_usage: f64) {
    server.report(Metrics {
        running,
        waiting,
        kv_cache_usage,
    });
}

#[unsafe(no_mangle)]
extern "C" fn kaze_shutdown(server: Box<Server>) -> i32 {
    if let Err(error) = server.shutdown() {
        eprintln!("{error:#}");
        return 1;
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn kaze_next(server: &mut Server, wait: bool) -> Option<Box<Request>> {
    let request = if wait { server.wait() } else { server.poll() };
    request.map(Box::new)
}

#[unsafe(no_mangle)]
extern "C" fn kaze_drop_request(_: Box<Request>) {}

#[repr(C)]
struct Params {
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    seed: u64,
    has_seed: bool,
}

#[unsafe(no_mangle)]
extern "C" fn kaze_sampling(request: &Request) -> Params {
    let p = request.sampling;
    Params {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: p.min_p,
        seed: p.seed.unwrap_or_default(),
        has_seed: p.seed.is_some(),
    }
}

#[unsafe(no_mangle)]
extern "C" fn kaze_prompt(request: &Request, len: &mut usize) -> *const u32 {
    *len = request.prompt.len();
    request.prompt.as_ptr()
}

#[unsafe(no_mangle)]
extern "C" fn kaze_eos(request: &Request, token: &mut u32) -> bool {
    if let Some(id) = request.eos {
        *token = id;
        return true;
    }
    false
}

#[unsafe(no_mangle)]
extern "C" fn kaze_done(request: &Request) -> bool {
    request.done()
}

#[unsafe(no_mangle)]
extern "C" fn kaze_generated(request: &Request) -> usize {
    request.generated()
}

#[unsafe(no_mangle)]
extern "C" fn kaze_emit(request: &mut Request, tokens: *const u32, len: usize) {
    if len != 0 {
        // SAFETY: C++ borrows a contiguous span for the duration of this call.
        request.emit_many(unsafe { std::slice::from_raw_parts(tokens, len) });
    }
}

#[unsafe(no_mangle)]
extern "C" fn kaze_finish(request: &mut Request) {
    request.finish(FinishReason::Length);
}

#[unsafe(no_mangle)]
extern "C" fn kaze_fail(request: &mut Request, message: *const c_char) {
    // SAFETY: the C++ caller lends a null-terminated string for this call.
    let message = unsafe { CStr::from_ptr(message) };
    request.fail(EngineError::Failed(message.to_string_lossy().into_owned()));
}
