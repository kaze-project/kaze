"""Single-request echo server using the Kaze Front C ABI."""

import ctypes as C
import signal

lib = C.CDLL("target/debug/libkaze_front_c.so")


def bind(name, result, *args):
    fn = getattr(lib, "kaze_" + name)
    fn.restype = result
    fn.argtypes = args
    return fn


Handle = C.c_void_p
Token = C.c_uint32
start = bind("start", Handle, C.c_char_p, C.c_char_p, C.c_uint32, C.c_uint16)
ctrl_c = bind("ctrl_c", None, Handle)
shutdown = bind("shutdown", C.c_int32, Handle)
next_request = bind("next", Handle, Handle, C.c_bool)
drop_request = bind("drop_request", None, Handle)
prompt = bind("prompt", C.POINTER(Token), Handle, C.POINTER(C.c_size_t))
eos = bind("eos", C.c_bool, Handle, C.POINTER(Token))
emit = bind("emit", None, Handle, C.POINTER(Token), C.c_size_t)
done = bind("done", C.c_bool, Handle)
finish = bind("finish", None, Handle)


def echo(req):
    length = C.c_size_t()
    tokens = prompt(req, length)  # Borrowed until drop_request.
    for i in range(length.value):
        if done(req):
            return
        emit(req, Token(tokens[i]), 1)

    stop = Token()
    if not done(req) and eos(req, stop):
        emit(req, stop, 1)
    if not done(req):
        finish(req)


def main():
    # Let Tokio handle Ctrl-C while Python blocks in next_request.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    server = start(b"crates/kaze-front/examples/echo-model", b"echo", 4096, 8000)
    if not server:
        raise SystemExit(1)
    try:
        ctrl_c(server)
        while req := next_request(server, True):
            try:
                echo(req)
            finally:
                drop_request(req)
    finally:
        status = shutdown(server)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
