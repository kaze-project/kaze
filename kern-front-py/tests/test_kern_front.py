"""Unit and end-to-end tests for the `kern-front` Python bindings."""

from __future__ import annotations

import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import kern_front

FIXTURE_MODEL_DIR = Path(__file__).resolve().parents[2] / "kern-front-vllm" / "examples" / "echo-model"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(port: int, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"server on port {port} did not become ready within {timeout}s")


def _post_json(port: int, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode())


def _post_sse(port: int, path: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        for raw_line in resp:
            line = raw_line.decode().strip()
            if line.startswith("data: {"):
                chunks.append(json.loads(line[6:]))
    return chunks


class _EchoScheduler:
    def __init__(self, record_threads: list[int] | None = None, engine_info: kern_front.EngineInfo | None = None) -> None:
        self.init_tid = threading.get_ident()
        self.step_tids: set[int] = set()
        self.record_threads = record_threads
        self.engine_info = engine_info
        self.saved_ledger: kern_front.RequestLedger | None = None
        self.queued: list[kern_front.Request] = []
        self.running: list[tuple[kern_front.Request, list[int]]] = []

    def submit(self, request: kern_front.Request) -> None:
        self.queued.append(request)

    def step(self, ledger: kern_front.RequestLedger) -> None:
        self.saved_ledger = ledger
        tid = threading.get_ident()
        self.step_tids.add(tid)
        if self.record_threads is not None and not self.record_threads:
            self.record_threads.extend([self.init_tid, tid])

        for req in self.queued:
            if ledger.is_aborted(req.id):
                ledger.retire(req.id)
                continue
            script = list(req.prompt_tokens)
            if req.stop_policy.eos_token_id is not None:
                script.append(req.stop_policy.eos_token_id)
            script.reverse()
            ledger.admit(req.id)
            self.running.append((req, script))
        self.queued.clear()

        still_running: list[tuple[kern_front.Request, list[int]]] = []
        for req, script in self.running:
            if ledger.is_aborted(req.id):
                ledger.retire(req.id)
                continue
            if not script:
                ledger.finish(req.id, kern_front.FinishReason.length())
                continue
            token = script.pop()
            stops_allowed = ledger.completion_tokens(req.id) >= req.min_tokens
            ledger.push_tokens(req.id, [token])
            cause = req.stop_policy.classify(token) if stops_allowed else None
            if cause is not None:
                ledger.finish(req.id, kern_front.FinishReason.stop(cause))
            elif ledger.completion_tokens(req.id) >= req.max_tokens:
                ledger.finish(req.id, kern_front.FinishReason.length())
            else:
                still_running.append((req, script))
        self.running = still_running

    def metrics(self) -> kern_front.SchedulerMetrics:
        return kern_front.SchedulerMetrics(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.queued),
        )


class TypesTest(unittest.TestCase):
    def test_sampling_params_and_greedy(self) -> None:
        greedy = kern_front.SamplingParams()
        self.assertTrue(greedy.is_greedy)
        self.assertEqual(greedy.top_k, -1)
        self.assertIsNone(greedy.seed)

        sampled = kern_front.SamplingParams(temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, seed=42)
        self.assertFalse(sampled.is_greedy)
        self.assertEqual(sampled.top_k, 40)
        self.assertEqual(sampled.seed, 42)

        top1 = kern_front.SamplingParams(temperature=0.8, top_k=1)
        self.assertTrue(top1.is_greedy)

    def test_stop_policy_classification(self) -> None:
        default_policy = kern_front.StopPolicy("model_default", None, [7, 3, 7])
        self.assertEqual(default_policy.eos_mode, "model_default")
        self.assertIsNone(default_policy.eos_token_id)
        self.assertEqual(default_policy.token_ids, [3, 7])
        self.assertEqual(default_policy.classify(99, {99}), kern_front.StopCause.eos(99))
        self.assertEqual(default_policy.classify(99, lambda t: t == 99), kern_front.StopCause.eos(99))
        self.assertEqual(default_policy.classify(3, {99}), kern_front.StopCause.token(3))
        self.assertIsNone(default_policy.classify(5, {99}))

        token_policy = kern_front.StopPolicy("token", 1, [1, 2])
        self.assertEqual(token_policy.eos_token_id, 1)
        self.assertEqual(token_policy.classify(1), kern_front.StopCause.eos(1))
        self.assertEqual(token_policy.classify(2), kern_front.StopCause.token(2))

        with self.assertRaises(ValueError):
            kern_front.StopPolicy("token", None, [])
        with self.assertRaises(ValueError):
            kern_front.StopPolicy("ignore", 1, [])

    def test_finish_and_reject_reasons(self) -> None:
        self.assertEqual(kern_front.FinishReason.length().kind, "length")
        self.assertIsNone(kern_front.FinishReason.length().cause)
        stop = kern_front.FinishReason.stop_eos(2)
        self.assertEqual(stop.kind, "stop")
        self.assertEqual(stop.cause, kern_front.StopCause.eos(2))

        rej = kern_front.RejectReason.unsupported("custom-mode")
        self.assertIn("custom-mode", str(rej))

    def test_metrics_and_capacity(self) -> None:
        cap = kern_front.KvCapacity(total_blocks=10, block_size=16)
        self.assertEqual(cap.total_tokens(), 160)
        self.assertEqual(cap.blocks_for(17), 2)
        with self.assertRaises(ValueError):
            kern_front.KvCapacity(total_blocks=10, block_size=0)

        spec = kern_front.SpecDecodeCounters(num_spec_tokens=3)
        spec.observe_draft(2, 2)
        spec.observe_draft(3, 1)
        self.assertEqual(spec.num_drafts, 2)
        self.assertEqual(spec.num_accepted_tokens, 3)
        self.assertEqual(spec.num_accepted_tokens_per_pos, [2, 1, 0])

        prefix = kern_front.PrefixCacheCounters(queries=100, hits=64)
        metrics = kern_front.SchedulerMetrics(
            kv_used_blocks=3,
            kv_total_blocks=10,
            num_running_reqs=1,
            num_waiting_reqs=2,
            spec_decode=spec,
            prefix_cache=prefix,
        )
        self.assertEqual(metrics.kv_used_blocks, 3)
        self.assertEqual(metrics.prefix_cache.hits, 64)
        self.assertEqual(metrics.spec_decode.num_drafts, 2)


class ServeIntegrationTest(unittest.TestCase):
    def test_echo_server_end_to_end(self) -> None:
        port = _free_port()
        shutdown = kern_front.ShutdownToken()
        created: list[_EchoScheduler] = []
        thread_ids: list[int] = []
        server_errors: list[BaseException] = []
        main_tid = threading.get_ident()

        def factory() -> _EchoScheduler:
            sched = _EchoScheduler(
                record_threads=thread_ids,
                engine_info=kern_front.EngineInfo(
                    kv_capacity=kern_front.KvCapacity(total_blocks=64, block_size=16),
                    servable_len=1024,
                ),
            )
            created.append(sched)
            return sched

        def run_server() -> None:
            try:
                kern_front.serve(
                    factory,
                    model=FIXTURE_MODEL_DIR,
                    served_model_names=["echo"],
                    host="127.0.0.1",
                    port=port,
                    capabilities=kern_front.Capabilities(logprobs=False, sampling=False),
                    history=kern_front.History.UNMEASURED,
                    shutdown=shutdown,
                    handle_ctrl_c=False,
                    name="test-echo",
                )
            except BaseException as exc:  # pragma: no cover - surfaced below
                server_errors.append(exc)

        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()
        try:
            _wait_ready(port)

            # Plain completion
            status, body = _post_json(
                port,
                "/v1/completions",
                {"model": "echo", "prompt": "hello, infront", "max_tokens": 64},
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["choices"][0]["text"], "hello, infront")

            # Plain chat completion
            messages = [
                {"role": "user", "content": "hello, "},
                {"role": "assistant", "content": "in"},
                {"role": "user", "content": "front"},
            ]
            status, body = _post_json(
                port,
                "/v1/chat/completions",
                {"model": "echo", "max_tokens": 64, "messages": messages},
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["choices"][0]["message"]["content"], "hello, infront")
            self.assertEqual(body["choices"][0]["finish_reason"], "stop")

            # Streamed chat completion
            chunks = _post_sse(
                port,
                "/v1/chat/completions",
                {"model": "echo", "max_tokens": 64, "messages": messages, "stream": True},
            )
            choices = [choice for chunk in chunks for choice in chunk["choices"]]
            content = "".join(choice["delta"].get("content") or "" for choice in choices)
            self.assertEqual(content, "hello, infront")
            self.assertEqual(choices[-1]["finish_reason"], "stop")

            # min_tokens overrides EOS
            status, body = _post_json(
                port,
                "/v1/completions",
                {"model": "echo", "prompt": "hello, infront", "max_tokens": 64, "min_tokens": 32},
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["choices"][0]["text"], "hello, infront")
            self.assertEqual(body["choices"][0]["finish_reason"], "length")

            # Capability and unservable parameter refusals
            status, _ = _post_json(
                port,
                "/v1/completions",
                {"model": "echo", "prompt": "hi", "temperature": 0.7},
            )
            self.assertEqual(status, 400)
            status, _ = _post_json(
                port,
                "/v1/completions",
                {"model": "echo", "prompt": "hi", "frequency_penalty": 0.5},
            )
            self.assertEqual(status, 400)
        finally:
            shutdown.cancel()
            thread.join(timeout=15.0)

        self.assertFalse(thread.is_alive(), "server thread did not shut down cleanly")
        self.assertEqual(server_errors, [])
        self.assertEqual(len(created), 1)

        # Factory and step ran on the exact same dedicated OS thread.
        sched = created[0]
        self.assertEqual(len(thread_ids), 2)
        self.assertEqual(thread_ids[0], thread_ids[1])
        self.assertNotEqual(thread_ids[0], main_tid)
        self.assertEqual(sched.step_tids, {sched.init_tid})

        # Stale RequestLedger raises RuntimeError outside step().
        self.assertIsNotNone(sched.saved_ledger)
        with self.assertRaises(RuntimeError):
            sched.saved_ledger.is_active(0)  # type: ignore[union-attr]

    def test_factory_exception_propagates(self) -> None:
        port = _free_port()

        def broken_factory() -> _EchoScheduler:
            raise ValueError("weight file missing")

        with self.assertRaisesRegex(ValueError, "weight file missing"):
            kern_front.serve(
                broken_factory,
                model=FIXTURE_MODEL_DIR,
                served_model_names=["echo"],
                host="127.0.0.1",
                port=port,
                handle_ctrl_c=False,
            )

    def test_multiple_schedulers_dp(self) -> None:
        port = _free_port()
        shutdown = kern_front.ShutdownToken()
        server_errors: list[BaseException] = []

        def run_server() -> None:
            try:
                kern_front.serve(
                    [_EchoScheduler, _EchoScheduler],
                    model=FIXTURE_MODEL_DIR,
                    served_model_names=["echo"],
                    host="127.0.0.1",
                    port=port,
                    capabilities=kern_front.Capabilities(logprobs=False, sampling=False),
                    shutdown=shutdown,
                    handle_ctrl_c=False,
                )
            except BaseException as exc:  # pragma: no cover - surfaced below
                server_errors.append(exc)

        thread = threading.Thread(target=run_server, daemon=True)
        thread.start()
        try:
            _wait_ready(port)
            for prompt in ["first", "second", "third", "fourth"]:
                status, body = _post_json(
                    port,
                    "/v1/completions",
                    {"model": "echo", "prompt": prompt, "max_tokens": 32},
                )
                self.assertEqual(status, 200)
                self.assertEqual(body["choices"][0]["text"], prompt)
        finally:
            shutdown.cancel()
            thread.join(timeout=15.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(server_errors, [])


if __name__ == "__main__":
    unittest.main()
