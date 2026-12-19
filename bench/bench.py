# /// script
# requires-python = ">=3.12"
# dependencies = ["aiohttp==3.14.5"]
# ///
"""Replay complete coding sessions against an OpenAI chat endpoint."""

import argparse
import asyncio
import json
import lzma
import sys
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import aiohttp

DATA = Path(__file__).parent / "data/sessions.jsonl.xz"


def load(args):
    sessions = []
    with lzma.open(DATA) as f:
        for line in f:
            body = json.loads(line)
            index = body.pop("session")
            if index == args.sessions:
                break
            if index == len(sessions):
                sessions.append([])
            delay = body.pop("delay")
            body.update(
                model=args.model,
                max_tokens=args.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
            sessions[index].append((delay, payload))
    if len(sessions) < args.sessions:
        raise ValueError(f"Only {len(sessions)} sessions available")
    return sessions


async def request(client, payload, epoch):
    offsets = []
    usage = finish = None
    start = perf_counter_ns()
    async with client.post("/v1/chat/completions", data=payload) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            received = perf_counter_ns()
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice["delta"]
                if any(
                    delta.get(k)
                    for k in ("content", "reasoning", "reasoning_content", "tool_calls")
                ):
                    offsets.append((received - start) // 1000 / 1000)
        else:
            raise RuntimeError("Missing [DONE]")
    if not offsets or not usage or finish not in ("stop", "length", "tool_calls"):
        raise RuntimeError(f"Incomplete stream: {finish=}, {usage=}")
    tokens = usage["completion_tokens"]
    if tokens < 1 or usage["prompt_tokens"] < 1:
        raise RuntimeError(f"Invalid token usage: {usage}")
    return {
        "start_s": (start - epoch) / 1e9,
        "end_s": (received - epoch) / 1e9,
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": tokens,
        "finish_reason": finish,
        "ttft_ms": offsets[0],
        "tpot_ms": (offsets[-1] - offsets[0]) / (tokens - 1) if tokens > 1 else None,
        "e2e_s": (received - start) / 1e9,
        "chunk_offsets_ms": offsets,
    }


def summary(rows, wall):
    print(f"\n{'':12} {'Mean':>10} {'P50':>10} {'P95':>10} {'P99':>10}")
    for field, label in [("ttft_ms", "TTFT (ms)"), ("tpot_ms", "TPOT (ms)"), ("e2e_s", "E2E (s)")]:
        values = sorted(r[field] for r in rows if r[field] is not None)
        if not values:
            print(f"{label:12} {'n/a':>10}")
            continue
        stats = [mean(values)] + [values[ceil(p * len(values)) - 1] for p in (0.5, 0.95, 0.99)]
        print(f"{label:12}", *(f"{v:10.3f}" for v in stats))
    print(f"\nInput tokens  {sum(r['input_tokens'] for r in rows):,}")
    print(f"Output tokens {sum(r['output_tokens'] for r in rows):,}")
    print(f"Single chunk  {sum(r['chunks'] == 1 for r in rows):,}")
    print(f"Capped        {sum(r['finish_reason'] == 'length' for r in rows):,}")
    print(f"Wall time     {wall:.2f}s")


async def replay(args):
    sessions = load(args)
    pending = enumerate(sessions)
    total = sum(map(len, sessions))
    rows = []
    path = args.out / "requests.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"{args.model}  clients={args.clients}  sessions={len(sessions)}  "
        f"delay={'off' if args.no_delay else 'recorded'}  max_tokens={args.max_tokens}",
        flush=True,
    )

    async def worker():
        for index, turns in pending:
            for turn, (delay, payload) in enumerate(turns):
                if delay and not args.no_delay:
                    await asyncio.sleep(delay)
                try:
                    row = await request(client, payload, epoch)
                except Exception as error:
                    error.add_note(f"Session {index}, turn {turn}")
                    raise
                record = dict(
                    model=args.model,
                    clients=args.clients,
                    no_delay=args.no_delay,
                    max_tokens=args.max_tokens,
                    session=index,
                    turn=turn,
                    **row,
                )
                print(json.dumps(record, separators=(",", ":")), file=log, flush=True)
                row["chunks"] = len(row.pop("chunk_offsets_ms"))
                rows.append(row)
                if sys.stdout.isatty():
                    print(f"\rRequests {len(rows)}/{total}", end="", flush=True)

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=300)
    async with aiohttp.ClientSession(
        args.url, headers={"Content-Type": "application/json"}, timeout=timeout
    ) as client:
        with path.open("x") as log:
            epoch = perf_counter_ns()
            await asyncio.gather(*(worker() for _ in range(args.clients)))
            wall = (perf_counter_ns() - epoch) / 1e9
    print(("\r" if sys.stdout.isatty() else "") + f"Requests {len(rows)}/{total}")
    summary(rows, wall)
    print(f"Saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--clients", type=int, default=1)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--no-delay", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--out", type=Path, default=Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    args = parser.parse_args()
    if not 1 <= args.clients <= args.sessions or args.max_tokens < 1:
        parser.error("require 1 <= clients <= sessions and max-tokens >= 1")
    asyncio.run(replay(args))
