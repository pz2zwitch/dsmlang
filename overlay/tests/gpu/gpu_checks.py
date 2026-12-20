"""Request-level checks against a running dsmlang server (Qwen4 BF16 / FP8).

    python -I gpu_checks.py --base http://127.0.0.1:30000 --run fp8 --out checks.json

Run by run_gpu_validation.sh with the venv's python (needs requests and
Pillow, both dependencies of dsmlang). Every request is greedy (temperature
0) so a rerun gives the same text. Each check records what came back, so a
failure that is the model's wording rather than the engine can be told apart
when reading checks.json.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageDraw, ImageFont

TIMEOUT = 600
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.model = requests.get(f"{self.base}/v1/models", timeout=60).json()["data"][0]["id"]

    def chat(self, messages, **kw):
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": 512, **kw}
        r = requests.post(f"{self.base}/v1/chat/completions", json=body, timeout=TIMEOUT)
        return r

    def chat_ok(self, messages, **kw) -> dict:
        r = self.chat(messages, **kw)
        if r.status_code != 200:
            raise AssertionError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def stream(self, messages, **kw):
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": 512, "stream": True,
                "stream_options": {"include_usage": True}, **kw}
        with requests.post(f"{self.base}/v1/chat/completions", json=body,
                           timeout=TIMEOUT, stream=True) as r:
            if r.status_code != 200:
                raise AssertionError(f"HTTP {r.status_code}: {r.text[:300]}")
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                yield json.loads(data)


def msg(resp: dict) -> dict:
    return resp["choices"][0]["message"]


def reasoning_of(m: dict) -> str:
    return m.get("reasoning_content") or m.get("reasoning") or ""


def png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def shape_image(color: str, shape: str = "circle", size: int = 512) -> Image.Image:
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    box = (size // 4, size // 4, 3 * size // 4, 3 * size // 4)
    (d.ellipse if shape == "circle" else d.rectangle)(box, fill=color)
    return img


def text_image(text: str) -> Image.Image:
    img = Image.new("RGB", (900, 360), "white")
    d = ImageDraw.Draw(img)
    d.text((60, 80), text, fill="black", font=ImageFont.load_default(size=180))
    return img


def image_part(img: Image.Image) -> dict:
    return {"type": "image_url", "image_url": {"url": png_data_url(img)}}


def user(text: str, *images: Image.Image) -> dict:
    if not images:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [*map(image_part, images), {"type": "text", "text": text}]}


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


def has(text: str, *words: str) -> bool:
    low = text.lower()
    return all(w.lower() in low for w in words)


# ── checks ────────────────────────────────────────────────────────────────
def c_text(c: Client):
    m = msg(c.chat_ok([user("What is 17 * 23? Reply with the number only.")], **NO_THINK))
    assert "391" in m["content"], m["content"]
    assert not reasoning_of(m), f"reasoning with thinking off: {reasoning_of(m)[:100]}"
    return m["content"]


def c_reasoning(c: Client):
    m = msg(c.chat_ok([user("What is 17 * 23? Give the final number.")],
                      reasoning_effort="low", max_tokens=4096))
    r = reasoning_of(m)
    assert r, "no reasoning_content with reasoning_effort=low"
    assert "391" in (m["content"] or ""), m["content"]
    return f"reasoning {len(r)} chars; answer {m['content'][-80:]!r}"


def c_reasoning_none(c: Client):
    m = msg(c.chat_ok([user("What is 17 * 23? Reply with the number only.")],
                      reasoning_effort="none"))
    assert not reasoning_of(m), reasoning_of(m)[:100]
    assert "391" in m["content"], m["content"]
    return m["content"]


def c_reasoning_invalid(c: Client):
    r = c.chat([user("hi")], reasoning_effort="bogus")
    assert r.status_code == 400, f"HTTP {r.status_code}: {r.text[:200]}"
    return r.text[:120]


def c_stream_reasoning(c: Client):
    reasoning, content, usage = [], [], None
    for ch in c.stream([user("What is 17 * 23? Give the final number.")],
                       reasoning_effort="low", max_tokens=4096):
        usage = ch.get("usage") or usage
        for choice in ch.get("choices", []):
            d = choice.get("delta", {})
            reasoning.append(d.get("reasoning_content") or "")
            content.append(d.get("content") or "")
    r, t = "".join(reasoning), "".join(content)
    assert r, "no streamed reasoning_content"
    assert "391" in t, t[-200:]
    assert usage and usage.get("completion_tokens"), f"usage {usage}"
    return f"reasoning {len(r)} chars; content {t[-60:]!r}; usage {usage}"


def c_image_color(c: Client):
    m = msg(c.chat_ok([user("What color is the shape? Answer with one word.",
                             shape_image("red"))], **NO_THINK))
    assert has(m["content"], "red"), m["content"]
    return m["content"]


def c_image_text(c: Client):
    m = msg(c.chat_ok([user("What number is written in the image? Reply with the digits only.",
                             text_image("4821"))], **NO_THINK))
    assert "4821" in m["content"].replace(" ", ""), m["content"]
    return m["content"]


def c_two_images(c: Client):
    m = msg(c.chat_ok([user("Name the color of the shape in each image, in order, "
                             "as two words separated by a comma.",
                             shape_image("red"), shape_image("blue", "square"))], **NO_THINK))
    t = m["content"].lower()
    assert "red" in t and "blue" in t and t.index("red") < t.index("blue"), m["content"]
    return m["content"]


def c_large_image(c: Client):
    m = msg(c.chat_ok([user("What color is the shape? Answer with one word.",
                             shape_image("green", size=2560))], **NO_THINK))
    assert has(m["content"], "green"), m["content"]
    return m["content"]


def c_image_multiturn(c: Client):
    first = user("What color is the shape? Answer with one word.", shape_image("red"))
    a1 = msg(c.chat_ok([first], **NO_THINK))["content"]
    m = msg(c.chat_ok([first, {"role": "assistant", "content": a1},
                       user("And what shape is it? Answer with one word.")], **NO_THINK))
    assert has(m["content"], "circle") or has(m["content"], "round"), m["content"]
    return f"{a1!r} -> {m['content']!r}"


def c_image_thinking(c: Client):
    m = msg(c.chat_ok([user("What number is written in the image?", text_image("4821"))],
                      reasoning_effort="low", max_tokens=4096))
    assert reasoning_of(m), "no reasoning"
    assert "4821" in (m["content"] or "").replace(" ", "").replace(",", ""), m["content"]
    return m["content"][-80:]


def _tool_call(m: dict):
    calls = m.get("tool_calls") or []
    assert calls, f"no tool_calls; content {m.get('content')!r}"
    fn = calls[0]["function"]
    assert fn["name"] == "get_weather", fn
    args = json.loads(fn["arguments"])
    assert "paris" in str(args.get("city", "")).lower(), args
    return calls[0], args


def c_tool_call(c: Client):
    q = [user("What's the weather in Paris right now? Use the tool.")]
    resp = c.chat_ok(q, tools=[WEATHER_TOOL], **NO_THINK)
    call, args = _tool_call(msg(resp))
    assert resp["choices"][0]["finish_reason"] == "tool_calls", resp["choices"][0]["finish_reason"]
    follow = q + [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"],
         "content": json.dumps({"temp_c": 18, "condition": "sunny"})},
    ]
    m = msg(c.chat_ok(follow, tools=[WEATHER_TOOL], **NO_THINK))
    assert "18" in (m["content"] or ""), m["content"]
    return f"args {args}; answer {m['content'][:100]!r}"


def c_tool_call_thinking(c: Client):
    resp = c.chat_ok([user("What's the weather in Paris right now? Use the tool.")],
                     tools=[WEATHER_TOOL], reasoning_effort="low", max_tokens=4096)
    _, args = _tool_call(msg(resp))
    assert reasoning_of(msg(resp)), "no reasoning"
    return f"args {args}"


def c_tool_call_stream(c: Client):
    name, arg_parts, finish = None, [], None
    for ch in c.stream([user("What's the weather in Paris right now? Use the tool.")],
                       tools=[WEATHER_TOOL], **NO_THINK):
        for choice in ch.get("choices", []):
            finish = choice.get("finish_reason") or finish
            for tc in choice.get("delta", {}).get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name") or name
                arg_parts.append(fn.get("arguments") or "")
    assert name == "get_weather", name
    args = json.loads("".join(arg_parts))
    assert "paris" in str(args.get("city", "")).lower(), args
    assert finish == "tool_calls", finish
    return f"args {args}"


def c_no_tool_needed(c: Client):
    m = msg(c.chat_ok([user("Say hello in French, one word.")], tools=[WEATHER_TOOL], **NO_THINK))
    assert not m.get("tool_calls"), m["tool_calls"]
    assert has(m["content"], "bonjour") or has(m["content"], "salut"), m["content"]
    return m["content"]


def c_prefix_cache(c: Client):
    filler = " ".join(f"Item {i}: the value is {i * 7 % 101}." for i in range(1500))
    q = [user(filler + "\n\nWhat is the value of item 1234? Reply with the number only.")]
    want = str(1234 * 7 % 101)
    r1 = c.chat_ok(q, **NO_THINK)
    r2 = c.chat_ok(q, **NO_THINK)
    t1, t2 = msg(r1)["content"], msg(r2)["content"]
    assert t1 == t2, f"{t1!r} != {t2!r}"
    cached = (r2.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    assert want in t1, f"want {want}: {t1!r}"
    return f"prompt {r1['usage']['prompt_tokens']} tokens; cached on repeat: {cached}; {t1!r}"


def c_concurrency(c: Client):
    jobs = []
    for i in range(24):
        if i % 3 == 0:
            jobs.append(([user("What color is the shape? Answer with one word.",
                               shape_image(["red", "blue", "green"][i % 9 // 3]))],
                         ["red", "blue", "green"][i % 9 // 3]))
        else:
            jobs.append(([user(f"What is {i} + {i * 3}? Reply with the number only.")], str(4 * i)))

    def one(job):
        m, want = job
        return want, msg(c.chat_ok(m, **NO_THINK))["content"]

    with ThreadPoolExecutor(12) as ex:
        results = list(ex.map(one, jobs))
    bad = [(w, t) for w, t in results if w not in t.lower()]
    assert not bad, f"{len(bad)}/{len(results)} wrong: {bad[:3]}"
    return f"{len(results)} parallel requests ok"


def c_long_decode(c: Client):
    t0 = time.time()
    resp = c.chat_ok([user("Write a detailed 1500-word essay about the history of bridges.")],
                     max_tokens=2048, **NO_THINK)
    dt = time.time() - t0
    text = msg(resp)["content"]
    n = resp["usage"]["completion_tokens"]
    words = re.findall(r"\w+", text.lower())
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    distinct = len(set(grams)) / max(1, len(grams))
    assert n >= 800, f"only {n} tokens"
    assert distinct > 0.5, f"repetitive output (distinct 4-grams {distinct:.2f}): {text[-300:]!r}"
    return f"{n} tokens in {dt:.1f}s = {n / dt:.1f} tok/s; distinct 4-grams {distinct:.2f}"


def c_server_info(c: Client):
    info = requests.get(f"{c.base}/server_info", timeout=60).json()
    found = {}

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if "accept" in k or k in ("speculative_algorithm", "kv_cache_dtype",
                                          "quantization", "page_size", "tp_size",
                                          "max_total_num_tokens"):
                    found[path + k] = v
                walk(v, path + k + ".")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}{i}.")

    walk(info)
    return json.dumps(found, default=str)[:600]


CHECKS = [
    ("text", c_text),
    ("reasoning effort low", c_reasoning),
    ("reasoning effort none", c_reasoning_none),
    ("reasoning effort invalid -> 400", c_reasoning_invalid),
    ("stream with reasoning", c_stream_reasoning),
    ("image: color", c_image_color),
    ("image: read digits", c_image_text),
    ("image: two images in order", c_two_images),
    ("image: 2560px", c_large_image),
    ("image: multi-turn", c_image_multiturn),
    ("image + thinking", c_image_thinking),
    ("tool call + tool result", c_tool_call),
    ("tool call with thinking", c_tool_call_thinking),
    ("tool call streamed", c_tool_call_stream),
    ("tools offered, none needed", c_no_tool_needed),
    ("prefix cache repeat", c_prefix_cache),
    ("24 concurrent text+image", c_concurrency),
    ("long decode", c_long_decode),
    ("server info", c_server_info),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = Client(a.base)
    results = []
    for name, fn in CHECKS:
        t0 = time.time()
        try:
            detail, ok = str(fn(c)), True
        except Exception as e:  # noqa: BLE001 - every failure is recorded
            detail, ok = f"{type(e).__name__}: {e}", False
            if not isinstance(e, AssertionError):
                detail += " | " + traceback.format_exc(limit=2).replace("\n", " ")[-300:]
        dt = time.time() - t0
        results.append({"name": name, "ok": ok, "seconds": round(dt, 1), "detail": detail})
        print(f"[{a.run}] {'ok  ' if ok else 'FAIL'} {name} ({dt:.1f}s): {detail[:200]}", flush=True)
    # The server must still answer after everything above.
    alive = requests.get(f"{c.base}/health_generate", timeout=120).status_code == 200
    results.append({"name": "healthy at end", "ok": alive, "seconds": 0, "detail": str(alive)})
    with open(a.out, "w") as f:
        json.dump({"run": a.run, "model": c.model, "checks": results}, f, indent=2)
    failed = [r["name"] for r in results if not r["ok"]]
    print(f"[{a.run}] {len(results) - len(failed)}/{len(results)} passed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
