#!/usr/bin/env python3
"""Show prefill and decode speed under every answer, in any chat front end.

A small pass-through in front of the server: the front end (Open WebUI, Unsloth, any
OpenAI client) talks to this port instead of the server's, and each streamed chat
answer ends with one line such as

    ⚡ prefill 8,185 tok in 3.4 s (2,407 tok/s) · decode 512 tok at 84.1 tok/s

    scripts/speed_proxy.py                       # listens on 0.0.0.0:8081, server on :8080
    scripts/speed_proxy.py --port 9001 --upstream http://127.0.0.1:8080 --bind 127.0.0.1

Then give the front end  http://<this machine>:8081/v1  (same API key as the server, if
any: headers pass through). Everything else (/v1/models, /health, /metrics, a browser's
CORS preflight) is forwarded unchanged, so nothing else needs to know about it.

What the numbers are:
  prefill  the prompt tokens the server had to compute (prompt minus the ones its prefix
           cache already held, shown as "cached"), over the time to the first token. A
           follow-up turn of a chat is mostly cached, so its rate says little: judge
           prefill on a first message or a new document.
  decode   the answer's tokens (reasoning included) over the time from the first token
           to the last. Short answers are noisy.
Both are measured here, at the proxy, so they include the request's time in the
server's queue when it is busy.

The line is added to streamed chat answers only (titles and other background requests
of a front end are not streamed, and answers that call tools are left alone), and it is
removed from the history a front end sends back, so the model never sees it and the
prefix cache still hits. Standard library only.

Thinking: the server takes one signal, `reasoning_effort` (none, minimal, low, medium,
high, xhigh, max at the top of a request; a number in 0-0.99 only inside
`chat_template_kwargs`), and silently ignores every other spelling. Chat requests that
name no `reasoning_effort` get one from what the client did send:

    reasoning: {"effort": "high"} / {"enabled": false}     (OpenRouter style: Hermes Agent)
    thinking: {"type": "disabled"} / false                 (Anthropic / DeepSeek style)
    think: false / "low"                                   (Ollama style)
    enable_thinking: false                                 (top level or chat_template_kwargs)
    reasoning_effort: 0.5                                  (a number at the top level)

Off becomes "none" (this model still reasons a little at 0: it has no switch), on
without an effort leaves the server's default, and token budgets (`budget_tokens`,
`max_tokens`) are dropped: the model takes an effort, not a budget. The first time each
shape of signal arrives, one line on stdout names it and what it became. That is
Inkling's server; Qwen4's takes xhigh, high, low and none, maps the other words to those
(stacks/qwen4/serve.sh) and refuses a number.

Privacy: the only connection this proxy opens is to --upstream, which must be this
machine or a private address (--remote-upstream to allow another). It writes nothing to
disk, and its stdout lines carry the thinking fields' own values (words, booleans,
numbers), never a prompt, an answer or a header.
"""

import argparse
import http.client
import ipaddress
import json
import re
import select
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARK = "\n\n---\n⚡ "
STRIP = re.compile(re.escape(MARK) + r"[^\n]*\s*$")
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host",
       "proxy-connection", "upgrade", "te", "trailer"}


def strip_stats(body):
    """Our line out of the assistant turns a front end sends back."""
    for message in body.get("messages") or []:
        if message.get("role") == "assistant" and isinstance(message.get("content"), str):
            message["content"] = STRIP.sub("", message["content"])


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
FOREIGN = ("reasoning", "thinking", "think", "enable_thinking")  # not server fields
WORDS = ("enabled", "disabled", "adaptive", "auto", "on", "off", "true", "false", "default")
SHOWN = ("effort", "enabled", "type", "exclude", "budget_tokens", "max_tokens")


def _effort(value):
    """A client's effort as the server takes it: a word, a number in 0-0.99, or None."""
    if isinstance(value, str):
        word = value.strip().lower()
        if word in EFFORTS:
            return word
        try:
            value = float(word)
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return None
    return min(max(float(value), 0.0), 0.99)


def _switch(value):
    """An on/off signal: "none" for off, an effort if it names one, else None."""
    if value is False:
        return "none"
    if isinstance(value, str) and value.strip().lower() in ("disabled", "off", "false"):
        return "none"
    return _effort(value)


def _foreign_effort(name, value):
    if isinstance(value, dict):
        if value.get("enabled") is False or _switch(value.get("type")) == "none":
            return "none"
        return _effort(value.get("effort"))
    return _switch(value) if name != "reasoning" else _effort(value)


def _shown(value):
    """A thinking field for the log: its own flags and numbers, nothing free-form."""
    if isinstance(value, dict):
        return {k: _shown(value[k]) for k in SHOWN if k in value and not isinstance(value[k], dict)}
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        word = value.strip().lower()
        known = word in EFFORTS or word in WORDS or _effort(word) is not None
        return word if known else "<text>"
    return f"<{type(value).__name__}>"


def thinking_effort(body):
    """Other clients' thinking signals into the server's `reasoning_effort`, in place.
    Returns (what the client sent, what the server gets) for the log."""
    kwargs = body.get("chat_template_kwargs")
    kwargs = kwargs if isinstance(kwargs, dict) else {}
    sent = {k: _shown(body[k]) for k in ("reasoning_effort", *FOREIGN) if k in body}
    sent.update({f"chat_template_kwargs.{k}": _shown(kwargs[k])
                 for k in ("reasoning_effort", "enable_thinking") if k in kwargs})
    effort = None
    if body.get("reasoning_effort") is not None:
        effort = _effort(body["reasoning_effort"])
        if effort is None:  # not a value we know: the server answers it
            return sent, "unchanged"
        del body["reasoning_effort"]
    elif kwargs.get("reasoning_effort") is None:
        for name in FOREIGN:
            if effort is None and name in body:
                effort = _foreign_effort(name, body[name])
        if effort is None and kwargs.get("enable_thinking") is False:
            effort = "none"
    for name in FOREIGN:
        body.pop(name, None)
    if isinstance(effort, str):
        body["reasoning_effort"] = effort
    elif effort is not None:
        body["chat_template_kwargs"] = {**kwargs, "reasoning_effort": effort}
    if effort is None:
        own = kwargs.get("reasoning_effort")
        return sent, "the server's default" if own is None else f"reasoning_effort {_shown(own)}"
    return sent, f"reasoning_effort {effort}"


def stats_line(usage, started, first, now):
    prompt = usage.get("prompt_tokens") or 0
    done = usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    wait = max(first - started, 1e-6)
    if cached is None:  # the server does not report its prefix-cache hits
        prefill = f"prompt {prompt:,} tok, first token after {wait:.1f} s"
    else:
        fresh = max(prompt - cached, 0)
        prefill = f"prefill {fresh:,} tok in {wait:.1f} s ({fresh / wait:,.0f} tok/s)"
        if cached:
            prefill += f", {cached:,} cached"
    span = now - first
    decode = f"decode {done:,} tok"
    if done > 1 and span > 0:
        decode += f" at {done / span:.1f} tok/s"
    return f"{prefill} · {decode}"


PRODUCED = ("content", "reasoning_content", "reasoning", "tool_calls")


def with_stats(event, choice, note):
    """The chunk that ends an answer, as the chunks to send in its place: what it still
    carries of the answer (the server may put the last tokens in the same chunk as the
    finish reason), then our line, then the end."""
    bare = {k: v for k, v in event.items() if k != "usage"}
    index = choice.get("index", 0)
    delta = choice.get("delta") or {}
    out = []
    if len(event.get("choices") or []) == 1 and any(delta.get(k) for k in PRODUCED):
        out.append({**bare, "choices": [{**choice, "finish_reason": None}]})
        role = {"role": delta["role"]} if "role" in delta else {}
        event = {**event, "choices": [{**choice, "delta": role}]}
    out.append({**bare, "choices": [{"index": index, "delta": {"content": MARK + note},
                                    "finish_reason": None}]})
    return [*out, event]


def close_when_gone(client, upstream, done):
    """Close `upstream` if the client hangs up first (as scripts/model_switch.py): the
    server drops a request when its own connection closes, and the first bytes it sends
    come only after it read the whole prompt, for nobody."""
    try:
        while not done.is_set():
            if select.select([client], [], [], 0.5)[0]:
                try:
                    gone = client.recv(1, socket.MSG_PEEK) == b""
                except ConnectionError:  # a reset: it closed with our headers unread
                    gone = True
                if gone and not done.is_set():
                    upstream.shutdown(socket.SHUT_RDWR)
                return  # gone, or it sent more: nothing to watch for either way
    except (OSError, ValueError):
        pass  # the request ended meanwhile and its sockets closed


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # a response ends when the connection closes
    upstream = None
    seen = set()  # shapes of thinking signal already logged

    def log_message(self, *args):
        pass

    def _forward(self, method):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        chat = method == "POST" and self.path.split("?")[0].endswith("/chat/completions")
        annotate = False
        if chat and body:
            try:
                request = json.loads(body)
                strip_stats(request)
                note = "thinking: client sent {} -> {}".format(*thinking_effort(request))
                if note not in self.seen and len(self.seen) < 64:
                    self.seen.add(note)
                    print(f"speed proxy: {note}", flush=True)
                if request.get("stream"):
                    annotate = True
                    options = request.setdefault("stream_options", {})
                    options["include_usage"] = options["continuous_usage_stats"] = True
                body = json.dumps(request).encode()
            except (ValueError, AttributeError, TypeError):
                annotate = False
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        started = time.monotonic()
        conn = http.client.HTTPConnection(self.upstream.hostname, self.upstream.port or 80,
                                          timeout=3600)
        done = threading.Event()
        try:
            conn.connect()
            threading.Thread(target=close_when_gone, args=(self.connection, conn.sock, done),
                             daemon=True).start()
            conn.request(method, self.path, body=body, headers=headers)
            response = conn.getresponse()
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() not in HOP:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            if annotate and response.status == 200:
                self._stream(response, started)
            else:
                while chunk := response.read(65536):
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, http.client.IncompleteRead):
            pass  # the client went away (and close_when_gone cut the answer short)
        except OSError as error:
            try:
                self.send_error(502, f"server unreachable: {error}")
            except OSError:
                pass
        finally:
            done.set()
            conn.close()

    def _stream(self, response, started):
        """Server-sent events, one line at a time; our line goes in just before the
        chunk that ends the answer."""
        first, usage = None, {}
        while line := response.readline():
            text = line.strip()
            if text.startswith(b"data: ") and text != b"data: [DONE]":
                try:
                    event = json.loads(text[6:])
                except ValueError:
                    event = {}
                if event.get("usage"):
                    details = usage.get("prompt_tokens_details")
                    usage = dict(event["usage"])
                    if details and not usage.get("prompt_tokens_details"):
                        usage["prompt_tokens_details"] = details  # sent once, at the start
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    produced = any(delta.get(k) for k in PRODUCED)
                    if first is None and produced:
                        first = time.monotonic()
                    if choice.get("finish_reason") in ("stop", "length") and first and usage:
                        note = stats_line(usage, started, first, time.monotonic())
                        *before, last = with_stats(event, choice, note)
                        for extra in before:
                            self.wfile.write(b"data: " + json.dumps(extra).encode() + b"\n\n")
                        if len(before) > 1:  # the end went out without its tokens
                            line = b"data: " + json.dumps(last).encode() + b"\n"
            self.wfile.write(line)
            self.wfile.flush()

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")

    def do_DELETE(self):
        self._forward("DELETE")

    def do_OPTIONS(self):
        self._forward("OPTIONS")


def is_local(host):
    """This machine or a private address: where prompts may go without being asked."""
    if host in (None, "localhost"):
        return host is not None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not address.is_global  # loopback, private, or a VPN's shared range (100.64/10)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", default="http://127.0.0.1:8080", help="the vLLM server")
    ap.add_argument("--bind", default="0.0.0.0", help="127.0.0.1 = this machine only")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--remote-upstream", action="store_true",
                    help="allow an upstream that is not this machine or a private address")
    args = ap.parse_args()
    Proxy.upstream = urllib.parse.urlsplit(args.upstream)
    if Proxy.upstream.scheme != "http" or not (
            args.remote_upstream or is_local(Proxy.upstream.hostname)):
        ap.error(f"--upstream {args.upstream}: prompts would leave this machine's network "
                 "(or not over http, the only scheme forwarded); --remote-upstream to allow")
    print(f"speed proxy: {args.bind}:{args.port} -> {args.upstream}", flush=True)
    ThreadingHTTPServer((args.bind, args.port), Proxy).serve_forever()


if __name__ == "__main__":
    main()
