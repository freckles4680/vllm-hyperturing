#!/usr/bin/env python3
"""One endpoint for several models, one model on the GPU at a time.

vLLM serves one model per process and the card holds one model, so this sits in front:
it reads the "model" field of each request, and when that model is not the one running it
waits for the requests in flight to end, stops the running server, starts the asked one
and forwards the request once it answers /health. Open WebUI (or any OpenAI client) sees
every chat model in /v1/models and switches by picking one.

    scripts/model_switch.py                                 # scripts/models.toml, :8080
    scripts/model_switch.py --config my.toml --port 9000 --bind 127.0.0.1
    scripts/serve-switch.sh                                 # the usual way: with the speed proxy

The servers behind it listen on 127.0.0.1 only, without a key: the key (API_KEY) is
checked here. Everything every server prints goes, prefixed with its name, into one log
(--log, .local/model-switch.log by default) next to the switch events, so one file shows
a whole session.

To a client it answers as one vLLM server serving every listed model:
  GET  /v1/models         vLLM's model cards, one per name (aliases and presets too, as vLLM
                          lists each --served-model-name), with max_model_len. Nothing starts: each
                          card is the one the model's own server gave at its last boot here
                          (--cards, .local/model-cards.json); before a first boot, a card
                          with models.toml's max_model_len
  GET  /version           the vLLM version of the running model (else of the last one run)
  GET  /health            200, empty, while the switcher runs (whatever model is loaded)
  OPTIONS                 CORS preflight, as vLLM's defaults (any origin)
Errors have vLLM's shape ({"error": {"message", "type", "param", "code"}}, a wrong key
{"error": "Unauthorized"}). Unlike vLLM, the key guards every path but /health and
/version (vLLM: /v1 and /v2 only), the switch endpoints among them.

Endpoints of its own:
  GET  /switch/status     which model runs, which is starting, requests in flight
  POST /switch/load       {"model": "clef"}: switch now (to warm a model up ahead)
  POST /switch/unload     stop the running model, free the GPU
Requests without a model field (/metrics, /tokenize...) go to the running server.
Standard library only.
"""

import argparse
import collections
import http.client
import json
import os
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host",
       "proxy-connection", "upgrade", "te", "trailer", "authorization"}
# vLLM's error types by status (vllm/entrypoints/serve/exception_handling).
ERROR_TYPES = {400: "BadRequestError", 404: "NotFoundError", 500: "InternalServerError",
               502: "InternalServerError", 503: "ServiceUnavailableError"}


def model_permission(created):
    """vLLM's ModelPermission with its defaults (a new id each time, as vLLM)."""
    return {"id": f"modelperm-{uuid.uuid4().hex}", "object": "model_permission",
            "created": created, "allow_create_engine": False, "allow_sampling": True,
            "allow_logprobs": True, "allow_search_indices": False, "allow_view": True,
            "allow_fine_tuning": False, "organization": "*", "group": None,
            "is_blocking": False}


class Log:
    """One file for the switcher and every server it starts, also echoed to stdout."""

    def __init__(self, path):
        self.lock = threading.Lock()
        self.file = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.file = open(path, "a", buffering=1, encoding="utf-8", errors="replace")

    def __call__(self, source, text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{source}] {text.rstrip()}"
        with self.lock:
            print(line, flush=True)
            if self.file:
                self.file.write(line + "\n")


class Model:
    def __init__(self, name, spec, defaults):
        self.name = name
        self.command = spec["command"]
        self.port = int(spec["port"])
        self.health = spec.get("health", "/health")
        self.aliases = list(spec.get("aliases", []))
        # Names that pick this model with fields of the request set: "model" becomes the
        # model's own name, then each field is set (a table merges into the request's).
        self.presets = {k: dict(v) for k, v in spec.get("presets", {}).items()}
        self.listed = bool(spec.get("listed", True))
        # Paths this model answers. A chat sent to a decision model fails here, with a
        # message, instead of after a switch.
        self.paths = list(spec.get("paths", []))
        self.start_timeout = float(spec.get("start_timeout", defaults["start_timeout"]))
        self.env = {k: str(v) for k, v in spec.get("env", {}).items()}
        # Output lines (substrings) that mean the model is ready after /health answers:
        # Inkling's start.sh warms up in the background after /health, and a request sent
        # during that warm-up shares the decode slots with it (half the speed). If none is
        # printed within ready_timeout seconds of /health, requests go through anyway.
        ready = spec.get("ready_line", [])
        self.ready_lines = [ready] if isinstance(ready, str) else list(ready)
        self.ready_timeout = float(spec.get("ready_timeout", 600))
        self.description = spec.get("description", "")
        # The context /v1/models shows until the model has booted here once (its server's
        # own card replaces it then); None = unknown (null, as vLLM's type allows).
        length = spec.get("max_model_len")
        self.max_model_len = int(length) if length else None

    def accepts(self, path):
        return not self.paths or any(path.startswith(p) for p in self.paths)


class Switcher:
    def __init__(self, config, log, cards_path=None):
        defaults = {"start_timeout": 900, "stop_timeout": 60, "idle_unload": 0,
                    "group_timeout": 10}
        defaults.update(config.get("switch", {}))
        self.stop_timeout = float(defaults["stop_timeout"])
        self.group_timeout = float(defaults["group_timeout"])
        self.idle_unload = float(defaults["idle_unload"])
        self.models = {}
        self.names = {}
        for name, spec in config.get("models", {}).items():
            model = Model(name, spec, defaults)
            self.models[name] = model
            for key in [name, *model.aliases, *model.presets]:
                if key in self.names:
                    raise SystemExit(f"model name {key!r} is used twice in the config")
                self.names[key] = model
        if not self.models:
            raise SystemExit("the config has no [models.<name>] entry")
        self.log = log
        self.cond = threading.Condition()
        self.active = None       # Model whose server is up
        self.target = None       # Model being started (or None)
        self.inflight = 0
        self.process = None
        self.last_used = time.monotonic()
        self.last_error = ""
        self.tail = collections.deque(maxlen=40)
        # What each model's own server said about itself at its last boot here:
        # {name: {"card": <its /v1/models entry>, "version": <its /version>, "seen": time}}.
        self.cards_path = Path(cards_path) if cards_path else None
        self.cards_lock = threading.Lock()
        self.cards = {}
        if self.cards_path and self.cards_path.exists():
            try:
                saved = json.loads(self.cards_path.read_text())
                self.cards = {k: v for k, v in saved.items()
                              if k in self.models and isinstance(v, dict)}
            except (OSError, ValueError) as exc:
                log("switch", f"{self.cards_path}: not read ({exc}); cards come back "
                              "at each model's next boot")

    # --- what clients see -----------------------------------------------------------
    def model_list(self):
        """vLLM's /v1/models: a card per name a client may send, nothing started."""
        now = int(time.time())
        data = []
        for model in self.models.values():
            if not model.listed:
                continue
            with self.cards_lock:
                known = self.cards.get(model.name, {}).get("card") or {}
            for name in [model.name, *model.aliases, *model.presets]:
                # vLLM's ModelCard fields in its order, then the server's own values.
                card = {"id": name, "object": "model", "created": now, "owned_by": "vllm",
                        "root": None, "parent": None, "max_model_len": None,
                        "permission": []}
                card.update(known)
                card.update(id=name, created=now, permission=[model_permission(now)])
                if card["max_model_len"] is None:
                    card["max_model_len"] = model.max_model_len
                data.append(card)
        return {"object": "list", "data": data}

    def version(self):
        """The running model's vLLM version, else the one seen last; None if never seen."""
        with self.cond:
            active = self.active
        with self.cards_lock:
            entries = dict(self.cards)
        if active is not None and entries.get(active.name, {}).get("version"):
            return entries[active.name]["version"]
        seen = [e for e in entries.values() if e.get("version")]
        return max(seen, key=lambda e: e.get("seen", 0))["version"] if seen else None

    def _learn(self, model):
        """Keep the card and version the model's server gives, for when it is not loaded."""
        listing = http_json(model.port, "/v1/models")
        cards = [c for c in (listing or {}).get("data", []) if isinstance(c, dict)]
        card = next((c for c in cards if c.get("id") == model.name),
                    cards[0] if cards else None)
        if card is None:
            self.log("switch", f"{model.name}: no model card from its /v1/models")
            return
        version = (http_json(model.port, "/version") or {}).get("version")
        entry = {"card": {k: v for k, v in card.items() if k not in ("created", "permission")},
                 "version": version, "seen": time.time()}
        with self.cards_lock:
            changed = self.cards.get(model.name, {}).get("card") != entry["card"]
            self.cards[model.name] = entry
            if self.cards_path:
                try:
                    self.cards_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self.cards_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(self.cards, indent=1) + "\n")
                    os.replace(tmp, self.cards_path)
                except OSError as exc:
                    self.log("switch", f"{self.cards_path}: not written ({exc})")
        if changed:
            self.log("switch", f"{model.name}: max_model_len {card.get('max_model_len')}"
                               + (f", vLLM {version}" if version else ""))

    # --- requests -------------------------------------------------------------------
    def resolve(self, name):
        return self.names.get(name) if isinstance(name, str) else None

    def acquire(self, model):
        """Wait until `model` runs (switching to it if needed); count the request."""
        with self.cond:
            while True:
                if self.target is None and self.active is model:
                    self.inflight += 1
                    return
                if self.target is None:
                    self.target = model  # new requests for the old model now wait too
                    break
                self.cond.wait()
            while self.inflight:
                self.cond.wait()
            old = self.active
            self.active = None
        error = ""
        try:
            if old is not None:
                self._stop(old, f"switching to {model.name}")
            self._start(model)
        except Exception as exc:  # report it to every waiting request
            error = str(exc)
        with self.cond:
            self.target = None
            if error:
                self.last_error = error
            else:
                self.active = model
                self.inflight += 1
            self.cond.notify_all()
        if error:
            raise RuntimeError(error)

    def release(self):
        with self.cond:
            self.inflight -= 1
            self.last_used = time.monotonic()
            self.cond.notify_all()

    def unload(self, reason):
        with self.cond:
            while self.target is not None or self.inflight:
                self.cond.wait()
            old, self.active = self.active, None
            self.target = old  # hold new requests while it stops
        try:
            if old is not None:
                self._stop(old, reason)
        finally:
            with self.cond:
                self.target = None
                self.cond.notify_all()
        return old

    def status(self):
        with self.cond:
            return {"active": self.active.name if self.active else None,
                    "starting": self.target.name if self.target else None,
                    "inflight": self.inflight,
                    "idle_s": round(time.monotonic() - self.last_used, 1),
                    "last_error": self.last_error,
                    "models": {m.name: {"description": m.description, "port": m.port,
                                        "listed": m.listed, "aliases": m.aliases,
                                        "presets": m.presets, "paths": m.paths,
                                        **self._known(m)}
                               for m in self.models.values()}}

    def _known(self, model):
        with self.cards_lock:
            entry = self.cards.get(model.name, {})
        card = entry.get("card") or {}
        return {"max_model_len": card.get("max_model_len") or model.max_model_len,
                "version": entry.get("version")}

    # --- processes ------------------------------------------------------------------
    def _start(self, model):
        if port_open(model.port):
            raise RuntimeError(f"port {model.port} for {model.name} is already taken by "
                               "something this switcher did not start")
        self.log("switch", f"starting {model.name}: {model.command}")
        self.tail.clear()
        self.ready_seen = threading.Event()
        env = {**os.environ, **model.env}
        started = time.monotonic()
        self.process = subprocess.Popen(
            model.command, shell=True, cwd=REPO, env=env, start_new_session=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        threading.Thread(target=self._pump, args=(model, self.process, self.ready_seen),
                         daemon=True).start()
        deadline = started + model.start_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = "\n".join(self.tail)
                self.process = None
                raise RuntimeError(f"{model.name} exited while starting; its last lines:\n"
                                   f"{tail}")
            if http_ok(model.port, model.health):
                break
            time.sleep(1)
        else:
            self._stop(model, "start timed out")
            raise RuntimeError(f"{model.name} did not answer {model.health} within "
                               f"{model.start_timeout:.0f} s")
        if model.ready_lines:
            self.log("switch", f"{model.name} answers {model.health} after "
                               f"{time.monotonic() - started:.0f} s; waiting for its "
                               f"warm-up ({' / '.join(model.ready_lines)})")
            ready_deadline = time.monotonic() + model.ready_timeout
            while not self.ready_seen.wait(1):
                if self.process.poll() is not None:
                    tail = "\n".join(self.tail)
                    self.process = None
                    raise RuntimeError(f"{model.name} exited while warming up; its last "
                                       f"lines:\n{tail}")
                if time.monotonic() > ready_deadline:
                    self.log("switch", f"{model.name}: no warm-up line within "
                                       f"{model.ready_timeout:.0f} s, serving anyway")
                    break
        self.log("switch", f"{model.name} ready in {time.monotonic() - started:.0f} s")
        try:
            self._learn(model)
        except Exception as exc:  # a card is never worth a failed start
            self.log("switch", f"{model.name}: its model card was not read ({exc})")

    def _pump(self, model, process, ready_seen):
        for raw in process.stdout:
            text = raw.decode("utf-8", "replace").rstrip()
            self.tail.append(text)
            self.log(model.name, text)
            if any(line in text for line in model.ready_lines):
                ready_seen.set()

    def _stop(self, model, reason):
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        self.log("switch", f"stopping {model.name} ({reason})")
        started = time.monotonic()
        signal_group(process.pid, signal.SIGTERM)
        try:
            process.wait(self.stop_timeout)
        except subprocess.TimeoutExpired:
            self.log("switch", f"{model.name} ignored SIGTERM for "
                               f"{self.stop_timeout:.0f} s: SIGKILL")
            signal_group(process.pid, signal.SIGKILL)
            process.wait()
        # The group's other members can outlive the leader (serve.sh is the leader, the
        # vLLM server its grandchild). They get group_timeout seconds, not stop_timeout:
        # vLLM kills its engine at once on SIGTERM, then waits without limit for the HTTP
        # requests still open, which no engine will answer (a switch during Inkling's
        # warm-up leaves the warm-up's requests there).
        deadline = time.monotonic() + self.group_timeout
        while group_alive(process.pid):
            if time.monotonic() > deadline:
                self.log("switch", f"{model.name}: processes left {self.group_timeout:.0f} s "
                                   "after SIGTERM: SIGKILL")
                signal_group(process.pid, signal.SIGKILL)
                break
            time.sleep(0.2)
        wait_gpu_free(self.log)
        self.log("switch", f"{model.name} stopped in {time.monotonic() - started:.0f} s")

    def idle_loop(self):
        while self.idle_unload > 0:
            time.sleep(min(30, self.idle_unload))
            with self.cond:
                idle = (self.active is not None and self.target is None
                        and not self.inflight
                        and time.monotonic() - self.last_used > self.idle_unload)
            if idle:
                self.unload(f"idle for {self.idle_unload:.0f} s")

    def shutdown(self):
        if self.active is not None or self.process is not None:
            model = self.active or self.target or next(iter(self.models.values()))
            self._stop(model, "switcher exiting")


def with_fields(request, fields):
    """`request` with each of `fields` set; a table merges into the request's own."""
    out = dict(request)
    for key, value in fields.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = with_fields(out[key], value)
        else:
            out[key] = value
    return out


def close_when_gone(client, upstream, done):
    """Close `upstream` if the client hangs up first. vLLM drops a request when its own
    connection closes; a pass-through blocked on the server's first bytes would learn of
    the hang-up only from them, after a whole prompt was read for nobody (minutes at
    200k tokens), with the client's retry queued behind it."""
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


def signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def group_alive(pgid):
    try:
        out = subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return bool(out.stdout.strip())


def wait_gpu_free(log, seconds=30):
    """A stopped engine can hold the card's memory for a moment after it exits."""
    for i in range(seconds):
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                                  "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=10)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return
        if not out.stdout.strip():
            return
        if i == 0:
            log("switch", f"waiting for the GPU to be released: {out.stdout.strip()}")
        time.sleep(1)
    log("switch", "the GPU still has compute processes after the stop; starting anyway")


def port_open(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.connect()
        return True
    except OSError:
        return False
    finally:
        conn.close()


def http_ok(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", path)
        return conn.getresponse().status == 200
    except OSError:
        return False
    finally:
        conn.close()


def http_json(port, path):
    """GET a local server's JSON; None on any failure."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return json.loads(response.read()) if response.status == 200 else None
    except (OSError, ValueError):
        return None
    finally:
        conn.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # a response ends when the connection closes
    switcher = None
    api_key = ""

    def log_message(self, *args):
        pass

    def _reply(self, status, data=b"", content_type=None, headers=()):
        self.send_response(status)
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if self.headers.get("Origin"):  # CORS, as vLLM's default (any origin)
            self.send_header("Access-Control-Allow-Origin", "*")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status, body):
        self._reply(status, json.dumps(body).encode(), "application/json")

    def _error(self, status, message, kind=None, param=None):
        self._json(status, {"error": {"message": message,
                                      "type": kind or ERROR_TYPES.get(status, "BadRequestError"),
                                      "param": param, "code": status}})

    def _authorized(self):
        if not self.api_key:
            return True
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        return scheme.lower() == "bearer" and secrets.compare_digest(
            token.encode(), self.api_key.encode())

    def _handle(self, method):
        path = self.path.split("?")[0]
        sw = self.switcher
        if path == "/health":
            return self._reply(200)
        if path == "/version":
            version = sw.version()
            if version is None:
                return self._error(503, "no model has run here yet: its version is not known")
            return self._json(200, {"version": version})
        if not self._authorized():
            return self._json(401, {"error": "Unauthorized"})
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        if method == "GET" and path in ("/v1/models", "/models"):
            return self._json(200, sw.model_list())
        if path == "/switch/status":
            return self._json(200, sw.status())
        request = None
        if body:
            try:
                request = json.loads(body)
            except ValueError:
                request = None
        name = request.get("model") if isinstance(request, dict) else None
        if path == "/switch/unload" and method == "POST":
            old = sw.unload("asked for")
            return self._json(200, {"unloaded": old.name if old else None})
        if path == "/switch/load" and method == "POST":
            model = sw.resolve(name)
            if model is None:
                return self._error(404, f"no model {name!r} in the config", param="model")
            try:
                sw.acquire(model)
            except RuntimeError as exc:
                return self._error(503, str(exc))
            sw.release()
            return self._json(200, {"active": model.name})
        if name is None:
            # Nothing names a model: the running server answers, if there is one.
            with sw.cond:
                model = sw.active if sw.target is None else None
            if model is None:
                return self._error(503, "no model is running; name one in the request's "
                                        "\"model\" field, or POST /switch/load")
        else:
            model = sw.resolve(name)
            if model is None:
                shown = name if len(str(name)) <= 256 else str(name)[:256] + "..."
                return self._error(404, f"The model `{shown}` does not exist. Valid "
                                        f"aliases: {', '.join(sw.names)}.", param="model")
        if not model.accepts(path):
            return self._error(400, f"{model.name} does not answer {path}: it answers "
                                    f"{', '.join(model.paths)} only. {model.description}")
        if name in model.presets:
            fields = model.presets[name]
            body = json.dumps(with_fields({**request, "model": model.name}, fields),
                              ensure_ascii=False).encode()
            sw.log("switch", f"{name}: {model.name} with {json.dumps(fields)}")
        try:
            sw.acquire(model)
        except RuntimeError as exc:
            return self._error(503, f"could not start {model.name}: {exc}")
        try:
            self._forward(method, model, body)
        finally:
            sw.release()

    def _forward(self, method, model, body):
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection("127.0.0.1", model.port, timeout=3600)
        done = threading.Event()
        try:
            conn.connect()
            threading.Thread(target=close_when_gone, args=(self.connection, conn.sock, done),
                             daemon=True).start()
            conn.request(method, self.path, body=body, headers=headers)
            response = conn.getresponse()
            # The server's own Server and Date headers, not a second pair of ours.
            self.send_response_only(response.status)
            for key, value in response.getheaders():
                if key.lower() not in HOP:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := response.read1(65536):  # streams as the server writes
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, http.client.IncompleteRead):
            pass  # the client went away (and close_when_gone cut the answer short)
        except OSError as error:
            try:
                self._error(502, f"{model.name} unreachable: {error}")
            except OSError:
                pass
        finally:
            done.set()
            conn.close()

    def do_OPTIONS(self):
        """A CORS preflight, answered as vLLM's CORS middleware does with its defaults."""
        if not self.headers.get("Access-Control-Request-Method"):
            return self._json(405, {"detail": "Method Not Allowed"})
        headers = [("Access-Control-Allow-Methods", "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT"),
                   ("Access-Control-Max-Age", "600")]
        if requested := self.headers.get("Access-Control-Request-Headers"):
            headers.append(("Access-Control-Allow-Headers", requested))
        self._reply(200, b"OK", "text/plain; charset=utf-8", headers)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(REPO / "scripts/models.toml"))
    ap.add_argument("--bind", default=os.environ.get("BIND", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    ap.add_argument("--log", default=os.environ.get("SWITCH_LOG",
                                                    str(REPO / ".local/model-switch.log")))
    ap.add_argument("--preload", default=os.environ.get("PRELOAD", ""),
                    help="model to start at once instead of on the first request")
    ap.add_argument("--cards", default=os.environ.get("SWITCH_CARDS",
                                                      str(REPO / ".local/model-cards.json")),
                    help="where the model cards each server gave are kept between runs")
    args = ap.parse_args()
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
    log = Log(args.log)
    switcher = Switcher(config, log, args.cards)
    Handler.switcher = switcher
    Handler.api_key = os.environ.get("API_KEY", "")
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.daemon_threads = True

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    names = ", ".join(f"{m.name}" + ("" if m.listed else " (unlisted)")
                      for m in switcher.models.values())
    log("switch", f"listening on {args.bind}:{args.port}, models: {names}; "
                  f"log {args.log}" + (" (API key required)" if Handler.api_key else ""))
    if switcher.idle_unload > 0:
        threading.Thread(target=switcher.idle_loop, daemon=True).start()
    if args.preload:
        model = switcher.resolve(args.preload)
        if model is None:
            raise SystemExit(f"PRELOAD={args.preload}: no such model in the config")
        threading.Thread(target=lambda: _preload(switcher, model), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        switcher.shutdown()
        log("switch", "exited")


def _preload(switcher, model):
    try:
        switcher.acquire(model)
        switcher.release()
    except RuntimeError as exc:
        switcher.log("switch", f"preload of {model.name} failed: {exc}")


if __name__ == "__main__":
    sys.exit(main())
