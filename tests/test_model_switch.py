"""scripts/model_switch.py with stand-in servers (no GPU): routing by model name, one
server at a time, waiting requests, refused paths, the API key, and the answers a client
of a stock vLLM server expects (model cards with max_model_len, /version, errors, CORS)."""

import http.client
import json
import socket
import sys
import textwrap
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import model_switch  # noqa: E402

FAKE = textwrap.dedent('''
    import json, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    name, port, delay = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    time.sleep(delay)  # a boot
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path == "/v1/models":  # as vLLM's, for the switcher to keep
                return self.reply({"object": "list", "data": [{
                    "id": name, "object": "model", "created": 1, "owned_by": "vllm",
                    "root": "/models/" + name, "parent": None, "max_model_len": 4096,
                    "permission": [{"id": "modelperm-x"}]}]})
            if self.path == "/version":
                return self.reply({"version": "0.0.test-" + name})
            self.reply({"served_by": name, "path": self.path})
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            request = json.loads(body)
            time.sleep(request.get("sleep", 0))
            self.reply({"served_by": name, "path": self.path,
                        "auth": self.headers.get("Authorization")})
    print(name, "up", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def switch(tmp_path, monkeypatch):
    # The stand-ins use no GPU: a model on the card (another server) must not make each
    # stop wait for it to be released.
    monkeypatch.setattr(model_switch, "wait_gpu_free", lambda log, seconds=30: None)
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    ports = {"a": free_port(), "b": free_port()}
    config = {
        "switch": {"stop_timeout": 5, "start_timeout": 20},
        "models": {
            "a": {"command": f"{sys.executable} {fake} a {ports['a']} 0.3",
                  "port": ports["a"], "aliases": ["local"]},
            "b": {"command": f"{sys.executable} {fake} b {ports['b']} 0.3",
                  "port": ports["b"], "listed": False, "paths": ["/v1/systemone"]},
        },
    }
    lines = []
    switcher = model_switch.Switcher(config, lambda src, text: lines.append((src, text)),
                                     tmp_path / "cards.json")
    handler = type("H", (model_switch.Handler,), {"switcher": switcher, "api_key": ""})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], switcher, handler, lines
    server.shutdown()
    switcher.shutdown()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers=headers or {})
    response = conn.getresponse()
    out = response.status, json.loads(response.read() or b"null")
    conn.close()
    return out


def raw(port, method, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.request(method, path, headers=headers or {})
    response = conn.getresponse()
    out = response.status, response.getheaders(), response.read()
    conn.close()
    return out


# vLLM's ModelCard fields, in its order (vllm/entrypoints/serve/engine/protocol.py).
CARD = ["id", "object", "created", "owned_by", "root", "parent", "max_model_len",
        "permission"]


def test_models_listed_without_starting(switch):
    port, switcher, _, _ = switch
    status, body = call(port, "GET", "/v1/models")
    # every name a client may send, as vLLM lists each --served-model-name
    assert status == 200 and [m["id"] for m in body["data"]] == ["a", "local"]
    card = body["data"][0]
    assert list(card) == CARD and card["owned_by"] == "vllm"
    assert card["max_model_len"] is None  # not booted, nothing in the config
    assert card["permission"][0]["object"] == "model_permission"
    assert switcher.status()["active"] is None
    switcher.models["a"].max_model_len = 400000  # models.toml's, until a first boot
    assert call(port, "GET", "/v1/models")[1]["data"][1]["max_model_len"] == 400000


def test_model_card_from_its_server(switch, tmp_path):
    port, switcher, _, _ = switch
    switcher.models["a"].max_model_len = 400000
    call(port, "POST", "/switch/load", {"model": "a"})
    cards = call(port, "GET", "/v1/models")[1]["data"]
    assert [(c["id"], c["max_model_len"], c["root"]) for c in cards] == [
        ("a", 4096, "/models/a"), ("local", 4096, "/models/a")]  # the server's, not the config's
    assert list(cards[0]) == CARD and cards[0]["created"] > 1  # fresh, as vLLM's
    assert call(port, "GET", "/version") == (200, {"version": "0.0.test-a"})
    assert switcher.status()["models"]["a"]["max_model_len"] == 4096
    # kept: after a restart the card is there before any boot
    call(port, "POST", "/switch/unload", {})
    again = model_switch.Switcher({"models": {"a": {"command": "false", "port": 1}}},
                                  lambda *a: None, tmp_path / "cards.json")
    assert again.model_list()["data"][0]["max_model_len"] == 4096
    assert again.version() == "0.0.test-a"


def test_vllm_shaped_answers(switch):
    port, switcher, handler, _ = switch
    assert call(port, "GET", "/version")[0] == 503  # nothing has run yet
    status, body = call(port, "POST", "/v1/chat/completions", {"model": "nope"})
    assert status == 404 and body["error"]["type"] == "NotFoundError"
    assert body["error"]["param"] == "model" and "`nope` does not exist" in body["error"]["message"]
    handler.api_key = "k"
    status, headers, data = raw(port, "GET", "/health")
    assert status == 200 and data == b""
    assert call(port, "GET", "/v1/models") == (401, {"error": "Unauthorized"})
    assert call(port, "GET", "/v1/models", headers={"Authorization": "bearer k"})[0] == 200
    # a browser's preflight needs no key; the answer allows any origin
    status, headers, data = raw(port, "OPTIONS", "/v1/chat/completions", {
        "Origin": "http://ui", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type"})
    headers = dict((k.lower(), v) for k, v in headers)
    assert status == 200 and headers["access-control-allow-origin"] == "*"
    assert headers["access-control-allow-headers"] == "authorization,content-type"
    # a forwarded answer carries the server's own Server header, not a second one
    call(port, "POST", "/switch/load", {"model": "a"}, {"Authorization": "Bearer k"})
    status, headers, _ = raw(port, "GET", "/metrics", {"Authorization": "Bearer k"})
    assert status == 200 and [k.lower() for k, _ in headers].count("server") == 1


def test_switches_by_model_and_alias(switch):
    port, switcher, _, lines = switch
    assert call(port, "POST", "/v1/chat/completions", {"model": "local"})[1]["served_by"] == "a"
    # a request without a model goes to whatever runs
    assert call(port, "GET", "/metrics")[1]["served_by"] == "a"
    assert call(port, "POST", "/v1/systemone", {"model": "b"})[1]["served_by"] == "b"
    assert switcher.status()["active"] == "b"
    assert any("stopping a" in text for _, text in lines)
    assert any(src == "b" and "up" in text for src, text in lines)  # its output is logged
    assert call(port, "GET", "/metrics")[0] == 400  # b answers /v1/systemone only


def test_refuses_unknown_model_and_path(switch):
    port, switcher, _, _ = switch
    assert call(port, "POST", "/v1/chat/completions", {"model": "nope"})[0] == 404
    status, body = call(port, "POST", "/v1/chat/completions", {"model": "b"})
    assert status == 400 and "/v1/systemone" in body["error"]["message"]
    assert switcher.status()["active"] is None  # refused before any switch


def test_switch_waits_for_requests_in_flight(switch):
    port, switcher, _, _ = switch
    call(port, "POST", "/switch/load", {"model": "a"})
    results = {}
    slow = threading.Thread(target=lambda: results.update(
        slow=call(port, "POST", "/v1/chat/completions", {"model": "a", "sleep": 1.5})))
    slow.start()
    time.sleep(0.3)
    results["b"] = call(port, "POST", "/v1/systemone", {"model": "b"})
    slow.join()
    assert results["slow"] == (200, results["slow"][1]) and results["slow"][1]["served_by"] == "a"
    assert results["b"][1]["served_by"] == "b"


def test_unload_and_api_key(switch):
    port, switcher, handler, _ = switch
    call(port, "POST", "/switch/load", {"model": "a"})
    assert call(port, "POST", "/switch/unload", {})[1] == {"unloaded": "a"}
    assert switcher.status()["active"] is None
    handler.api_key = "k"
    assert call(port, "GET", "/v1/models")[0] == 401
    assert call(port, "GET", "/health")[0] == 200
    status, body = call(port, "POST", "/v1/chat/completions", {"model": "a"},
                        {"Authorization": "Bearer k"})
    assert status == 200 and body["auth"] is None  # the key stays at the switcher


def test_failed_start_is_reported(switch, tmp_path):
    port, switcher, _, _ = switch
    switcher.models["a"].command = "echo broken config; exit 3"
    status, body = call(port, "POST", "/v1/chat/completions", {"model": "a"})
    assert status == 503 and "broken config" in body["error"]["message"]
    assert call(port, "POST", "/v1/systemone", {"model": "b"})[0] == 200  # still usable


def test_waits_for_ready_line_after_health(switch, tmp_path):
    port, switcher, _, lines = switch
    warm = tmp_path / "warm.py"
    a_port = switcher.models["a"].port
    warm.write_text(FAKE.replace('print(name, "up", flush=True)\n',
                                 'import threading\n'
                                 'threading.Timer(1.5, lambda: print("warm-up done in 1.5 s",'
                                 ' flush=True)).start()\n'))
    switcher.models["a"].command = f"{sys.executable} {warm} a {a_port} 0.1"
    switcher.models["a"].ready_lines = ["warm-up done"]
    t0 = time.monotonic()
    assert call(port, "POST", "/v1/chat/completions", {"model": "a"})[0] == 200
    assert time.monotonic() - t0 >= 1.5
    texts = [t for _, t in lines]
    assert texts.index("warm-up done in 1.5 s") < next(
        i for i, t in enumerate(texts) if t.startswith("a ready in"))


def test_stop_kills_group_members_that_outlive_the_leader(switch, tmp_path):
    # serve.sh is the group leader and dies on SIGTERM; a vLLM server stopped during its
    # warm-up hangs on open requests. What is left gets group_timeout, not stop_timeout.
    port, switcher, _, lines = switch
    stuck = tmp_path / "stuck.py"
    stuck.write_text("import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + FAKE)
    wrapper = tmp_path / "wrap.sh"
    a_port = switcher.models["a"].port
    wrapper.write_text(f"#!/bin/bash\n{sys.executable} {stuck} a {a_port} 0.1\n")
    wrapper.chmod(0o755)
    switcher.models["a"].command = str(wrapper)
    switcher.stop_timeout, switcher.group_timeout = 30, 1
    assert call(port, "POST", "/v1/chat/completions", {"model": "a"})[0] == 200
    t0 = time.monotonic()
    assert call(port, "POST", "/v1/systemone", {"model": "b"})[1]["served_by"] == "b"
    assert time.monotonic() - t0 < 10
    assert any("SIGKILL" in text for _, text in lines)
