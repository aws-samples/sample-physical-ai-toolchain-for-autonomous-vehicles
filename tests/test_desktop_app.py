"""`desktop app`: the proxy, the stop of its child and the Run Command. Nothing reaches beyond 127.0.0.1."""

from __future__ import annotations

import base64
import hashlib
import http.client
import http.server
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

import cfn
from helpers import CLI, UNSPECIFIED, bash_script, heredoc, load_module, page_js, popen_python, ui_namespace, write_exe
from pipeline_cli.core.loopback import LoopbackHTTPServer
from pipeline_cli.lib import desktop as cli_desktop
from test_desktop_session import DESKTOP_SH, operator  # noqa: F401 (fixture)

ROOT = cfn.REPO_ROOT
da = load_module("desktop_app", ROOT / "bin/desktop_app.py")
ui = ui_namespace()
PAI_UI = ROOT / "scripts/desktop/bin/pai-ui"
WS_GUID = "258EAFA5-E914-47A5-95CA-C5AB0DC85B11"
MEDIA = bytes(range(256)) * 4


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- a fake app on the desktop's side of the forward -----------------------------------------------------------
class Upstream(http.server.BaseHTTPRequestHandler):
    """Routes like FiftyOne's, a WebSocket echo like viser's, and keep-alive like uvicorn."""

    protocol_version = "HTTP/1.1"
    seen: list[dict] = []
    release = threading.Event()

    def log_message(self, *a):
        pass

    def _chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _stream_head(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def do_HEAD(self):
        Upstream.seen.append({"method": "HEAD", "path": self.path, "headers": dict(self.headers.items())})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if self.path == "/events" else "text/html")
        if self.path != "/events":  # /events: no length, like a stream
            self.send_header("Content-Length", "33")
        self.end_headers()

    def do_GET(self):
        Upstream.seen.append({"method": "GET", "path": self.path, "headers": dict(self.headers.items())})
        if self.headers.get("Upgrade", "").lower() == "websocket":
            return self._websocket()
        if self.path == "/":
            body = b"<!doctype html><title>app</title>"
            self.send_response(200)
            for k, v in (
                ("Content-Type", "text/html"),
                ("ETag", '"abc"'),
                ("Last-Modified", "Wed, 21 Oct 2026 07:28:00 GMT"),
                ("Expires", "Thu, 01 Dec 2026 16:00:00 GMT"),
                ("Cache-Control", "public, max-age=3600"),
                ("Access-Control-Allow-Origin", "*"),
                ("Content-Length", str(len(body))),
            ):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/media":
            rng = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range") or "")
            if rng:
                a, b = int(rng.group(1)), int(rng.group(2))
                part = MEDIA[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(MEDIA)}")
            else:
                part = MEDIA
                self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)
        elif self.path == "/folded":  # a header over two lines (obsolete folding): http.client keeps the line break
            self.send_response(200)
            self.send_header("X-Folded", "a;\r\n Set-Cookie: injected=1")
            self.send_header("X-Plain", "b")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path == "/events":
            # an EventSourceResponse, chunked. The second event waits for the test
            self._stream_head()
            self._chunk(b"data: first\n\n")
            Upstream.release.wait(10)
            self._chunk(b"data: second\n\n")
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/slow-events":  # a quiet stream: the second event after 1.5 s
            self._stream_head()
            self._chunk(b"data: a\n\n")
            time.sleep(1.5)
            self._chunk(b"data: b\n\n")
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/events-die":  # the forward or the app ends in the middle of a stream
            self._stream_head()
            self._chunk(b"data: first\n\n")
            self.close_connection = True
        elif self.path == "/cl-and-chunked":  # both framings: http.client reads it chunked, so the length is wrong
            self.send_response(200)
            self.send_header("Content-Length", "50")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(b"hello")
            self.wfile.write(b"0\r\n\r\n")
        elif self.path == "/short":  # a body cut short: 10 of 100 bytes, then the connection ends
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"x" * 10)
            self.wfile.flush()
            self.close_connection = True
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:5151/datasets/x")
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        Upstream.seen.append({"method": "POST", "path": self.path, "headers": dict(self.headers.items()), "body": body})
        out = json.dumps({"echo": body.decode()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _websocket(self):
        key = self.headers["Sec-WebSocket-Key"]
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode(), usedforsecurity=False).digest()).decode()
        self.wfile.write(
            (
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"X-Folded: a;\r\n b\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode()
        )
        self.wfile.flush()
        sock = self.connection
        while True:  # the proxy does not parse frames. A close frame (0x88) ends it
            data = sock.recv(65536)
            if not data:
                break
            sock.sendall(data)
            if data[0] == 0x88:
                sock.shutdown(socket.SHUT_RDWR)
                break
        self.close_connection = True


@pytest.mark.parametrize("server_class", [da.Proxy, ui.Server])
def test_loopback_listeners_start_without_reverse_dns(server_class, monkeypatch):
    def no_lookup(host):
        pytest.fail(f"the loopback listener looked up {host}")

    monkeypatch.setattr(socket, "getfqdn", no_lookup)
    with server_class(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as server:
        assert (server.server_name, server.server_port) == server.server_address


def _proxy_to_upstream(app_port=5151, app_host=da.HOST):
    Upstream.seen = []
    Upstream.release = threading.Event()
    up = LoopbackHTTPServer(("127.0.0.1", 0), Upstream)
    up.daemon_threads = True
    threading.Thread(target=up.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    srv = da.make_proxy(0, app_port, up.server_address[1], app_host)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield srv
    Upstream.release.set()
    srv.shutdown()
    srv.server_close()
    up.shutdown()
    up.server_close()


@pytest.fixture
def proxy():
    yield from _proxy_to_upstream()


@pytest.fixture
def cds_proxy():
    """The proxy as bin/desktop_app.py makes it for APP=cds."""
    yield from _proxy_to_upstream(da.APPS["cds"], da.UPSTREAM_HOST["cds"])


def get(srv, method, path, headers=None, body=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    h = {"Host": host or f"127.0.0.1:{srv.port}", **(headers or {})}
    conn.request(method, path, body=body, headers=h)
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r, data


def own(srv) -> str:
    return f"http://127.0.0.1:{srv.port}"


def test_proxy_listens_on_loopback_only(proxy):
    assert proxy.server_address[0] == "127.0.0.1"
    assert UNSPECIFIED not in (ROOT / "bin/desktop_app.py").read_text(), "binds to every interface"


@pytest.mark.parametrize("host", ["evil.example:5151", "127.0.0.1:1", "localhost", None])
def test_a_foreign_host_is_refused(proxy, host):
    r, body = get(proxy, "GET", "/", host=host or "127.0.0.1.nip.io")
    assert r.status == 403 and b"Host" in body and r.getheader("Cache-Control") == "no-store"
    assert r.getheader("Connection") == "close"  # the proxy closes after a refusal, and says so
    assert Upstream.seen == []


@pytest.mark.parametrize(
    "headers,status",
    [
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}, 403),
        (
            {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"},
            403,
        ),  # another localhost page
        ({"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "iframe"}, 403),
        (
            {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"},
            200,
        ),  # the UI's link
        ({"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}, 200),  # typed address
        ({"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"}, 200),
        ({"Origin": "http://evil.example"}, 403),  # a foreign Origin on a GET
    ],
)
def test_requests_from_other_sites_are_refused(proxy, headers, status):
    r, _ = get(proxy, "GET", "/", headers)
    assert r.status == status


def test_a_request_with_a_body_needs_the_proxy_origin(proxy):
    for headers in (
        {},
        {"Origin": "http://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:8765"},
    ):  # the UI's own origin is another origin
        r, _ = get(proxy, "POST", "/graphql", {"Content-Type": "application/json", **headers}, b'{"q": 1}')
        assert r.status == 403, headers
    r, _ = get(proxy, "DELETE", "/thing", {})  # no body, still not GET / HEAD
    assert r.status == 403
    assert Upstream.seen == []
    r, body = get(
        proxy,
        "POST",
        "/graphql",
        {"Content-Type": "application/json", "Origin": own(proxy), "Sec-Fetch-Site": "same-origin"},
        b'{"q": 1}',
    )
    assert r.status == 200 and json.loads(body) == {"echo": '{"q": 1}'}
    seen = Upstream.seen[-1]["headers"]
    # the app sees its own address on the desktop
    assert seen["Host"] == "127.0.0.1:5151" and seen["Origin"] == "http://127.0.0.1:5151"


def test_cds_gets_host_localhost_and_the_checks_stay(cds_proxy):
    """CDS's traefik routes only Host: localhost, so the proxy sends that Host and Origin upstream."""
    with pytest.raises(ValueError):
        da.make_proxy(0, 8890, 1, "evil.example")  # the upstream name is a loopback name only
    for host, headers in (
        (f"evil.example:{cds_proxy.port}", {}),
        ("localhost", {}),
        (None, {"Origin": "http://evil.example"}),
    ):
        r, _ = get(cds_proxy, "GET", "/v1/docs", headers, host=host)
        assert r.status == 403
    assert Upstream.seen == []
    r, _ = get(cds_proxy, "GET", "/", host=f"localhost:{cds_proxy.port}")
    assert r.status == 200 and Upstream.seen[-1]["headers"]["Host"] == "localhost:8890"
    r, _ = get(
        cds_proxy,
        "POST",
        "/v1/collections",
        {"Content-Type": "application/json", "Origin": own(cds_proxy), "Sec-Fetch-Site": "same-origin"},
        b"{}",
    )
    seen = Upstream.seen[-1]["headers"]
    assert r.status == 200 and seen["Host"] == "localhost:8890" and seen["Origin"] == "http://localhost:8890"


def _raw(srv, head: str) -> bytes:
    s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
    s.sendall(head.encode("latin-1"))
    buf = b""
    while b"\r\n\r\n" not in buf:
        data = s.recv(4096)
        if not data:
            break
        buf += data
    s.close()
    return buf


def test_malformed_requests_are_not_forwarded(proxy):
    """Also a length that int() reads but the app may not, and a header line that email.parser stops at."""
    host = f"127.0.0.1:{proxy.port}"
    own_post = f"POST /graphql HTTP/1.1\r\nHost: {host}\r\nOrigin: http://{host}\r\n"
    heads = [
        own_post + "Content-Length: 2\r\nContent-Length: 40\r\n\r\n{}",
        own_post + "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    ]
    heads += [
        own_post + f"Content-Length: {cl}\r\n\r\n{{}}" for cl in ("+2", "2_0", "0x2", "-1", "99999999999999999999")
    ]
    heads += [
        own_post + "Transfer-Encoding : chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n",  # space before the colon
        own_post + "garbage\r\nContent-Length: 2\r\n\r\n{}",
    ]  # a line without a colon
    for head in heads:
        buf = _raw(proxy, head)
        assert buf.startswith((b"HTTP/1.1 400", b"HTTP/1.1 411")), (head, buf[:80])
        assert b"Cache-Control: no-store" in buf and b"Connection: close" in buf
    assert Upstream.seen == []


@pytest.mark.parametrize(
    "request_line,status",
    [
        ("PROPFIND / HTTP/1.1", b"501"),  # a method the proxy does not know (the stdlib's send_error)
        ("GET / HTTP/9.9", b"505"),
        ("GET /" + "a" * 70000 + " HTTP/1.1", b"414"),
    ],
)
def test_the_proxy_s_own_errors_carry_the_same_headers(proxy, request_line, status):
    buf = _raw(proxy, f"{request_line}\r\nHost: 127.0.0.1:{proxy.port}\r\n\r\n")
    head = buf.split(b"\r\n\r\n", 1)[0]
    assert head.split(b" ")[1] == status, head[:80]
    for h in (
        b"Cache-Control: no-store",
        b"X-Content-Type-Options: nosniff",
        b"Referrer-Policy: no-referrer",
        b"Connection: close",
    ):
        assert h in head, h
    assert Upstream.seen == []


def test_expect_100_continue_from_another_site_is_refused_before_the_body(proxy):
    buf = _raw(
        proxy,
        f"POST /graphql HTTP/1.1\r\nHost: 127.0.0.1:{proxy.port}\r\nOrigin: http://evil.example\r\n"
        "Expect: 100-continue\r\nContent-Length: 2\r\n\r\n",
    )
    assert buf.startswith(b"HTTP/1.1 403") and b"100 Continue" not in buf and Upstream.seen == []


def test_get_passes_with_no_store_and_without_validators(proxy):
    r, body = get(
        proxy,
        "GET",
        "/",
        {
            "If-None-Match": '"abc"',
            "If-Modified-Since": "Wed, 21 Oct 2026 07:28:00 GMT",
            "Connection": "keep-alive",
            "Sec-Fetch-Site": "none",
        },
    )
    assert r.status == 200 and body == b"<!doctype html><title>app</title>"
    assert r.getheader("Cache-Control") == "no-store"
    for h in ("ETag", "Last-Modified", "Expires", "Access-Control-Allow-Origin"):
        assert r.getheader(h) is None, h
    assert r.getheader("X-Content-Type-Options") == "nosniff" and r.getheader("Referrer-Policy") == "no-referrer"
    assert r.getheader("X-Frame-Options") == "SAMEORIGIN"
    assert r.getheader("Content-Security-Policy") is None  # no CSP that would break the app
    seen = Upstream.seen[-1]["headers"]
    assert seen["Host"] == "127.0.0.1:5151" and "If-None-Match" not in seen and "If-Modified-Since" not in seen


def test_range_gives_206_with_content_range(proxy):
    r, body = get(proxy, "GET", "/media", {"Range": "bytes=10-19"})
    assert r.status == 206 and body == MEDIA[10:20]
    assert r.getheader("Content-Range") == f"bytes 10-19/{len(MEDIA)}" and r.getheader("Cache-Control") == "no-store"
    r, body = get(proxy, "GET", "/media")
    assert r.status == 200 and body == MEDIA


def test_redirects_to_the_app_address_point_at_the_proxy(proxy):
    r, _ = get(proxy, "GET", "/redirect")
    assert r.status == 302 and r.getheader("Location") == f"{own(proxy)}/datasets/x"
    # a browser on localhost stays there: the UI links there when opened on localhost
    r, _ = get(proxy, "GET", "/redirect", host=f"localhost:{proxy.port}")
    assert r.status == 302 and r.getheader("Location") == f"http://localhost:{proxy.port}/datasets/x"


def test_an_event_stream_reaches_the_browser_before_it_ends(proxy):
    s = socket.create_connection(("127.0.0.1", proxy.port), timeout=10)
    s.sendall(f"GET /events HTTP/1.1\r\nHost: 127.0.0.1:{proxy.port}\r\nAccept: text/event-stream\r\n\r\n".encode())
    buf = b""
    while b"data: first" not in buf:
        data = s.recv(4096)
        assert data, buf
        buf += data
    assert not Upstream.release.is_set()  # the upstream has not finished
    head = buf.split(b"\r\n\r\n", 1)[0].decode()
    assert "200" in head.split("\r\n")[0] and "Transfer-Encoding: chunked" in head and "Cache-Control: no-store" in head
    Upstream.release.set()
    while b"0\r\n\r\n" not in buf:
        data = s.recv(4096)
        if not data:
            break
        buf += data
    s.close()
    assert b"data: second" in buf and buf.endswith(b"0\r\n\r\n")


def _frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """A masked frame, as a browser sends it."""
    mask = os.urandom(4)
    return bytes([0x80 | opcode, 0x80 | len(payload)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def _ws_handshake(port, origin, then=b""):
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(
        (
            f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            + (f"Origin: {origin}\r\n" if origin else "")
            + "\r\n"
        ).encode()
        + then
    )
    buf = b""
    while b"\r\n\r\n" not in buf:
        data = s.recv(4096)
        if not data:
            break
        buf += data
    return s, key, buf


@pytest.mark.parametrize("origin", ["http://evil.example", None, "http://localhost:1"])
def test_a_websocket_from_a_foreign_origin_is_refused(proxy, origin):
    s, _key, buf = _ws_handshake(proxy.port, origin)
    s.close()
    assert buf.startswith(b"HTTP/1.1 403") and Upstream.seen == []


def test_a_websocket_from_the_proxy_origin_echoes(proxy):
    s, key, buf = _ws_handshake(proxy.port, own(proxy))
    head, rest = buf.split(b"\r\n\r\n", 1)
    assert head.startswith(b"HTTP/1.1 101")
    accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode(), usedforsecurity=False).digest()).decode()
    assert f"Sec-WebSocket-Accept: {accept}".encode() in head
    assert b"\r\nX-Folded: a; b\r\n" in buf  # a header over two lines comes as one
    frame = _frame(b"hello")
    s.sendall(frame)
    got = rest
    while len(got) < len(frame):
        data = s.recv(4096)
        assert data
        got += data
    s.close()
    assert got == frame
    seen = Upstream.seen[-1]["headers"]
    assert seen["Host"] == "127.0.0.1:5151" and seen["Origin"] == "http://127.0.0.1:5151"
    assert seen["Upgrade"] == "websocket" and seen["Sec-WebSocket-Key"] == key


def _recv_all(s, want: bytes, got: bytes = b"") -> bytes:
    while want not in got:
        data = s.recv(4096)
        assert data, got
        got += data
    return got


def test_bytes_sent_with_the_websocket_handshake_reach_the_app(proxy):
    """A frame in the same packet as the handshake sits in the proxy's read buffer: it must still be forwarded."""
    frame = _frame(b"early")
    s, _key, buf = _ws_handshake(proxy.port, own(proxy), then=frame)
    head, rest = buf.split(b"\r\n\r\n", 1)
    assert head.startswith(b"HTTP/1.1 101")
    s.settimeout(3)
    assert _recv_all(s, frame, rest).endswith(frame)
    s.close()


def test_a_websocket_closed_by_the_app_closes_the_browser_s(proxy):
    s, _key, buf = _ws_handshake(proxy.port, own(proxy))
    rest = buf.split(b"\r\n\r\n", 1)[1]
    close = _frame(b"\x03\xe8", opcode=0x8)
    s.sendall(close)
    s.settimeout(2)  # the proxy passes the app's close on at once, not after its 5 s join
    got = _recv_all(s, close, rest)
    while True:
        data = s.recv(4096)
        if not data:
            break
        got += data
    s.close()
    assert got == close


def test_keep_alive_and_head(proxy):
    """Also after a HEAD whose response has no length: no body may follow it."""
    conn = http.client.HTTPConnection("127.0.0.1", proxy.port, timeout=10)
    h = {"Host": f"127.0.0.1:{proxy.port}"}
    conn.request("GET", "/", headers=h)
    conn.getresponse().read()
    sock = conn.sock
    assert sock is not None  # kept open (http.client drops a connection the server will close)
    for method, path in (("HEAD", "/events"), ("HEAD", "/"), ("GET", "/media")):
        conn.request(method, path, headers=h)
        r = conn.getresponse()
        body = r.read()
        assert r.status == 200 and r.getheader("Cache-Control") == "no-store", (method, path)
        assert conn.sock is sock, (method, path)
        if method == "HEAD":
            assert body == b"" and r.getheader("Transfer-Encoding") is None
    assert body == MEDIA
    conn.close()
    assert [x["method"] for x in Upstream.seen] == ["GET", "HEAD", "HEAD", "GET"]


def test_a_chunked_response_is_not_sent_with_the_app_s_length(proxy):
    r, body = get(proxy, "GET", "/cl-and-chunked")
    assert r.status == 200 and body == b"hello" and r.getheader("Content-Length") is None
    assert r.getheader("Transfer-Encoding") == "chunked"


def test_a_response_header_over_two_lines_reaches_the_browser_as_one(proxy):
    r, body = get(proxy, "GET", "/folded")
    assert r.status == 200 and body == b"ok" and r.getheader("X-Plain") == "b"
    assert r.getheader("X-Folded") == "a; Set-Cookie: injected=1" and r.getheader("Set-Cookie") is None


def test_a_body_cut_short_closes_the_browser_s_connection(proxy):
    s = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
    s.sendall(f"GET /short HTTP/1.1\r\nHost: 127.0.0.1:{proxy.port}\r\n\r\n".encode())
    got = b""
    while True:  # a keep-alive connection left open would block here until the timeout
        data = s.recv(4096)
        if not data:
            break
        got += data
    s.close()
    head, body = got.split(b"\r\n\r\n", 1)
    assert b"Content-Length: 100" in head and body == b"x" * 10


def test_an_upstream_that_dies_mid_stream_ends_the_response_quietly(proxy, capfd):
    """The browser's connection ends without the last chunk, and no traceback reaches the UI's output."""
    s = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
    s.sendall(f"GET /events-die HTTP/1.1\r\nHost: 127.0.0.1:{proxy.port}\r\n\r\n".encode())
    got = b""
    while True:
        data = s.recv(4096)
        if not data:
            break
        got += data
    s.close()
    time.sleep(0.2)
    assert b"data: first" in got and not got.endswith(b"0\r\n\r\n")
    err = capfd.readouterr().err
    assert "Traceback" not in err and "IncompleteRead" not in err, err


def test_a_quiet_stream_outlives_the_connect_timeout(proxy, monkeypatch):
    """Server-sent events can be quiet for longer than the timeout that guards the connect."""
    monkeypatch.setattr(da, "CONNECT_TIMEOUT_S", 1)
    r, body = get(proxy, "GET", "/slow-events")
    assert r.status == 200 and b"data: a" in body and b"data: b" in body


def test_the_forward_down_is_a_502_not_a_hang():
    srv = da.make_proxy(0, 8888, _free_port())  # nothing listens on the forward's port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r, body = get(srv, "GET", "/")
        assert (
            r.status == 502
            and f"{CLI} desktop app again".encode() in body
            and r.getheader("Cache-Control") == "no-store"
        )
    finally:
        srv.shutdown()
        srv.server_close()


# --- bin/desktop_app.py and its child -------------------------------------------------------------------------
FAKE_DESKTOP_SH = r"""
# stands in for bin/desktop.sh app: records its environment and pid, then serves a page on 127.0.0.1:$FWD_PORT
# (the forward) until it is stopped (FAKE_FORWARD_FOR seconds, or forever)
echo "$$ $APP $FILE $FWD_PORT" > "$FAKE_STATE/child"
echo "$*" > "$FAKE_STATE/argv"
echo "desktop i-0r: starting $APP …"
exec python3 -I -c '
import http.server, os, runpy, threading, time
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b"fiftyone page"
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
server_class = runpy.run_path(os.environ["FAKE_LOOPBACK_SERVER"])["LoopbackHTTPServer"]
srv = server_class(("127.0.0.1", int(os.environ["FWD_PORT"])), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
t = float(os.environ.get("FAKE_FORWARD_FOR") or 3600)
time.sleep(t)
'
"""


# the real chain: bash execs aws, which ignores SIGINT during ssm start-session and waits for session-manager-plugin,
# a grandchild that listens on $FWD_PORT. FAKE_PLUGIN_STUBBORN=1: the plugin ignores SIGINT and SIGTERM
FAKE_PLUGIN = r"""
import http.server, os, runpy, signal
def bye(*a):
    os._exit(0)
for s in (signal.SIGINT, signal.SIGTERM):
    signal.signal(s, signal.SIG_IGN if os.environ.get("FAKE_PLUGIN_STUBBORN") else bye)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b"forward"
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
server_class = runpy.run_path(os.environ["FAKE_LOOPBACK_SERVER"])["LoopbackHTTPServer"]
srv = server_class(("127.0.0.1", int(os.environ["FWD_PORT"])), H)
open(os.path.join(os.environ["FAKE_STATE"], "plugin"), "w").write(str(os.getpid()))
srv.serve_forever()
"""
FAKE_AWS = r"""
import os, signal, subprocess, sys
signal.signal(signal.SIGINT, signal.SIG_IGN)
sys.exit(subprocess.Popen([sys.executable, "-I", sys.argv[1]]).wait())
"""


# bin/desktop_app.py with a fake bin/desktop.sh app in DESKTOP_SH: no environment variable replaces the launcher
FAKE_APP = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("desktop_app", sys.argv[1])
da = importlib.util.module_from_spec(spec)
spec.loader.exec_module(da)
da.DESKTOP_SH = sys.argv[2]
sys.exit(da.main([]))
"""


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LOOPBACK_SERVER", str(ROOT / "pipeline_cli/core/loopback.py"))
    state = tmp_path / "state"
    state.mkdir()
    fake = tmp_path / "desktop.sh"
    fake.write_text(FAKE_DESKTOP_SH)
    app = tmp_path / "app.py"
    app.write_text(FAKE_APP)
    (tmp_path / "aws.py").write_text(FAKE_AWS)
    (tmp_path / "plugin.py").write_text(FAKE_PLUGIN)
    chain = tmp_path / "chain.sh"
    chain.write_text(
        f'echo "$$ $APP $FILE $FWD_PORT" > "$FAKE_STATE/child"\n'
        f"exec {sys.executable} -I {tmp_path / 'aws.py'} {tmp_path / 'plugin.py'}\n"
    )

    def start(sh=None, **env):
        e = {**os.environ, "FAKE_STATE": str(state), "OPEN": "0", **env}
        return popen_python(
            "-I",
            app,
            ROOT / "bin/desktop_app.py",
            sh or fake,
            env=e,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    start.chain, start.app = chain, app
    return start, state


def _read_until(proc, prefix, timeout=30):
    lines, end = [], time.time() + timeout
    while time.time() < end:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line.rstrip("\n"))
        if line.startswith(prefix):
            return line.rstrip("\n"), lines
    raise AssertionError(f"no {prefix} line: {lines}")


def _gone(pid, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_the_child_is_stopped_on_exit(launcher, sig):
    """The UI's Disconnect sends SIGINT. The child runs in its own process group and is stopped with it."""
    start, state = launcher
    port = _free_port()
    p = start(APP="fiftyone", PORT=str(port))
    line, _ = _read_until(p, "APP_URL=")
    assert line == f"APP_URL=http://127.0.0.1:{port}/"
    pid, app, fwd = (state / "child").read_text().split()
    assert app == "fiftyone" and int(fwd) != port
    assert (state / "argv").read_text().split() == ["app"], "the child is not bin/desktop.sh app"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})
    r = conn.getresponse()
    assert r.status == 200 and r.read() == b"fiftyone page" and r.getheader("Cache-Control") == "no-store"
    conn.close()
    os.kill(p.pid, sig)
    assert p.wait(30) == 0
    assert _gone(int(pid)), "the forward (child) still runs"
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def _plugin(state) -> int:
    for _ in range(100):
        if (state / "plugin").exists() and (state / "plugin").read_text():
            return int((state / "plugin").read_text())
        time.sleep(0.1)
    raise AssertionError("the fake plugin did not start")


def _closed(port, timeout=15) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
        except OSError:
            return True
        time.sleep(0.1)
    return False


def test_stop_child_reaches_a_plugin_that_outlives_aws(launcher, monkeypatch):
    """The stop goes on to SIGKILL on the group after aws, the group's leader, is gone, so the forward's port does not
    stay open."""
    start, state = launcher
    monkeypatch.setattr(da, "STOP_WAIT_S", 1)
    fwd = _free_port()
    child = subprocess.Popen(
        ["bash", str(start.chain)],
        env={**os.environ, "FWD_PORT": str(fwd), "FAKE_STATE": str(state), "FAKE_PLUGIN_STUBBORN": "1"},
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        plugin = _plugin(state)
        for _ in range(100):
            if da.accepts(fwd):
                break
            time.sleep(0.1)
    finally:
        da.stop_child(child)
    assert child.poll() is not None and _gone(plugin, 5), "session-manager-plugin still runs"
    assert _closed(fwd, 2)


def test_a_killed_desktop_app_leaves_no_forward(launcher):
    """kill -9 or the OOM killer: the watchdog, in a session of its own, sees the pipe close and stops the forward."""
    start, state = launcher
    port = _free_port()
    p = start(sh=start.chain, APP="fiftyone", PORT=str(port), FAKE_PLUGIN_STUBBORN="1")
    _read_until(p, "APP_URL=")
    plugin = _plugin(state)
    fwd = int((state / "child").read_text().split()[-1])
    os.kill(p.pid, signal.SIGKILL)
    p.wait(10)
    assert _gone(plugin, da.WATCHDOG_GRACE_S + 10), "the forward outlived bin/desktop_app.py"
    assert _closed(fwd, 2) and _closed(port, 2)


@pytest.mark.parametrize("done", [True, False])
def test_the_watchdog_acts_only_when_desktop_app_did_not_finish(done):
    """done: bin/desktop_app.py stopped its child itself. A pipe closed without it means the process was killed."""
    group = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        dog = da.start_watchdog(group)
        if done:
            da.release_watchdog(dog)
        else:
            dog.stdin.close()
            assert group.wait(10) == -signal.SIGTERM  # reaped here (in the UI's case init reaps it)
            dog.wait(10)
        assert dog.returncode == 0
        assert (group.poll() is None) == done
    finally:
        group.kill()
        group.wait()


PARENT = r"""
import subprocess, sys
p = subprocess.Popen([sys.executable, "-I", *sys.argv[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                     text=True, start_new_session=True)
for line in p.stdout:
    if line.startswith("APP_URL="):
        print(p.pid, flush=True)
        break
sys.stdin.read()
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_desktop_app_stops_when_its_parent_dies(launcher, tmp_path, sig):
    """The UI starts bin/desktop_app.py in a session of its own: when the UI dies some way other than Ctrl-C, the proxy
    and the forward must not stay open with no Disconnect."""
    start, state = launcher
    port = _free_port()
    (tmp_path / "parent.py").write_text(PARENT)
    env = {**os.environ, "FAKE_STATE": str(state), "OPEN": "0", "APP": "fiftyone", "PORT": str(port)}
    parent = popen_python(
        "-I",
        tmp_path / "parent.py",
        start.app,
        ROOT / "bin/desktop_app.py",
        start.chain,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    dapp = int(parent.stdout.readline())
    plugin = _plugin(state)
    os.kill(parent.pid, sig)
    parent.wait(10)
    assert _gone(dapp, 15), "bin/desktop_app.py outlived its parent"
    assert _gone(plugin, 5) and _closed(port, 2)


def test_the_end_of_the_forward_ends_it(launcher):
    start, _state = launcher
    p = start(APP="ncore", FILE="/mnt/runs/nurec/r1/pai_clip.json", PORT=str(_free_port()), FAKE_FORWARD_FOR="2")
    _read_until(p, "APP_URL=")
    out = p.communicate(timeout=30)[0]
    assert p.returncode == 1 and "the SSM port forward ended" in out


@pytest.mark.parametrize(
    "env,msg",
    [
        ({"APP": "jupyter"}, "APP must be"),
        ({"APP": "ncore"}, "FILE must be"),
        ({"APP": "ncore", "FILE": "/mnt/runs/../etc/pai_x.json"}, "FILE must be"),
        ({"APP": "ncore", "FILE": "/home/ubuntu/pai_x.json"}, "FILE must be"),
        ({"APP": "ncore", "FILE": "/mnt/runs/a;b/pai_x.json"}, "FILE must be"),
        (
            {"APP": "ncore", "FILE": "/mnt/runs/nurec/r1/pai_x.json\n"},
            "FILE must be",
        ),  # re's $ matches before a newline
        ({"APP": "fiftyone", "FILE": "/mnt/runs/a/pai_x.json"}, "FILE is for APP=ncore"),
        ({"APP": "fiftyone", "PORT": "80"}, "PORT must be"),
        ({"APP": "fiftyone", "OPEN": "yes"}, "OPEN must be"),
    ],
)
def test_bad_settings_are_refused_before_the_child_starts(launcher, env, msg):
    start, state = launcher
    p = start(**{"OPEN": "0", **env})
    out = p.communicate(timeout=30)[0]
    assert p.returncode == 2 and msg in out and not (state / "child").exists()


def test_a_busy_port_fails_before_anything_starts_on_the_desktop(launcher):
    start, state = launcher
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        p = start(APP="fiftyone", PORT=str(busy.getsockname()[1]))
        out = p.communicate(timeout=30)[0]
    assert p.returncode == 1 and "already in use" in out and not (state / "child").exists()
    # the UI cannot set the port: the message says what to do from there
    assert f"{CLI} desktop app fiftyone --port <free port> in a terminal" in out


def test_a_dry_run_checks_the_settings_and_starts_nothing(launcher):
    start, state = launcher
    p = start(APP="ncore", FILE="/mnt/runs/nurec/r1/pai_clip.json", PORT=str(_free_port()), DRY_RUN="1")
    out = p.communicate(timeout=30)[0]
    assert p.returncode == 0 and "nothing was started" in out and not (state / "child").exists(), out


def test_cds_plans_pai_cds_up_on_8890_and_opens_its_swagger_page(launcher):
    start, state = launcher
    port = _free_port()
    p = start(APP="cds", PORT=str(port), DRY_RUN="1")
    out = p.communicate(timeout=30)[0]
    assert p.returncode == 0 and not (state / "child").exists(), out
    assert "on the desktop's 127.0.0.1:8890 with pai-cds up" in out and "pai-install cds in the DCV session" in out
    assert f"serve http://127.0.0.1:{port}/v1/docs;" in out
    p = start(APP="cds", PORT=str(port))
    try:
        line, _ = _read_until(p, "APP_URL=")
        assert line == f"APP_URL=http://127.0.0.1:{port}/v1/docs" and (state / "child").read_text().split()[1] == "cds"
    finally:
        os.kill(p.pid, signal.SIGTERM)
        p.wait(30)


def test_the_launcher_is_bin_desktop_sh_and_no_environment_variable_replaces_it():
    src = (ROOT / "bin/desktop_app.py").read_text()
    assert da.DESKTOP_SH == ROOT / "bin" / "desktop.sh" and "PAI_TEST_DESKTOP_SH" not in src


# --- bin/desktop.sh app ---------------------------------------------------------------------------------------
def _desktop(operator, tmp_path, running=True, **state):
    setup, run, st, log = operator
    setup(
        {"i-0r": {"state": "running" if running else "terminated"}}, {"i-0r": "[PHASE +5s] DESKTOP READY: x\n"}, **state
    )
    write_exe(tmp_path / "bin", "session-manager-plugin", "exit 0\n")
    return run, st, log


@pytest.mark.parametrize(
    "env",
    [
        {"APP": "jupyter"},
        {"APP": "ncore"},  # no FILE
        {"APP": "ncore", "FILE": "/etc/passwd.json"},  # outside /mnt/runs | /mnt/cache
        {"APP": "ncore", "FILE": "/mnt/runs/../../etc/pai_x.json"},
        {"APP": "ncore", "FILE": "/mnt/runs/nurec/r1/pai_$(id).json"},  # shell characters
        {"APP": "ncore", "FILE": "/mnt/runs/nurec/r1/pai_x.json;reboot"},
        {"APP": "ncore", "FILE": "/mnt/runs/nurec/r 1/pai_x.json"},
        {"APP": "ncore", "FILE": "/mnt/runs/nurec/r1/pai_`id`.json"},
        {"APP": "ncore", "FILE": "/mnt/runs/nurec/r1/pai_x.json\n/mnt/runs/y.json"},
        {"APP": "fiftyone", "FILE": "/mnt/runs/nurec/r1/pai_x.json"},
        {"APP": "fiftyone", "FWD_PORT": "80"},
        {"APP": "fiftyone", "APP_WAIT_S": "300; reboot"},
        {"APP": "fiftyone", "APP_WAIT_S": "1801"},
    ],
)
def test_app_refuses_bad_input_before_any_aws_call(operator, tmp_path, env):
    run, _st, log = _desktop(operator, tmp_path)
    r = run("app", **{"FWD_PORT": str(_free_port()), **env})
    assert r.returncode == 1 and "ERROR:" in r.stderr
    assert log.read_text() == ""  # not even the SSM contract was read


def _ssm_script(st) -> str:
    (script,) = json.loads(st.read_text())["ssm"]
    return script


@pytest.mark.parametrize(
    "app,file,port",
    [
        ("fiftyone", "", "5151"),
        ("fiftyone-review", "", "5151"),
        ("ncore", "/mnt/runs/nurec/r1/pai_0123-abcd.json", "8888"),
    ],
)
def test_app_sends_its_settings_and_forwards_the_app_s_port(operator, tmp_path, app, file, port):
    """The Run Command gets APP, FILE and PORT as variables. The output says what holds off the idle stop."""
    run, st, log = _desktop(operator, tmp_path)
    fwd = str(_free_port())
    r = run("app", APP=app, FILE=file, FWD_PORT=fwd)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text()
    assert "ssm send-command --instance-ids i-0r --document-name AWS-RunShellScript" in calls
    assert (
        "ssm start-session --target i-0r --document-name AWS-StartPortForwardingSession --parameters "
        f'{{"portNumber":["{port}"],"localPortNumber":["{fwd}"]}}'
    ) in calls
    assert "s3 cp" not in calls  # app does not read the artifacts bucket
    script = _ssm_script(st)
    assert script.startswith(f"APP={app}\nFILE={file or chr(39) * 2}\nPORT={port}\nWAIT_S=300\n")
    if file:  # FILE is a variable in the script, never spliced into a command
        assert script.split("\n", 4)[4].count(file) == 0
    # one line, so that the UI's output column does not cut it mid-sentence (lib.sh desktop_busy)
    assert any(
        "while a browser tab shows the app the desktop counts as busy" in line
        and "IDLE_MINUTES" in line
        and "DESKTOP_HOURS still applies" in line
        for line in r.stdout.splitlines()
    )
    assert "its output appears when it is done" in r.stdout  # the Run Command's lines come at its end


def test_app_cds_forwards_8890_and_says_a_tab_does_not_hold_off_the_idle_stop(operator, tmp_path):
    run, st, log = _desktop(operator, tmp_path)
    fwd = str(_free_port())
    r = run("app", APP="cds", FWD_PORT=fwd)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f'{{"portNumber":["8890"],"localPortNumber":["{fwd}"]}}' in log.read_text()
    assert _ssm_script(st).startswith("APP=cds\nFILE=''\nPORT=8890\nWAIT_S=300\n")
    # CDS keeps no connection open between requests (lib.sh desktop_busy sees only a request in progress)
    assert "an open tab does not hold off the idle stop" in r.stdout and "counts as busy" not in r.stdout


def test_app_needs_a_running_desktop(operator, tmp_path):
    run, _st, log = _desktop(operator, tmp_path, running=False)
    r = run("app", APP="fiftyone", FWD_PORT=str(_free_port()))
    assert r.returncode == 1 and "no desktop running" in r.stderr and "send-command" not in log.read_text()


def test_app_stops_when_the_app_does_not_start(operator, tmp_path):
    run, _st, log = _desktop(
        operator,
        tmp_path,
        invocation_status="Failed",
        invocation_output="FAIL: fiftyone did not listen on 127.0.0.1:5151 within 300 s\t",
    )
    r = run("app", APP="fiftyone", FWD_PORT=str(_free_port()))
    assert r.returncode == 1 and "FAIL: fiftyone did not listen" in r.stdout and "did not start" in r.stderr
    assert "start-session" not in log.read_text()


def test_app_refuses_a_busy_forward_port(operator, tmp_path):
    run, _st, log = _desktop(operator, tmp_path)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        r = run("app", APP="fiftyone", FWD_PORT=str(busy.getsockname()[1]))
    assert r.returncode == 1 and "already in use" in r.stderr and "send-command" not in log.read_text()


# --- the Run Command script, run here against stubs ------------------------------------------------------------
@pytest.fixture
def desktop_box(operator, tmp_path):
    """The Run Command script, run as on the desktop against stubs. sudo runs with HOME = the fake /home/ubuntu."""
    run, st, _log = _desktop(operator, tmp_path)
    home = tmp_path / "home-ubuntu"
    stubs = tmp_path / "desk-bin"
    for d in (home / ".cache", home / "src/ncore", home / "venvs/ncore/bin", home / "venvs/fiftyone/bin", stubs):
        d.mkdir(parents=True, exist_ok=True)
    listen, table, calls = tmp_path / "listen", tmp_path / "ps-table", tmp_path / "desk-calls"
    table.write_text("")
    # a login shell's /etc/profile sets PATH on some hosts (Debian): the profile puts the stubs first again
    (home / ".bash_profile").write_text(f'export PATH="{stubs}:$PATH"\n')
    # ss: "<pid>" in the listen file = a listener on the port while that process lives
    write_exe(
        stubs,
        "ss",
        f'p=$(cat {listen} 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null || exit 0\n'
        f'echo "LISTEN 0 128 127.0.0.1:8888 0.0.0.0:* users:((\\"python\\",pid=$p,fd=3))"\n',
    )
    # ps -o args= / ppid= -p <pid>: from the table "<pid>|<ppid>|<args>", else the real ps
    write_exe(
        stubs,
        "ps",
        f"""
        pid="${{@: -1}}"; f=""; for a in "$@"; do case "$a" in args=|ppid=|sid=|comm=) f="$a" ;; esac; done
        line=$(grep "^$pid|" {table} | head -1)
        if [ -n "$line" ]; then
          case "$f" in
            args=) echo "$line" | cut -d'|' -f3- ;; ppid=) echo "$line" | cut -d'|' -f2 ;;
            comm=) basename "$(echo "$line" | cut -d'|' -f3 | cut -d' ' -f1)" ;;
          esac; exit 0
        fi
        exec /bin/ps "$@"
        """,
    )
    write_exe(
        stubs,
        "sudo",
        f"""
        echo "sudo $*" >> {calls}
        while [ $# -gt 0 ]; do case "$1" in -u) shift 2 ;; -H) shift ;; *) break ;; esac; done
        exec env HOME={home} "$@"
        """,
    )
    # setsid: its own session, as on the desktop
    write_exe(
        stubs,
        "setsid",
        f'exec {sys.executable} -I -c "import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])" "$@"\n',
    )
    write_exe(
        stubs, "pai-install", f'echo "pai-install $*" >> {calls}; echo "installed $1"; exit ${{FAKE_INSTALL_RC:-0}}\n'
    )
    # FAKE_APP_DIES: the app ends before it listens. FAKE_APP_SILENT: it stays up without listening
    started = tmp_path / "started"
    app_body = (
        f'echo "app $(pwd) $0 $*" >> {calls}; echo $$ >> {started}; echo "app started"\n'
        f'[ -n "${{FAKE_APP_DIES:-}}" ] && exit 3\n[ -n "${{FAKE_APP_SILENT:-}}" ] && exec sleep 30\n'
        f"echo $$ > {listen}; exec sleep 30\n"
    )
    write_exe(home / "venvs/ncore/bin", "python", app_body)
    write_exe(home / "venvs/fiftyone/bin", "fiftyone", app_body)
    write_exe(stubs, "pai-fiftyone", app_body)
    # pai-cds up publishes the port and ends. curl: CDS's /health
    write_exe(
        stubs,
        "pai-cds",
        f'echo "pai-cds $*" >> {calls}; echo "CDS: up"\n'
        f"sleep 30 >/dev/null 2>&1 & echo $! > {listen}; echo $! >> {started}\n",
    )
    write_exe(stubs, "curl", f'echo "curl $*" >> {calls}; printf %s "${{FAKE_CURL_CODE:-200}}"\n')
    procs: list[int] = []

    def remote(app="ncore", file="/mnt/runs/nurec/r1/pai_a.json", **env):
        """Run bin/desktop.sh app (fake aws), then the script it sent, as root would on the desktop."""
        r = run("app", APP=app, FILE=file, FWD_PORT=str(_free_port()))
        assert r.returncode == 0, r.stderr
        script = json.loads(st.read_text())["ssm"][-1]
        script = script.replace("WAIT_S=300\n", "WAIT_S=6\n", 1)
        e = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "PAI_APP_HOME": str(home), **env}
        out = subprocess.run(["bash", bash_script(script)], env=e, capture_output=True, text=True, timeout=60)
        return out

    def listener(args, ppid=1):
        """A process that listens on the port with these ps arguments, detached so that kill -0 finds no zombie."""
        pid = int(
            subprocess.run(["bash", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"], capture_output=True, text=True).stdout
        )
        procs.append(pid)
        listen.write_text(str(pid))
        with table.open("a") as f:
            f.write(f"{pid}|{ppid}|{args}\n")
        return pid

    box = type(
        "Box",
        (),
        {
            "remote": staticmethod(remote),
            "listener": staticmethod(listener),
            "home": home,
            "calls": calls,
            "listen": listen,
            "mnt": tmp_path,
            "started": started,
        },
    )
    yield box
    pid = listen.read_text().strip() if listen.exists() else ""
    more = [int(x) for x in started.read_text().split()] if started.exists() else []
    for p in procs + more + ([int(pid)] if pid.isdigit() else []):
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_run_command_installs_and_starts_the_app_as_ubuntu_on_loopback(desktop_box):
    out = desktop_box.remote(app="fiftyone", file="")
    assert out.returncode == 0, out.stdout + out.stderr
    calls = desktop_box.calls.read_text()
    assert "sudo -u ubuntu -H bash -lc" in calls and "pai-install fiftyone" in calls
    assert "sudo -u ubuntu -H env PAI_APP=fiftyone" in calls
    assert re.search(
        r"app \S+ \S+/venvs/fiftyone/bin/fiftyone app launch --remote --address 127\.0\.0\.1 --port 5151 "
        r"--wait -1",
        calls,
    ), calls
    assert "app: fiftyone listens on 127.0.0.1:" in out.stdout
    ra, pid, _boot = (desktop_box.home / ".cache/pai-app-5151.run").read_text().split(" ")
    assert ra == "fiftyone" and pid.strip() == desktop_box.listen.read_text().strip()
    log = (desktop_box.home / ".cache/pai-app-fiftyone.log").read_text()
    assert "installed fiftyone" in log and "app started" in log


def test_run_command_starts_fiftyone_review_with_pai_fiftyone(desktop_box):
    """FiftyOne review is pai-fiftyone app: FiftyOne with the review plugin."""
    out = desktop_box.remote(app="fiftyone-review", file="")
    assert out.returncode == 0, out.stdout + out.stderr
    calls = desktop_box.calls.read_text()
    assert "pai-install fiftyone-review" in calls and re.search(r"^app \S+ \S+/pai-fiftyone app$", calls, re.M), calls


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_run_command_reuses_a_running_app_and_restarts_ncore_vis_for_another_file(desktop_box):
    # `sudo -u ubuntu -H test -r <FILE>`: the path exists only on the desktop, so a stub test says it is readable
    write_exe(desktop_box.mnt / "desk-bin", "test", "exit 0\n")
    f1, f2 = "/mnt/runs/nurec/r1/pai_a.json", "/mnt/runs/nurec/r2/pai_b.json"
    vis = "/home/ubuntu/venvs/ncore/bin/python tools/ncore_vis/cli.py --host 127.0.0.1 --port 8888 v4 --component-group"
    old = desktop_box.listener(f"{vis} {f1}")
    out = desktop_box.remote(file=f1)
    assert out.returncode == 0 and "ncore_vis already shows" in out.stdout, out.stdout
    assert "pai-install" not in (desktop_box.calls.read_text() if desktop_box.calls.exists() else "")
    out = desktop_box.remote(file=f2)
    assert out.returncode == 0, out.stdout
    assert "shows another file: restarting it" in out.stdout and not _alive(old)
    calls = desktop_box.calls.read_text()
    assert f"sudo -u ubuntu kill -s TERM -- {old}" in calls  # root signals the app as ubuntu (ubuntu's processes only)
    assert (
        "pai-install ncore" in calls
        and f"tools/ncore_vis/cli.py --host 127.0.0.1 --port 8888 v4 --component-group {f2}" in calls
    )
    assert "/src/ncore " in calls  # started in ~/src/ncore


def test_run_command_never_stops_another_program_on_the_port(desktop_box):
    """It names the other program by pid and executable only: its command line can carry a token, and SSM keeps the
    Run Command's output."""
    write_exe(desktop_box.mnt / "desk-bin", "test", "exit 0\n")
    other = desktop_box.listener(
        "/home/ubuntu/venvs/lab/bin/jupyter-lab --port 8888 --IdentityProvider.token=s3cr3t-T0KEN"
    )
    out = desktop_box.remote()
    assert out.returncode == 1 and _alive(other)
    assert f"used by another program (pid {other}, jupyter-lab): stop it there first" in out.stdout
    assert "sudo ss -ltnp 'sport = :8888'" in out.stdout
    assert "s3cr3t" not in out.stdout + out.stderr and "--port 8888" not in out.stdout


def test_run_command_uses_a_fiftyone_started_on_the_desktop(desktop_box):
    started_there = desktop_box.listener(
        "/home/ubuntu/venvs/fiftyone/bin/python .../fiftyone/server/main.py --port 5151"
    )
    out = desktop_box.remote(app="fiftyone-review", file="")
    assert out.returncode == 0 and "started on the desktop): using it as it is" in out.stdout
    assert "review plugin is there only if" in out.stdout and _alive(started_there)


def test_run_command_reports_the_end_of_the_log_when_the_app_dies(desktop_box):
    out = desktop_box.remote(app="fiftyone", file="", FAKE_APP_DIES="1")
    assert out.returncode == 1 and "fiftyone ended before it listened" in out.stdout
    assert "  | app started" in out.stdout  # the end of ~/.cache/pai-app-fiftyone.log
    assert "sudo -u ubuntu tail -n 30" in desktop_box.calls.read_text()  # read with ubuntu's rights, not root's


def test_run_command_stops_an_app_that_does_not_listen_in_time(desktop_box):
    """Left running, it would bind the port later next to the next attempt's copy, and the run file would point at a
    dead pid."""
    out = desktop_box.remote(app="fiftyone", file="", FAKE_APP_SILENT="1")
    assert out.returncode == 1 and "fiftyone did not listen on 127.0.0.1:5151 within 6 s (stopped it)" in out.stdout
    (pid,) = [int(x) for x in desktop_box.started.read_text().split()]
    assert _gone(pid, 10), "the app that did not listen still runs"
    assert not (desktop_box.home / ".cache/pai-app-5151.run").exists()
    assert f"sudo -u ubuntu kill -s TERM -- -{pid} {pid}" in desktop_box.calls.read_text()  # its process group


def test_run_command_stops_when_ubuntu_cannot_read_the_file(desktop_box):
    write_exe(desktop_box.mnt / "desk-bin", "test", "exit 1\n")
    out = desktop_box.remote()
    assert out.returncode == 1 and "ubuntu cannot read /mnt/runs/nurec/r1/pai_a.json" in out.stdout
    assert "pai-install" not in (desktop_box.calls.read_text() if desktop_box.calls.exists() else "")


def _cds_installed(box, *, licence=True):
    (box.home / "pai-cds").mkdir(exist_ok=True)
    (box.home / "pai-cds/compose.json").write_text("{}")
    if licence:
        (box.home / ".config/pai").mkdir(parents=True, exist_ok=True)
        (box.home / ".config/pai/cds-licence-accepted").write_text("accepted\n")


def _calls(box) -> str:
    return box.calls.read_text() if box.calls.exists() else ""


def test_run_command_starts_cds_with_pai_cds_up_only_once_installed(desktop_box):
    """pai-install cds asks the operator to accept licence terms, so the Run Command never runs it."""
    for licence in (None, False):
        if licence is False:
            _cds_installed(desktop_box, licence=False)
        out = desktop_box.remote(app="cds", file="")
        assert out.returncode == 1 and "CDS is not installed on the desktop" in out.stdout, out.stdout
        assert "in the DCV session" in out.stdout and "pai-install cds" in out.stdout
        assert "pai-cds up" not in _calls(desktop_box) and "pai-install" not in _calls(desktop_box)
    _cds_installed(desktop_box)
    out = desktop_box.remote(app="cds", file="")
    assert out.returncode == 0 and "app: cds listens on 127.0.0.1:8890" in out.stdout, out.stdout + out.stderr
    calls = _calls(desktop_box)
    assert "sudo -u ubuntu -H bash -lc" in calls and "pai-cds up" in calls and "pai-install" not in calls
    assert "CDS: up" in (desktop_box.home / ".cache/pai-app-cds.log").read_text()


def test_run_command_uses_a_running_cds_and_never_stops_another_program(desktop_box):
    _cds_installed(desktop_box)
    other = desktop_box.listener("/home/ubuntu/venvs/lab/bin/jupyter-lab --port 8890")
    out = desktop_box.remote(app="cds", file="")
    assert out.returncode == 1 and f"used by another program (pid {other}, jupyter-lab)" in out.stdout and _alive(other)
    proxy = desktop_box.listener(
        "/usr/bin/docker-proxy -proto tcp -host-ip 127.0.0.1 -host-port 8890 "
        "-container-ip 172.18.0.5 -container-port 8890"
    )
    out = desktop_box.remote(app="cds", file="")
    assert out.returncode == 0 and "app: CDS already runs (pai-cds) on 127.0.0.1:8890" in out.stdout, out.stdout
    assert "-H Host: localhost http://127.0.0.1:8890/health" in _calls(desktop_box) and "pai-cds up" not in _calls(
        desktop_box
    )
    out = desktop_box.remote(app="cds", file="", FAKE_CURL_CODE="000")  # published, but the API is not ready yet
    assert out.returncode == 0 and "pai-cds up" in _calls(desktop_box) and _alive(proxy), out.stdout


# --- one table of apps, ports and the file format everywhere ---------------------------------------------------
def test_apps_ports_and_file_format_agree_everywhere():
    """The `app` forward tests check bin/desktop.sh's own port table."""
    assert (
        da.APPS == cli_desktop.APPS == {"fiftyone": 5151, "fiftyone-review": 5151, "ncore": 8888, "cds": 8890}
    )  # the UI's too
    cds_port = re.search(r"^CDS_PORT=(\d+)", (ROOT / "scripts/desktop/bin/pai-cds").read_text(), re.M)
    assert cds_port and int(cds_port.group(1)) == da.APPS["cds"], "pai-cds serves on another port"
    # the page that opens is one the UI links to (its own line, only on 127.0.0.1)
    for app, page in da.PAGES.items():
        assert ui._APP_URL_LINE.fullmatch(f"APP_URL=http://127.0.0.1:{da.APPS[app]}{page}"), app
    fmt = r"^/mnt/(runs|cache)/[A-Za-z0-9._/@+=-]+\.json$"  # '=': a run folder of the layout form
    assert da.FILE_RE.pattern == ui._APP_FILE.pattern == fmt
    sh = re.findall(r"^(?:APP_FILE_)?RE=['\"]?(.+?)['\"]?$", DESKTOP_SH.read_text(), re.M)
    assert sh == [fmt, fmt], "bin/desktop.sh checks FILE with another pattern"
    js = re.search(r"\bAPP_FILE = /(.+)/;", page_js(ui))
    assert js and js.group(1).replace("\\/", "/") == fmt, "the UI's page checks FILE with another pattern"


def _fiftyone_db(text: str) -> set[str]:
    return set(re.findall(r'FIFTYONE_DATABASE_DIR=[^\n]*?(\$HOME/[^"\s}]+)', text))


def test_pai_ui_binds_loopback_and_shares_desktop_app_s_ports_and_fiftyone_database():
    """desktop app then uses a FiftyOne that pai-ui started. Both open the database that pai-fiftyone loads into."""
    pai_ui = PAI_UI.read_text()
    binds = re.findall(r"--(?:address|host) (\S+) --port (\d+)", pai_ui)
    assert binds and {h for h, _ in binds} == {"127.0.0.1"} and UNSPECIFIED not in pai_ui, binds
    assert {int(p) for _, p in binds} == {da.APPS["fiftyone"], da.APPS["ncore"]}
    (loads,) = _fiftyone_db((ROOT / "scripts/desktop/bin/pai-fiftyone").read_text())
    assert _fiftyone_db(pai_ui) == _fiftyone_db(heredoc(DESKTOP_SH.read_text(), "APP_START", "START")) == {loads}
