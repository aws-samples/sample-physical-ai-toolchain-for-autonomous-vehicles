#!/usr/bin/env python3
"""desktop_app.py — the CLI's desktop app: a GPU desktop web app (FiftyOne, ncore_vis, CDS) in the local browser.

  APP=fiftyone|fiftyone-review|ncore|cds [FILE=/mnt/runs/…/pai_<clip>.json] [PORT=5151|8888|8890] [OPEN=0]
  bin/desktop_app.py  → APP_URL=http://127.0.0.1:<PORT>/ (cds: …/v1/docs)

The child bin/desktop.sh app starts the app on the desktop and the SSM port forward to FWD_PORT; the browser opens
this proxy on 127.0.0.1:PORT (by default the app's own port, so the app looks local). The apps have no login, so the
gates are the loopback listener, the proxy's cross-site checks and the operator's IAM: any local process can reach
the port. Responses get no-store, so confidential images stay out of the disk cache, and no CSP, because a CSP breaks
the apps (docs/desktop.md).
"""

from __future__ import annotations

import http.client
import http.server
import os
import re
import runpy
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The command name for hints, by path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
LoopbackHTTPServer = runpy.run_path(str(ROOT / "pipeline_cli/core/loopback.py"))["LoopbackHTTPServer"]
HOST = "127.0.0.1"  # do not change (docs/desktop.md)
# The same ports as bin/desktop.sh app and pai-ui. No CVAT: it would show PhysicalAI-AV derived data in this browser
# (docs/design/desktop-search-and-labels.md D10 and "Licence and deployment questions" item 12; use it in the DCV
# session).
APPS = {"fiftyone": 5151, "fiftyone-review": 5151, "ncore": 8888, "cds": 8890}
# The name in Host and Origin upstream (default HOST): CDS's traefik (scripts/desktop/pai-cds-rules.yml) answers only
# localhost.
UPSTREAM_HOST = {"cds": "localhost"}
# The page that opens (default /): CDS's Swagger page
PAGES = {"cds": "/v1/docs"}
# = APP_FILE_RE in bin/desktop.sh; valid_file also refuses ..
FILE_RE = re.compile(r"^/mnt/(runs|cache)/[A-Za-z0-9._/@+=-]+\.json$")
# Tests patch this; no environment variable replaces it
DESKTOP_SH = ROOT / "bin" / "desktop.sh"
CHUNK = 64 << 10
CONNECT_TIMEOUT_S = 30
FORWARD_WAIT_S = 2400  # wait for the first pai-install (the SSM Run Command limit is 1800 seconds)
STOP_WAIT_S = 10
WATCHDOG_GRACE_S = 5

# Hop-by-hop headers, and the headers that are dropped or set again
HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
DROP_REQUEST = HOP | {
    "host",
    "origin",
    "referer",
    "expect",
    "if-none-match",
    "if-modified-since",
    "if-match",
    "if-unmodified-since",
    "if-range",
}
DROP_RESPONSE = HOP | {
    "etag",
    "last-modified",
    "expires",
    "cache-control",
    "pragma",
    "age",
    "x-content-type-options",
    "referrer-policy",
}
SECURITY_HEADERS = (
    ("Cache-Control", "no-store"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
)
# RFC 9110 token. A value must not add a line to the WebSocket handshake, which is built as text.
_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_BAD_VALUE = re.compile(r"[\r\n\x00]")
# A line break in a response header (obsolete line folding): a proxy joins the lines with a space (RFC 9112, 5.2)
_FOLD = re.compile(r"[ \t]*[\r\n\x00]+[ \t]*")
_LENGTH = re.compile(r"[0-9]{1,15}")  # Content-Length (refuses the +2, 2_0 and spaces that int() accepts)

# Stops the forward if this process dies. $1 = the child's process group, $2 = the grace in 0.1 s (never script
# text). Only this process holds its stdin's write end, so the pipe closes however this process ends (SIGKILL, a
# crash): without "done", it sends TERM, then KILL.
WATCHDOG = r"""
[ "$(cat)" = done ] && exit 0
for sig in TERM KILL; do
    kill -s "$sig" -- "-$1" 2>/dev/null || exit 0
    n=0
    while [ "$n" -lt "$2" ]; do
        kill -s 0 -- "-$1" 2>/dev/null || exit 0
        sleep 0.1
        n=$((n + 1))
    done
done
exit 0
"""


def valid_file(path: str) -> bool:
    # fullmatch: with re.match, $ also matches before a trailing newline
    return bool(FILE_RE.fullmatch(path or "")) and ".." not in path and len(path) <= 512


def port_busy(port: int) -> bool:
    """Does something listen on port at 127.0.0.1 or ::1 (localhost can resolve to either)?"""
    for family, addr in ((socket.AF_INET, HOST), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex((addr, port)) == 0:
                    return True
        except OSError:
            continue
    return False


def free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def accepts(port: int) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=1):
            return True
    except OSError:
        return False


class Proxy(LoopbackHTTPServer):
    daemon_threads = True
    port: int  # this proxy's port (the Host and Origin checks)
    app_port: int  # the app's port on the desktop
    app_host: str  # UPSTREAM_HOST
    fwd_port: int  # the local end of the SSM port forward

    def own_hosts(self) -> set[str]:
        return {f"{HOST}:{self.port}", f"localhost:{self.port}"}

    def own_origins(self) -> set[str]:
        return {f"http://{h}" for h in self.own_hosts()}


class Handler(http.server.BaseHTTPRequestHandler):
    server: Proxy
    protocol_version = "HTTP/1.1"
    # A request line that fails before its version is read still gets a status line, not a bare HTTP/0.9 body
    default_request_version = "HTTP/1.1"
    server_version = "pai-desktop-app"
    sys_version = ""

    def log_message(self, fmt, *args):  # do not print request lines (they only list data names)
        pass

    # --- Checks ---
    def _is_websocket(self) -> bool:
        return (
            "websocket" in (self.headers.get("Upgrade") or "").lower()
            and "upgrade" in (self.headers.get("Connection") or "").lower()
        )

    def _has_body(self) -> bool:
        return self.headers.get("Content-Length") not in (None, "", "0") or "Transfer-Encoding" in self.headers

    def _malformed(self) -> str | None:
        """Why the request is not forwarded (400): a length that the app could read another way, a header line where
        email.parser silently ends the headers (no colon, or a space before it), or bad characters."""
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) > 1:
            return "more than one Content-Length"
        if lengths and not _LENGTH.fullmatch(lengths[0]):
            return "a Content-Length that is not a plain number"
        if self.headers.defects:
            return "a header line this proxy cannot read"
        for k, v in self.headers.items():
            if not _TOKEN.match(k) or _BAD_VALUE.search(v):
                return "a header this proxy does not forward"
        return None

    def _refusal(self) -> str | None:
        """The reason to refuse, or None."""
        if self.headers.get("Host") not in self.server.own_hosts():
            return "its Host is not this address (DNS rebinding)"
        site = self.headers.get("Sec-Fetch-Site")
        # Same-site: only a top-level page GET (a link from the CLI's ui on 127.0.0.1:8765)
        navigation = (
            self.command == "GET"
            and self.headers.get("Sec-Fetch-Mode") == "navigate"
            and self.headers.get("Sec-Fetch-Dest") == "document"
        )
        if site and site not in ("same-origin", "none") and not (site == "same-site" and navigation):
            return f"it comes from another site (Sec-Fetch-Site: {site})"
        origin = self.headers.get("Origin")
        needs_origin = self._is_websocket() or self._has_body() or self.command not in ("GET", "HEAD")
        if (origin is not None or needs_origin) and origin not in self.server.own_origins():
            return "its Origin is not this address"
        return None

    # --- Send ---
    def _reply(self, status: int, text: str) -> None:
        body = (text + "\n").encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in SECURITY_HEADERS:
            self.send_header(k, v)
        self.send_header("Content-Security-Policy", "default-src 'none'")  # only for this proxy's own texts
        if self.close_connection:  # an HTTP/1.1 client must not send more on a closed socket
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):  # noqa: ARG002
        """The standard library's errors (501, 505, 414, 431, 400) with the headers of other responses, then close."""
        self.close_connection = True
        short = self.responses.get(code, ("Error",))[0]
        self._reply(code, f"{code} {message or short}.")

    def handle_expect_100(self):
        """Refuse before any 100 Continue (browsers do not send Expect)."""
        why = self._refusal()
        if why:
            self._refuse(why)
            return False
        return super().handle_expect_100()

    def _refuse(self, why: str) -> None:
        self.close_connection = True
        self._reply(
            403,
            f"Refused: {why}. Open http://{HOST}:{self.server.port}/ by typing it in the address bar "
            f"(or from {CLI} ui).",
        )

    def _upstream_headers(self, length: int | None = None) -> list[tuple[str, str]]:
        """The headers for the app; length replaces the client's Content-Length text."""
        app = f"{self.server.app_host}:{self.server.app_port}"
        out = [("Host", app)]
        drop = set(DROP_REQUEST) | {"content-length"}
        drop |= {t.strip().lower() for t in (self.headers.get("Connection") or "").split(",")} - {"upgrade"}
        for k, v in self.headers.items():
            if k.lower() not in drop:
                out.append((k, v))
        if length is not None:
            out.append(("Content-Length", str(length)))
        if self.headers.get("Origin"):  # our own (checked): send the app's
            out.append(("Origin", f"http://{app}"))
        return out

    def _location(self, value: str) -> str:
        """An absolute Location of the app, pointed at this proxy."""
        for h in (f"http://{HOST}:{self.server.app_port}", f"http://localhost:{self.server.app_port}"):
            if value == h or value.startswith(h + "/"):
                # The browser's own name (_refusal passes only ours)
                return f"http://{self.headers['Host']}" + value[len(h) :]
        return value

    def _dispatch(self) -> None:
        why = self._refusal()
        if why:
            self._refuse(why)
            return
        bad = (
            "a bad request target"
            if not self.path.startswith("/") or _BAD_VALUE.search(self.path)
            else self._malformed()
        )
        if bad:
            self.close_connection = True
            self._reply(400, f"Bad request: {bad}.")
            return
        try:
            if self._is_websocket():
                self._websocket()
            else:
                self._forward()
        # The browser closed the connection, or the forward, the desktop or the app ended (IncompleteRead)
        except (OSError, http.client.HTTPException):
            self.close_connection = True

    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _dispatch

    # --- HTTP: stream without buffering ---
    def _forward(self) -> None:
        if "Transfer-Encoding" in self.headers:
            self.close_connection = True
            self._reply(411, "Send a Content-Length (chunked request bodies are not forwarded).")
            return
        given = self.headers.get("Content-Length")
        left = int(given) if given is not None else 0  # _malformed checked the text (digits only)
        up = http.client.HTTPConnection(HOST, self.server.fwd_port, timeout=CONNECT_TIMEOUT_S)
        try:
            try:
                up.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
                for k, v in self._upstream_headers(left if given is not None else None):
                    up.putheader(k, v)
                up.endheaders()
                while left > 0:
                    chunk = self.rfile.read(min(CHUNK, left))
                    if not chunk:
                        break
                    up.send(chunk)
                    left -= len(chunk)
                up.sock.settimeout(None)  # server-sent events last a long time
                r = up.getresponse()
            except (OSError, http.client.HTTPException) as e:
                self.close_connection = True
                self._reply(
                    502,
                    f"The forward to the desktop did not answer ({type(e).__name__}). It ends when the "
                    f"desktop stops; run {CLI} desktop app again.",
                )
                return
            self._stream(r)
        finally:
            up.close()

    def _stream(self, r: http.client.HTTPResponse) -> None:
        # http.client reads a chunked response as chunked: its Content-Length would not match the body
        length = None if r.chunked else r.getheader("Content-Length")
        no_body = self.command == "HEAD" or r.status in (204, 304) or 100 <= r.status < 200
        # No length (server-sent events): chunked, or for HTTP/1.0 a close marks the end
        chunked = not no_body and length is None and self.request_version == "HTTP/1.1"
        if not no_body and length is None and not chunked:
            self.close_connection = True
        self.send_response_only(r.status, r.reason)  # Server and Date come from the app
        for k, v in r.getheaders():
            lk = k.lower()
            if lk in DROP_RESPONSE or lk.startswith("access-control-") or (lk == "content-length" and r.chunked):
                continue
            v = _FOLD.sub(" ", v)  # http.client keeps the line breaks
            self.send_header(k, self._location(v) if lk == "location" else v)
        for k, v in SECURITY_HEADERS:
            self.send_header(k, v)
        if not r.getheader("X-Frame-Options"):
            self.send_header("X-Frame-Options", "SAMEORIGIN")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        elif self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        sent = 0
        while not no_body:
            data = r.read1(CHUNK)
            if not data:
                break
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
            sent += len(data)
        if chunked:
            self.wfile.write(b"0\r\n\r\n")
        if length is not None and not no_body and sent != int(length):
            self.close_connection = True  # a cut response: no next request on this connection

    # --- WebSocket: rewrite and pass the handshake, then join the two sockets ---
    def _websocket(self) -> None:
        self.close_connection = True
        try:
            up = socket.create_connection((HOST, self.server.fwd_port), timeout=CONNECT_TIMEOUT_S)
        except OSError as e:
            self._reply(502, f"The forward to the desktop did not answer ({type(e).__name__}).")
            return
        try:
            head = [f"{self.command} {self.path} HTTP/1.1"]
            for k, v in self._upstream_headers():
                head.append(f"{k}: {v}")
            head += ["Connection: Upgrade", f"Upgrade: {self.headers.get('Upgrade')}"]
            up.sendall(("\r\n".join(head) + "\r\n\r\n").encode("latin-1"))
            buf = b""
            while b"\r\n\r\n" not in buf:
                data = up.recv(CHUNK)
                if not data or len(buf) > (64 << 10):
                    self._reply(502, "The app closed the WebSocket handshake.")
                    return
                buf += data
            raw, rest = buf.split(b"\r\n\r\n", 1)
            lines = re.sub(r"\r\n[ \t]+", " ", raw.decode("latin-1")).split("\r\n")
            out = [_FOLD.sub(" ", lines[0])]
            for line in lines[1:]:
                k = line.split(":", 1)[0].strip().lower()
                if k in DROP_RESPONSE - {"connection", "upgrade"} or k.startswith("access-control-"):
                    continue
                out.append(_FOLD.sub(" ", line))
            out += [f"{k}: {v}" for k, v in SECURITY_HEADERS]
            self.connection.sendall(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + rest)
            up.settimeout(None)
            if lines[0].split(" ")[1:2] != ["101"]:
                self._pipe(up, self.connection)  # the body of a response that refused the handshake
                return
            t = threading.Thread(target=self._client_to_upstream, args=(up,), daemon=True)
            t.start()
            self._pipe(up, self.connection)
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            t.join(5)
        finally:
            up.close()

    def _client_to_upstream(self, up: socket.socket) -> None:
        # rfile may hold bytes after the handshake
        try:
            while True:
                data = self.rfile.read1(CHUNK)
                if not data:
                    break
                up.sendall(data)
        except OSError:
            pass
        try:
            up.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    @staticmethod
    def _pipe(src: socket.socket, dst: socket.socket) -> None:
        try:
            while True:
                data = src.recv(CHUNK)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass


def make_proxy(port: int, app_port: int, fwd_port: int, app_host: str = HOST) -> Proxy:
    """The proxy on 127.0.0.1:port (0: a free port). app_host is HOST or localhost: the desktop's loopback."""
    if app_host not in (HOST, "localhost"):
        raise ValueError(f"app_host must be {HOST} or localhost")
    srv = Proxy((HOST, port), Handler)
    srv.port, srv.app_port, srv.app_host, srv.fwd_port = srv.server_address[1], app_port, app_host, fwd_port
    return srv


def group_gone(child: subprocess.Popen, timeout: float) -> bool:
    """Wait until the child's process group (bash → aws, session-manager-plugin) is empty."""
    end = time.monotonic() + timeout
    while True:
        child.poll()  # reap the leader: a zombie also counts in the group
        try:
            os.killpg(child.pid, 0)
        except (ProcessLookupError, PermissionError):
            # macOS gives EPERM for a group of zombies that another parent must reap: nothing runs
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.1)


def stop_child(child: subprocess.Popen) -> None:
    """SIGINT, SIGTERM, then SIGKILL to the child's group while anything is left: session-manager-plugin can outlive
    aws."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except (ProcessLookupError, PermissionError):  # as in group_gone
            break
        if group_gone(child, STOP_WAIT_S):
            break
    child.poll()


def usage(msg: str) -> int:
    print(f"ERROR: {msg}", file=sys.stderr)
    print(
        f"usage: {CLI} desktop app fiftyone|fiftyone-review|ncore|cds [--file /mnt/runs/stage=<dir>/dt=<dt>/run_id=<run>/…/pai_<clip>.json] "
        "[--port …] [--no-open]",
        file=sys.stderr,
    )
    return 2


def start_watchdog(child: subprocess.Popen) -> subprocess.Popen:
    """WATCHDOG in another session, out of reach of Ctrl-C, SIGHUP and the child's group signals. No output, so it
    does not hold the CLI ui's pipe open."""
    return subprocess.Popen(
        ["sh", "-c", WATCHDOG, "_", str(child.pid), str(int(WATCHDOG_GRACE_S * 10))],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def release_watchdog(dog: subprocess.Popen) -> None:
    """After the stop: "done", so the watchdog never signals the stopped group's number."""
    try:
        dog.stdin.write(b"done")
        dog.stdin.close()
    except OSError:
        pass
    try:
        dog.wait(5)
    except subprocess.TimeoutExpired:
        dog.kill()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        return usage("no arguments: settings come from the environment (APP, FILE, PORT, OPEN)")
    env = os.environ
    app, file = env.get("APP") or "", env.get("FILE") or ""
    if app not in APPS:
        return usage("APP must be fiftyone, fiftyone-review, ncore or cds")
    if app == "ncore" and not valid_file(file):
        return usage(
            "FILE must be an NCore v4 component group under /mnt/runs or /mnt/cache, e.g. "
            "/mnt/runs/stage=<dir>/dt=<dt>/run_id=<run>/…/pai_<clip>.json (letters, digits and ._/@+=- only, no ..)"
        )
    if app != "ncore" and file:
        return usage("FILE is for APP=ncore only")
    port_s, open_s = env.get("PORT") or str(APPS[app]), env.get("OPEN") or "1"
    if not port_s.isdigit() or not 1024 <= int(port_s) <= 65535:
        return usage("PORT must be 1024-65535")
    if open_s not in ("0", "1"):
        return usage("OPEN must be 0 or 1")
    port = int(port_s)
    url = f"http://{HOST}:{port}{PAGES.get(app, '/')}"
    # Before anything starts on the desktop
    if port_busy(port):
        print(
            f"ERROR: 127.0.0.1:{port} (or localhost on ::1) is already in use: another {CLI} desktop app, or a local "
            f"server (lsof -nP -iTCP:{port} -sTCP:LISTEN). Stop it, or run {CLI} desktop app {app} --port <free port> "
            f"in a terminal ({CLI} ui always uses the app's own port)",
            file=sys.stderr,
        )
        return 1
    if env.get("DRY_RUN") == "1":
        how = " with pai-cds up (CDS must be installed: pai-install cds in the DCV session)" if app == "cds" else ""
        print(
            f"DRY_RUN: would start {app}{' on ' + file if file else ''} on the desktop's {HOST}:{APPS[app]}{how} "
            f"(bin/desktop.sh app, SSM), forward it and serve {url}; nothing was started",
            flush=True,
        )
        return 0
    fwd = free_port()
    try:
        srv = make_proxy(port, APPS[app], fwd, UPSTREAM_HOST.get(app, HOST))
    except OSError as e:
        print(f"ERROR: cannot listen on {HOST}:{port}: {e} (PORT=…)", file=sys.stderr)
        return 1
    stop = threading.Event()
    # Another parent means the CLI or its ui died: stop, nobody can send Disconnect
    parent = os.getppid()

    def on_signal(signum, frame):  # noqa: ARG001
        stop.set()

    def stopping() -> bool:
        if os.getppid() != parent:
            stop.set()
        return stop.is_set()

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)
    # Its own process group: a stop also reaches session-manager-plugin
    child = subprocess.Popen(
        ["bash", str(DESKTOP_SH), "app"],
        cwd=ROOT,
        env={**env, "APP": app, "FILE": file, "FWD_PORT": str(fwd)},
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    dog = start_watchdog(child)
    code, serving = 0, False
    try:
        deadline = time.monotonic() + FORWARD_WAIT_S
        while not stopping():
            if child.poll() is not None:
                print(
                    f"ERROR: bin/desktop.sh app ended (exit {child.returncode}) before the forward came up",
                    file=sys.stderr,
                )
                return child.returncode or 1
            if accepts(fwd):
                break
            if time.monotonic() > deadline:
                print(f"ERROR: the forward did not come up in {FORWARD_WAIT_S} s", file=sys.stderr)
                return 1
            stop.wait(0.5)
        if stopping():
            return 0
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        serving = True
        print(f"APP_URL={url}", flush=True)
        print(
            f"  {app} on the desktop, through the SSM port forward and a guarded proxy on {HOST}:{port} only. "
            "The data shown is confidential: keep it on this screen. While it is open anything on this computer "
            "can reach the port (the app has no login). Ctrl-C closes it.",
            flush=True,
        )
        if open_s == "1":
            webbrowser.open(url)
        while not stopping() and child.poll() is None:
            stop.wait(0.5)
        if not stop.is_set():
            print(f"the SSM port forward ended (exit {child.returncode}): run {CLI} desktop app again", file=sys.stderr)
            code = 1
        return code
    finally:
        if serving:
            srv.shutdown()
        srv.server_close()
        stop_child(child)
        release_watchdog(dog)


if __name__ == "__main__":
    sys.exit(main())
