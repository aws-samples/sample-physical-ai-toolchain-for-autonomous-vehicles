"""The HTTP server of the UI, on 127.0.0.1 only, with the Host / Origin / Sec-Fetch-Site checks. serve() is the one
entry: `pai ui` calls it."""

from __future__ import annotations

import contextlib
import http.server
import json
import math
import os
import re
import signal
import sys
import threading
import urllib.parse

from pipeline_cli.core import aws as core_aws, env as core_env, errors, hints, mask, prefixes, repo
from pipeline_cli.core.errors import BadKey
from pipeline_cli.core.loopback import LoopbackHTTPServer
from pipeline_cli.lib import recording
from pipeline_cli.lib.sfn import IMPROVE_MACHINE, LIBRARY_MACHINE, MACHINE_STAGE, OUTER_MACHINE
from pipeline_cli.lib.store import count_stale, fresh_reads, shared_reads
from pipeline_cli.ui.common import _VALUE_CTRL, QS, aws_paths, aws_profile, step_word
from pipeline_cli.ui.app import App, PARTS, SHARED_S, vew_url
from pipeline_cli.ui.app_common import STATIC, throttle_text
from pipeline_cli.ui.media import ahead_view, video_answer
from pipeline_cli.ui.results_cosmos import C3

HOST = "127.0.0.1"  # do not change (docs/pipeline-ui.md)
DEFAULT_PORT = 8765
# Contract key → name on the page, as undeployed ones have no readable name
MACHINE_LABELS = {
    **{k: step_word(s) for k, s in MACHINE_STAGE.items()},
    "loop-state-machine-arn": "NuRec and AlpaSim loop",
    IMPROVE_MACHINE: "Improve loop",
    LIBRARY_MACHINE: "Scenario library batch",
    OUTER_MACHINE: "Flywheel Outer loop",
    "transfer-state-machine-arn": "Transfer batch",
    "caption-state-machine-arn": "Clip captions",
    "anonymise-state-machine-arn": "Face and plate blur",
    "embed-state-machine-arn": "Search index (embed)",
}
CHUNK = 256 << 10
CALLS_EVERY_S = 60
# The reads behind a decision answer only what AWS says now (lib/store.py fresh_reads): every POST, and the GETs that
# a start's confirmation or a Start button reads. The Cache page's fill is a POST, so it needs no row here
FRESH_GETS = {
    "/api/launch/command",
    "/api/flywheel/decision",
    "/api/search/command",
    "/api/export/promote",
    "/api/desktop/status",
    "/api/desktop/online",
}
# Every tab reads these on each redraw, and a running run's page its Lineage every 15 s: a kept value up to SHARED_S
# old answers them, so all tabs share one read of each key (lib/store.py shared_reads)
SHARED_GETS = {
    "/api/pipeline",
    "/api/flywheel",
    "/api/other",
    "/api/overview",
    "/api/activity",
    "/api/desktops",
    "/api/lineage",
}
# No pipeline state: their polls do not keep the keep-warm loop reading (App.touch)
LOCAL_GETS = {"/api/launches", "/api/checks", "/api/agent", "/api/object/ahead"}
# An idle page (js/api.js IDLE_AFTER_MS) sends it: its reads do not keep the keep-warm loop reading
IDLE_HEADER = "X-Pai-Idle"
# Each App method refuses without --operate, but check_run (a read)
POST = {
    "/api/launch": "launch",
    "/api/launch/stop": "launch_stop",
    "/api/ingest": "ingest",
    "/api/search": "search",
    "/api/desktop": "desktop_action",
    "/api/checks/run": "check_run",
    "/api/cache/fill": "cache_fill",
    "/api/lineage": "lineage_build",
    "/api/export/promote": "promote_export",
    "/api/desktop/open": "desktop_open",
    "/api/runs/cancel": "run_cancel",
    "/api/search/save": "search_save",
    "/api/flywheel/decide": "flywheel_decide",
    "/api/flywheel/review/save": "flywheel_review",
    "/api/flywheel/continue": "flywheel_continue",
}

TRACKER_HOLES = ("dir", "run_id")

# Gone is a 404: a reload does not fix it
_GONE = {
    "ExecutionDoesNotExist": "This execution no longer exists in Step Functions (its history is kept for 90 days after "
    "it ends)",
    "StateMachineDoesNotExist": "This state machine no longer exists in Step Functions (its stack was destroyed or "
    "re-created)",
}


def aws_message(e: Exception) -> str:
    """The ClientError's Message, else the exception's text."""
    resp = getattr(e, "response", None)
    msg = resp.get("Error", {}).get("Message") if isinstance(resp, dict) else None
    return str(msg or e)


def tracker_template(v: str) -> str:
    """Check the --tracker-url template, else ValueError. No placeholder in the host, so a run folder's name never
    picks the host."""
    holes = re.findall(r"\{([^{}]*)\}", v)
    rest = re.sub(r"\{(?:dir|run_id)\}", "", v)
    if len(v) > 2048 or _VALUE_CTRL.search(v) or re.search(r"[\s\"'<>\\`^|]", v):
        raise ValueError("the template: no spaces, quotes or control characters (at most 2048 characters)")
    if set(holes) - set(TRACKER_HOLES) or "{" in rest or "}" in rest:
        raise ValueError("the template's only placeholders are {dir} and {run_id}")
    if not holes:
        raise ValueError("the template needs {run_id} (or {dir}) where the run goes")
    # http only on this machine: MLflow behind an SSM port forward (as scripts/track.py LOOPBACK_RE)
    loop = re.match(r"^http://(127\.0\.0\.1|localhost):(\d{1,5})(?=[/?#]|$)", v)
    if not v.startswith("https://") and not (loop and 1 <= int(loop.group(2)) <= 65535):
        raise ValueError("the template must start with https://, or http://127.0.0.1:<port> or http://localhost:<port>")
    rest_url = v[len("https://") :] if v.startswith("https://") else v[len("http://") :]
    host = re.split(r"[/?#]", rest_url, maxsplit=1)[0]
    if "@" in host:
        raise ValueError("the template: no user name before the host")
    if "{" in host:
        raise ValueError("the template: no placeholder in the host name")
    if not host:
        raise ValueError("the template needs a host name after https://")
    return v


# --- HTTP --------------------------------------------------------------------------------------------------------
PAGE_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self'; "
    "font-src 'self'; connect-src 'self'; frame-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
# Bundled libraries (vendor/, MIT) and fonts (fonts/: IBM Plex and Open Sans, OFL-1.1), pinned by SHA256SUMS
# (tests/test_pipeline_ui.py)
VENDOR_JS = ("chart.umd.min.js", "cytoscape.min.js", "cytoscape-dagre.min.js")
FONTS = (
    tuple(f"ibm-plex-sans-latin-{w}-normal.woff2" for w in (300, 400, 500, 600))
    + tuple(f"ibm-plex-mono-latin-{w}-normal.woff2" for w in (400, 500))
    + tuple(f"open-sans-{w}-normal.woff2" for w in (300, 400, 700))
)
# The server writes the theme into <html>, so the page has its look before the first paint. A new theme needs its CSS
# file (every theme variable of app.css), a row here and in the --theme choice of commands/ui.py
# (tests/test_pipeline_ui.py)
THEMES = ("cloudscape", "instrument")
DEFAULT_THEME = "cloudscape"
# the instrument theme is dark in every mode
MODES = ("auto", "light", "dark")
DEFAULT_MODE = "auto"
# The theme files that index.html loads. cloudscape-tokens.css is generated (tools/cloudscape_theme.py)
THEME_CSS = ("cloudscape-tokens.css", "cloudscape.css", "instrument.css")
# The masthead's triangle. index.html holds no http text, so the SVG with xmlns comes from here
FAVICON = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#006CE0" stroke-width="1.75" '
    b'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3L21.5 20.5H2.5Z"/>'
    b'<path d="M8.6 10H15.4M6.2 14.5H17.8M4.3 18H19.7"/></svg>'
)
JS = "text/javascript; charset=utf-8"
# tests/helpers.py page_js reads them as one text in this order. A module loads only with a JavaScript Content-Type
# (nosniff). Only this table is served
UI_MODULES = (
    "dom.js",
    "api.js",
    "parts.js",
    "graphs.js",
    "hits.js",
    "cams.js",
    "steps.js",
    "pipeline.js",
    "run.js",
    "ops.js",
    "flywheel.js",
    "bench.js",
    "pins.js",
    "data.js",
    "agent.js",
    "overview.js",
    "scenarios.js",
    "router.js",
)
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", JS),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    **{f"/themes/{n}": (f"themes/{n}", "text/css; charset=utf-8") for n in THEME_CSS},
    **{f"/js/{n}": (f"js/{n}", JS) for n in UI_MODULES},
    **{f"/vendor/{n}": (f"vendor/{n}", JS) for n in VENDOR_JS},
    **{f"/fonts/{n}": (f"fonts/{n}", "font/woff2") for n in FONTS},
}


def page_html(theme: str = DEFAULT_THEME, mode: str = DEFAULT_MODE) -> bytes:
    """index.html with the theme and mode on <html>, from THEMES and MODES only."""
    if theme not in THEMES or mode not in MODES:
        raise ValueError(f"the theme is one of {', '.join(THEMES)} and the mode one of {', '.join(MODES)}")
    html, tag = (STATIC / "index.html").read_bytes(), b'<html lang="en">'
    if html.count(tag) != 1:
        raise ValueError(f"index.html must have one {tag.decode()}")
    return html.replace(tag, f'<html lang="en" data-theme="{theme}" data-mode="{mode}">'.encode())


# A page that left before its answer was written: nothing went wrong
GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class Server(LoopbackHTTPServer):
    daemon_threads = True
    app: App
    port: int
    theme: str = DEFAULT_THEME
    mode: str = DEFAULT_MODE

    def handle_error(self, request, client_address):
        """Drop GONE quietly. Any other error keeps socketserver's traceback."""
        if isinstance(sys.exc_info()[1], GONE):
            return
        super().handle_error(request, client_address)


class Handler(http.server.BaseHTTPRequestHandler):
    server: Server
    # A request line that fails before its version is read still gets a status line and headers, not an HTTP/0.9 body
    default_request_version = "HTTP/1.1"
    server_version = "pipeline-ui"
    sys_version = ""

    def log_message(self, fmt, *args):  # no request lines (just keys); errors come from _error
        pass

    # --- Sending ---
    def _headers(self, status: int, ctype: str, length: int | None, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        # A page on another site that opened this one cannot re-navigate its fragment (#/launch/…)
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        hdrs = {"X-Frame-Options": "DENY", "Content-Security-Policy": PAGE_CSP, **(extra or {})}
        if self._stale is not None:
            # The kept values that a read in flight replaces, so the page reads again soon (js/api.js). While AWS
            # throttles, X-Pai-Throttled gives the seconds left instead
            wait = self.server.app.cache.backoff()
            hdrs["X-Pai-Refreshing"] = "0" if wait else str(len(self._stale))
            if wait:
                hdrs["X-Pai-Throttled"] = str(math.ceil(wait))
        for k, v in hdrs.items():
            if v is not None:
                self.send_header(k, v)
        self.end_headers()

    def _json(self, status: int, payload) -> None:
        body = self.server.app.mask_known(json.dumps(payload, default=str)).encode()
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _error(self, status: int, msg: str) -> None:
        if status >= 500:
            print(f"error: {self.command} {urllib.parse.urlsplit(self.path).path}: {msg}", file=sys.stderr)
        with contextlib.suppress(*GONE):  # the page left before its error was written
            self._json(status, {"error": mask.mask_account(msg)})

    # --- Request checks ---
    def _origin_ok(self) -> bool:
        port = self.server.port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in hosts:  # DNS rebinding
            return False
        # GET / opens from another site's link too: it holds no data, and X-Frame-Options and CSP keep it out of
        # frames. The rest only from the same origin
        site = self.headers.get("Sec-Fetch-Site")
        page = self.command == "GET" and urllib.parse.urlsplit(self.path).path == "/"
        if site and site not in ("same-origin", "none") and not page:
            return False
        if self.command == "POST":
            if self.headers.get("Origin") not in {f"http://{h}" for h in hosts}:
                return False
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return False
        return True

    _stale: set | None = None  # count_stale()'s keys while an /api/ request runs

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch()

    def _dispatch(self) -> None:
        if not self._origin_ok():
            # A reload sends the same Sec-Fetch-Site. Only a typed address (none) passes
            self._error(
                403,
                "Refused because this tab was opened from another site. Click the address bar and press "
                "Enter, or type http://127.0.0.1:%d/ into a new tab." % self.server.port,
            )
            return
        url = urllib.parse.urlsplit(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query, keep_blank_values=True).items()}
        app = self.server.app
        if not url.path.startswith("/api/"):
            self._serve(app, url, q)
            return
        if self.command != "GET" or (url.path not in LOCAL_GETS and self.headers.get(IDLE_HEADER) != "1"):
            app.touch()
        fresh = self.command == "POST" or url.path in FRESH_GETS
        shared = self.command == "GET" and url.path in SHARED_GETS
        with (
            fresh_reads() if fresh else shared_reads(SHARED_S) if shared else contextlib.nullcontext(),
            count_stale() as stale,
        ):
            self._stale = stale
            try:
                self._serve(app, url, q)
            finally:
                self._stale = None

    def _serve(self, app: App, url: urllib.parse.SplitResult, q: dict) -> None:
        try:
            if self.command == "GET" and url.path == "/favicon.svg":
                self._headers(200, "image/svg+xml", len(FAVICON))
                self.wfile.write(FAVICON)
            elif self.command == "GET" and url.path in STATIC_FILES:
                name, ctype = STATIC_FILES[url.path]
                # The page's ?mode= wins over --mode
                mode = q.get("mode") if q.get("mode") in MODES else self.server.mode
                body = page_html(self.server.theme, mode) if url.path == "/" else (STATIC / name).read_bytes()
                self._headers(200, ctype, len(body))
                self.wfile.write(body)
            elif self.command == "GET":
                self._get(app, url.path, q)
            else:
                # A negative length would read until the client closes; every route takes one JSON object
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= 65536:
                    raise BadKey("Content-Length must be 0-65536 (body too large or negative)")
                req = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(req, dict):
                    raise BadKey("body must be a JSON object")
                if url.path in POST:
                    self._json(200, getattr(app, POST[url.path])(req))
                else:
                    self._error(404, "not found")
        except GONE:
            pass
        except Exception as e:  # noqa: BLE001
            # The library's refusals first (core/errors.py), then AWS's error codes
            status, code = errors.status(e), core_aws.code(e)
            if status:
                self._error(status, str(e))
            elif core_aws.throttled(e):
                app.cache.note_throttle()
                self._error(503, throttle_text(e))
            elif code in ("AccessDenied", "AccessDeniedException", "403", "UnauthorizedOperation"):
                self._error(403, f"{code}: these credentials cannot read this (bucket policy or IAM)")
            elif code in ("NoSuchKey", "404", "NotFound"):
                self._error(404, "no such object")
            elif code in _GONE:
                self._error(404, _GONE[code])
            elif code == "ResourceNotFoundException":
                self._error(404, f"This no longer exists in AWS: {aws_message(e)[:300]}")
            elif code:
                self._error(502, f"{code}: {aws_message(e)[:300]}")
            else:
                self._error(500, f"{type(e).__name__}: {str(e)[:300]}")

    def _get(self, app: App, path: str, q: dict) -> None:
        where = q.get("b", "gpu")
        if where not in prefixes.BUCKETS:  # once, before any App call: the session takes a region name as well
            raise BadKey("b must be gpu or lake")
        if path == "/api/config":
            # The launch spec comes read-only too: launch() refuses the launch itself. js/cams.js reads camera_views in
            # output names
            self._json(
                200,
                {
                    "operate": app.operate,
                    "region": app.aws.region,
                    "src_region": app.aws.src_region,
                    "buckets": {w: b for b, w in app.bucket_names().items()},
                    **app.health(),
                    "steps": app.steps(),
                    "parts": PARTS,
                    "machine_labels": MACHINE_LABELS,
                    "launch": app.launch_spec(),
                    "cli": repo.cli_name(),
                    "aws_flags": app.aws_flags(),
                    "aws_paths": aws_paths(),
                    "operate_cmd": app.operate_cmd,
                    "vew_url": vew_url(),
                    "camera_views": C3.VIEWS,
                    "cameras": list(QS.clip_index.NCORE_CAMERAS),
                },
            )
        elif path == "/api/health":
            self._json(200, app.health(fresh=q.get("fresh") == "1"))
        elif path == "/api/statemachine":
            self._json(200, app.statemachine(q.get("key", "")))
        elif path == "/api/activity":
            days = q.get("days", "14")
            if not days.isdigit():
                raise BadKey("days must be a number")
            self._json(200, app.activity(int(days)))
        elif path == "/api/pipeline":
            if q.get("refresh") == "light":
                app.cache.expire_changing()
            elif q.get("refresh") == "1":  # also what the disk kept
                app.cache.clear(disk=True)
                app.final_texts.clear()
                app.final_results.clear()
                app.forget_videos()
            self._json(200, app.pipeline())
        elif path == "/api/step":
            self._json(200, app.step(q.get("id", "")))
        elif path == "/api/overview":
            self._json(200, app.overview())
        elif path == "/api/runs":
            rs = app.runs(q.get("dir", ""), where)  # dir and b are checked here
            more = app.executions_more(rs)
            # On copies, as the listing is cached. Only with drives=1: one register read per run
            if q.get("drives") == "1":
                rs = [dict(r) for r in rs]
                app.add_drives(rs)
            if any(r.get("overdue") for r in rs):
                rs = [dict(r) for r in rs]
                app.add_logs(rs)
            self._json(
                200,
                {
                    "dir": q.get("dir"),
                    "bucket": where,
                    "runs": rs,
                    "folders": app.dir_folders(where, q["dir"]),
                    "truncated": app.runs_truncated(q["dir"], where),
                    "notes": app.list_notes(q["dir"], where),
                    "executions_more": {"newest": prefixes.EXEC_PAGE, "machines": more} if more else None,
                },
            )
        elif path == "/api/run":
            self._json(200, app.run(q.get("dir", ""), q.get("id", ""), where))
        elif path == "/api/other":
            self._json(200, app.other_dirs())
        elif path == "/api/list":
            self._json(200, app.browse(where, q.get("prefix", "")))
        elif path == "/api/clips":
            off = q.get("offset", "0")
            if not off.isdigit() or len(off) > 6:
                raise BadKey("offset: a whole number from 0")
            self._json(200, app.window_clips(q.get("prefix", ""), q.get("camera") or None, int(off)))
        elif path == "/api/clip":
            self._json(200, app.clip(q.get("key", "")))
        elif path == "/api/scenarios":
            self._json(200, app.scenarios())
        elif path == "/api/scenario":
            self._json(200, app.scenario(q.get("id", "")))
        elif path == "/api/lineage":
            self._json(200, app.lineage(where, q.get("dir", ""), q.get("id", "")))
        elif path == "/api/execution":
            self._json(200, app.execution(q.get("arn", "")))
        elif path == "/api/jobs":
            self._json(200, {"queue": q.get("queue"), "jobs": app.jobs(q.get("queue", ""))})
        elif path == "/api/job":
            self._json(200, app.job(q.get("id", "")))
        elif path == "/api/drive":
            self._json(200, app.drive(q.get("name", "")))
        elif path == "/api/drives":
            self._json(
                200,
                {
                    "drives": recording.drive_names(
                        app, q.get("vehicle") or None, q.get("month") or None, q.get("campaign") or None
                    )
                },
            )
        elif path == "/api/text":
            self._json(200, app.text(where, q.get("key", ""), q.get("tail") == "1"))
        elif path == "/api/html":
            body = app.html(where, q.get("key", ""))
            self._headers(
                200,
                "text/html; charset=utf-8",
                len(body),
                {
                    "X-Frame-Options": "SAMEORIGIN",
                    "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                    "frame-ancestors 'self'",
                },
            )
            self.wfile.write(body)
        elif path == "/api/object":
            self._object(app, where, q.get("key", ""))
        elif path == "/api/object/ahead":
            # How much of a video pai ui holds read ahead, never its bytes. Any turn not in media.TURNS reads as first
            self._json(200, ahead_view(app, where, q.get("key", ""), q.get("start") == "1", q.get("turn", "first")))
        elif path == "/api/desktops":
            self._json(200, {"operate": app.operate, **app.desktops()})
        elif path == "/api/desktop/status":
            self._json(200, app.desktop_status())
        elif path == "/api/desktop/online":
            # reads only: no SSH, nothing starts
            self._json(200, {"operate": app.operate, **app.desktop_online()})
        elif path == "/api/checks":
            self._json(200, app.checks_view())
        elif path == "/api/cache":
            self._json(200, app.cache_view(q.get("build", "")))
        elif path == "/api/launches":
            self._json(200, {"operate": app.operate, "launches": app.launches.list()})
        elif path == "/api/launch/command":
            # The command to copy, checked. The launch POST stays --operate
            try:
                req = json.loads(q.get("req") or "")
            except ValueError:
                raise BadKey("req: the launch request as JSON") from None
            self._json(200, app.launch_preview(req))
        elif path == "/api/search/command":
            # The same for a search
            try:
                req = json.loads(q.get("req") or "")
            except ValueError:
                raise BadKey("req: the search request as JSON") from None
            self._json(200, app.search_preview(req))
        elif path == "/api/lookup":
            # known kinds only (a read, so without --operate too)
            self._json(200, app.lookup(q.get("kind", "")))
        elif path == "/api/explain":
            self._json(200, app.explain(q.get("key", "")))
        elif path == "/api/pins":
            # S3 reads of the deployed pins.env copies and the upstream on the internet, kept 10 minutes (refresh=1
            # reads again). No POST route
            self._json(200, app.pins_view(refresh=q.get("refresh") == "1"))
        elif path == "/api/pins/copy":
            # n names a row of lib/pins.py DEPLOYED: no bucket or key comes from the request
            self._json(200, app.pins_copy(q.get("n", "")))
        elif path == "/api/export/promote":
            # a read. The copy is the POST, --operate only
            self._json(200, app.promote_view(q.get("id", "")))
        elif path == "/api/flywheel":
            self._json(200, app.flywheel_view())
        elif path == "/api/flywheel/component":
            self._json(200, app.flywheel_component(q.get("name", "")))
        elif path == "/api/flywheel/decision":
            # a read. Approve and Reject are POST /api/flywheel/decide, --operate only
            if "batch" in q:
                self._json(200, app.flywheel_plugin_decision(q.get("batch", ""), q.get("candidate", "")))
            else:
                self._json(200, app.flywheel_decision(q.get("gate", "")))
        elif path == "/api/flywheel/review":
            # a read. Save review is POST /api/flywheel/review/save, --operate only
            self._json(200, app.flywheel_review_view(q.get("run", "")))
        elif path == "/api/flywheel/compare":
            # a read. Its start is POST /api/flywheel/continue, --operate only
            self._json(200, app.flywheel_compare(q.get("run_a", ""), q.get("run_b", "")))
        elif path == "/api/flywheel/video":
            self._json(200, app.flywheel_video(q.get("prefix", "")))
        elif path == "/api/flywheel/exports":
            self._json(200, app.flywheel_exports())
        elif path == "/api/flywheel/export":
            # read as its trainer reads it
            self._json(200, app.flywheel_export(q.get("ref", "")))
        elif path == "/api/alpasim/steps":
            self._json(200, app.alpasim_steps(q.get("id", "")))
        elif path == "/api/alpasim/rollout":
            # 403 for a confidential scene
            self._json(200, app.alpasim_rollout(q.get("id", ""), q.get("clip", ""), q.get("rollout", "")))
        elif path == "/api/data/sources":
            self._json(200, app.data_sources())
        elif path == "/api/data/ncore":
            self._json(200, app.drive_ncore(q.get("source", ""), q.get("drive", "")))
        elif path == "/api/data/coverage":
            # odd: a file in the checkout or under the home folder (app_data.odd_path), else pai.toml [ui] odd_file
            self._json(200, app.data_coverage(q.get("odd")))
        elif path == "/api/agent":
            # local files only
            self._json(200, app.agent_view())
        elif path == "/api/bench":
            self._json(200, app.bench_suites())
        elif path == "/api/bench/board":
            self._json(200, app.bench_board(q.get("suite", ""), q.get("since", "")))
        elif path == "/api/bench/compare":
            # one subject: the same subject on both runs
            self._json(
                200,
                app.bench_compare(
                    q.get("run_a", ""),
                    q.get("run_b", ""),
                    tuple(s for s in (q.get("subject_a", ""), q.get("subject_b", "")) if s),
                ),
            )
        else:
            self._error(404, "not found")

    def _object(self, app: App, where: str, key: str) -> None:
        r = video_answer(app, where, key, self.headers.get("Range"), ahead=True)
        ctype = {**prefixes.VIDEO, **prefixes.IMAGE}[os.path.splitext(key.lower())[1]]
        extra = {"Accept-Ranges": "bytes", "Content-Security-Policy": "sandbox; default-src 'none'"}
        if r.get("ContentRange"):
            extra["Content-Range"] = r["ContentRange"]
        self._headers(206 if r.get("ContentRange") else 200, ctype, r.get("ContentLength"), extra)
        body = r["Body"]
        try:
            while True:
                chunk = body.read(CHUNK)
                if not chunk:
                    break
                self.wfile.write(chunk)
        finally:
            body.close()


def report_calls(aws: core_aws.Aws, stop: threading.Event, every: float = CALLS_EVERY_S) -> None:
    """Print the session's CallMeter line every `every` seconds until stop, unless it made no calls."""
    while not stop.wait(every):
        if line := aws.meter.line():
            print(line, flush=True)


def _interrupt(signum, frame):  # noqa: ARG001
    raise KeyboardInterrupt


def stop_on_signals() -> dict:
    """SIGTERM and SIGHUP end the server as Ctrl-C does, so serve's finally stops the launches: they run in sessions of
    their own, which the terminal's SIGHUP never reaches. Returns the handlers it replaced."""
    return {s: signal.signal(s, _interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}


def serve(
    env: core_env.Env,
    *,
    port: int | None = None,
    operate: bool = False,
    tracker: str | None = None,
    theme: str | None = None,
    mode: str | None = None,
) -> int:
    """Serve the UI on HOST:port until a stop signal, then stop what it started. Returns 1 when the port cannot be
    bound. Nothing here reads OPERATE, PORT or TRACKER_URL from the environment. Bad input raises ValueError before any
    AWS call."""
    port = DEFAULT_PORT if port is None else port
    if not 1024 <= port <= 65535:
        raise ValueError(f"the port is 1024-65535, not {port}")
    theme, mode = theme or DEFAULT_THEME, mode or DEFAULT_MODE
    page_html(theme, mode)
    tracker = tracker_template(tracker) if tracker else None
    if env.profile:  # the commands to copy name the session's profile (common.aws_profile reads it)
        os.environ["AWS_PROFILE"] = env.profile
    # Read-only clients: core.aws refuses every call that is not a read, and every secret read, before it is sent
    app = App(core_aws.session(env), operate=operate, tracker=tracker)
    # The read-only page's restart line, with --operate
    app.operate_cmd = hints.cmd(
        "ui",
        operate=True,
        port=None if port == DEFAULT_PORT else port,
        region=env.region,
        src_region=None if env.src_region == env.region else env.src_region,
        profile=aws_profile() or None,
        tracker_url=tracker,
        theme=None if theme == DEFAULT_THEME else theme,
        mode=None if mode == DEFAULT_MODE else mode,
    )
    try:
        httpd = Server((HOST, port), Handler)
    except OSError as e:
        print(f"cannot listen on {HOST}:{port}: {e}", file=sys.stderr)
        app.step_pool.shutdown(wait=False)
        app.row_pool.shutdown(wait=False)
        app.warm_pool.shutdown(wait=False)
        app.video_ahead.shutdown()
        app.pool.shutdown(wait=False)
        return 1
    httpd.app, httpd.port, httpd.theme, httpd.mode = app, port, theme, mode
    mode = "operate: starts runs after their dry run" if operate else "read-only"
    print(
        f"Pipeline UI: http://{HOST}:{port}/  ({mode}; REGION={env.region} SRC_REGION={env.src_region}; Ctrl-C stops)",
        flush=True,
    )
    if tracker:
        print(f"Open in tracker: {tracker}", flush=True)

    # Daemon threads: Ctrl-C does not wait for them
    def start() -> None:
        print(app.attach_disk(), flush=True)
        app.warm()

    threading.Thread(target=start, name="warm", daemon=True).start()
    warm_stop = threading.Event()
    threading.Thread(target=app.keep_warm, args=(warm_stop,), name="keep-warm", daemon=True).start()
    threading.Thread(target=report_calls, args=(app.aws, warm_stop), name="aws-calls", daemon=True).start()
    handlers = {}
    try:
        handlers = stop_on_signals()
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for sig, handler in handlers.items():  # the CLI's process goes on after serve returns
            signal.signal(sig, handler)
        warm_stop.set()
        app.launches.stop_all()
        app.checks.stop_all()
        httpd.server_close()
        app.step_pool.shutdown(wait=False, cancel_futures=True)
        app.row_pool.shutdown(wait=False, cancel_futures=True)
        app.warm_pool.shutdown(wait=False, cancel_futures=True)
        app.video_ahead.shutdown()
        app.pool.shutdown(wait=False, cancel_futures=True)
    return 0
