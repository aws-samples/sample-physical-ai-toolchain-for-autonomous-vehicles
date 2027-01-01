"""Text from S3, Batch and Logs before a terminal or the UI shows it: escapes stripped, secrets redacted, account
IDs masked, a confidential run's result lines withheld. The CLI and the UI share these patterns."""

from __future__ import annotations

import os
import re

_SECRET_VALUES = [
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "hf_…(redacted)"),
    (re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}"), "nvapi-…(redacted)"),
    (re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b"), r"\1…(redacted)"),
    (re.compile(r"(authToken=)[A-Za-z0-9_-]+"), r"\1…(redacted)"),  # the DCV URL of bin/desktop.sh connect
    (
        re.compile(
            r"(?i)\b((?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|NGC_API_KEY|NGC_KEY|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|"
            r"DCV_TOKEN|PASSWORD|DOCKER_PAT)\s*[=:]\s*[\"']?)[^\s\"']+"
        ),
        r"\1…(redacted)",
    ),
]
# An env var whose name marks its value as a secret
SECRET_NAME = re.compile(
    r"(?i)token|secret|password|passwd|credential|api_?key|access_?key|key_?id|(?<![a-z0-9])pat(?![a-z0-9])"
)
# A UUID's last 12 digits follow a - and stay
_ACCT_IN_ARN = re.compile(r"\b(arn:aws[a-z-]*:[a-z0-9-]*:[a-z0-9-]*:)\d{8}(\d{4})(?=:)")
_ACCT_BARE = re.compile(r"(?<![\w-])\d{8}(\d{4})(?![\w-])")
# CSI and OSC sequences, then the C0 / C1 controls but \t and \n
_ESCAPES = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b.?")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def redact(text: str) -> str:
    for pattern, repl in _SECRET_VALUES:
        text = pattern.sub(repl, text)
    return text


def for_terminal(text: str) -> str:
    """Strip escapes and controls (but \\n and \\t), then redact secrets."""
    return redact(_CONTROL.sub("", _ESCAPES.sub("", text)))


def one_line(value, n: int = 300) -> str:
    """for_terminal on one line of at most n characters, for a table cell."""
    return for_terminal(str(value)).replace("\n", " ").replace("\t", " ")[:n]


def mask_arns(text: str) -> str:
    """Mask the account ID of every ARN. A bare 12-digit number stays (a size, a count)."""
    return _ACCT_IN_ARN.sub(r"\1••••••••\2", text)


def mask_account(text: str) -> str:
    """Mask every account ID, also a bare one (the page's maskErr has the same form)."""
    return _ACCT_BARE.sub(r"••••••••\1", mask_arns(text))


def mask_home(text: str, home: str | None = None) -> str:
    """The home folder as ~, so the UI does not show the user's name.
    Run it after for_terminal: an escape can split the folder."""
    home = (os.path.expanduser("~") if home is None else home).rstrip("/")
    if not home:
        return text
    return re.sub(rf"(?<![\w.-]){re.escape(home)}(?![\w.-])", "~", text)


# AlpaSim's result lines: a metrics line (anywhere: a log record puts its time first) and an eval table line (a box
# character first, after a compose prefix). A horizontal rule and the cause arrows of uv and pip ("╰─▶") stay. A light
# vertical or a rounded corner (a rich panel) is a table line only inside a table (flywheel-ops D9)
_COMPOSE = re.compile(r"^[\w.-]+\s*\|\s?")
_TABLE = re.compile(r"\s*(?![├└╰]─*[▶>])[│┃┆┇┊-╋║-╰]")
_PANEL = re.compile(r"\s*[│╭╮╰╯]")
_BOTTOM = re.compile(r"\s*[└┕┖┗╘╙╚]")
# A decimal cell between two verticals is a value row, also when the table state misses the table (a read inside it)
_CELL = re.compile(r"[│┃║]\s*[-+]?\d+\.\d+[^│┃║]*[│┃║]")
_METRICS = "Aggregated metrics for "
# The Alpamayo drivers' reasoning text is about the scene: a confidential run withholds it. It can span lines, so
# metrics_after sets a depth that no } closes
_REASONING = "Chain-of-Causation: "
_OPEN_TEXT = 1 << 20
# A wrapped metrics dict goes on: a line that starts with one of these, or any line while a { is open (a wrap can cut
# a key). A blank line or a new log record ends it
_CONTINUED = re.compile(r"[\s{}'\d]")
_RECORD = re.compile(
    r"\s*(?:\[?\d{4}-\d{2}-\d{2}[T ])?\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]?\s*(?:\[[\w.]+\]\s*)*\[?"
    r"(?:INFO|WARNING|WARN|ERROR|DEBUG|CRITICAL)\b"
)
# AlpaSim's eval metrics (the runner, the minADE scorer, scripts/flywheel/metric_contract.json): a decimal a few
# characters after one is its value, anywhere in the line (fail closed)
EVAL_METRICS = (
    r"collision_\w*",
    r"(?:lateral_)?dist_to_gt_\w*",
    r"left_corridor_\w*",
    r"frame_quality_\w*",
    r"(?:gt_)?dist_traveled_m",
    r"offroad\w*",
    r"wrong_lane",
    r"progress\w*",
    r"min_distance_\w*",
    r"plan_deviation",
    r"open_loop_collision",
    r"img_is_black",
    r"safety_monitor_triggered",
    r"eval_relevant",
    r"duration_frac_\w*",
    r"min_ade(?:@[\d.]+s(?:\(\w*\))?)?\w*",
    r"min_fde\w*",
    r"minADE\w*",
    r"minFDE\w*",
)
_METRIC_VALUE = re.compile(rf"(?<![\w-])(?:{'|'.join(EVAL_METRICS)})[:=|\s'\"]{{0,6}}[-+]?\d+\.\d+")


def _raw_parts(line: str) -> list[str]:
    """The \\r parts of a line, without escapes and controls, so `pai runs logs` and --follow decide alike."""
    return [_CONTROL.sub("", p) for p in _ESCAPES.sub("", line).split("\r")]


def _parts(line: str) -> list[str]:
    """_raw_parts without the docker compose prefix."""
    return [_COMPOSE.sub("", p, count=1) for p in _raw_parts(line)]


def _box(part: str, in_table: bool) -> bool:
    """A box character first, but a panel's (│ ╭ ╮ ╰ ╯) only inside a table."""
    return bool(_TABLE.match(part)) and (in_table or not _PANEL.match(part))


def result_line(line: str, in_table: bool = False, continued: bool = False, open_: bool = False) -> bool:
    """Whether a log line is an AlpaSim result line. continued and open_ come from metrics_after, in_table from
    table_after."""
    if any(  # the prefix too
        _METRICS in p or _REASONING in p or _METRIC_VALUE.search(p) or _CELL.search(p) for p in _raw_parts(line)
    ):
        return True
    return any((continued and _goes_on(p, open_)) or _box(p, in_table) for p in _parts(line))


def _goes_on(part: str, open_: bool = False) -> bool:
    return bool(part.strip() and (open_ or _CONTINUED.match(part)) and not _RECORD.match(part))


def _braces(text: str) -> int:
    return text.count("{") - text.count("}")


def metrics_after(line: str, continued: bool, depth: int = 0) -> tuple[bool, int]:
    """(continued, depth) for the next line: whether it can go on with a metrics or reasoning line, and the { open."""
    parts = _parts(line)
    marked = [p.partition(_METRICS)[2] for p in parts if _METRICS in p]
    if marked:
        return True, max(0, _braces(marked[-1]))
    if any(_REASONING in p for p in parts):
        return True, _OPEN_TEXT
    if continued and any(_goes_on(p, depth > 0) for p in parts):
        return True, max(0, depth + sum(_braces(p) for p in parts))
    return False, 0


def table_after(line: str, state):
    """The table state after this line: True from a box line that is no panel's to the bottom-left corner (a progress
    line inside keeps it open), "maybe" from a read inside a log to the first line that is no box line, else False."""
    parts = _parts(line)
    if any(_BOTTOM.match(p) for p in parts):
        return False
    if state is True or any(_box(p, False) for p in parts):
        return True
    return "maybe" if state and any(_box(p, True) for p in parts) else False


class Results:
    """One log's lines, with one withheld line per block of result lines of a confidential run.
    confidential: a bool, or a function called once, at the first result line, so a log without one reads nothing
    more. One object per log, so a block across --follow reads is withheld once."""

    def __init__(self, confidential, withheld: str, inside: bool = False):
        self._decide, self._known, self._block, self._withheld = confidential, None, False, withheld
        self._table, self._continued, self._depth = False, False, 0
        if inside:
            self.inside()

    def inside(self) -> None:
        """The next lines start inside the log (--tail, a follow from the last MiB): a table or a metrics dict may be
        open (fail closed)."""
        self._table, self._continued = "maybe", True

    def _confidential(self) -> bool:
        if self._known is None:
            got = self._decide() if callable(self._decide) else self._decide
            if got is None:  # the run ID is not known yet: withhold, ask again
                return True
            self._known = bool(got)
        return self._known

    def __call__(self, lines: list[str]) -> list[str]:
        out = []
        for line in lines:
            hit = result_line(line, bool(self._table), self._continued, self._depth > 0)
            self._table = table_after(line, self._table)
            self._continued, self._depth = metrics_after(line, self._continued, self._depth)
            if hit and self._confidential():
                if not self._block:
                    out.append(self._withheld)
                self._block = True
                continue
            self._block = False
            out.append(line)
        return out

    def line(self, text: str) -> str:
        """One stream line (its \\n kept) through for_terminal and Results, for core.runner's show=."""
        end = "\n" if text.endswith("\n") else ""
        return "".join(for_terminal(x) + end for x in self([text.removesuffix("\n")]))


def results(text: str, confidential, withheld: str, inside: bool = False) -> str:
    """A log text through Results."""
    return "\n".join(Results(confidential, withheld, inside)(text.split("\n")))
