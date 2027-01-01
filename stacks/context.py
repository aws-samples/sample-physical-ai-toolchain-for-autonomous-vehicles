"""The rules of the app's -c values: each function returns the parsed value or stops the synth with a message that
names the pai.toml setting. Standard library only, so the tests check the rules without a synth."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping

from stacks import config
from stacks.constants import BUCKET_NAMESPACE_UNSUPPORTED_REGIONS
from stacks.network import AZ_NAME_RE

Get = Callable[[str], object]


def ctx_bool(get: Get, name: str, default: bool | None) -> bool | None:
    """true / false in any case, or a boolean; missing or empty gives default. Any other value stops the synth, so a
    typo does not give the default."""
    v = get(name)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ValueError(f"{config.label(name)} = {config.toml_value(v)}: expected true or false")


def solution_adoption_metrics(get: Get, environ: Mapping[str, str]) -> bool:
    """On unless [global] solution_adoption_metrics = false in pai.toml, or PAI_SOLUTION_ADOPTION_METRICS=false."""
    on = ctx_bool(get, "solutionAdoptionMetrics", True)
    v = environ.get("PAI_SOLUTION_ADOPTION_METRICS", "")
    if v and v.lower() not in ("true", "false"):
        raise ValueError(f"PAI_SOLUTION_ADOPTION_METRICS={v}: expected true or false")
    return on and v.lower() != "false"


def items(value) -> list[str]:
    """A comma list: "a, b,,c" -> ["a", "b", "c"]; a missing value gives []."""
    return [t.strip() for t in str(value or "").split(",") if t.strip()]


def ctx_days(get: Get, name: str) -> int | None:
    """Days, 1 or more; missing or empty gives None."""
    v = get(name)
    if v is None or v == "":
        return None
    if (
        isinstance(v, bool)
        or not (isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"[0-9]+", v)))
        or int(v) < 1
    ):
        raise ValueError(f"{config.label(name)} = {config.toml_value(v)}: expected a whole number of days, 1 or more")
    return int(v)


def ctx_whole(get: Get, name: str, low: int, high: int, unit: str) -> int:
    """A whole number from low to high: a billing guard has no value that turns it off. Missing or empty gives the
    setting's default."""
    v = get(name)
    if v is None or v == "":
        return config.BY_CTX[name].default
    if (
        isinstance(v, bool)
        or not (isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"[0-9]+", v)))
        or not low <= int(v) <= high
    ):
        raise ValueError(
            f"{config.label(name)} = {config.toml_value(v)}: expected a whole number of {unit}, {low}-{high}"
        )
    return int(v)


def ctx_log_days(get: Get, name: str, default: int, allowed: Collection[int]) -> int:
    """A log retention in days, one of allowed (what CloudWatch Logs accepts); missing or empty gives default."""
    days = ctx_days(get, name)
    if days is None:
        return default
    if days not in allowed:
        raise ValueError(
            f"{config.label(name)} = {days}: not a retention that CloudWatch Logs accepts "
            f"(days: {', '.join(map(str, allowed))})"
        )
    return days


# The anonymise job's model files (pinned in stacks/pins.py ANON_MODEL_SHA256)
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def sha256_override(value, name: str) -> str | None:
    """A model sha256 override, or None for the pin."""
    if value is not None and not (isinstance(value, str) and SHA256_RE.fullmatch(value)):
        raise ValueError(
            f"{config.label(name)}: not the sha256 of the model file (64 lowercase hex); leave it out to use the "
            "pinned value in stacks/pins.py (model setup: docs/components.md, face and licence-plate "
            "anonymisation)"
        )
    return value


RAW_READER_RE = re.compile(r"arn:aws[a-z-]*:iam::\d{12}:role/[\w+=,.@/-]+")


def raw_readers(value) -> list[str]:
    """-c rawReaders: the IAM role ARNs that can read the restricted payloads."""
    readers = items(value)
    if bad := [r for r in readers if not RAW_READER_RE.fullmatch(r)]:
        raise ValueError(
            f"{config.label('rawReaders')}: not an IAM role ARN (arn:aws:iam::<account>:role/<name>): {', '.join(bad)}"
        )
    return readers


GPU_REGION_RE = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-\d")
MAX_GPU_REGIONS = 2


def gpu_regions(value, cli_region: str | None) -> list[str | None]:
    """-c gpuRegions: 1 or 2 distinct regions, primary first. Missing or empty gives the CDK CLI's region (None when it
    resolves none)."""
    if value in (None, ""):
        return [cli_region]
    rs = items(value)
    bad = [r for r in rs if not GPU_REGION_RE.fullmatch(r)]
    if bad:
        raise ValueError(f"{config.label('gpuRegions')} = {config.toml_value(rs)}: not a region name: {', '.join(bad)}")
    if not 1 <= len(rs) <= MAX_GPU_REGIONS or len(set(rs)) != len(rs):
        raise ValueError(
            f"{config.label('gpuRegions')} = {config.toml_value(rs)}: expected 1-{MAX_GPU_REGIONS} distinct regions "
            "(the pipeline runs in 1-2 regions)"
        )
    return rs


def check_bucket_namespace(regions: Iterable[str | None]) -> None:
    """S3 does not offer the buckets' account regional namespace in some regions: the synth stops there, before a
    deploy fails on the first bucket."""
    if no_ns := sorted({r for r in regions if r in BUCKET_NAMESPACE_UNSUPPORTED_REGIONS}):
        raise ValueError(
            f"{', '.join(no_ns)}: the S3 account regional namespace of the buckets (names ending in -an) is "
            "not available in this region; deploy the stacks in another region"
        )


def lake_fill(auto_caption: bool, hyperpod_captions: bool, lake_cache_fill: bool) -> bool:
    """Whether app.py makes PhysicalAiAutoLakeCacheFill: while a caption path runs, as a caption is stored only after
    the text guardrail, whose word lists it fills."""
    if not lake_cache_fill and (auto_caption or hyperpod_captions):
        path = (
            "[stages.captions] enabled (-c autoCaption)"
            if auto_caption
            else "the HyperPod captions ([stages.hyperpod] lake or lake_bucket)"
        )
        raise ValueError(
            f"-c lakeCacheFill=false ([tools.lake-cache-fill] enabled = false) with {path}: a caption job stores a "
            "caption only after the text guardrail, whose word lists PhysicalAiAutoLakeCacheFill fills. Keep "
            "[tools.lake-cache-fill] enabled, or turn off [stages.captions] enabled and [stages.hyperpod] lake and "
            "lake_bucket"
        )
    return auto_caption or hyperpod_captions


AZ_ID_RE = re.compile(r"(?P<code>[a-z]+\d+)-az\d+")  # use1-az3
_AZ_ID_WORDS = {"gov": "g", "central": "c"}


def az_id_code(region: str) -> str:
    """The prefix of an AZ ID (us-east-1 -> use1, ap-northeast-1 -> apne1, us-gov-west-1 -> usgw1)."""
    parts = region.split("-")
    words = [_AZ_ID_WORDS.get(w) or re.sub(r"(north|south|east|west)", lambda m: m.group(1)[0], w) for w in parts[1:-1]]
    return parts[0] + "".join(words) + parts[-1]


def skip_az_entries(value, region: str | None, gpu_regions: list[str | None]) -> tuple[list[str], list[str]]:
    """(AZ names, AZ IDs) of -c s3filesSkipAzs for one GPU region. An entry of no GPU region stops the synth, so a
    typo is not dropped."""
    names, ids, bad = [], [], []
    for z in items(value):
        if (m := AZ_NAME_RE.fullmatch(z)) and (m["region"] in gpu_regions or None in gpu_regions):
            if m["region"] == region or not region:
                names.append(z)
        elif (m := AZ_ID_RE.fullmatch(z)) and any(r and az_id_code(r) == m["code"] for r in gpu_regions):
            if region and az_id_code(region) == m["code"]:
                ids.append(z)
        else:
            bad.append(z)
    if bad:
        raise ValueError(
            f"{config.label('s3filesSkipAzs')} = {config.toml_value(items(value))}: {', '.join(bad)} is not an AZ "
            f"name or AZ ID of a GPU region ({', '.join(r or '<CLI region>' for r in gpu_regions)}). Use e.g. "
            "us-east-1e or use1-az3"
        )
    return names, ids
