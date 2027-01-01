#!/usr/bin/env python3
"""usdz-graft-map.py: a copy of a NuRec run's scene with NVIDIA's map of the same drive.

Not a pipeline step. NVIDIA's map (clipgt/*.parquet + map.xodr) comes from NVIDIA's own annotations of the drives
that NVIDIA has labelled, not from NuRec. With the map and the drive the same, AlpaSim can run on NVIDIA's scene and
on this scene.

What it does:
  1. downloads output/*/artifacts/last.usdz of the NuRec run's folder (stacks/layout.py) from the
     artifacts bucket
  2. reads clipgt/*, map.xodr and rig_trajectories.json from NVIDIA's USDZ of the same drive
     (nvidia/PhysicalAI-Autonomous-Vehicles-NuRec, ranged reads — the donor file is not downloaded)
  3. writes a copy with the map added, NVIDIA's T_world_base (georeference the map needs), and a new
     scene_id (<scene_id>-nvmap) and uuid so it never collides with either original
  4. uploads it to experiments/nvmap/last.usdz of the run's folder

usage: bin/usdz-graft-map.py --nurec-run 01hz8q3m7k9v2x4n6p5r1s0wtd [--region us-east-2] [--release 26.04_release]
then:  launch alpasim --region … --driver alpamayo1_5 --scene-usdz s3://…/experiments/nvmap/last.usdz (the CLI)
"""

import argparse, io, json, os, runpy, shutil, subprocess, sys, tempfile, urllib.parse, urllib.request, uuid, zipfile
from pathlib import Path

HF_REPO = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec"
# repo.py is standard library only, so it loads by path
CLI = runpy.run_path(str(Path(__file__).resolve().parents[1] / "pipeline_cli/core/repo.py"))["cli_name"]()


def _layout():
    """stacks/layout.py by path (standard library only): the NuRec run's folder"""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "stacks" / "layout.py"
    spec = importlib.util.spec_from_file_location("_pai_layout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LAYOUT = _layout()


def aws(*a, region):
    r = subprocess.run(["aws", *a, "--region", region], text=True, capture_output=True)
    if r.returncode:
        sys.exit(f"aws {' '.join(a[:2])} failed: {r.stderr.strip()[-800:]}")
    return r.stdout.strip()


def gpu_bucket(region):
    """Artifacts bucket from the SSM contract (bin/lib/contract.sh: /pai-auto/artifacts/bucket)."""
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "contract.sh")
    r = subprocess.run(
        ["bash", lib, "get", "artifacts", "bucket"],
        text=True,
        capture_output=True,
        env={**os.environ, "PAI_REGION": region},
    )
    if r.returncode or not r.stdout.strip():
        sys.exit(f"PhysicalAiAutoBase not found in {region} (check --region / credentials)")
    return r.stdout.strip()


class SameHostAuth(urllib.request.HTTPRedirectHandler):
    """A redirect that keeps the Authorization header (an unredirected one, range_request) only on the same host: the
    Hub's own redirects (a renamed repository, a canonical path) keep the token, and its 302 to the CDN goes without."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        auth = req.unredirected_hdrs.get("Authorization")
        same = urllib.parse.urlsplit(newurl).hostname == urllib.parse.urlsplit(req.full_url).hostname
        if new is not None and auth and same:
            new.add_unredirected_header("Authorization", auth)
        return new


def _https_opener():
    """urlopen's handlers for https only (the proxy of the environment, redirects to the CDN, HTTP errors): the token
    goes in a header. It has no http, file, ftp or data handler, so UnknownHandler refuses a URL (or a redirect) of
    any other scheme."""
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        SameHostAuth(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    return opener


HTTPS = _https_opener()


def range_request(url, headers, rng):
    """A GET of one byte range. Authorization goes as an unredirected header: urllib copies the other headers to the
    host of a redirect, and the Hub answers with a 302 to its CDN, whose signed URL needs no token."""
    req = urllib.request.Request(url, headers={k: v for k, v in headers.items() if k.lower() != "authorization"})
    req.add_header("Range", rng)
    for k, v in headers.items():
        if k.lower() == "authorization":
            req.add_unredirected_header(k, v)
    return req


class RangeFile(io.RawIOBase):
    """Seekable read-only view of an HTTP object via Range requests (zip index + chosen entries only)."""

    def __init__(self, url, headers):
        self.url, self.h, self.pos = url, headers, 0
        r = HTTPS.open(range_request(url, headers, "bytes=0-0"))
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = range_request(self.url, self.h, f"bytes={self.pos}-{end}")
        data = HTTPS.open(req).read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def upload_sequential(path, bucket, key, region, part_mb=64, tries=5):
    """Multipart upload one part at a time: `aws s3 cp` sends parts in parallel, which can saturate a slow uplink
    (RequestTimeout on UploadPart). The bucket's default SSE-KMS applies. The file goes into a run folder that the
    run's end tagged already, so it gets the highest class itself (an untagged object matches no retention rule)."""
    tagging = f"{LAYOUT.PII_TAG}={LAYOUT.PII_CLASSES[0]}"
    up = json.loads(
        aws("s3api", "create-multipart-upload", "--bucket", bucket, "--key", key, "--tagging", tagging, region=region)
    )["UploadId"]
    parts, n = [], 0
    try:
        with open(path, "rb") as f, tempfile.TemporaryDirectory() as tmp:
            while chunk := f.read(part_mb << 20):
                n += 1
                part = os.path.join(tmp, "part")
                with open(part, "wb") as pf:
                    pf.write(chunk)
                for t in range(1, tries + 1):
                    r = subprocess.run(
                        [
                            "aws",
                            "s3api",
                            "upload-part",
                            "--bucket",
                            bucket,
                            "--key",
                            key,
                            "--part-number",
                            str(n),
                            "--upload-id",
                            up,
                            "--body",
                            part,
                            "--region",
                            region,
                        ],
                        text=True,
                        capture_output=True,
                    )
                    if r.returncode == 0:
                        break
                    print(f"  part {n}: attempt {t} failed ({r.stderr.strip()[-160:]})")
                else:
                    raise RuntimeError(f"part {n} failed {tries} times")
                parts.append({"PartNumber": n, "ETag": json.loads(r.stdout)["ETag"]})
                print(f"  part {n} uploaded ({n * part_mb} MiB)", flush=True)
        aws(
            "s3api",
            "complete-multipart-upload",
            "--bucket",
            bucket,
            "--key",
            key,
            "--upload-id",
            up,
            "--multipart-upload",
            json.dumps({"Parts": parts}),
            region=region,
        )
    except BaseException:
        subprocess.run(
            [
                "aws",
                "s3api",
                "abort-multipart-upload",
                "--bucket",
                bucket,
                "--key",
                key,
                "--upload-id",
                up,
                "--region",
                region,
            ],
            capture_output=True,
        )
        raise


def set_top_level(yaml_text, key, value):
    out, done = [], False
    for line in yaml_text.splitlines():
        if line.startswith(f"{key}:"):
            line, done = f"{key}: {value}", True
        out.append(line)
    if not done:
        sys.exit(f"metadata.yaml has no top-level '{key}:'")
    return "\n".join(out) + "\n"


def build(bucket, key, token, release, out_path, region):
    """Write out_path: the NuRec run's USDZ from s3://<bucket>/<key> plus the map entries of NVIDIA's USDZ of the
    same drive.
    The file is built as <out_path>.part and renamed when complete, so a failed build is never reused or uploaded."""
    with tempfile.TemporaryDirectory() as tmp:
        ours_path = os.path.join(tmp, "ours.usdz")
        print(f"download s3://{bucket}/{key}")
        aws("s3", "cp", f"s3://{bucket}/{key}", ours_path, "--only-show-errors", region=region)
        ours = zipfile.ZipFile(ours_path)
        meta = ours.read("metadata.yaml").decode()
        scene_id = next(l.split(":", 1)[1].strip() for l in meta.splitlines() if l.startswith("scene_id:"))
        clip = scene_id.split("_", 1)[-1].split("-nvmap")[0]
        donor_url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/sample_set/{release}/{clip}/{clip}.usdz"
        print(f"ours: {scene_id}  donor: {donor_url}")
        donor = zipfile.ZipFile(
            io.BufferedReader(RangeFile(donor_url, {"Authorization": f"Bearer {token}"}), buffer_size=1 << 20)
        )
        map_entries = [n for n in donor.namelist() if n.startswith("clipgt/") or n == "map.xodr"]
        if "map.xodr" not in map_entries:
            sys.exit("donor USDZ has no map.xodr")

        rig_ours = json.loads(ours.read("rig_trajectories.json"))
        rig_donor = json.loads(donor.read("rig_trajectories.json"))
        # T_world_base places the map: valid only if both reconstructions share the local frame
        off = [
            abs(rig_ours["world_to_nre"]["matrix"][i][3] - rig_donor["world_to_nre"]["matrix"][i][3]) for i in range(3)
        ]
        print(f"local-frame offset difference (m): {[round(x, 3) for x in off]}")
        if max(off) > 0.5:
            sys.exit("local frames differ by more than 0.5 m — the donor map would not line up")
        rig_ours["T_world_base"] = rig_donor["T_world_base"]

        new_id = f"{scene_id}-nvmap"
        meta = set_top_level(set_top_level(meta, "scene_id", new_id), "uuid", str(uuid.uuid4()))
        # stored (uncompressed) entries, like both originals
        part_path = out_path + ".part"
        with zipfile.ZipFile(part_path, "w", compression=zipfile.ZIP_STORED) as out:
            for info in ours.infolist():
                if info.filename == "metadata.yaml":
                    out.writestr(info.filename, meta)
                elif info.filename == "rig_trajectories.json":
                    out.writestr(info.filename, json.dumps(rig_ours))
                else:
                    with (
                        ours.open(info) as src,
                        out.open(zipfile.ZipInfo(info.filename, info.date_time), "w", force_zip64=True) as dst,
                    ):
                        shutil.copyfileobj(src, dst, 1 << 24)
            for n in map_entries:
                out.writestr(n, donor.read(n))
        os.replace(part_path, out_path)
    return new_id, len(map_entries)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nurec-run", required=True, help="a nurec run ID (its RUN_ID= line)")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"))
    ap.add_argument("--release", default="26.04_release", help="NuRec dataset release folder of the donor scene")
    ap.add_argument("--out", help="local path of the built USDZ (kept; default ~/Downloads/<run>-nvmap.usdz)")
    a = ap.parse_args()
    if not a.region:
        sys.exit("--region (or AWS_REGION) is required")

    try:
        _, a.nurec_run = LAYOUT.parse_run_ref(a.nurec_run, "nurec")
    except ValueError as e:
        sys.exit(f"--nurec-run: {e}")
    bucket = gpu_bucket(a.region)
    # The run folder whose output/ holds the scene
    folder = LAYOUT.run_prefix("nurec", a.nurec_run, "artifacts")
    r = subprocess.run(
        ["aws", "s3", "ls", f"s3://{bucket}/{folder}output/", "--recursive", "--region", a.region],
        text=True,
        capture_output=True,
    )
    key = next((l.split()[-1] for l in r.stdout.splitlines() if l.endswith("artifacts/last.usdz")), None)
    if not key:
        sys.exit(f"no artifacts/last.usdz under output/ of nurec run {a.nurec_run} in s3://{bucket}/")

    out_path = os.path.expanduser(a.out or f"~/Downloads/{a.nurec_run}-nvmap.usdz")
    dest_key = f"{folder}experiments/nvmap/last.usdz"
    dest = f"s3://{bucket}/{dest_key}"
    if os.path.exists(out_path):
        print(f"reusing {out_path} (delete it to rebuild)")
    else:
        # The donor USDZ is in a gated dataset: the HF token of PhysicalAiAutoBase, with the operator's credentials
        secret = aws(
            "ssm",
            "get-parameter",
            "--name",
            "/pai-auto/base/hf-secret-arn",
            "--query",
            "Parameter.Value",
            "--output",
            "text",
            region=a.region,
        )
        token = aws(
            "secretsmanager",
            "get-secret-value",
            "--secret-id",
            secret,
            "--query",
            "SecretString",
            "--output",
            "text",
            region=a.region,
        )
        new_id, n_map = build(bucket, key, token, a.release, out_path, a.region)
        print(f"built {out_path} ({n_map} map entries added, scene_id {new_id}); upload {dest}")
    upload_sequential(out_path, bucket, dest_key, a.region)
    print(f"\nnext: {CLI} launch alpasim --region {a.region} --driver alpamayo1_5 --scene-usdz {dest}")


if __name__ == "__main__":
    main()
