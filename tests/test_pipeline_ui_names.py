"""A run's names in the UI (js/run.js, js/parts.js, js/flywheel.js) and the order of its page's parts. Offline: node."""

import json
import re
import shutil
import subprocess

import pytest
from helpers import css_rules, ui_namespace

from pipeline_cli.lib import flywheel as lib_flywheel

ui = ui_namespace()

RUN_NAME_JS = r"""
import fs from "node:fs";
const [parts, run] = process.argv.slice(2).map((p) => fs.readFileSync(p, "utf8"));
// the text of src from a up to b
const cut = (src, a, b) => src.slice(src.indexOf(a), src.indexOf(b, src.indexOf(a)));
// dom.js h as plain objects; say gives an element's text
const h = (tag, a, ...kids) => ({tag, cls: (a || {}).class || "", text: (a || {}).text || "", href: (a || {}).href || null,
  title: (a || {}).title || null, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "")});
const say = (x) => (typeof x === "string" ? x : x.text + x.kids.map(say).join(""));
const WORD = {scene_ids: "Scene", nurec_runs: "Scene", traffic: "Traffic", experiment: "Experiment", steps: "Steps",
  renderer: "Renderer"}, STAGE = {alpagym: "AlpaGym", search: "Clip index"};
const lib = new Function("mask", "valWord", "keyWord", "stageWord", "cap",
  `${cut(parts, "const ULID = ", ";")}; ${cut(parts, "const NVIDIA_MODEL = ", "// A value with its unit")};
  ${cut(parts, "// A few parameters per stage that tell runs apart", "// A long list")};
  return {nameOfRun, driveOfUri, identityKeys, ULID};`)(
  (s) => s, (k, v) => (k === "driver" && v === "alpamayo1_5" ? "Alpamayo (1.5)"
    : k === "renderer" ? {nurec: "NuRec", "sim-auto": "Cosmos 3 (Nano Sim-Auto)"}[v] || v : v),
  (k) => WORD[k] || k, (d) => STAGE[d] || d, (s) => s[0].toUpperCase() + s.slice(1));
const isObj = (o) => !!o && typeof o === "object" && !Array.isArray(o);
const objs = (xs) => (Array.isArray(xs) ? xs.filter(isObj) : []);
// the line under a run's title (js/run.js runSubject): each part as [label, its words, its link, its title]
const subject = new Function("h", "lampGroup", "runHref", "extMark", "enc", "cap", "ULID",
  `${cut(run, "const subjectSay = ", "\nasync function viewRun(")}; return {runSubject, ioScene};`)(h,
  (label, el) => h("span", {class: "lamp-group"}, h("span", {class: "lamp-label", text: label}), el),
  (b, d, id) => `#/run/${b}/${d}/${id}`, () => h("span", {class: "ext-mark"}), encodeURIComponent,
  (s) => s[0].toUpperCase() + s.slice(1), lib.ULID);
// the run page's title and the parts of the line under it (js/run.js), from its run record
const title = new Function("subs", "r", "dir", "i", "isObj", "objs", "mask", "stageWord", "cap", "nameOfRun", "driveOfUri",
  "ioScene", `${cut(run, "  const sub0 = subs.find(", "  // A NuRec run's start beside its tags")};
  return {runTitle, name, subject, titled: [...titled]};`);
const titleOf = (x) => title([], {run_json: {params: x.params, models: x.models, inputs: x.inputs, parents: x.parents},
  info: {}, io: {input: x.io || []}}, x.dir,
  {result: x.result}, isObj, objs, (s) => s, (d) => STAGE[d] || d, (s) => s, lib.nameOfRun, lib.driveOfUri, subject.ioScene);
const link = (x) => (typeof x === "string" ? null : x.tag === "a" ? x : x.kids.map(link).find(Boolean) || null);
const subjectOf = (parts, x) => subject.runSubject(parts, {input: x.io || []}).map((g) => {
  const label = g.kids.find((k) => k.cls === "lamp-label"), a = link(g);
  return [label ? label.text : null, say(g).slice(label ? label.text.length : 0), a ? a.href : null, (a || g.kids.at(-1) || g).title];
});
// its row in the Runs table (js/parts.js runsTable): the Run cell, and the keys that its Input says
const named = new Function("nameOfRun", "driveOfUri", "sets", "byDrive", "driveOf",
  `${cut(parts, "  const names = new Map();", "  // Up to 3 identity keys")}; return named;`)(lib.nameOfRun, lib.driveOfUri,
  (r) => r.datasets || [], false, () => "");
const runCell = new Function("h", "named", "idCell", "sub", "runHref", "enc", "idCopy",
  `${cut(parts, "  const runCell = (r) =>", "  // The columns: Status")}; return runCell;`)(h, named,
  (href, id) => h("a", {class: "id-link", text: id}), () => "", (b, d, id) => `#/run/${b}/${d}/${id}`, encodeURIComponent,
  (id) => h("span", {class: "id-copy", text: id}));
const ids = new Function("identityKeys", "made", "mask", "named",
  `${cut(parts, "  const has = (r, k) =>", "  // A row with parameters starts its Input")}; return ids;`)(
  lib.identityKeys, () => "", (s) => s, named);
const runs = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(runs.map((x) => ({title: titleOf(x).runTitle, name: titleOf(x).name.parts.map((p) => p.text),
  subject: subjectOf(titleOf(x).subject, x), titled: titleOf(x).titled, lead: titleOf(x).name.subject.length > 0,
  row: [runCell({...x, bucket: "gpu"})].flat().filter(Boolean).map((c) => [c.cls, say(c)]), input: ids(x).map(([k]) => k)}))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_s_title_and_its_runs_row_lead_with_its_subject_in_the_same_words(tmp_path):
    # One helper (nameOfRun) names a run on its page and in the Runs table. A scene's UUID keeps its first 8
    # characters, which tell scenes apart
    nb = "\N{NO-BREAK SPACE}"
    ulid = {
        k: f"01mcc5rm00000000000000{k}"
        for k in ("0aaa", "0nnn", "0ccc", "0bbb", "0sss", "0uuu", "0ddd", "0mmm", "0ggg", "0hhh", "0jjj")
    }
    uri = "s3://lake/datasets/drive_id=dr-a/ncore/"
    long = "physicalai-av-0a1b2c3d-0000-4000-8000-00000000beef"
    nurec, usdz = "01mcc5rm000000000000000rrr", "s3://gpu/runs/stage=nurec/run_id=01mcc5rm000000000000000rrr/last.usdz"
    nv, hf, rev = (
        "clipgt-a1b2c3d4-0000-4000-8000-000000000000",
        "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec",
        "0f" * 20,
    )
    uri2 = f"s3://lake/datasets/drive_id={long}/ncore/"
    scene = {
        "k": "Scene",
        "item": {"name": "scene_usdz", "uri": usdz},
        "run": {"b": "gpu", "dir": "nurec", "id": nurec, "step": "NuRec reconstruction"},
    }
    runs = [
        {
            "dir": "alpasim",
            "params": {"scene_ids": "clipgt-a", "driver": "alpamayo1_5", "traffic": "replay"},
            "io": [scene],
        },
        {
            "dir": "nurec",
            "params": {"epochs": "default", "cameras": "a,b"},
            "io": [{"item": {"name": "dataset", "uri": uri}}],
            "datasets": [{"uri": uri}],
        },
        {"dir": "nurec", "params": {"epochs": "default"}, "datasets": [{"source": "PhysicalAI-AV", "clip": "c1"}]},
        {
            "dir": "alpasim-batch",
            "params": {},
            "result": {"subject": "urban@3", "driver": "alpamayo1_5@alpagym:" + ulid["0aaa"]},
        },
        {"dir": "search", "params": {}},
        {
            "dir": "alpasim",
            "params": {"scene_ids": nv, "driver": "alpamayo1_5", "traffic": "replay"},
            "io": [
                {
                    "k": "Scene",
                    "item": {"name": f"scene:{nv}", "uri": f"hf://datasets/{hf}/{nv}.usdz", "version": f"rev:{rev}"},
                }
            ],
        },
        {"dir": "nurec", "params": {}, "io": [{"item": {"name": "dataset", "uri": uri2}}], "datasets": [{"uri": uri2}]},
        {"dir": "alpasim", "params": {"scene_ids": "clipgt-a,clipgt-b", "driver": "alpamayo1_5"}},
        {
            "dir": "alpagym",
            "params": {
                "experiment": "grpo",
                "renderer": "nurec",
                "steps": "800",
                "nurec_runs": nurec,
                "init_alpagym_run": "x",
            },
            "models": [{"name": "nvidia/Alpamayo-1.5-10B"}],
            "io": [scene],
        },
        {"dir": "nurec-render", "params": {"harmonize": "1"}, "io": [scene]},
        {"dir": "scenario", "params": {}, "result": {"subject": "cut_in", "model": "claude-x"}},
    ]
    for run, k in zip(runs, ulid):
        run["run_id"] = ulid[k]
    script = tmp_path / "name.mjs"
    script.write_text(RUN_NAME_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js"), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps(runs),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    names = [
        [f"Scene{nb}clipgt-a", f"Alpamayo{nb}(1.5)"],
        [f"Drive{nb}dr-a"],
        [],
        ["urban@3", f"Alpamayo{nb}(1.5) from AlpaGym"],
        [],
        [f"Scene{nb}clipgt-a1b2c3d4…", f"Alpamayo{nb}(1.5)"],
        # a drive differs at its end (a UUID, a time): its middle goes
        [f"{f'Drive{nb}{long}'[:16]}…{long[-15:]}"],
        [f"2{nb}scenes", f"Alpamayo{nb}(1.5)"],
        [f"Experiment{nb}grpo", f"Renderer{nb}NuRec"],
        [],
        ["cut_in"],
    ]
    assert [g["name"] for g in got] == names
    assert [g["title"] for g in got] == [
        *("alpasim", "nurec", "nurec", "alpasim batch", "Clip index", "alpasim", "nurec", "alpasim", "alpagym"),
        *("nurec render", "scenario"),
    ]
    model = ["Model", f"Alpamayo{nb}(1.5)", None, None]
    # a scene that a run built
    scene = ["Scene", f"NuRec reconstruction · {nurec[:8]}…", f"#/run/gpu/nurec/{nurec}", nurec]
    assert [g["subject"] for g in got] == [
        [["Scene", "clipgt-a", f"#/run/gpu/nurec/{nurec}", None], model],
        [["Drive", "dr-a", "#/drive/dr-a", None]],
        [],
        [["Library", "urban@3", None, None], ["Model", f"Alpamayo{nb}(1.5) from AlpaGym", None, None]],
        [],
        [
            [
                "Scene",
                "clipgt-a1b2c3d4…",
                f"https://huggingface.co/datasets/{hf}/blob/{rev}/{nv}.usdz",
                f"{nv}: opens this scene on Hugging Face",
            ],
            model,
        ],
        [["Drive", f"{long[:10]}…{long[-15:]}", f"#/drive/{long}", long]],
        [["Scenes", "2", None, None], model],
        [
            scene,
            # trained further from an earlier AlpaGym run's weights
            ["Model", f"Alpamayo{nb}(1.5) from AlpaGym", None, "nvidia/Alpamayo-1.5-10B"],
            ["Renderer", "NuRec", None, None],
            ["Experiment", "grpo", None, None],
            ["Steps", "800", None, None],
        ],
        [scene],
        [["Scenario", "cut_in", None, None], ["Model", "claude-x", None, None]],
    ]
    # the head shows these whole, so Input leaves them out. A cut scene and a count keep their Input row
    assert [g["titled"] for g in got] == [
        *(["scene_ids", "driver"], [], [], [], [], ["driver"], [], ["driver"]),
        *(["nurec_runs", "renderer", "experiment", "steps"], [], []),
    ]
    for g, run in zip(got, runs):
        # no subject: the ID is the link
        words = g["name"] if g["lead"] else []
        want = (
            [["run-name", f"{nb}· ".join(words)], ["cell-sub mono run-id", run["run_id"]]]
            if words
            else [["id-link", run["run_id"]]]
        )
        assert g["row"] == want, g
    assert got[0]["input"] == ["traffic"] and got[1]["input"] == ["cameras"]
    # a cut scene ID stays whole in Input: Filter runs matches the row's text
    assert got[5]["input"] == ["scene_ids", "traffic"]
    # also the scenes that a count names
    assert got[7]["input"] == ["scene_ids"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_alpasim_run_on_an_alpagym_run_s_weights_says_its_driver_from_alpagym(tmp_path):
    # run_alpasim.sh ALPAGYM_RUN records the alpagym_driver input and the AlpaGym run as the parent
    nb, gym = "\N{NO-BREAK SPACE}", "01m5x06m4002twbaanj8s21zyh"
    params = {"scene_ids": "clipgt-a", "driver": "alpamayo1_5"}
    weights = [{"name": "alpagym_driver", "uri": f"s3://gpu/runs/stage=alpagym/dt=2026-10-28/run_id={gym}/driver/"}]
    runs = [
        {"dir": "alpasim", "params": params, "inputs": weights, "run_id": "01m62sk7w0010h8k2mqfkea16a"},
        {
            "dir": "alpasim",
            "params": params,
            "parents": [{"stage": "alpagym", "run_id": gym}],
            "run_id": "01m62sk7w0010h8k2mqfkea16b",
        },
        {"dir": "alpasim", "params": params, "run_id": "01m62sk7w0010h8k2mqfkea16c"},
    ]
    script = tmp_path / "name.mjs"
    script.write_text(RUN_NAME_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js"), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps(runs),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    trained, plain = f"Alpamayo{nb}(1.5) from AlpaGym", f"Alpamayo{nb}(1.5)"
    assert [g["name"] for g in got] == [[f"Scene{nb}clipgt-a", d] for d in (trained, trained, plain)]
    # the Runs row reads the catalogue row's parents
    assert [[t for _, t in g["row"] if "Alpamayo" in t] for g in got] == [
        [f"Scene{nb}clipgt-a{nb}· {d}"] for d in (plain, trained, plain)
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_flywheel_step_has_one_name_on_its_run_page_its_folder_and_the_step_navigator(tmp_path):
    # the navigator's steps (lib.flywheel INNER_STEPS, META_STEPS) give the names
    runs = [{"dir": "flywheel-generate", "params": {}, "run_id": "01m637apc00320vfx62xge3ke5"}]
    script = tmp_path / "name.mjs"
    script.write_text(RUN_NAME_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js"), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps(runs),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)[0]["title"] == ui.step_name("flywheel-generate") == "Flywheel variants"
    assert ui.io_kind("generate") == "Variants"
    steps = dict(lib_flywheel.INNER_STEPS) | dict(lib_flywheel.META_STEPS)
    assert steps["variants"] == "Variants" and steps["gate"] == ui.EXTRA_STEPS[("gpu", "flywheel-gate")]["step"]
    # js/parts.js STAGE_WORD
    parts = (ui.STATIC / "js" / "parts.js").read_text()
    for d, k in (("flywheel-generate", "variants"), ("flywheel-gate", "gate")):
        assert f'"{d}": "{steps[k]}"' in parts, d


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_s_short_form_is_one_on_charts_tables_and_links_and_keeps_its_id_on_a_narrow_plate(tmp_path):
    # js/flywheel.js: <stage>/<run-id> reads "<stage word> <first 10 characters>…". The link's title and name keep
    # the whole reference
    script = tmp_path / "ref.mjs"
    script.write_text(
        r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b, js.indexOf(a)));
const h = (tag, a, ...kids) => ({tag, a: a || {}, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "")});
const text = (n) => (typeof n === "string" ? n : (n.a.text || "") + n.kids.map(text).join(""));
const all = (n, f) => (typeof n === "string" ? [] : [...(f(n) ? [n] : []), ...n.kids.flatMap((k) => all(k, f))]);
const t = new Function("h", "stageWord", "runHref", "dash",
  `${cut("const shortId", "// A command of the server")}; return {refShort, refText, refLink};`)(h,
  (d) => ({"alpasim-batch": "Scenario library"})[d] || d, (b, d, id) => `#/run/${b}/${d}/${id}`, () => "—");
const ref = "alpasim-batch/01m658j380000000000000001a", link = t.refLink(ref, true), plain = t.refText(ref);
const a = all(link, (n) => n.tag === "a")[0];
console.log(JSON.stringify({say: [t.refShort(ref), text(plain), text(link)], a: [a.a.href, a.a.title, a.a["aria-label"], text(a)],
  stage: [link, plain].map((n) => all(n, (k) => k.a.class === "ref-stage").map(text)),
  hidden: all(link, (k) => k.a.class === "ref-stage").map((k) => k.a["aria-hidden"])}));
"""
    )
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "flywheel.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    ref = "alpasim-batch/01m658j380000000000000001a"
    assert got["say"] == ["Scenario library 01m658j380…"] * 3
    assert got["a"] == [f"#/run/gpu/{ref}", ref, "Scenario library 01m658j380000000000000001a", "01m658j380…"]
    assert got["stage"] == [["Scenario library "], ["Scenario library "]]
    # the link's name says the word, so a screen reader reads it once
    assert got["hidden"] == ["true"]
    css = (ui.STATIC / "app.css").read_text()
    at = css.index("@container readout (max-width: 720px) {", css.index(".dot-label .ref {"))
    narrow = css_rules(css[at : css.index("\n}\n", at)].split("{", 1)[1])
    hides = (".dot-label .ref-stage", ".bn-run > .ref > .ref-stage", ".results td .ref > .ref-stage")
    assert [narrow[s]["display"] for s in hides] == ["none"] * 3


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_that_ended_leads_with_its_media_and_results_before_its_input_and_output(tmp_path):
    # js/run.js viewRun: an ended run is opened for what it made, a succeeded gate for its decision
    script = tmp_path / "order.mjs"
    script.write_text(
        r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("  const serving = running &&");
const names = ["media", "results", "kept", "io", "fail", "decision", "caps", "next", "files", "chartSlot", "states",
  "lineage", "params", "record", "progress", "embed"];
const order = new Function("running", "r", "dir", ...names, `${js.slice(at, js.indexOf("  render(...head", at))}; return body;`);
// a part is there unless o says false; What went wrong and a search embed's progress only where o says so
const page = (o) => order(!!o.running, {results: {}}, o.dir || "alpasim",
  ...names.map((n) => (o[n] === false || (["fail", "embed"].includes(n) && !o[n]) ? null : n))).filter(Boolean).slice(0, 5);
console.log(JSON.stringify([page({}), page({media: false}), page({fail: true}), page({media: false, fail: true}),
  page({running: true, media: false}), page({dir: "flywheel-gate", media: false}),
  page({dir: "search", media: false, embed: true}), page({dir: "search", running: true, embed: true})]));
"""
    )
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        ["media", "results", "kept", "io", "decision"],
        ["results", "kept", "io", "decision", "caps"],
        ["fail", "media", "results", "kept", "io"],
        ["fail", "results", "kept", "io", "decision"],
        ["progress", "io", "states", "results", "files"],
        ["decision", "results", "kept", "io", "caps"],
        # a search embed's bar: before its results once ended, under Progress while it runs
        ["embed", "results", "kept", "io", "decision"],
        ["progress", "embed", "io", "states", "results"],
    ]
    # the media is its own section: Play output jumps to its h2
    js = (ui.STATIC / "js" / "run.js").read_text()
    assert 'section("Driving result", {id: "run-output",' in js
    assert "const media = driveOut || (output ? runDuo(output, null, outMore) : null);" in js
    assert js.count('section("Output", {id: "run-output", count') == 2 and "outPart" not in js


def test_the_line_under_a_driving_run_s_title_names_a_world_model_renderer_by_its_model():
    # RENDERER_WORD as results_nurec.py RENDERER_WORDS, never Sim-Auto alone
    src = (ui.STATIC / "js" / "parts.js").read_text()
    table = re.search(r"const RENDERER_WORD = \{(.*?)\};", src, re.S).group(1)
    words = dict(re.findall(r'"?([\w-]+)"?: "([^"]+)"', table))
    for k in ("omnidreams", "sim-auto"):
        assert words[k] == re.match(r"The (.+?) world model", ui.RENDERER_WORDS[k]).group(1), (k, words[k])


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_line_under_a_driving_run_s_title_says_the_renderer_s_whole_name(tmp_path):
    # a name part keeps 32 characters, but a renderer keeps its whole name
    nb = "\N{NO-BREAK SPACE}"
    run = {
        "dir": "alpasim",
        "run_id": "01mcc5rm000000000000000aaa",
        "params": {"scene_ids": "clipgt-a", "driver": "alpamayo1_5", "renderer": "sim-auto"},
    }
    script = tmp_path / "name.mjs"
    script.write_text(RUN_NAME_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js"), str(ui.STATIC / "js" / "run.js")],
        input=json.dumps([run]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    (got,) = json.loads(r.stdout)
    assert ["Renderer", "Cosmos 3 (Nano Sim-Auto)", None, None] in got["subject"], got["subject"]
    assert got["name"] == [f"Scene{nb}clipgt-a", f"Alpamayo{nb}(1.5)"]


def test_the_step_words_and_about_texts_name_transfer_auto_by_its_model(fake):
    # NVIDIA's name and the variant, in one form everywhere. The launch word cosmos3-auto stays
    for js in ("parts.js", "run.js"):
        src = (ui.STATIC / "js" / js).read_text()
        assert '"cosmos3-auto": "Cosmos 3 (Nano Transfer-Auto)"' in src, js
    # the brackets hold the variant only
    assert 'alpamayo2edgesft: "Alpamayo (2 Edge) SFT"' in (ui.STATIC / "js" / "parts.js").read_text()
    assert ui.step_word("cosmos3-auto") == "Cosmos 3 (Nano Transfer-Auto)"
    assert ui.App(fake).launch_spec()["stages"]["cosmos3-auto"]["step"] == "Cosmos 3 (Nano Transfer-Auto)"
    assert [ui.step_word(s) for s in ui.stages.STAGES if s != "cosmos3-auto"] == [
        v["step"] for s, v in ui.stages.STAGES.items() if s != "cosmos3-auto"
    ]
    about = (ui.STATIC / "explain.json").read_text()
    assert "Cosmos 3 (Nano Transfer-Auto)" in about and not re.search(r"(?<!Cosmos 3 \(Nano )Transfer-Auto", about)


def test_the_wsm_step_is_named_world_scenario_map_controls_not_after_a_cosmos_model():
    # No Cosmos model runs in a cosmos3-wsm run: NVIDIA's WSM renderer draws the controls
    for js in ("parts.js", "run.js"):
        src = (ui.STATIC / "js" / js).read_text()
        assert '"cosmos3-wsm": "World Scenario Map controls"' in src, js
    about = json.loads((ui.STATIC / "explain.json").read_text())
    assert about["run:cosmos3-wsm"]["title"] == "Augmentation: World Scenario Map controls"
    assert "Cosmos 3 WSM" not in json.dumps(about)


def test_every_built_in_driver_has_its_model_name_in_the_page():
    # results_nurec.py DRIVER_WORDS, short, in the 32 characters of the line under a title
    js = (ui.STATIC / "js" / "parts.js").read_text()
    fn = js[js.index("const driverName = ") : js.index("// A value with its unit")]
    drivers = [*ui.stages.DRIVER_TYPES, "vavam_video_model"]
    prog = f"const driverName = new Function({json.dumps(fn + '; return driverName;')})();"
    prog += f"console.log(JSON.stringify({json.dumps(drivers)}.map(driverName)));"
    words = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    for d, w in zip(drivers, words, strict=True):
        short = re.sub(r"\) (?:on the (front-wide) camera|with (CFG guidance))$", r", \1\2)", ui.DRIVER_WORDS[d])
        assert w == short and len(w) <= 32, (d, w)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_nvidia_model_id_has_nvidia_s_name_and_its_variant_on_the_page_and_the_server():
    # js/parts.js nvidiaModel and results_words.py nvidia_model. Another owner's ID gets no name: the caller shows it
    js = (ui.STATIC / "js" / "parts.js").read_text()
    fn = js[js.index("const NVIDIA_MODEL = ") : js.index("// A value with its unit")]
    # the pinned IDs, then a bare name and two IDs without a name
    ids = [
        "nvidia/Alpamayo-R1-10B",
        "nvidia/Alpamayo-1.5-10B",
        "nvidia/Alpamayo2-Edge",
        "nvidia/Alpamayo2-Edge-Robotics",
        "nvidia/Alpamayo2-Super",
        "nvidia/Cosmos-Transfer2.5-2B",
        "nvidia/Cosmos-Predict2.5-2B",
        "nvidia/Cosmos3-Nano",
        "nvidia/Cosmos3-Nano-Transfer-Auto",
        "nvidia/Cosmos3-Nano-Sim-Auto",
        "nvidia/Cosmos-Reason1-7B",
        "nvidia/Cosmos-Reason2-8B",
        "nvidia/Cosmos-Embed1-448p",
        "Alpamayo-1.5-10B",
        "nvidia/alpamayo2-edge",
        "meta/Llama-3-8B",
        "nvidia/Cosmos-Guardrail1",
    ]
    prog = f"const nvidiaModel = new Function('cap', {json.dumps(fn + '; return nvidiaModel;')})("
    prog += "(s) => s[0].toUpperCase() + s.slice(1));"
    prog += f"console.log(JSON.stringify({json.dumps(ids)}.map(nvidiaModel)));"
    page = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert (
        page
        == [ui.nvidia_model(i) for i in ids]
        == [
            "Alpamayo (1)",
            "Alpamayo (1.5)",
            "Alpamayo (2 Edge)",
            "Alpamayo (2 Edge Robotics)",
            "Alpamayo (2 Super)",
            "Cosmos (Transfer 2.5)",
            "Cosmos (Predict 2.5)",
            "Cosmos 3 (Nano)",
            "Cosmos 3 (Nano Transfer-Auto)",
            "Cosmos 3 (Nano Sim-Auto)",
            "Cosmos Reason (Reason1-7B)",
            "Cosmos Reason (Reason2-8B)",
            "Cosmos Embed (Embed1)",
            "Alpamayo (1.5)",
            "Alpamayo (2 Edge)",
            None,
            None,
        ]
    )


SENSOR_WORDS_JS = r"""
import fs from "node:fs";
const [cams, parts] = process.argv.slice(2).map((p) => fs.readFileSync(p, "utf8"));
const cut = (src, a, b) => src.slice(src.indexOf(a), src.indexOf(b, src.indexOf(a)));
const h = (tag, a, ...kids) => ({tag, cls: (a || {}).class || "", text: (a || {}).text || "", title: (a || {}).title || null,
  kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined && k !== "")});
const say = (x) => (typeof x === "string" ? x : x.text + x.kids.map(say).join(""));
const lib = new Function("h", "mask", "cap", "camWords", `${cut(cams, "const shortCam = ", "// A camera of the clip index")}
  ${cut(parts, "const sensorWords = ", "// A value with its unit")}
  ${cut(parts, "  const sensorVal = ", "  const tokVal = ")}; return {camName, sensorWords, sensorVal};`)(h, (s) => s,
  (s) => s[0].toUpperCase() + s.slice(1), (c) => c.replace(/^camera_/, "").replace(/_/g, " "));
const lidar = lib.sensorVal("lidar", "lidar_top_360fov"), cams2 = lib.sensorVal("cameras", "camera_front_wide_120fov,camera_cross_left_120fov");
console.log(JSON.stringify({
  twice: lib.camName("camera_front_wide_120fov", ["camera_front_wide_120fov", "camera_front_wide_120fov"]),
  alike: lib.sensorWords("camera_front_wide_120fov,camera_front_wide_30fov"),
  lidar: [say(lidar), lidar.title], cams: [say(cams2), cams2.kids.filter((k) => k.cls === "nowrap").map(say)]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_run_list_says_its_cameras_and_lidar_as_the_run_page_does(tmp_path):
    # js/parts.js sensorWords and sensorVal, by cams.js camName. The IDs stay in the title
    script = tmp_path / "sensors.mjs"
    script.write_text(SENSOR_WORDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "cams.js"), str(ui.STATIC / "js" / "parts.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["twice"] == "Front wide"
    assert got["alike"] == ["Front wide 120fov", "Front wide 30fov"]
    assert got["lidar"] == ["top", "lidar_top_360fov"]
    assert got["cams"] == ["Front wide, Cross left", ["Front wide", "Cross left"]]


PARAM_WORD_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b, js.indexOf(a)));
const lib = new Function(`${cut("const PARAM_WORD = ", "// A built-in driver in words")}
  const SENSOR_KEYS = new Set(); const RENDERER_WORD = {}; const driverName = (v) => v;
  ${cut("const valWord = ", "// A few parameters per stage")}
  ${cut("const START_KEY = ", "// The sensor lists of a run")}; return {PARAM_WORD, valWord, START_KEY, START_WORD, startWord};`)();
console.log(JSON.stringify({table: lib.PARAM_WORD, said: [["traffic", "catk"], ["mode", "wsm"], ["reward", "own_reward"],
  ["experiment", "grpo"], ["traffic", "constructor"], ["constructor", "x"]].map(([k, v]) => lib.valWord(k, v)),
  start: [lib.START_KEY, lib.START_WORD], startSaid: [["depth", "depthanythingv2"], ["init", "constructor"]]
    .map(([k, v]) => lib.startWord(k, v))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_launch_value_reads_in_the_words_of_the_run_pages_and_any_other_stays_as_typed(tmp_path):
    # an inherited key of an object also stays as typed. START_KEY and START_WORD are app_runs.py's
    from pipeline_cli.ui.results_nurec import EGO_WORDS, TRAFFIC_WORDS

    script = tmp_path / "params.mjs"
    script.write_text(PARAM_WORD_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    modes = {v["fixed_env"]["MODE"] for v in ui.stages.STAGES.values() if v.get("runs") == "cosmos3"}
    assert set(got["table"]["traffic"]) == set(TRAFFIC_WORDS) and set(got["table"]["ego"]) == set(EGO_WORDS)
    assert set(got["table"]["mode"]) == modes and set(got["table"]["reward"]) == set(ui.stages.ALPAGYM_REWARDS)
    assert got["said"] == ["Reactive (CATK)", "World Scenario Map", "own_reward", "grpo", "constructor", "x"]
    # a NuRec run's start as app_runs.py says it, a backend's name as recorded
    assert got["start"] == [ui.START_KEY_WORDS, ui.START_WORDS] and got["startSaid"] == [
        "depthanythingv2",
        "constructor",
    ]


COPY_NAME_JS = r"""
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [partsPath, domPath] = process.argv.slice(2);
const dom = await import(pathToFileURL(domPath));
const parts = fs.readFileSync(partsPath, "utf8");
const cut = parts.slice(parts.indexOf("const COPY_SKIP = "), parts.indexOf("function copyCmd"));
const copyWhat = new Function("mask", `${cut}; return copyWhat;`)(dom.mask);
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map(copyWhat)));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_copy_button_s_name_says_what_it_copies(tmp_path):
    # buttons all named Copy read as one. Each takes its line's first words, without region and profile (on every
    # line), account IDs masked
    script = tmp_path / "copy.mjs"
    script.write_text(COPY_NAME_JS)
    lines = [
        "pai desktop launch --persist --region us-east-2 --profile dev",
        "AWS_PROFILE=dev PAI_AGENT_GUARD=auto claude",
        "pai agent set --max-job-hours 12 --otherwise ask --region=us-east-2",
        "aws s3 ls s3://pai-auto-lake-123456789012-us-east-2/runs/",
        "pai launch transfer --clip a --frames 121 --seed 7 --variants 4 --region us-east-2",
    ]
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(lines),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    names = json.loads(r.stdout)
    assert names[:3] == [
        "pai desktop launch --persist",
        "PAI_AGENT_GUARD=auto claude",
        "pai agent set --max-job-hours 12 --otherwise ask",
    ]
    assert "123456789012" not in names[3] and names[3].startswith("aws s3 ls s3://pai-auto-lake-")
    assert names[4] == "pai launch transfer --clip a --frames 121 --seed …"
    js = (ui.STATIC / "js" / "parts.js").read_text()
    copy = js[js.index("function copyCmd") :]
    assert '"aria-label": `Copy ${(o && o.name) || copyWhat(text)}`' in copy[: copy.index("\n}\n")]
