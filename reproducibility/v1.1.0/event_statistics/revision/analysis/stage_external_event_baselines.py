"""Freeze both external event-stat campaigns from previously verified archives."""

import ast
import csv
import json
import sys
from dataclasses import asdict
from zipfile import ZipFile

from stage_geoid_resnet import shared_setup
from stage_impactmesh_kaggle import ARCHIVE, OUT as IMPACT, OWNER, REV, SLUG, digest, dump, read, sha

sys.path.insert(0, str(REV))
from baselines_v2 import Config, METHODS


OUT = REV / "generated/external_baselines_event_20261125"
ANALYSIS = REV / "analysis"
GEOID = REV / "generated/geoid_resnet50_followup_20261125_candidate"
DATA = REV.parent.parent / "data"


def functions(path, names):
    source = path.read_text(encoding="utf-8")
    blocks = {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name in names}
    assert blocks.keys() == set(names), path
    return "\n\n".join(blocks.values())


def stage():
    geoid = read(GEOID / "protocol.json")
    assert digest(json.dumps(geoid, sort_keys=True).encode()) == read(GEOID / "freeze.json")["protocol_sha256"]
    impact = read(IMPACT / "protocol.json")
    verified = read(IMPACT / "verified_results.json")
    assert verified["activations"] == 13 and verified["seed_count"] == 3
    model = impact["models"]["resnet50"]
    checkpoints = {r["path"]: r["sha256"] for r in model["checkpoints"].values()}
    assert len(checkpoints) == 3 and all(geoid["impactmesh_files"][k] == v for k, v in checkpoints.items())
    assert all(model[k] == v for k, v in geoid["calibration"].items())
    with ZipFile(IMPACT / "dataset" / ARCHIVE) as bundle:
        assert digest(bundle.read("protocol.json")) == geoid["impactmesh_protocol_sha256"]
        selected = json.loads(bundle.read("selected.json"))
        hashes = json.loads(bundle.read("input_verification.json"))
        assert {c for v in selected.values() for c in v} == set(hashes)
        metadata = {name: digest(bundle.read(name)) for name in ("selected.json", "input_verification.json")}
        files = dict(checkpoints, **impact["code_sha256"])
        assert all(digest(bundle.read(name)) == fingerprint for name, fingerprint in files.items())
    old = read(IMPACT / "downloads/seed0/impactmesh_followup/results.json")
    support = {}
    assert set(old["events"]) == set(selected)
    for event, chips in selected.items():
        previous = old["events"][event]
        assert previous["chips"] == chips
        row = previous["metrics"]["resnet50"]["ordinary"]
        support[event] = [row["tp"] + row["fn"], row["fp"] + row["tn"]]
    assert (len(selected), sum(map(len, selected.values()))) == (13, 516)
    impact_spec = dict(selected=selected, support=support, impact_metadata=metadata)

    assert (len(geoid["selected"]), sum(map(len, geoid["selected"].values()))) == (9, 424)
    radar_and_label = {r[layer] for r in geoid["tiles"].values() for layer in ("s1_post", "label")}
    geoid_spec = {key: geoid[key] for key in ("release", "geoid_protocol_sha256", "selected", "support", "tiles")}
    geoid_spec["shards"] = [row for row in geoid["shards"] if "/dem/" not in row["path"]]
    assert len(geoid_spec["shards"]) == 6
    geoid_spec["raster_hashes"] = {name: geoid["raster_hashes"][name] for name in sorted(radar_and_label)}
    check = read(GEOID / "verified_all_arms.json")
    assert check

    split = DATA / "flood_handlabeled/flood_train_data.csv"
    with split.open(newline="", encoding="utf-8") as stream:
        radar_names = [row[0].strip() for row in csv.reader(stream) if row]
    assert len(set(radar_names)) == len(radar_names) == 252
    assert all(name.endswith("_S1Hand.tif") and "/" not in name and "\\" not in name for name in radar_names)
    records = [[name, sha(DATA / "S1Hand" / name)] for name in radar_names]

    adapter = REV / "baselines_v2.py"
    crops = REV / "eval_baselines_v2.py"
    normalization = REV / "diagnose_bn_collapse.py"
    geo_runner = ANALYSIS / "run_geoid_resnet.py"
    impact_runner = ANALYSIS / "impactmesh_kaggle_run.py"
    entry = ANALYSIS / "external_event_baselines.py"
    runner = "\n\n".join((
        shared_setup(),
        'import numpy as np\nfrom sklearn.metrics import average_precision_score, roc_curve',
        adapter.read_text(encoding="utf-8"),
        functions(crops, ("Crops",)),
        functions(normalization, ("set_stats",)),
        functions(geo_runner, ("materialize_models", "flood_metrics")),
        functions(impact_runner, ("load_event",)),
        entry.read_text(encoding="utf-8"),
    ))
    OUT.mkdir(exist_ok=False)
    for cohort, specific in (("impactmesh", impact_spec), ("geoid", geoid_spec)):
        spec = dict(
            **specific, cohort=cohort, steps=200, bn_batches=50, seeds=[0, 1, 2],
            calibration=geoid["calibration"], adapter_config=asdict(Config()), methods=list(METHODS),
            fisher_records=records, fisher_split_sha256=sha(split), fisher_seed=1729, fisher_batches=20,
            fisher_crop_size=256, fisher_crop_batch=8, adaptation_crop_size=256, adaptation_crop_batch=8,
            impactmesh_archive_sha256=geoid["impactmesh_archive_sha256"],
            impactmesh_protocol_sha256=geoid["impactmesh_protocol_sha256"],
            impactmesh_files=files if cohort == "impactmesh" else geoid["impactmesh_files"],
            adaptation_seed="checkpoint_seed" if cohort == "impactmesh" else 0,
            code_sha256={x.name: sha(x) for x in (adapter, crops, normalization, geo_runner, impact_runner, entry)},
        )
        fingerprint = digest(json.dumps(spec, sort_keys=True).encode())
        job = OUT / cohort
        job.mkdir()
        payload = runner + f"\n\nrun({spec!r}, {fingerprint!r})\n"
        compile(payload, "run.py", "exec")
        (job / "run.py").write_bytes(payload.encode())
        kernel = f"{OWNER}/px1-{cohort}-event-stat-tta-baselines"
        dump(job / "kernel-metadata.json", dict(
            id=kernel, title=f"PX1 {cohort} event stat TTA baselines", code_file="run.py",
            language="python", kernel_type="script", is_private=True, enable_gpu=True,
            enable_internet=True, dataset_sources=[f"{OWNER}/{SLUG}"],
            competition_sources=[], kernel_sources=[]))
        dump(OUT / f"{cohort}.protocol.json", spec)
        dump(OUT / f"{cohort}.freeze.json", dict(
            kernel=kernel, protocol_sha256=fingerprint, runner_sha256=sha(job / "run.py"),
            events=len(spec["selected"]), rows=len(spec["selected"]) * 3 * len(METHODS)))
        print(cohort, fingerprint, len(spec["selected"]), len(records), kernel)


if __name__ == "__main__":
    stage()
