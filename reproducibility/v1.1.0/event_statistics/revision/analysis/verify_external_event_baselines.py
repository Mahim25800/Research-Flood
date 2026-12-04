"""Audit the external event-stat results and compare to archived physics scores."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from sklearn.metrics import average_precision_score

REV = Path(__file__).resolve().parents[1]
GENERATED = REV / "generated"
CAMPAIGN = GENERATED / "external_baselines_event_20261125"
METHODS = ("tent_v2", "eata_v2", "sar_v2", "cotta_v2", "physics")
METRICS = ("ap", "miss", "fpr")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, expected, deadline=None):
    while not path.is_file() or sha(path) != expected:
        if deadline is None or time.monotonic() >= deadline:
            raise ValueError(f"Missing or invalid checksum: {path}")
        time.sleep(3)


def verify_metrics(path, row, truth, threshold):
    with np.load(path, allow_pickle=False) as archive:
        scores = archive["scores"]
    assert scores.dtype == np.float32 and scores.shape == truth.shape, path
    assert np.isfinite(scores).all() and 0 <= scores.min() <= scores.max() <= 1, path
    wet = scores >= threshold
    tp, fp = int((wet & truth).sum()), int((wet & ~truth).sum())
    fn, tn = int(truth.sum()) - tp, int((~truth).sum()) - fp
    assert (tp, fp, fn, tn) == tuple(row[k] for k in ("tp", "fp", "fn", "tn")), path
    expected = [average_precision_score(truth, scores), fn / (tp + fn), fp / (fp + tn)]
    np.testing.assert_allclose(expected, [row[k] for k in METRICS], rtol=1e-10, atol=1e-12,
                               err_msg=str(path))


def audit(cohort, arrays, metadata_only, wait_minutes):
    metadata = CAMPAIGN / f"download_{cohort}/external_event_baselines"
    spec = read(CAMPAIGN / f"{cohort}.protocol.json")
    freeze = read(CAMPAIGN / f"{cohort}.freeze.json")
    run = read(metadata / "run.json")
    assert run["status"] == "completed" and run["cohort"] == cohort
    assert run["seeds"] == spec["seeds"] == [0, 1, 2]
    assert run["methods"] == spec["methods"] == list(METHODS[:-1])
    assert run["threshold"] == spec["calibration"]["threshold"] == .430
    assert run["spec_sha256"] == freeze["protocol_sha256"]
    assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == run["spec_sha256"]
    check_file(CAMPAIGN / cohort / "run.py", freeze["runner_sha256"])
    check_file(metadata / "results.json", run["results_sha256"])
    data = read(metadata / "results.json")
    assert data.keys() == spec["selected"].keys() and len(data) == freeze["events"]

    physics = {}
    if cohort == "impactmesh":
        for seed in run["seeds"]:
            root = GENERATED / f"impactmesh_kaggle_followup/downloads/seed{seed}/impactmesh_followup"
            archived = read(root / "results.json")
            assert archived["run"]["seed"] == seed and archived["run"]["steps"] == spec["steps"]
            assert archived["run"]["protocol_sha256"] == spec["impactmesh_protocol_sha256"]
            physics[seed] = (root, archived["events"])
    else:
        root = GENERATED / "geoid_resnet50_followup_20261125_candidate/download_v1/geoid_resnet"
        archived = read(root / "results.json")
        assert archived["run"]["threshold"] == run["threshold"]
        physics = {seed: (root, archived["events"]) for seed in run["seeds"]}
    deadline = time.monotonic() + 60 * wait_minutes if wait_minutes else None
    row_keys = {f"{seed}:{arm}" for seed in run["seeds"] for arm in METHODS[:-1]}
    events = {}
    updates = {method: [] for method in METHODS[:-1]}
    recoveries = []
    verified_scores = 0
    for event, record in data.items():
        assert record["methods"].keys() == row_keys and record["support"] == spec["support"][event]
        truth_path = arrays / f"{event}_truth.npy"
        if not metadata_only:
            check_file(truth_path, record["truth_sha256"], deadline)
            truth = np.load(truth_path, allow_pickle=False)
            assert truth.ndim == 1 and truth.dtype == np.bool_
            assert [int(truth.sum()), int((~truth).sum())] == record["support"]
            if cohort == "geoid":
                check_file(root / truth_path.name, record["truth_sha256"])
        event_rows = {arm: {} for arm in METHODS}
        for seed in run["seeds"]:
            p_root, p_events = physics[seed]
            p_event = p_events[event]
            if cohort == "impactmesh":
                assert p_event["chips"] == spec["selected"][event]
                p_row = p_event["metrics"]["resnet50"]["joint"]
                assert p_row["threshold"] == run["threshold"]
            else:
                assert p_event["selected"] == spec["selected"][event]
                assert p_event["truth_sha256"] == record["truth_sha256"]
                p_row = p_event["rows"][f"{seed}:joint"]
            p_path = p_root / p_row["score_file"]
            for arm in METHODS:
                row = p_row if arm == "physics" else record["methods"][f"{seed}:{arm}"]
                assert [row["tp"] + row["fn"], row["tn"] + row["fp"]] == record["support"]
                assert all(0 <= row[metric] <= 1 for metric in METRICS)
                if arm != "physics":
                    assert row["score_file"] == f"{event}_{seed}_{arm}.npz"
                    n = row["adaptation_stats"]
                    assert n["steps"] == n["updates"] + n["skipped"] == spec["steps"]
                    assert len(row["bn_sha256"]) == (2 if arm == "cotta_v2" else 1)
                    updates[arm].append(n["updates"])
                    if arm == "sar_v2":
                        recoveries.append(n["recoveries"])
                if not metadata_only:
                    path = p_path if arm == "physics" else arrays / row["score_file"]
                    check_file(path, row["score_sha256"], deadline if arm != "physics" else None)
                    verify_metrics(path, row, truth, run["threshold"])
                    verified_scores += 1
                event_rows[arm][str(seed)] = {k: row[k] for k in METRICS}
        events[event] = event_rows
        print(f"{cohort} {event}: {verified_scores} score arrays verified", flush=True)
    assert sum(len(r["methods"]) for r in data.values()) == freeze["rows"]
    means = {arm: {} for arm in METHODS}
    contrasts = {}
    for arm in METHODS:
        for metric in METRICS:
            means[arm][metric] = float(np.mean([
                np.mean([row[metric] for row in e[arm].values()]) for e in events.values()]))
        if arm == "physics":
            continue
        d = np.asarray([[np.mean([e["physics"][s][k] - e[arm][s][k] for s in e[arm]])
                         for k in METRICS] for e in events.values()])
        contrasts[arm] = {"mean_physics_minus_baseline": dict(zip(METRICS, d.mean(axis=0).tolist())),
                          "physics_ap_wins": int((d[:, 0] > 0).sum()),
                          "physics_fewer_miss_events": int((d[:, 1] < 0).sum()),
                          "physics_lower_fpr_events": int((d[:, 2] < 0).sum())}
    return dict(run=run, baseline_metadata_rows=freeze["rows"], verified_scores=verified_scores,
                means=means, contrasts=contrasts, per_event=events,
                update_counts={m: dict(min=min(v), median=float(np.median(v)), max=max(v))
                               for m, v in updates.items()},
                sar_recoveries=dict(min=min(recoveries), median=float(np.median(recoveries)), max=max(recoveries)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("impactmesh", "geoid"))
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--wait-minutes", type=int, default=0)
    parser.add_argument("--arrays-root", type=Path, default=Path(tempfile.gettempdir()),
                        help="Parent of the cohort download directories")
    args = parser.parse_args()
    arrays = args.arrays_root / f"px1-external-event-stat-20261125-{args.cohort}/external_event_baselines"
    report = audit(args.cohort, arrays, args.metadata_only, args.wait_minutes)
    suffix = "metadata_readback" if args.metadata_only else "verified"
    path = CAMPAIGN / f"{args.cohort}.{suffix}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_event"}, indent=2))


if __name__ == "__main__":
    main()
