"""Run the fixed post-hoc PX1 checks on archived raster inputs and score summaries."""

import json
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from stage_impactmesh_kaggle import HERE, REV, RUN, read, sha
from stage_geoid_resnet import ORIGINAL
from verify_impactmesh_kaggle import paired


GEN = REV / "generated"
OUT = GEN / "isprs_readiness_20261125"
GEO = GEN / "geoid_resnet50_followup_20261125_candidate"
IMPACT = GEN / "isprs_review_20261120/controls_summary.json"
LOCAL = GEN / "finish_line_b_20261124/geoid_cpu"


def ranking(chips):
    scores, labels, valid = [], [], []
    for raw, radar, annotation in chips:
        keep = (annotation == 0) | (annotation == 2)
        scores.append(-raw[keep])
        valid.append(radar[keep])
        labels.append(annotation[keep] == 2)
    s, r, y = map(np.concatenate, (scores, valid, labels))
    assert r.any() and y.any() and (~y).any() and np.isfinite(s[r]).all()
    floor = float(s[r].min()) - 1
    return float(average_precision_score(y, np.where(r, s, floor))), [int(y.sum()), int((~y).sum())]


def impact_chips(chips, pins):
    for chip in chips:
        data, target = HERE / f"prepared/{chip}.npz", RUN / f"labels/{chip}.npy"
        assert sha(data) == pins[chip]["input_sha256"] and sha(target) == pins[chip]["label_sha256"]
        with np.load(data, allow_pickle=False) as arrays:
            yield arrays["raw"][0], arrays["rv"], np.load(target, allow_pickle=False)


def geoid_chips(evaluator, spec, windows):
    root = LOCAL / "rasters"
    for name, y, x in windows:
        tile = spec["tiles"][name]
        for layer in ("s1_post", "label"):
            key = tile[layer]
            assert sha(root / key) == spec["raster_hashes"][key]
        radar, valid, grid = evaluator.chips(root, tile)
        label, _ = evaluator.raster(root, tile["label"], grid)
        window = np.s_[y:y+512, x:x+512]
        yield radar[0][window], valid[window], np.where(valid, label[0].filled(255), 255)[window]


def headroom(cohorts):
    rng = np.random.default_rng(20261125)
    rho, nulls, sizes = {}, [], []
    for name, data in cohorts.items():
        h = rankdata([1 - row["source_ap"] for row in data.values()])
        g = rankdata([row["joint_ap"] - row["ordinary_ap"] for row in data.values()])
        h = (h - h.mean()) / np.linalg.norm(h - h.mean())
        g = (g - g.mean()) / np.linalg.norm(g - g.mean())
        rho[name] = float(h @ g)
        nulls.append(np.array([h @ rng.permutation(g) for _ in range(10000)]))
        sizes.append(len(h))
    combined = float(np.average(list(rho.values()), weights=sizes))
    null = np.average(nulls, weights=sizes, axis=0)
    return dict(within_cohort_spearman=rho, weighted_rho=combined,
                permutation_p_positive=float((1 + np.sum(null >= combined)) / (len(null) + 1)))


def main():
    spec, geoid = read(GEO / "protocol.json"), read(GEO / "verified_all_arms.json")
    assert geoid["scores_verified"] == 162
    assert sha(ORIGINAL / "results/results.json") == spec["geoid_results_sha256"]
    sys.path.insert(0, str(LOCAL / "protocol/revision"))
    import geoid_evaluate as evaluator

    pins, selected, original = read(HERE / "input_verification.json"), read(HERE / "selected.json"), read(RUN / "results.json")
    controls = read(IMPACT)["events"]
    assert len(selected) == 13 and set(controls) == set(original["counts"]) == set(selected)
    assert len(spec["selected"]) == 9 and set(geoid["events"]) == set(spec["selected"])
    events = {"ImpactMesh": {}, "GEOID-Flood": {}}
    for name, chips in selected.items():
        ap, support = ranking(impact_chips(chips, pins))
        archived = original["counts"][name]["adabn_st_valid"][0]
        assert support == [archived["tp"] + archived["fn"], archived["fp"] + archived["tn"]]
        c = controls[name]
        events["ImpactMesh"][name] = dict(radar_ap=ap, source_ap=c["none_valid"][0],
                                         ordinary_ap=c["adabn_st_valid"][0], joint_ap=c["adabn_physa_valid"][0])
        print(name, "radar AP verified", flush=True)
    for name, windows in spec["selected"].items():
        ap, support = ranking(geoid_chips(evaluator, spec, windows))
        assert support == spec["support"][name]
        c = geoid["events"][name]
        events["GEOID-Flood"][name] = dict(radar_ap=ap, source_ap=c["source"]["ap"],
                                          ordinary_ap=c["ordinary"]["ap"], joint_ap=c["joint"]["ap"])
        print(name, "radar AP verified", flush=True)
    report = dict(
        scope="Fixed-plan post-hoc checks on 22 already evaluated activations",
        protocol_sha256=sha(OUT / "CPU_ANALYSIS_PLAN.md"),
        means={name: {key: float(np.mean([r[key] for r in rows.values()])) for key in next(iter(rows.values()))}
               for name, rows in events.items()},
        joint_vs_radar={name: paired([r["joint_ap"] - r["radar_ap"] for r in rows.values()])
                        for name, rows in events.items()},
        headroom=headroom(events), events=events)
    with (OUT / "cpu_verification.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps({key: report[key] for key in ("means", "joint_vs_radar", "headroom")}, indent=2))


if __name__ == "__main__":
    main()
