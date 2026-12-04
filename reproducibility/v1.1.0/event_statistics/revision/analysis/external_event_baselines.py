"""GPU runner assembled with the frozen PX1 adapters and cohort loaders."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from urllib.parse import quote

SOURCE_URL = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand/"


def source_fisher(work, records, ref, models):
    from sen1floods11_unet_baseline import load_s1

    folder = work / "fisher_source"
    folder.mkdir()

    def download(record):
        name, fingerprint = record
        path = folder / name
        fetch(SOURCE_URL + quote(name), path, fingerprint)
        return load_s1(str(path))

    with ThreadPoolExecutor(max_workers=8) as pool:
        inputs = list(pool.map(download, records))
    shutil.rmtree(folder)
    values = {}
    for seed, model in models.items():
        torch.manual_seed(1729)
        crops = Crops(inputs, ref["mean"], ref["std"], "cuda", seed=1729)
        values[seed] = estimate_source_fisher(model, (crops() for _ in range(20)))
    print("SOURCE_FISHER_VERIFIED", len(records), len(values), flush=True)
    return values


@torch.no_grad()
def calibrate_adapter(adapter, source, crops, batches):
    """Put fixed event-wise BN buffers in each network used for prediction."""
    networks = [adapter.model] if adapter.teacher is None else [adapter.teacher, adapter.anchor]
    for network in networks:
        set_stats(network, "source", source)
        for layer in network.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
    for _ in range(batches):
        batch = crops()
        for network in networks:
            network(batch)
    fingerprints = []
    for network in networks:
        network.eval()
        digest = hashlib.sha256()
        for layer in network.modules():
            if isinstance(layer, nn.BatchNorm2d):
                assert int(layer.num_batches_tracked) == batches
                for value in (layer.running_mean, layer.running_var):
                    assert torch.isfinite(value).all()
                    digest.update(value.cpu().numpy().tobytes())
        fingerprints.append(digest.hexdigest())
    return fingerprints


def score_event(model, fisher, raw, masks, truth, ref, seed, method, out, steps=200, bn_batches=50):
    torch.manual_seed(seed)
    crops = Crops(raw, ref["mean"], ref["std"], "cuda", seed=seed)
    adapter = Adapter(model, method, Config(), fisher if method == "eata_v2" else None)
    augment = sar_augment(torch.as_tensor(ref["std"], device="cuda"))
    start = time.perf_counter()
    for _ in range(steps):
        adapter.step(crops(), augment)
    adaptation_stats = dict(adapter.stats)
    assert adaptation_stats["steps"] == steps
    assert adaptation_stats["updates"] + adaptation_stats["skipped"] == steps
    stats_crops = Crops(raw, ref["mean"], ref["std"], "cuda", seed=seed)
    bn_hashes = calibrate_adapter(adapter, model, stats_crops, bn_batches)
    result = []
    with torch.no_grad():
        for image, mask in zip(raw, masks):
            score = adapter.predict(crops.image(image), augment).softmax(1)[0, 1].cpu().numpy()
            assert score.dtype == np.float32 and np.isfinite(score).all()
            result.append(score[mask])
    values = np.concatenate(result)
    assert values.shape == truth.shape and 0 <= values.min() <= values.max() <= 1
    np.savez_compressed(out, scores=values)
    row = flood_metrics(truth, values, ref["threshold"])
    row["fdp"] = row["fp"] / (row["tp"] + row["fp"]) if row["tp"] + row["fp"] else None
    return dict(**row, adaptation_stats=adaptation_stats, final_stats=adapter.stats,
                bn_sha256=bn_hashes, score_file=out.name, score_sha256=sha(out),
                seconds=time.perf_counter() - start)


def impact_inputs(mount, work, spec):
    archives = list(mount.rglob("px1_impactmesh_followup.zip"))
    if archives:
        (archive,) = archives
        assert sha(archive) == spec["impactmesh_archive_sha256"]
        root = work / "impact"
        with ZipFile(archive) as src:
            src.extractall(root)
    else:
        (protocol,) = [p for p in mount.rglob("protocol.json") if sha(p) == spec["impactmesh_protocol_sha256"]]
        root = protocol.parent
    assert sha(root / "protocol.json") == spec["impactmesh_protocol_sha256"]
    for name, expected in spec["impact_metadata"].items():
        assert sha(root / name) == expected, name
    assert json.loads((root / "selected.json").read_text()) == spec["selected"]
    hashes = json.loads((root / "input_verification.json").read_text())
    return root, hashes


def geoid_inputs(work, spec, evaluator):
    assert spec["release"] == RELEASE and spec["geoid_protocol_sha256"] == PROTOCOL_HASH
    root = work / "rasters"
    root.mkdir()
    tiles = {name: {"id": name, "activation": row["activation"]} for name, row in spec["tiles"].items()}
    for entry in spec["shards"]:
        path = PurePosixPath(entry["path"])
        layer = path.parts[-2]
        assert layer in {"s1grd", "label"} and path.parts[:3] == ("geoid-flood-heldout", "shards", "test")
        local = work / path.name
        fetch(HF + entry["path"], local, entry["lfs"]["oid"], entry["size"])
        extract(local, layer, root, tiles)
        local.unlink()
    for name, tile in tiles.items():
        for layer in ("s1_post", "label"):
            relative = tile[layer]
            assert relative == spec["tiles"][name][layer]
            assert sha(root / relative) == spec["raster_hashes"][relative], relative
    print("GEOID_INPUTS_VERIFIED", len(spec["raster_hashes"]), flush=True)
    return root, tiles


def geoid_event(evaluator, root, tiles, windows):
    raw, radar_valid, masks, labels = [], [], [], []
    # Consecutive windows from a tile share the audited raster reads.
    last = None
    for name, y, x in windows:
        if name != last:
            radar, valid, grid = evaluator.chips(root, tiles[name])
            truth, _ = evaluator.raster(root, tiles[name]["label"], grid)
            truth = truth[0].filled(255)
            assert np.isin(truth, [0, 1, 2, 255]).all()
            last = name
        window = np.s_[y:y + 512, x:x + 512]
        mask = valid[window]
        assert mask.shape == (512, 512) and mask.sum() >= 512 * 512 // 2
        label = truth[window]
        keep = mask & ((label == 0) | (label == 2))
        raw.append(radar[:, window[0], window[1]].copy())
        radar_valid.append(mask.copy())
        masks.append(keep)
        labels.append(label[keep] == 2)
    return raw, radar_valid, masks, np.concatenate(labels)


def run(spec, expected_sha):
    mount = Path("/kaggle/input")
    if not torch.cuda.is_available() or not mount.is_dir():
        raise RuntimeError("This experiment requires a Kaggle GPU")
    assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == expected_sha
    assert asdict(Config()) == spec["adapter_config"]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    work = Path("/tmp/px1_external_baselines")
    out = Path("/kaggle/working/external_event_baselines")
    for folder in (work, out):
        folder.mkdir()
    cohort = spec["cohort"]
    code = work / "code"
    if cohort == "geoid":
        fetch(PROTOCOL_URL, work / "protocol.zip", PROTOCOL_HASH)
        with ZipFile(work / "protocol.zip") as src:
            src.extractall(code)
    checkpoints = materialize_models(mount, code, work, spec)
    sys.path[:0] = [str(code / "revision"), str(code / "revision/fresh_sar_test")]
    from experiment import FloodResNet

    models = {}
    for seed, path in sorted(checkpoints.items()):
        model = FloodResNet(cin=2).cuda()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[seed] = model.eval()
    ref = spec["calibration"]
    fisher = source_fisher(work, spec["fisher_records"], ref, models)
    if cohort == "impactmesh":
        root, inputs = impact_inputs(mount, work, spec)
    else:
        import geoid_evaluate as evaluator

        assert set(spec["selected"]) == evaluator.ACTIVATIONS
        root, inputs = geoid_inputs(work, spec, evaluator)
    metadata = dict(cohort=cohort, spec_sha256=expected_sha, gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), cuda=torch.version.cuda, methods=list(METHODS),
                    seeds=sorted(models), threshold=ref["threshold"], status="running")
    save(out / "run.json", metadata)
    rows = {}
    for event, chips in spec["selected"].items():
        if cohort == "impactmesh":
            loaded, masks, truth = load_event(root, chips, inputs)
            raw, valid = loaded["raw"], loaded["radar_valid"]
        else:
            raw, valid, masks, truth = geoid_event(evaluator, root, inputs, chips)
        assert [int(truth.sum()), int((~truth).sum())] == spec["support"][event], event
        mean = np.asarray(ref["mean"], dtype=np.float32)[:, None, None]
        raw = [np.where(mask[None], image, mean).astype(np.float32) for image, mask in zip(raw, valid)]
        labels = out / f"{event}_truth.npy"
        np.save(labels, truth, allow_pickle=False)
        rows[event] = {"support": spec["support"][event], "truth_sha256": sha(labels), "methods": {}}
        for seed, model in models.items():
            rng = seed if cohort == "impactmesh" else 0
            for method in METHODS:
                path = out / f"{event}_{seed}_{method}.npz"
                row = score_event(model, fisher[seed], raw, masks, truth, ref, rng, method, path,
                                  steps=spec["steps"], bn_batches=spec["bn_batches"])
                rows[event]["methods"][f"{seed}:{method}"] = row
                save(out / "results.json", rows)
                print("EXTERNAL_ARM_DONE", cohort, event, seed, method, round(row["seconds"], 1), flush=True)
    assert sum(len(r["methods"]) for r in rows.values()) == len(rows) * 3 * len(METHODS)
    save(out / "run.json", dict(metadata, status="completed", results_sha256=sha(out / "results.json")))
    print("EXTERNAL_BASELINES_DONE", cohort, len(rows), flush=True)
