import hashlib

import json

from pathlib import Path, PurePosixPath

import re

import shutil

import sys

import tarfile

import time

from zipfile import ZipFile

import numpy as np

import rasterio

import requests

import torch

RELEASE = '4f1b9c52da789dbad9333e8f62c7b27ff48304bd'

COMMIT = '84400ca74868ada12900f8756e2ba5ddd2f41082'

PROTOCOL_HASH = 'f9e01319fac638a35a22af8ed3a10517c82233dae9b5c46172f30ca22d503e1a'

HF = f'https://huggingface.co/datasets/links-ads/geoid-flood/resolve/{RELEASE}/'

PROTOCOL_URL = (
    f'https://raw.githubusercontent.com/Mahim25800/Research-Flood/{COMMIT}/'
    'revision/prereg/artifacts/px1-geoid-protocol-20261117-v4.zip'
)

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def fetch(url, path, expected, size=None):
    if path.is_file() and sha(path) == expected:
        return
    part = path.with_suffix('.part')
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with part.open('wb') as stream:
                    for chunk in response.iter_content(8 << 20):
                        stream.write(chunk)
            if (size is not None and part.stat().st_size != size) or sha(part) != expected:
                raise ValueError(f'Checksum or size mismatch: {path.name}')
            part.replace(path)
            print('Verified download', path.name, flush=True)
            return
        except (OSError, requests.RequestException, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f'Download failed: {path.name}') from None
            print('Retrying', path.name, type(error).__name__, flush=True)
            time.sleep(5 * (attempt + 1))

def extract(shard, layer, root, tiles):
    suffix = {'s1grd': r'_s1grd_post_[^.]+', 'label': r'_label', 'dem': r'_dem'}[layer]
    field = {'s1grd':'s1_post', 'label':'label', 'dem':'dem'}[layer]
    pattern = re.compile(r'^(EMSR\d+-\d+-\d+)'+suffix+r'\.tif$')
    with tarfile.open(shard, mode='r|') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            matched = pattern.fullmatch(path.name)
            if not member.isfile() or not matched or matched[1] not in tiles:
                continue
            tile = tiles[matched[1]]
            if field in tile:
                raise ValueError(f'Duplicate {field} for {tile["id"]}')
            relative = Path(tile['activation'])/layer/path.name
            dest = root/relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as inp, dest.open('xb') as out:
                shutil.copyfileobj(inp, out)
            tile[field] = relative.as_posix()

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

"""PX1 event-wise segmentation ports. See BASELINES_V2_PROTOCOL.md.

Independent implementation of mechanisms described by TENT, EATA, SAR and CoTTA.
No labels enter these adapters. Prediction never performs an optimiser update.
"""
from copy import deepcopy
from dataclasses import dataclass, asdict
import math

import torch
from torch import nn
from torch.nn import functional as F

METHODS = ('tent_v2', 'eata_v2', 'sar_v2', 'cotta_v2')


@dataclass(frozen=True)
class Config:
    lr: float = 1e-3
    teacher_lr: float = 1e-4
    entropy_margin: float = 0.4 * math.log(2)
    diversity_margin: float = 0.05
    fisher_weight: float = 2000.0
    rho: float = 0.05
    recovery_entropy: float = 0.2
    ema_decay: float = 0.99
    restore_probability: float = 0.01
    anchor_confidence: float = 0.9
    views: int = 32

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f'Nonfinite configuration: {key}')
        if self.lr <= 0 or self.teacher_lr <= 0 or self.views < 1:
            raise ValueError('Positive learning rates and view count required')
        if self.entropy_margin <= 0 or self.rho <= 0 or self.fisher_weight < 0:
            raise ValueError('Invalid loss settings')
        for value in (self.diversity_margin, self.ema_decay, self.restore_probability, self.anchor_confidence):
            if not 0 <= value <= 1:
                raise ValueError('Probability/decay/margin must be in [0,1]')


def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def configure(model, all_weights=False):
    model.train()
    model.requires_grad_(all_weights)
    found = False
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            found = True
            if not module.affine:
                raise ValueError('Affine BatchNorm required')
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
            module.requires_grad_(True)
    if not found:
        raise ValueError('This version supports BatchNorm2d models only')
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def estimate_source_fisher(source_model, batches):
    """Mean squared batch pseudo-label gradient on SOURCE inputs; no model mutation.

    The caller supplies source-training crops, excluding the held-out source event.
    Returns CPU tensors, reusable for the same checkpoint/normalisation/source split.
    """
    model = deepcopy(source_model)
    parameters = configure(model)
    result = {name: torch.zeros_like(p) for name, p in parameters.items()}
    count = 0
    for x in batches:
        logits = model(x)
        loss = F.cross_entropy(logits, logits.detach().argmax(1))
        gradients = torch.autograd.grad(loss, tuple(parameters.values()))
        for name, grad in zip(parameters, gradients):
            if not torch.isfinite(grad).all():
                raise FloatingPointError('Nonfinite source Fisher gradient')
            result[name].add_(grad.detach().square())
        count += 1
    if count == 0:
        raise ValueError('EATA requires nonempty source Fisher batches')
    return {name: (value / count).cpu() for name, value in result.items()}


class Adapter:
    def __init__(self, source_model, method, config=None, fisher=None):
        if method not in METHODS:
            raise ValueError(f'Unknown baseline {method}')
        self.method, self.config = method, config or Config()
        self.model = deepcopy(source_model)
        self.parameters = configure(self.model, all_weights=method == 'cotta_v2')
        self.initial = deepcopy(self.model.state_dict())
        lr = self.config.teacher_lr if method == 'cotta_v2' else self.config.lr
        self.optimizer = torch.optim.Adam(self.parameters.values(), lr=lr)
        self.initial_optimizer = deepcopy(self.optimizer.state_dict())
        self.fisher = {}
        if method == 'eata_v2':
            if fisher is None or set(fisher) != set(self.parameters):
                raise ValueError('EATA requires Fisher for every adapted source parameter')
            for name, parameter in self.parameters.items():
                value = fisher[name].to(parameter)
                if value.shape != parameter.shape or not torch.isfinite(value).all() or (value < 0).any():
                    raise ValueError(f'Invalid Fisher tensor: {name}')
                self.fisher[name] = value.detach().clone()
        self.teacher = self.anchor = None
        if method == 'cotta_v2':
            self.teacher = deepcopy(self.model).requires_grad_(False)
            self.anchor = deepcopy(self.model).requires_grad_(False)
        self.probability_average = None
        self.entropy_average = None
        self.stats = dict(steps=0, updates=0, skipped=0, reliable_pixels=0,
                          selected_pixels=0, recoveries=0, augmented_calls=0, plain_calls=0)

    def reset(self):
        self.model.load_state_dict(self.initial)
        self.optimizer.load_state_dict(deepcopy(self.initial_optimizer))
        self.optimizer.zero_grad(set_to_none=True)
        self.probability_average = self.entropy_average = None
        if self.teacher is not None:
            self.teacher.load_state_dict(self.initial)
            self.anchor.load_state_dict(self.initial)

    def _update(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite adaptation loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.parameters.values()):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError('Nonfinite adaptation gradient')
        self.optimizer.step()
        self.stats['updates'] += 1

    def _eata(self, x):
        logits = self.model(x)
        h = entropy(logits)
        reliable = h < self.config.entropy_margin
        probabilities = logits.softmax(1).movedim(1, -1)[reliable]
        losses = h[reliable]
        self.stats['reliable_pixels'] += losses.numel()
        if probabilities.numel() and self.probability_average is not None:
            similarity = F.cosine_similarity(probabilities.detach(), self.probability_average[None], dim=1)
            diverse = similarity.abs() < self.config.diversity_margin
            probabilities, losses = probabilities[diverse], losses[diverse]
        self.stats['selected_pixels'] += losses.numel()
        if losses.numel() == 0:
            self.stats['skipped'] += 1
            return
        current = probabilities.detach().mean(0)
        self.probability_average = current if self.probability_average is None else 0.9 * self.probability_average + 0.1 * current
        weighted = (losses * torch.exp(self.config.entropy_margin - losses.detach())).mean()
        penalty = sum((self.fisher[n] * (p - self.initial[n]).square()).sum() for n, p in self.parameters.items())
        self._update(weighted + self.config.fisher_weight * penalty)

    def _sar(self, x):
        h = entropy(self.model(x))
        selected = h < self.config.entropy_margin
        self.stats['reliable_pixels'] += int(selected.sum())
        if not selected.any():
            self.stats['skipped'] += 1
            return
        parameters = tuple(self.parameters.values())
        gradients = torch.autograd.grad(h[selected].mean(), parameters)
        norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite sharpness gradient')
        originals = [p.detach().clone() for p in parameters]
        self.optimizer.zero_grad(set_to_none=True)
        value = None
        try:
            with torch.no_grad():
                for p, grad in zip(parameters, gradients):
                    p.add_(grad * (self.config.rho / norm.clamp_min(1e-12)))
            h2 = entropy(self.model(x))
            keep = selected & (h2 < self.config.entropy_margin)
            self.stats['selected_pixels'] += int(keep.sum())
            if keep.any():
                loss = h2[keep].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite sharpness loss')
                loss.backward()
                value = float(loss.detach())
        finally:
            # Restore exactly even if the second filter is empty or forward raises.
            with torch.no_grad():
                for p, original in zip(parameters, originals):
                    p.copy_(original)
        if value is None:
            self.stats['skipped'] += 1
            self.optimizer.zero_grad(set_to_none=True)
            return
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError('Nonfinite second sharpness gradient')
        self.optimizer.step()
        self.stats['updates'] += 1
        self.entropy_average = value if self.entropy_average is None else 0.9 * self.entropy_average + 0.1 * value
        if self.entropy_average < self.config.recovery_entropy:
            self.reset()
            self.stats['recoveries'] += 1

    @torch.no_grad()
    def _teacher_prediction(self, x, augment):
        confidence = self.anchor(x).softmax(1).amax(1).mean()
        if confidence >= self.config.anchor_confidence:
            self.stats['plain_calls'] += 1
            return self.teacher(x)
        if augment is None:
            raise ValueError('CoTTA low-confidence prediction requires spatially invertible SAR augmentation')
        total = None
        for _ in range(self.config.views):
            view, undo = augment(x)
            logits = undo(self.teacher(view))
            total = logits if total is None else total + logits
        self.stats['augmented_calls'] += 1
        return total / self.config.views

    def _cotta(self, x, augment):
        target = self._teacher_prediction(x, augment).softmax(1)
        self._update(-(target * self.model(x).log_softmax(1)).sum(1).mean())
        with torch.no_grad():
            for teacher, student in zip(self.teacher.parameters(), self.model.parameters()):
                teacher.lerp_(student, 1 - self.config.ema_decay)
            for name, p in self.parameters.items():
                restore = torch.rand_like(p) < self.config.restore_probability
                p.copy_(torch.where(restore, self.initial[name], p))

    def step(self, x, augment=None):
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite target input')
        self.stats['steps'] += 1
        self.model.train()
        with torch.enable_grad():
            if self.method == 'tent_v2':
                self._update(entropy(self.model(x)).mean())
            elif self.method == 'eata_v2':
                self._eata(x)
            elif self.method == 'sar_v2':
                self._sar(x)
            else:
                self._cotta(x, augment)

    @torch.no_grad()
    def predict(self, x, augment=None):
        self.model.eval()
        if self.teacher is not None:
            self.teacher.eval()
            self.anchor.eval()
            logits = self._teacher_prediction(x, augment)
        else:
            logits = self.model(x)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite prediction')
        return logits


def sar_augment(std):
    """D4 geometry with exact inverse; +/-1.5 dB shared radiometric offset.

    Operates on normalised VV/VH only; radiometric offsets are scaled by source std.
    """
    def transform(x):
        if x.shape[1] != 2:
            raise ValueError('SAR augmentation requires VV/VH input')
        k = int(torch.randint(4, ()).item())
        flip = bool(torch.randint(2, ()).item())
        value = torch.rot90(x, k, (-2, -1))
        if flip:
            value = value.flip(-1)
        offset = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) * 3 - 1.5)
        value = value + offset / std.to(x).reshape(1, 2, 1, 1)
        def inverse(logits):
            if flip:
                logits = logits.flip(-1)
            return torch.rot90(logits, -k, (-2, -1))
        return value, inverse
    return transform


class Crops:
    def __init__(self, raw, mean, std, device, seed=0, batch=8, size=256):
        if not raw or any(r.shape[0] != 2 or not np.isfinite(r).all() for r in raw):
            raise ValueError('Empty/invalid VV/VH inputs')
        self.raw, self.device = raw, device
        self.mean = np.asarray(mean, dtype='float32')[:, None, None]
        self.std = np.asarray(std, dtype='float32')[:, None, None]
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError('Invalid source normalisation')
        self.rng, self.batch = np.random.default_rng(seed), batch
        self.size = min(size, *(min(r.shape[-2:]) for r in raw))

    def __call__(self):
        values = []
        for index in self.rng.integers(0, len(self.raw), self.batch):
            r = self.raw[index]
            h, w = r.shape[-2:]
            y, x = self.rng.integers(0, h - self.size + 1), self.rng.integers(0, w - self.size + 1)
            value = (r[:, y:y+self.size, x:x+self.size] - self.mean) / self.std
            value = np.rot90(value, int(self.rng.integers(4)), axes=(1, 2))
            if self.rng.random() < 0.5:
                value = value[:, :, ::-1]
            values.append(value.copy())
        return torch.from_numpy(np.stack(values)).to(self.device)

    def image(self, raw):
        return torch.from_numpy(((raw - self.mean) / self.std).copy())[None].to(self.device)

def set_stats(model, mode, reference):
    model.eval()
    refs = dict(reference.named_modules())
    for name, layer in model.named_modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.track_running_stats = mode != 'batch'
            layer.running_mean = None if mode == 'batch' else refs[name].running_mean.detach().clone()
            layer.running_var = None if mode == 'batch' else refs[name].running_var.detach().clone()
            layer.num_batches_tracked = None if mode == 'batch' else refs[name].num_batches_tracked.detach().clone()
    return model

def materialize_models(mount, code, work, spec):
    from contextlib import ExitStack

    with ExitStack() as stack:
        archives = list(mount.rglob("px1_impactmesh_followup.zip"))
        if archives:
            (path,) = archives
            assert sha(path) == spec["impactmesh_archive_sha256"]
            archive = stack.enter_context(ZipFile(path))
        else:
            (path,) = [p for p in mount.rglob("protocol.json")
                       if sha(p) == spec["impactmesh_protocol_sha256"]]
            root = path.parent
        checkpoints = {}
        for name, expected in spec["impactmesh_files"].items():
            source = archive.open(name) if archives else (root / name).open("rb")
            dest = code / name if name.endswith(".py") else work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Restore the ImpactMesh adaptation implementation in the temporary
            # copy of the GEOID loader so both ResNet-50 cohorts use the same code.
            with source, dest.open("wb") as writer:
                shutil.copyfileobj(source, writer)
            assert sha(dest) == expected, name
            if name.endswith(".pt"):
                checkpoints[int(dest.stem[-1])] = dest
    assert set(checkpoints) == {0, 1, 2}
    return checkpoints

def flood_metrics(truth, score, threshold):
    pred = score >= threshold
    tp, fp, fn, tn = (int(mask.sum()) for mask in
                      (pred & truth, pred & ~truth, ~pred & truth, ~pred & ~truth))
    fpr, recall, _ = roc_curve(truth, score)
    return dict(ap=float(average_precision_score(truth, score)), iou=tp / (tp + fp + fn),
                miss=fn / (tp + fn), fpr=fp / (fp + tn),
                matched_recall=np.interp([.02, .05], fpr, recall).tolist(),
                tp=tp, fp=fp, fn=fn, tn=tn)

def load_event(root, chips, hashes):
    event = {key: [] for key in ("raw", "terr", "radar_valid", "terrain_valid")}
    scoring_masks = []
    labels = []
    for chip in chips:
        prepared = root / "prepared" / f"{chip}.npz"
        annotation = root / "labels" / f"{chip}.npy"
        assert sha(prepared) == hashes[chip]["input_sha256"], chip
        assert sha(annotation) == hashes[chip]["label_sha256"], chip
        actual = np.load(annotation, allow_pickle=False)
        assert np.isin(actual, [0, 1, 2, 255]).all(), chip
        keep = (actual == 0) | (actual == 2)
        scoring_masks.append(keep)
        labels.append(actual[keep] == 2)
        with np.load(prepared, allow_pickle=False) as data:
            assert data["raw"].shape == (2, *actual.shape), chip
            assert data["terr"].shape == (3, *actual.shape), chip
            assert data["rv"].shape == data["hv"].shape == actual.shape, chip
            for key, field in zip(event, ("raw", "terr", "rv", "hv")):
                event[key].append(data[field])
    event["physics_terrain"] = event["terr"]
    event["lab"] = [np.full(x.shape[1:], 255, np.uint8) for x in event["raw"]]
    event["clean"] = [False] * len(chips)
    event["hand_ok"] = sum(bool(mask.any()) for mask in event["terrain_valid"])
    return event, scoring_masks, np.concatenate(labels)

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



def otsu_dark(values):
    """Otsu threshold of a 1-D sample and the mean of the class below it."""
    v = values[values > -49.9]
    hist, edges = np.histogram(v, bins=256)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    s0 = np.cumsum(hist * c)
    mu0 = s0 / np.maximum(w0, 1); mu1 = (s0[-1] - s0) / np.maximum(w1, 1)
    k = int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))
    return float(c[k]), float(mu0[k])

def valid_adaptive_dark(raw_list, valid_list):
    """Same sampling grid as legacy, excluding invalid observations in both bands."""
    out = []
    for ch, cap in [(0, VV_CAP), (1, VH_CAP)]:
        values = np.concatenate([r[ch].ravel()[::7][v.ravel()[::7]] for r, v in zip(raw_list, valid_list)])
        values = values[np.isfinite(values) & (values > -49.9)]
        if not values.size:
            out.append(-float('inf'))  # no physical additions; teacher-only or skipped update
        else:
            threshold, dark_mean = otsu_dark(values)
            out.append(min(cap, (threshold + dark_mean) / 2))
    return out

def adaptive_water_mask(raw, terrain, tv, th):
    mask = ((raw[:, 0] < tv) & (raw[:, 1] < th)
            & (terrain[:, 2] * 50 < HAND_LOW) & (terrain[:, 1] * 10 < SLOPE_LOW))
    if terrain.shape[1] == 5:  # corrected variant: aligned radar and terrain validity
        mask = mask & (terrain[:, 3] > 0.5) & (terrain[:, 4] > 0.5)
    return mask

def darkness_only_water_mask(raw, terrain, tv, th):
    if terrain.shape[1] != 5:
        raise ValueError("Darkness-only mode requires the explicit radar-validity mask")
    return (raw[:, 0] < tv) & (raw[:, 1] < th) & (terrain[:, 3] > 0.5)
def prepare_selected(work, root, spec, evaluator, hand_fetch):
    tiles = {name: {"id": name, "activation": row["activation"]}
             for name, row in spec["tiles"].items()}
    for entry in spec["shards"]:
        path = PurePosixPath(entry["path"])
        layer = path.parts[-2]
        assert layer in {"s1grd", "dem", "label"} and path.parts[:3] == ("geoid-flood-heldout", "shards", "test")
        local = work / path.name
        fetch(HF + entry["path"], local, entry["lfs"]["oid"], entry["size"])
        extract(local, layer, root, tiles)
        local.unlink()
    hand_fetch.TILE_DIR = str(work / "hand_source")
    if not hand_fetch.probe():
        raise RuntimeError("Pinned HAND source is unavailable")
    for name, expected in spec["tiles"].items():
        tile = tiles[name]
        for layer in ("s1_post", "dem", "label"):
            assert tile[layer] == expected[layer], (name, layer)
            assert sha(root / tile[layer]) == spec["raster_hashes"][tile[layer]], tile[layer]
        tile["hand"] = expected["hand"]
        if tile["hand"] is None:
            continue
        _, _, (crs, affine, height, width) = evaluator.chips(root, tile)
        hand = hand_fetch.hand_on_grid(affine, crs, (height, width), preserve_nodata=True)
        path = root / tile["hand"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=1,
                           dtype="float32", crs=crs, transform=affine, nodata=np.nan,
                           compress="deflate") as stream:
            stream.write(hand, 1)
        assert sha(path) == spec["raster_hashes"][tile["hand"]], tile["hand"]
    for path in Path(hand_fetch.TILE_DIR).glob("*.tif"):
        assert sha(path) == spec["hand_sources"][path.name], path.name
    print("GEOID_INPUTS_VERIFIED", len(spec["raster_hashes"]), flush=True)
    return tiles

def load_archived_event(evaluator, root, tiles, windows):
    event = defaultdict(list)
    labels = []
    for name, y, x in windows:
        tile = tiles[name]
        raw, valid, grid = evaluator.chips(root, tile)
        dem, _ = evaluator.raster(root, tile["dem"], grid)
        dem = dem[0].astype("float32").filled(np.nan)
        hand = np.full(dem.shape, np.nan, dtype="float32")
        if tile["hand"]:
            values, _ = evaluator.raster(root, tile["hand"], grid)
            hand = values[0].astype("float32").filled(np.nan)
        north, east = np.gradient(dem, 10)
        slope = np.degrees(np.arctan(np.hypot(north, east)))
        terrain_valid = np.isfinite(dem) & np.isfinite(slope) & np.isfinite(hand) & (hand >= 0)
        terrain = np.stack([np.zeros_like(dem), np.nan_to_num(slope, nan=90) / 10,
                            np.where(terrain_valid, np.clip(hand, 0, 100), 100) / 50])
        truth, _ = evaluator.raster(root, tile["label"], grid)
        truth = truth[0].filled(255)
        assert np.isin(truth, [0, 1, 2, 255]).all()
        window = np.s_[y:y + 512, x:x + 512]
        assert valid[window].sum() >= 512 * 512 // 2
        event["raw"].append(raw[:, window[0], window[1]].copy())
        event["radar_valid"].append(valid[window].copy())
        event["terrain_valid"].append(terrain_valid[window].copy())
        event["physics_terrain"].append(terrain[:, window[0], window[1]].astype("float32"))
        labels.append(np.where(valid[window], truth[window], 255).astype("uint8"))
    event["lab"] = [np.full(y.shape, 255, dtype="uint8") for y in labels]
    event["clean"] = [False] * len(labels)
    return event, np.stack(labels)

from types import SimpleNamespace
from collections import defaultdict
HAND_LOW, SLOPE_LOW, VV_CAP, VH_CAP = 5., 3., -15., -22.
P_HI, P_LO, LR_ST, EMA, IGNORE = .9, .1, 1e-4, .99, 255

class AlignedCrops(Crops):
    # Identical indices, offsets, rotations and flips to H1 Crops.
    def __init__(self, raw, mean, std, device, seed, valid, rule):
        super().__init__(raw,mean,std,device,seed)
        self.valid,self.rule=valid,rule
        assert len(raw)==len(valid)==len(rule)
    def paired(self):
        xs,rs,vs,ms=[],[],[],[]
        for index in self.rng.integers(0,len(self.raw),self.batch):
            r=self.raw[index];h,w=r.shape[-2:]
            y,x=self.rng.integers(0,h-self.size+1),self.rng.integers(0,w-self.size+1)
            sl=np.s_[y:y+self.size,x:x+self.size]
            q=r[:,sl[0],sl[1]]
            v=self.valid[index][sl];m=self.rule[index][sl]
            a=(q-self.mean)/self.std
            k=int(self.rng.integers(4))
            a=np.rot90(a,k,axes=(1,2));q=np.rot90(q,k,axes=(1,2))
            v=np.rot90(v,k);m=np.rot90(m,k)
            if self.rng.random()<.5:
                a=a[:,:,::-1];q=q[:,:,::-1];v=v[:,::-1];m=m[:,::-1]
            xs.append(a.copy());rs.append(q.copy());vs.append(v.copy());ms.append(m.copy())
        return tuple(torch.from_numpy(np.stack(z)).to(self.device) for z in (xs,rs,vs,ms))

def fixed_bn(network,source,raw,ref,rng,device,batches):
    crops=Crops(raw,ref['mean'],ref['std'],device,seed=rng)
    return calibrate_adapter(SimpleNamespace(model=network,teacher=None),source,crops,batches)

def event_rules(raw_original, valid, terrain, terrain_valid):
    tv,th=valid_adaptive_dark(raw_original,valid)
    dark=[];joint=[]
    for raw,rv,terr,hv in zip(raw_original,valid,terrain,terrain_valid):
        d=(raw[0]<tv)&(raw[1]<th)&rv
        j=d & hv & (terr[2]*50 < HAND_LOW) & (terr[1]*10 < SLOPE_LOW)
        dark.append(d);joint.append(j)
    return dark,joint,[float(x) if math.isfinite(x) else None for x in (tv,th)]

def control_model(source,raw,valid,rule,ref,rng,arm,steps=200,bn_batches=50,device='cuda'):
    torch.manual_seed(rng)
    model=deepcopy(source)
    stats=dict(steps=0,updates=0,skipped=0,pseudo_water=0,pseudo_dry=0,
               physical_additions=0,physical_conflicts=0,invalid_targets_removed=0)
    initial_bn=None;final_bn=None
    if arm=='source':
        model.eval()
        return model,stats,initial_bn,final_bn,0.
    initial_bn=fixed_bn(model,source,raw,ref,rng,device,bn_batches)
    if arm=='adabn':
        return model,stats,initial_bn,initial_bn,0.
    assert arm in ('ordinary','darkness','joint')
    # Method-native AdaBN initialization; reset RNG for exactly the same
    # 200 adaptation crops used by H1, then the same post-adaptation BN stream.
    for m in model.modules():
        if isinstance(m,nn.BatchNorm2d):m.momentum=.1
    teacher=deepcopy(model).eval().requires_grad_(False)
    model.train()
    opt=torch.optim.Adam(model.parameters(),lr=LR_ST)
    ce=nn.CrossEntropyLoss(weight=torch.tensor([1.,3.],device=device),ignore_index=IGNORE)
    crops=AlignedCrops(raw,ref['mean'],ref['std'],device,rng,valid,rule)
    mean=torch.as_tensor(ref['mean'],dtype=torch.float32,device=device)[None,:,None,None]
    std=torch.as_tensor(ref['std'],dtype=torch.float32,device=device)[None,:,None,None]
    for _ in range(steps):
        stats['steps']+=1
        x,r,rv,mask=crops.paired()
        with torch.no_grad():
            pt=teacher(x).softmax(1)[:,1]
            y=torch.full_like(pt,IGNORE,dtype=torch.long)
            y[pt>P_HI]=1;y[pt<P_LO]=0
            if arm!='ordinary':
                stats['physical_additions']+=int((mask&(pt>=P_LO)&(pt<=P_HI)).sum())
                stats['physical_conflicts']+=int((mask&(pt<P_LO)).sum())
                y[mask&(pt>=P_LO)]=1;y[mask&(pt<P_LO)]=IGNORE
            stats['invalid_targets_removed']+=int(((y!=IGNORE)&~rv).sum())
            y[~rv]=IGNORE
            stats['pseudo_water']+=int((y==1).sum());stats['pseudo_dry']+=int((y==0).sum())
            off=torch.rand(r.shape[0],1,1,1,device=device)*3-1.5
        if not bool((y!=IGNORE).any()):
            stats['skipped']+=1;continue
        xs=(r+off-mean)/std
        xs=xs+0.1*torch.randn_like(xs)
        loss=ce(model(xs),y)
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite self-training loss')
        opt.zero_grad();loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('nonfinite self-training gradient')
        opt.step();stats['updates']+=1
        with torch.no_grad():
            for t,s in zip(teacher.parameters(),model.parameters()):t.mul_(EMA).add_(s.detach(),alpha=1-EMA)
            for t,s in zip(teacher.buffers(),model.buffers()):
                if t.dtype.is_floating_point:t.mul_(EMA).add_(s,alpha=1-EMA)
                else:t.copy_(s)
    assert stats['updates']+stats['skipped']==steps
    with torch.no_grad():
        delta=float(torch.stack([(t-s).square().sum() for t,s in zip(teacher.parameters(),source.parameters())]).sum().sqrt())
    assert math.isfinite(delta)
    final_bn=fixed_bn(teacher,source,raw,ref,rng,device,bn_batches)
    return teacher,stats,initial_bn,final_bn,delta

def score_control(source,raw,valid,rule,masks,truth,ref,rng,arm,path,steps,bn_batches):
    start=time.perf_counter()
    final,stats,initial_bn,final_bn,delta=control_model(source,raw,valid,rule,ref,rng,arm,steps,bn_batches)
    crops=Crops(raw,ref['mean'],ref['std'],'cuda',seed=rng)
    with torch.no_grad():
        values=np.concatenate([final(crops.image(r)).softmax(1)[0,1].cpu().numpy()[m] for r,m in zip(raw,masks)])
    assert values.dtype==np.float32 and values.shape==truth.shape and np.isfinite(values).all()
    assert 0<=values.min()<=values.max()<=1
    np.savez_compressed(path,scores=values)
    row=flood_metrics(truth,values,ref['threshold'])
    row['fdp']=row['fp']/(row['tp']+row['fp']) if row['tp']+row['fp'] else None
    prob=np.clip(values.astype(np.float64),1e-12,1-1e-12)
    row['mean_scored_entropy']=float(np.mean(-prob*np.log(prob)-(1-prob)*np.log1p(-prob)))
    return dict(**row,adaptation_stats=stats,initial_bn_sha256=initial_bn,bn_sha256=final_bn,
                parameter_delta_l2=delta,predicted_flood_fraction=(row['tp']+row['fp'])/values.size,
                adaptation_seed=rng,score_file=path.name,score_sha256=sha(path),
                seconds=time.perf_counter()-start)

def run_controls(spec,expected_sha):
    assert torch.cuda.is_available() and Path('/kaggle/input').is_dir()
    assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==expected_sha
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    work=Path('/tmp/px1_schedule_matched_controls');out=Path('/kaggle/working/schedule_matched_controls')
    work.mkdir();out.mkdir()
    code=work/'code';cohort=spec['cohort']
    if cohort=='geoid':
        assert spec['release']==RELEASE and spec['geoid_protocol_sha256']==PROTOCOL_HASH
        fetch(PROTOCOL_URL,work/'protocol.zip',PROTOCOL_HASH)
        with ZipFile(work/'protocol.zip') as z:z.extractall(code)
    checkpoints=materialize_models(Path('/kaggle/input'),code,work,spec)
    sys.path[:0]=[str(code/'revision'),str(code/'revision/fresh_sar_test'),str(code/'src')]
    from experiment import FloodResNet
    models={}
    for seed,path in sorted(checkpoints.items()):
        model=FloodResNet(cin=2).cuda()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        models[seed]=model.eval()
    if cohort=='impactmesh':
        root,inputs=impact_inputs(Path('/kaggle/input'),work,spec)
    else:
        import geoid_evaluate as evaluator
        import hand_fetch
        assert set(spec['selected'])==evaluator.ACTIVATIONS
        root=work/'rasters';root.mkdir()
        inputs=prepare_selected(work,root,spec,evaluator,hand_fetch)
    ref=spec['calibration'];arms=spec['controls']
    truth_dir=out/'truth';truth_dir.mkdir()
    rows={arm:{} for arm in arms}
    for arm in arms:(out/arm).mkdir()
    meta=dict(cohort=cohort,spec_sha256=expected_sha,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              cuda=torch.version.cuda,arms=arms,seeds=sorted(models),status='running',
              analysis_status=spec['analysis_status'],parent_protocol_sha256=spec['parent_protocol_sha256'],
              expected_rows=len(spec['selected'])*3*len(arms))
    save(out/'protocol.json',spec);save(out/'run.json',meta)
    for event,chips in spec['selected'].items():
        if cohort=='impactmesh':
            ev,masks,truth=load_event(root,chips,inputs)
        else:
            ev,labels=load_archived_event(evaluator,root,inputs,chips)
            masks=[(label==0)|(label==2) for label in labels]
            truth=np.concatenate([label[mask]==2 for label,mask in zip(labels,masks)])
        assert [int(truth.sum()),int((~truth).sum())]==spec['support'][event],event
        labels=truth_dir/f'{event}_truth.npy';np.save(labels,truth,allow_pickle=False)
        assert sha(labels)==spec['truth_sha256'][event],('truth mismatch',event)
        original=ev['raw'];valid=ev['radar_valid']
        dark,joint,thresholds=event_rules(original,valid,ev['physics_terrain'],ev['terrain_valid'])
        mean=np.asarray(ref['mean'],dtype=np.float32)[:,None,None]
        raw=[np.where(v[None],r,mean).astype(np.float32) for r,v in zip(original,valid)]
        for arm in arms:
            rows[arm][event]=dict(support=spec['support'][event],truth_sha256=sha(labels),
                                  truth_file='../truth/'+labels.name,methods={},dark_thresholds=thresholds)
        for seed,model in models.items():
            rng=seed if cohort=='impactmesh' else 0
            for arm in arms:
                rule=joint if arm=='joint' else dark
                path=out/arm/f'{event}_{seed}_{arm}.npz'
                row=score_control(model,raw,valid,rule,masks,truth,ref,rng,arm,path,spec['steps'],spec['bn_batches'])
                rows[arm][event]['methods'][f'{seed}:{arm}']=row
                save(out/arm/'results.json',rows[arm])
                print('H2_ARM_DONE',cohort,event,seed,arm,round(row['seconds'],1),flush=True)
    manifests={}
    for arm in arms:
        assert sum(len(x['methods']) for x in rows[arm].values())==len(spec['selected'])*3
        save(out/arm/'run.json',dict(status='completed',cohort=cohort,arm=arm,spec_sha256=expected_sha,
                                    rows=len(spec['selected'])*3,results_sha256=sha(out/arm/'results.json')))
        manifests[arm]=sha(out/arm/'run.json')
    save(out/'run.json',dict(meta,status='completed',arm_manifests=manifests))
    print('H2_COMPLETE',cohort,meta['expected_rows'],flush=True)

run_controls({'selected': {'EMSR788': ['EMSR788_1_30TWT_x575005_y5276845', 'EMSR788_1_30TWT_x577565_y5287595', 'EMSR788_1_30TWT_x582685_y5285035', 'EMSR788_1_30TWT_x582685_y5295275', 'EMSR788_1_30TWT_x585245_y5287595', 'EMSR788_1_30TWT_x585245_y5295275', 'EMSR788_1_30TWT_x587805_y5287595', 'EMSR788_1_30TWT_x587805_y5295275', 'EMSR788_1_30TWT_x590365_y5292715', 'EMSR788_1_30TWT_x595485_y5290155', 'EMSR788_1_30UWU_x587805_y5300395', 'EMSR788_1_30UWU_x590365_y5302955', 'EMSR788_1_30UWU_x592925_y5300395', 'EMSR788_1_30UWU_x595485_y5302955', 'EMSR788_1_30UWU_x598045_y5297835', 'EMSR788_1_30UWU_x598045_y5305515', 'EMSR788_1_30UWU_x603165_y5300395', 'EMSR788_2_30UWU_x591545_y5326135', 'EMSR788_2_30UWU_x594105_y5331255', 'EMSR788_3_30UWU_x590105_y5319735', 'EMSR788_3_30UWU_x592665_y5322295', 'EMSR788_3_30UWU_x600345_y5322295', 'EMSR788_4_30UWU_x589105_y5301375', 'EMSR788_4_30UWU_x591665_y5306495', 'EMSR788_5_30TWT_x580175_y5279565', 'EMSR788_5_30TWT_x582735_y5277005', 'EMSR788_5_30TWT_x582735_y5284685', 'EMSR788_5_30TWT_x585295_y5279565', 'EMSR788_5_30TWT_x585295_y5287245', 'EMSR788_5_30TWT_x585295_y5297485', 'EMSR788_5_30TWT_x587855_y5287245', 'EMSR788_5_30TWT_x587855_y5294925', 'EMSR788_6_30TWT_x549555_y5285625', 'EMSR788_6_30TWT_x552115_y5288185', 'EMSR788_6_30TWT_x557235_y5285625', 'EMSR788_6_30TWT_x559795_y5285625', 'EMSR788_6_30TWT_x562355_y5283065', 'EMSR788_6_30TWT_x562355_y5290745', 'EMSR788_6_30TWT_x564915_y5285625', 'EMSR788_6_30TWT_x564915_y5293305', 'EMSR788_6_30TWT_x567475_y5285625', 'EMSR788_6_30TWT_x572935_y5257205', 'EMSR788_6_30TWT_x572935_y5264885', 'EMSR788_6_30TWT_x572935_y5277945', 'EMSR788_6_30TWT_x575495_y5264885', 'EMSR788_6_30TWT_x575495_y5280505', 'EMSR788_6_30TWT_x578055_y5264885', 'EMSR788_6_30TWT_x583175_y5259765'], 'EMSR789': ['EMSR789_1_17MNV_x578785_y9925405', 'EMSR789_1_17MNV_x581345_y9912605', 'EMSR789_1_17MNV_x581345_y9915165', 'EMSR789_1_17MNV_x581345_y9920285', 'EMSR789_1_17MNV_x583905_y9910045', 'EMSR789_1_17MNV_x583905_y9915165', 'EMSR789_1_17MNV_x583905_y9917725', 'EMSR789_1_17MNV_x583905_y9920285', 'EMSR789_1_17MNV_x586465_y9907485', 'EMSR789_1_17MNV_x586465_y9910045', 'EMSR789_1_17MNV_x586465_y9915165', 'EMSR789_1_17MNV_x586465_y9917725', 'EMSR789_1_17MNV_x586465_y9920285', 'EMSR789_1_17MNV_x589025_y9904925', 'EMSR789_1_17MNV_x589025_y9907485', 'EMSR789_1_17MNV_x589025_y9912605', 'EMSR789_1_17MNV_x589025_y9915165', 'EMSR789_1_17MNV_x589025_y9917725', 'EMSR789_1_17MNV_x591585_y9910045', 'EMSR789_1_17MNV_x591585_y9912605', 'EMSR789_1_17MNV_x591585_y9917725', 'EMSR789_1_17MNV_x594145_y9907485', 'EMSR789_1_17MNV_x594145_y9910045', 'EMSR789_1_17MNV_x594145_y9915165', 'EMSR789_2_17MNU_x551385_y9897225', 'EMSR789_2_17MNU_x553945_y9891855', 'EMSR789_2_17MNU_x553945_y9899785', 'EMSR789_2_17MNU_x556505_y9881615', 'EMSR789_2_17MNU_x556505_y9889295', 'EMSR789_2_17MNU_x556505_y9897225', 'EMSR789_2_17MNU_x559065_y9889295', 'EMSR789_2_17MNU_x559065_y9891855', 'EMSR789_2_17MNU_x559065_y9897225', 'EMSR789_2_17MNU_x561625_y9889295', 'EMSR789_2_17MNU_x561625_y9897225', 'EMSR789_2_17MNU_x566745_y9889295', 'EMSR789_2_17MNV_x551385_y9904905', 'EMSR789_2_17MNV_x551385_y9907465', 'EMSR789_2_17MNV_x553945_y9904905', 'EMSR789_2_17MNV_x553945_y9907465', 'EMSR789_2_17MNV_x553945_y9912585', 'EMSR789_2_17MNV_x553945_y9915145', 'EMSR789_2_17MNV_x553945_y9917705', 'EMSR789_2_17MNV_x556505_y9904905', 'EMSR789_2_17MNV_x556505_y9907465', 'EMSR789_2_17MNV_x559065_y9902345', 'EMSR789_2_17MNV_x559065_y9904905', 'EMSR789_2_17MNV_x561625_y9902345'], 'EMSR795': ['EMSR795_2_32TPP_x659635_y4859655', 'EMSR795_2_32TPP_x662195_y4857095', 'EMSR795_2_32TPP_x662195_y4859655', 'EMSR795_2_32TPP_x664755_y4854535', 'EMSR795_2_32TPP_x669875_y4851975', 'EMSR795_2_32TPP_x669875_y4854535', 'EMSR795_2_32TPP_x672435_y4854535', 'EMSR795_2_32TPP_x672435_y4857095', 'EMSR795_2_32TPP_x674995_y4859655', 'EMSR795_6_32TPP_x628855_y4844385', 'EMSR795_6_32TPP_x628855_y4846945', 'EMSR795_6_32TPP_x628855_y4852065', 'EMSR795_6_32TPP_x628855_y4854625', 'EMSR795_6_32TPP_x628855_y4857185', 'EMSR795_6_32TPP_x631415_y4844385', 'EMSR795_6_32TPP_x631415_y4849505', 'EMSR795_6_32TPP_x631415_y4852065', 'EMSR795_6_32TPP_x631415_y4854625', 'EMSR795_6_32TPP_x631415_y4857185', 'EMSR795_6_32TPP_x633975_y4849505', 'EMSR795_6_32TPP_x633975_y4852065', 'EMSR795_6_32TPP_x633975_y4854625', 'EMSR795_6_32TPP_x636535_y4839265', 'EMSR795_6_32TPP_x636535_y4841825', 'EMSR795_6_32TPP_x636535_y4844385', 'EMSR795_6_32TPP_x636535_y4846945', 'EMSR795_6_32TPP_x636535_y4854625', 'EMSR795_6_32TPP_x636535_y4857185', 'EMSR795_6_32TPP_x639095_y4839265', 'EMSR795_6_32TPP_x639095_y4844385', 'EMSR795_6_32TPP_x639095_y4846945', 'EMSR795_6_32TPP_x639095_y4849505', 'EMSR795_6_32TPP_x639095_y4857185', 'EMSR795_6_32TPP_x641655_y4844385', 'EMSR795_6_32TPP_x641655_y4846945', 'EMSR795_6_32TPP_x641655_y4849505', 'EMSR795_6_32TPP_x641655_y4852065', 'EMSR795_6_32TPP_x641655_y4857185', 'EMSR795_6_32TPP_x644215_y4841825', 'EMSR795_6_32TPP_x644215_y4844385', 'EMSR795_6_32TPP_x644215_y4849505', 'EMSR795_6_32TPP_x644215_y4852065', 'EMSR795_6_32TPP_x644215_y4854625', 'EMSR795_6_32TPP_x644215_y4857185', 'EMSR795_6_32TPP_x646775_y4844385', 'EMSR795_6_32TPP_x646775_y4846945', 'EMSR795_6_32TPP_x646775_y4849505', 'EMSR795_6_32TPP_x649335_y4844385'], 'EMSR797': ['EMSR797_1_33TXK_x683095_y4951665', 'EMSR797_1_33TXK_x688215_y4943985', 'EMSR797_1_33TXK_x690775_y4941425', 'EMSR797_2_33TYK_x700925_y4950885', 'EMSR797_2_33TYK_x700925_y4958585', 'EMSR797_2_33TYK_x703485_y4953445', 'EMSR797_2_33TYK_x703485_y4958585', 'EMSR797_2_33TYK_x706045_y4961145', 'EMSR797_2_33TYK_x708605_y4961145', 'EMSR797_2_33TYK_x711165_y4961145', 'EMSR797_2_33TYK_x716285_y4966265', 'EMSR797_2_33TYK_x716285_y4968825', 'EMSR797_2_33TYK_x718845_y4963705', 'EMSR797_2_33TYK_x718845_y4968825', 'EMSR797_2_33TYK_x718845_y4971385'], 'EMSR799': ['EMSR799_2_19KDB_x494145_y8145165', 'EMSR799_2_19KDB_x499265_y8134925', 'EMSR799_2_19KDB_x504385_y8119565', 'EMSR799_2_19KEB_x512065_y8117005', 'EMSR799_2_19KEB_x517185_y8111605', 'EMSR799_2_19KEB_x519745_y8103925', 'EMSR799_2_19KEB_x522305_y8101365', 'EMSR799_2_19KEB_x522305_y8122125', 'EMSR799_2_19KEB_x524865_y8111605', 'EMSR799_2_19KEB_x524865_y8127245', 'EMSR799_2_19KEB_x527425_y8111605', 'EMSR799_2_19KEB_x527425_y8122125', 'EMSR799_2_19KEB_x529985_y8109045', 'EMSR799_2_19KEB_x529985_y8124685', 'EMSR799_2_19KEB_x532545_y8103925', 'EMSR799_2_19KEB_x532545_y8134925', 'EMSR799_2_19KEB_x535105_y8117005', 'EMSR799_2_19KEB_x537665_y8098805', 'EMSR799_2_19KEB_x537665_y8119565', 'EMSR799_2_19KEB_x545905_y8109045', 'EMSR799_4_19KFA_x624895_y7999555', 'EMSR799_4_19KFA_x635135_y7994435', 'EMSR799_4_19KFA_x642815_y7994435', 'EMSR799_4_19KFA_x650495_y8002115', 'EMSR799_4_19KFA_x658175_y8004675', 'EMSR799_4_19KFA_x668415_y7994435', 'EMSR799_4_19KFV_x630015_y7963715', 'EMSR799_4_19KFV_x632575_y7963715', 'EMSR799_4_19KFV_x635135_y7956035', 'EMSR799_4_19KFV_x637695_y7956035', 'EMSR799_4_19KFV_x640255_y7943235', 'EMSR799_4_19KFV_x640255_y7981635', 'EMSR799_4_19KFV_x642815_y7950915', 'EMSR799_4_19KFV_x642815_y7971395', 'EMSR799_4_19KFV_x645375_y7991875', 'EMSR799_4_19KFV_x650495_y7948355', 'EMSR799_4_19KFV_x650495_y7984195', 'EMSR799_4_19KFV_x653055_y7940675', 'EMSR799_4_19KFV_x653055_y7956035', 'EMSR799_4_19KFV_x653055_y7991875', 'EMSR799_4_19KFV_x655615_y7971395', 'EMSR799_4_19KFV_x658175_y7940675', 'EMSR799_4_19KFV_x658175_y7950915', 'EMSR799_4_19KFV_x660735_y7938115', 'EMSR799_4_19KFV_x660735_y7979075', 'EMSR799_4_19KFV_x665855_y7966275', 'EMSR799_4_19KFV_x668415_y7976515', 'EMSR799_4_19KFV_x670975_y7973955'], 'EMSR802': ['EMSR802_1_35TLL_x382115_y5059535', 'EMSR802_1_35TLL_x382115_y5062095', 'EMSR802_1_35TLL_x382115_y5064655', 'EMSR802_1_35TLL_x384675_y5064655', 'EMSR802_1_35TLL_x384675_y5067215', 'EMSR802_1_35TLL_x384675_y5085135', 'EMSR802_1_35TLL_x387235_y5064655', 'EMSR802_1_35TLL_x387235_y5074895', 'EMSR802_1_35TLL_x387235_y5077455', 'EMSR802_1_35TLL_x387235_y5080015', 'EMSR802_1_35TLL_x387235_y5082575', 'EMSR802_1_35TLL_x387235_y5085135', 'EMSR802_1_35TLL_x389795_y5074895', 'EMSR802_1_35TLL_x389795_y5077455', 'EMSR802_1_35TLL_x392355_y5074895', 'EMSR802_1_35TLL_x394915_y5067215', 'EMSR802_1_35TLL_x394915_y5069775', 'EMSR802_1_35TLL_x394915_y5072335', 'EMSR802_2_35TLL_x398675_y5065315', 'EMSR802_2_35TLL_x398675_y5067875', 'EMSR802_2_35TLL_x401235_y5065315', 'EMSR802_2_35TLL_x401235_y5070435', 'EMSR802_2_35TLL_x403795_y5065315', 'EMSR802_2_35TLL_x403795_y5067875', 'EMSR802_2_35TLL_x403795_y5070435', 'EMSR802_2_35TLL_x403795_y5072995', 'EMSR802_2_35TLL_x403795_y5075555', 'EMSR802_2_35TLL_x406355_y5070435', 'EMSR802_2_35TLL_x406355_y5072995', 'EMSR802_2_35TLL_x406355_y5075555', 'EMSR802_2_35TML_x408915_y5065315', 'EMSR802_2_35TML_x408915_y5067875', 'EMSR802_2_35TML_x408915_y5070435', 'EMSR802_2_35TML_x408915_y5072995', 'EMSR802_2_35TML_x411475_y5070435', 'EMSR802_2_35TML_x411475_y5072995', 'EMSR802_2_35TML_x411475_y5075555', 'EMSR802_3_35TML_x418845_y5075485', 'EMSR802_3_35TML_x418845_y5078045', 'EMSR802_3_35TML_x421405_y5075485', 'EMSR802_3_35TML_x421405_y5078045', 'EMSR802_3_35TML_x423965_y5078045', 'EMSR802_3_35TML_x423965_y5080605', 'EMSR802_3_35TML_x426525_y5080605', 'EMSR802_3_35TML_x426525_y5083165', 'EMSR802_3_35TML_x429085_y5075485', 'EMSR802_3_35TML_x429085_y5083165', 'EMSR802_3_35TML_x431645_y5078045'], 'EMSR838': ['EMSR838_10_43SBU_x268285_y3824435', 'EMSR838_1_43SDS_x413035_y3593425', 'EMSR838_1_43SDS_x423275_y3603665', 'EMSR838_1_43SDS_x428395_y3601105', 'EMSR838_1_43SDS_x430955_y3606225', 'EMSR838_1_43SDS_x433515_y3606225', 'EMSR838_1_43SDS_x436075_y3611345', 'EMSR838_1_43SDS_x441195_y3601105', 'EMSR838_1_43SDS_x446565_y3611345', 'EMSR838_2_43RCQ_x390495_y3463925', 'EMSR838_2_43RCQ_x398175_y3466485', 'EMSR838_2_43RCQ_x403295_y3466485', 'EMSR838_2_43RCQ_x405855_y3474165', 'EMSR838_2_43RDQ_x410975_y3479285', 'EMSR838_2_43RDQ_x423775_y3489525', 'EMSR838_3_43RBP_x257615_y3301665', 'EMSR838_3_43RBP_x265295_y3299105', 'EMSR838_3_43RBP_x272975_y3304225', 'EMSR838_3_43RBP_x275535_y3315045', 'EMSR838_3_43RBP_x278095_y3320165', 'EMSR838_3_43RBP_x285775_y3312485', 'EMSR838_3_43RBP_x288335_y3317605', 'EMSR838_3_43RBP_x290895_y3325285', 'EMSR838_3_43RBP_x298575_y3315045', 'EMSR838_3_43RBP_x301135_y3325285', 'EMSR838_3_43RCP_x334415_y3340645', 'EMSR838_3_43RCP_x339535_y3338085', 'EMSR838_3_43RCP_x344655_y3343205', 'EMSR838_3_43RCP_x349775_y3348325', 'EMSR838_3_43RCP_x354895_y3353445', 'EMSR838_3_43RCP_x367695_y3356005', 'EMSR838_3_43RCP_x377935_y3363685', 'EMSR838_3_43RCP_x388175_y3366245', 'EMSR838_3_43RCP_x390735_y3373925', 'EMSR838_3_43RCP_x395855_y3376485', 'EMSR838_4_43RDQ_x429215_y3410425', 'EMSR838_5_42RYV_x775795_y3410385', 'EMSR838_5_42RYV_x780915_y3410385', 'EMSR838_5_42RYV_x783475_y3421205', 'EMSR838_5_42RYV_x788595_y3418645', 'EMSR838_5_42RYV_x791155_y3423765', 'EMSR838_5_42RYV_x796345_y3434005', 'EMSR838_5_42RYV_x796345_y3459605', 'EMSR838_5_42RYV_x798905_y3449365', 'EMSR838_5_42RYV_x801465_y3451925', 'EMSR838_7_43RCP_x319405_y3335085', 'EMSR838_7_43RCP_x327085_y3332525', 'EMSR838_7_43RCP_x329645_y3347885'], 'EMSR843': ['EMSR843_1_32TNR_x500985_y5069095', 'EMSR843_1_32TNR_x503545_y5066535', 'EMSR843_1_32TNR_x503545_y5069095', 'EMSR843_1_32TNR_x503545_y5074215', 'EMSR843_1_32TNR_x506105_y5058855', 'EMSR843_1_32TNR_x506105_y5061415', 'EMSR843_1_32TNR_x506105_y5063975', 'EMSR843_1_32TNR_x506105_y5069095', 'EMSR843_1_32TNR_x508665_y5053735', 'EMSR843_1_32TNR_x508665_y5063975', 'EMSR843_1_32TNR_x511225_y5053735', 'EMSR843_1_32TNR_x511225_y5056295', 'EMSR843_1_32TNR_x511225_y5058855'], 'EMSR845': ['EMSR845_6_14QPJ_x640195_y2313485', 'EMSR845_6_14QPJ_x642755_y2316045', 'EMSR845_6_14QPJ_x645315_y2313485', 'EMSR845_6_14QPJ_x645315_y2316045', 'EMSR845_6_14QPJ_x647875_y2313485', 'EMSR845_6_14QPJ_x647875_y2316045', 'EMSR845_6_14QPJ_x647875_y2318605', 'EMSR845_6_14QPJ_x650435_y2313485', 'EMSR845_6_14QPJ_x650435_y2316045', 'EMSR845_6_14QPJ_x650435_y2318605', 'EMSR845_6_14QPJ_x652995_y2313485', 'EMSR845_6_14QPJ_x652995_y2316045', 'EMSR845_6_14QPJ_x652995_y2318605', 'EMSR845_6_14QPJ_x655555_y2313485', 'EMSR845_6_14QPJ_x655555_y2316045', 'EMSR845_6_14QPJ_x655555_y2318605', 'EMSR845_6_14QPJ_x658115_y2313485', 'EMSR845_6_14QPJ_x658115_y2316045', 'EMSR845_6_14QPJ_x658115_y2318605', 'EMSR845_6_14QPJ_x660675_y2313485', 'EMSR845_6_14QPJ_x660675_y2316045', 'EMSR845_6_14QPJ_x660675_y2318605', 'EMSR845_6_14QPJ_x660675_y2321165', 'EMSR845_6_14QPJ_x663235_y2316045', 'EMSR845_6_14QPJ_x663235_y2318605', 'EMSR845_6_14QPJ_x663235_y2321165', 'EMSR845_6_14QPJ_x665795_y2316045', 'EMSR845_6_14QPJ_x665795_y2318605', 'EMSR845_6_14QPJ_x665795_y2321165', 'EMSR845_6_14QPJ_x668355_y2318605', 'EMSR845_6_14QPJ_x670915_y2318605', 'EMSR845_6_14QPJ_x673475_y2321165'], 'EMSR848': ['EMSR848_16_49PBR_x269645_y1531075', 'EMSR848_16_49PBR_x274765_y1538755', 'EMSR848_16_49PBR_x282445_y1541315', 'EMSR848_16_49PBR_x287565_y1533635', 'EMSR848_16_49PBR_x292685_y1523395', 'EMSR848_16_49PBR_x295245_y1518275', 'EMSR848_16_49PBR_x295245_y1541315', 'EMSR848_16_49PBR_x297805_y1531075', 'EMSR848_16_49PBR_x300365_y1520835', 'EMSR848_16_49PBR_x300365_y1546435', 'EMSR848_16_49PBR_x302925_y1546435', 'EMSR848_16_49PBR_x305485_y1536195', 'EMSR848_17_49PCQ_x305015_y1451295', 'EMSR848_17_49PCQ_x313135_y1435375', 'EMSR848_17_49PCQ_x313135_y1458975', 'EMSR848_17_49PCQ_x315695_y1451295', 'EMSR848_17_49PCQ_x320815_y1427695', 'EMSR848_17_49PCQ_x331055_y1425135', 'EMSR848_19_48PZU_x817405_y1382485', 'EMSR848_19_48PZU_x822525_y1374805', 'EMSR848_19_48PZU_x825085_y1379925', 'EMSR848_19_48PZU_x827645_y1382485', 'EMSR848_19_48PZU_x832765_y1369685', 'EMSR848_19_48PZU_x835325_y1374805', 'EMSR848_19_48PZU_x843005_y1369685', 'EMSR848_19_48PZU_x843005_y1392935', 'EMSR848_19_48PZU_x845565_y1390375', 'EMSR848_2_48PZC_x216555_y1712655', 'EMSR848_2_48PZC_x224235_y1735695', 'EMSR848_3_48PZC_x802595_y1757955', 'EMSR848_3_48PZC_x820515_y1757955', 'EMSR848_3_48PZC_x825635_y1739585', 'EMSR848_3_48PZC_x828195_y1775875', 'EMSR848_3_48PZC_x833315_y1752835', 'EMSR848_3_48PZC_x843555_y1755395', 'EMSR848_3_48PZC_x851235_y1750275', 'EMSR848_3_48PZC_x856355_y1744705', 'EMSR848_4_48PYC_x786375_y1790365', 'EMSR848_4_48QYD_x742855_y1813485', 'EMSR848_4_48QYD_x760775_y1833965', 'EMSR848_4_48QYD_x771015_y1831405', 'EMSR848_4_48QYD_x788935_y1813485', 'EMSR848_4_48QYD_x796615_y1813485', 'EMSR848_7_48QYD_x747975_y1831405', 'EMSR848_7_48QYD_x758215_y1836525', 'EMSR848_7_48QYD_x768455_y1823725', 'EMSR848_7_48QYD_x786375_y1808365', 'EMSR848_7_48QYD_x806855_y1816045'], 'EMSR850': ['EMSR850_3_34TCM_x384035_y4601355', 'EMSR850_3_34TCM_x384035_y4603915', 'EMSR850_3_34TCM_x384035_y4606475', 'EMSR850_3_34TCM_x386595_y4601355', 'EMSR850_3_34TCM_x386595_y4611595', 'EMSR850_3_34TCM_x389155_y4601355', 'EMSR850_3_34TCM_x389155_y4606475', 'EMSR850_3_34TCM_x389155_y4609035', 'EMSR850_3_34TCM_x389155_y4611595', 'EMSR850_3_34TCM_x391715_y4609035', 'EMSR850_5_34TCL_x358255_y4499375', 'EMSR850_6_34TCM_x363545_y4645875', 'EMSR850_6_34TCM_x366105_y4640755', 'EMSR850_6_34TCM_x366105_y4643315', 'EMSR850_6_34TCM_x366105_y4645875', 'EMSR850_6_34TCM_x366105_y4648435', 'EMSR850_6_34TCM_x368665_y4640755', 'EMSR850_6_34TCM_x368665_y4643315', 'EMSR850_6_34TCM_x368665_y4645875', 'EMSR850_6_34TCM_x371225_y4638195', 'EMSR850_6_34TCM_x371225_y4640755', 'EMSR850_6_34TCM_x371225_y4643315', 'EMSR850_6_34TCM_x373785_y4640755', 'EMSR850_6_34TCM_x373785_y4643315', 'EMSR850_6_34TCM_x376345_y4635635', 'EMSR850_6_34TCM_x376345_y4638195', 'EMSR850_6_34TCM_x376345_y4640755', 'EMSR850_6_34TCM_x378905_y4633075', 'EMSR850_6_34TCM_x378905_y4635635', 'EMSR850_6_34TCM_x378905_y4638195', 'EMSR850_6_34TCM_x381465_y4633075', 'EMSR850_6_34TCM_x381465_y4635635', 'EMSR850_6_34TCM_x381465_y4638195', 'EMSR850_6_34TCM_x384025_y4627955', 'EMSR850_6_34TCM_x384025_y4630515', 'EMSR850_6_34TCM_x384025_y4633075', 'EMSR850_6_34TCM_x389205_y4617665', 'EMSR850_6_34TCM_x389205_y4620225', 'EMSR850_6_34TCM_x389205_y4622785'], 'EMSR851': ['EMSR851_15_44NMP_x473765_y852975', 'EMSR851_1_44NLN_x373635_y769265', 'EMSR851_1_44NLN_x373635_y771825', 'EMSR851_1_44NLN_x376195_y769265', 'EMSR851_1_44NLN_x376195_y771825', 'EMSR851_2_44NLN_x374745_y770225', 'EMSR851_2_44NLN_x374745_y772785', 'EMSR851_2_44NLN_x377305_y767665', 'EMSR851_2_44NLN_x377305_y772785', 'EMSR851_2_44NLN_x379865_y767665', 'EMSR851_2_44NLN_x379865_y770225', 'EMSR851_2_44NLN_x382425_y767665', 'EMSR851_2_44NLN_x382425_y770225', 'EMSR851_2_44NLN_x384985_y767665', 'EMSR851_2_44NLN_x384985_y770225', 'EMSR851_2_44NLN_x387545_y765105', 'EMSR851_2_44NLN_x387545_y767665', 'EMSR851_2_44NLN_x390105_y765105', 'EMSR851_2_44NLN_x390105_y767665', 'EMSR851_2_44NLN_x390105_y770225', 'EMSR851_2_44NLN_x395225_y765105', 'EMSR851_2_44NLN_x395225_y767665', 'EMSR851_2_44NLN_x397785_y765105', 'EMSR851_2_44NLN_x400345_y767665', 'EMSR851_2_44NLN_x402905_y770225', 'EMSR851_2_44NLN_x405465_y770225', 'EMSR851_3_44NMP_x457505_y812535', 'EMSR851_5_44PMQ_x492965_y981725', 'EMSR851_5_44PMQ_x495525_y989405', 'EMSR851_5_44PMQ_x498085_y981725', 'EMSR851_5_44PMQ_x500645_y984285', 'EMSR851_5_44PMQ_x500645_y986845', 'EMSR851_8_44NLN_x401445_y767475'], 'EMSR853': ['EMSR853_2_20KLG_x388055_y8191705', 'EMSR853_2_20KLG_x388055_y8199385', 'EMSR853_2_20KLG_x390615_y8181465', 'EMSR853_2_20KLG_x393175_y8191705', 'EMSR853_2_20KLG_x393175_y8196825', 'EMSR853_2_20KLG_x395735_y8191705', 'EMSR853_2_20KLG_x395735_y8194265', 'EMSR853_2_20KLG_x395735_y8196825', 'EMSR853_2_20KLG_x398295_y8178905', 'EMSR853_2_20KLG_x398295_y8191705', 'EMSR853_2_20KLG_x398295_y8194265', 'EMSR853_2_20KLG_x398295_y8199385', 'EMSR853_2_20KLG_x400855_y8189145', 'EMSR853_2_20KLG_x403415_y8163545', 'EMSR853_2_20KLG_x403415_y8184025', 'EMSR853_2_20KLG_x405975_y8168665', 'EMSR853_2_20KLG_x405975_y8184025', 'EMSR853_2_20KLG_x405975_y8189145', 'EMSR853_2_20KLG_x405975_y8191705', 'EMSR853_2_20KMG_x408535_y8191705', 'EMSR853_2_20KMG_x413655_y8145625', 'EMSR853_2_20KMG_x413655_y8168665', 'EMSR853_2_20KMG_x416215_y8140505', 'EMSR853_2_20KMG_x416215_y8143065', 'EMSR853_2_20KMG_x416215_y8148185', 'EMSR853_2_20KMG_x416215_y8150745', 'EMSR853_2_20KMG_x418775_y8140505', 'EMSR853_2_20KMG_x418775_y8143065', 'EMSR853_2_20KMG_x418775_y8148185', 'EMSR853_2_20KMG_x418775_y8166105', 'EMSR853_2_20KMG_x421335_y8117465', 'EMSR853_2_20KMG_x421335_y8120025', 'EMSR853_2_20KMG_x421335_y8122585', 'EMSR853_2_20KMG_x421335_y8137945', 'EMSR853_2_20KMG_x421335_y8168665', 'EMSR853_2_20KMG_x423895_y8127705', 'EMSR853_2_20KMG_x423895_y8137945', 'EMSR853_2_20KMG_x423895_y8145625', 'EMSR853_2_20KMG_x423895_y8153305', 'EMSR853_2_20KMG_x426455_y8117465', 'EMSR853_2_20KMG_x426455_y8125145', 'EMSR853_2_20KMG_x426455_y8143065', 'EMSR853_2_20KMG_x426455_y8155865', 'EMSR853_2_20KMG_x426455_y8158425', 'EMSR853_2_20KMG_x429015_y8117465', 'EMSR853_2_20KMG_x429015_y8130265', 'EMSR853_2_20KMG_x431575_y8132825', 'EMSR853_2_20KMG_x431575_y8158425']}, 'support': {'EMSR788': [147532, 2667081], 'EMSR789': [264847, 2774811], 'EMSR795': [126768, 2805885], 'EMSR797': [11187, 916078], 'EMSR799': [5335, 3088399], 'EMSR802': [183858, 2527449], 'EMSR838': [873494, 1953776], 'EMSR843': [1215, 796157], 'EMSR845': [409488, 1429806], 'EMSR848': [650325, 2302449], 'EMSR850': [168540, 2158273], 'EMSR851': [258569, 1378671], 'EMSR853': [28110, 3043479]}, 'impact_metadata': {'selected.json': '76b6bbf2737f79d5762310ab8647cd23886ba553bae18cc4eee3c8966871647e', 'input_verification.json': '4935f7984c6f26fabef8ce5866457a2d143da7ce6bee7b73b71cb1a2b0945915'}, 'cohort': 'impactmesh', 'steps': 200, 'bn_batches': 50, 'seeds': [0, 1, 2], 'calibration': {'mean': [-11.188689231872559, -17.89822769165039], 'std': [6.838869094848633, 6.575514793395996], 'threshold': 0.43}, 'adapter_config': {'lr': 0.001, 'teacher_lr': 0.0001, 'entropy_margin': 0.2772588722239781, 'diversity_margin': 0.05, 'fisher_weight': 2000.0, 'rho': 0.05, 'recovery_entropy': 0.2, 'ema_decay': 0.99, 'restore_probability': 0.01, 'anchor_confidence': 0.9, 'views': 32}, 'methods': ['tent_v2', 'eata_v2', 'sar_v2', 'cotta_v2'], 'fisher_records': [['Ghana_103272_S1Hand.tif', '1c46a973029c6d05ea931f7c82b1bce9f20282229cc44eb712b0fb84773fcab5'], ['Ghana_24858_S1Hand.tif', '9516e857143c4b2f47ce684dcdcae2471d1b5a2db149658deddce4b6544622e6'], ['Ghana_147015_S1Hand.tif', '0c0b1786cf1a9253a0410be894b7fe7682e51c2ba80d7bb0445e3ffdbd3b96a6'], ['Ghana_953791_S1Hand.tif', 'a89f3f732632efb34b1b5745bc6a6a182cd32bf83310da99f1f08070a860a521'], ['Ghana_154838_S1Hand.tif', '268a439ca5601acbb48029f41bc3eb382724a95d76b02b6b33c67c7393028847'], ['Ghana_134751_S1Hand.tif', '10ab55d06acb9cd737cdb67cbee5bd6179c8baae7f2f4827436df0998b5b496b'], ['Ghana_61925_S1Hand.tif', '8af21d3cc5c09af542430022dee40e30dfb77bfd104d73280c89f51d03b0e0df'], ['Ghana_156478_S1Hand.tif', '6faf9402fd5f94b32d9191bc9cb32ffe79277c815253ad290547c2c8165f5d49'], ['Ghana_144050_S1Hand.tif', '0dfbfce059a8daf5e77eabd8820912bb145e8748147bfc215421a5b32a2be138'], ['Ghana_49890_S1Hand.tif', 'f1c4a106e6c52be3b8c894ff03e0deda171944564c857bd25e074b63dc850902'], ['Ghana_97516_S1Hand.tif', 'eb4cde7af17c3a524b590cc173b8acb3fd0cf14136f747a3bc2dd7bf326767fd'], ['Ghana_168875_S1Hand.tif', '13aa61ee7a49a556fc53b514c909b49514a5ced3309ce14e5ad09707c51622d8'], ['Ghana_141910_S1Hand.tif', 'cc7251fdfa6910f76e11bb295c0a81c4865372f72e30bd73ea05dd6bddcd80b0'], ['Ghana_146222_S1Hand.tif', 'cd7be3babff5eb3ddf22e5666eb53cad42441583a9a3a658391df6bd04395367'], ['Ghana_11745_S1Hand.tif', '44e9e683f90b7b31eebf179ad431f0728285fe8e4ab6d03964422549f8364d01'], ['Ghana_161233_S1Hand.tif', 'aed12f222c03a7a0c4c2195a0c64142d6aa708b1ef5d711cce0bfa405a6d4e35'], ['Ghana_7496_S1Hand.tif', 'adbb184c54bc96f6eae27f080257aec94cafc1c10881b2b2100c1d709586ac30'], ['Ghana_128663_S1Hand.tif', 'ac8eed522f95c06403cd82699fd5de3792b827191b321fb4cecd56eac599dd27'], ['Ghana_264787_S1Hand.tif', '738540adc77ac9b61fd922acf0bfedcc6dce049e3e03a15927a49f1851385a5c'], ['Ghana_597288_S1Hand.tif', 'f9e4a0a2abb0e0b99a33996e1ab96eab98b97a86f68d97353dcef958fedb5c0d'], ['Ghana_8090_S1Hand.tif', '3c787dbaf4191295d135ed16472c7a26c9fc3dd74a22a68343e2221218b5ded7'], ['Ghana_187318_S1Hand.tif', '6de6e08127d187deeff5ed092ddb3cecb3f3b3bb28e09ed81390612b6f1808ec'], ['Ghana_362274_S1Hand.tif', '7466a38a0157eeadbdf7ad61c2133e8bc68eaf0d8d72c8170536362b82db4427'], ['Ghana_1089161_S1Hand.tif', '900e9292d7066069349970b46d07cc6e63ebc1c708db33ee3431abe44e56bffb'], ['Ghana_887131_S1Hand.tif', '3bc0409e1f5af5ea08202c1ce77dd12d89fc9150045d6244cfb8de8ef5af9170'], ['Ghana_247288_S1Hand.tif', 'd0c721df86f008c152b10ac1726142d36ce55789eb9c54236a65c8f17bb26ca3'], ['Ghana_194723_S1Hand.tif', 'd8f119dc80e4655d5f35dfbacdc56fc2a0f52eae6b5ef5cfe8f718edf61d4164'], ['Ghana_26376_S1Hand.tif', 'bf41fee1cd0f50d634c8cd797adade28e2e755e3b1ec6b990bcc601503e7c1d7'], ['Ghana_45911_S1Hand.tif', 'f8ffa315ac8a9cfef0a32ee1d4c4a601d5b4f1033b88329fbefd68c6b48a6364'], ['Ghana_83200_S1Hand.tif', 'd0e2d33df5338bffd7031723ee37ec51dff23433154b5fa1fd6fab1d445a707b'], ['Ghana_135389_S1Hand.tif', 'e662ed6c06adf8abc6598a12e4a74fec7765f6f22e6b619fba2c8288895c04f9'], ['India_285297_S1Hand.tif', 'd720e440668b59affe70047b8e3694d04917abe10309c0a342ecdb000f14319f'], ['India_1072277_S1Hand.tif', 'a77bd81e7735a427634f2a745937943d2bc6c9d3be272a14ce7e7dd5cc97dd23'], ['India_324254_S1Hand.tif', '2f8789d42a2cafa15ee49252004a9a2defec98ba895ad1949ef78028324efd1e'], ['India_177319_S1Hand.tif', '5afa85ff59ab4bd5db9e3eb96f6473724eae5883de2f7ff7dfb777a21a3fdb4b'], ['India_391908_S1Hand.tif', '0eb7787d56e12aa2ff643a1e7304f2b18ae68cf883c58cd0951511f74293403f'], ['India_166709_S1Hand.tif', '33603416eb7ca6b601a7d88e952a3fe2d91419b862a241dc495e8cd4f9264654'], ['India_534470_S1Hand.tif', 'c9f77bf8a8ee5d51bf2bafc6867180c193f0f2d6a2657fd6d8958b89a4d8f41f'], ['India_773682_S1Hand.tif', '53e1bfc6af232f5a1cdb3893b0b6b06c4e70ca9b6e141740e1d27a6dd5efded0'], ['India_956930_S1Hand.tif', '6d092ee7c30d0f7bc58396fba3b426303af495cf08a8269a1d53095843460359'], ['India_979278_S1Hand.tif', '2a6457391987f87dbb39037f1d3270f20bca2e39453050bd4a5256fc203415f8'], ['India_664410_S1Hand.tif', 'e60bddb7ed7f9c38f681193a183e49261d9792e3cdf37cb76491e7be2243dda9'], ['India_747970_S1Hand.tif', '516465bdaa35ceea8d46abe65f4198c63b3aad8360e174d79b1d0024d3b98092'], ['India_207862_S1Hand.tif', '22b353fe3c68edc2b4aafc8bb0a079de157377ac3d7867719427f6f2e77fdd44'], ['India_500266_S1Hand.tif', 'a278f76fe2f3fab425705bb17ebdead4fd58473a0d8eff6c49ff7b8977089b40'], ['India_179238_S1Hand.tif', '66f9fb02d4a6233269bd82ec9dbdcaa97c46e4f0a201f4030829a6bdd4a774c3'], ['India_287642_S1Hand.tif', '77e7343fbe818c3be93f3732d2f057ebdfc1aa202245a59ae30aaaf38594154a'], ['India_774689_S1Hand.tif', 'f0d5171ed0eea8297595db3489015b562d1e120c70806cf226994d4395d585c2'], ['India_383430_S1Hand.tif', 'c90e092e5995577cff25789d6dd3e568bd7a52e8e1cf565c294d4872cc9f260d'], ['India_373039_S1Hand.tif', '10088c37b464d500149e803f3ad743155e73b4eaa51942ced05643d61ab71a12'], ['India_698338_S1Hand.tif', 'd6381f7c72e560e4f44de164f9689bd88457e0f39adb89c0c0e21606581575de'], ['India_1017769_S1Hand.tif', '3db2f06ab052abea0dd47612a918c81e21bb2451a9573399abbc7fa4a3a320ec'], ['India_981708_S1Hand.tif', '241cdcceeb5984a47018232a75e5286cb0b4c64e04506330aaa40bb2d94deeb4'], ['India_91379_S1Hand.tif', 'bee1213abf087c670e479e9c1c9c029efb3d0cf714943d0bff04a88185ddc149'], ['India_59460_S1Hand.tif', '83456b355e9ec267de8543a677deb8c2f2b1a7241a7b910d77c473324aa16f53'], ['India_624341_S1Hand.tif', '0bd99dd05d6832e520f7d267eeecdb13fd13e6443a6a50f1ff97ea9092b71bf6'], ['India_566697_S1Hand.tif', '31d091773343b692cf7d72481c2bd7d27df520c42a26dd2c2c7fbd4ee35bbcbd'], ['India_804466_S1Hand.tif', '6ab387987072e405fb5fb18884340e6d78e235a9b0b5439866a0d055190e8e2a'], ['India_103447_S1Hand.tif', '5827b63630493152fe45660f33fe3d111bd5e8e9e9573cb18ac73704a4cc14a9'], ['India_136196_S1Hand.tif', '1b78a066ef0786aa470bd798006c1a5ff8d1117239ceb04600c042322e5197be'], ['India_842775_S1Hand.tif', 'faf120f0c8e4b3e4deac373c46c2e90d5402050d01ab513f75a765aed58ba6de'], ['India_25540_S1Hand.tif', '23c56172d1d9a32425e75f048397b4199f069d0fa720befc4b315535cecd9a37'], ['India_56450_S1Hand.tif', '22d6ebd641bf53dac257316be74c96afb548bbbe75adf764daf1827bdfed4832'], ['India_135434_S1Hand.tif', '6eddaf8da77935639fd066bc5c31a40201166434b60b29e6e9c8a9b2c8bb1cc5'], ['India_652725_S1Hand.tif', '4a6147de10d7454c959856bdc7deb2f203cc093030925b06b44a091e16c591be'], ['India_943439_S1Hand.tif', 'ab689f300cd381eb64372f41afc257d5b8bf718f91b80483c4f3cb074e1ac441'], ['India_73419_S1Hand.tif', '927b00f697d4ce8edf4cf1bdd86e59e86d3269c34255b947df8ce1029059f684'], ['India_591549_S1Hand.tif', '3674bfdcadea7af73f81153a637aedc76d13e0ddcc5e8010d5d981a590629444'], ['India_273873_S1Hand.tif', '77c63db8985f36f4f22db169d63ead884c72920f782e7eefac695863753d4367'], ['India_707886_S1Hand.tif', '034d001cf35b3284a5d2392d95af342d0d3029646fa829b6b2263ccf9f67a2e2'], ['India_265762_S1Hand.tif', '602309e9df326715a216e6115c3cb24010d6cf34d65fa974b6eaedf6ecb3c400'], ['Mekong_221789_S1Hand.tif', 'cd471fbd9b56deb10fed00f12f8fc70e86e405e98b2702adf684cc6288e7987b'], ['Mekong_52610_S1Hand.tif', 'd0eff70dd549f914a09f10c29f50184f8d5998ceef16a655bda5fa46d61dd91e'], ['Mekong_596495_S1Hand.tif', '9a65b8f124989a3944b9c3b436e02e01c7c67268b4330144e7c4c74b05082fde'], ['Mekong_1439641_S1Hand.tif', '8bb3895655b0a4895b8e9f4ef65efb2f623136036dcfb670574f20642225722b'], ['Mekong_1191208_S1Hand.tif', 'e73a8e62fa7fd0349fe881a36f6d5c944a57b6e6f9484ef6c7dc3c011c5dde04'], ['Mekong_774566_S1Hand.tif', '1f682a591666578a05eed752248e4d135638d8df3576701871ae07a93610faed'], ['Mekong_213094_S1Hand.tif', 'b808fbb37b5e054017fa399cb6508bcd8b1523f6ea46fda3260a69d9ad9d8d37'], ['Mekong_119477_S1Hand.tif', 'ecd01674f580dc4b5c5ad5ab05aed2b45606982f5ea5bd67f6043d7ac5625f3d'], ['Mekong_269835_S1Hand.tif', '6eed0d7ff2be9059b741b7d4321bd5f5c1603b297e31b101bac612bb97682e69'], ['Mekong_846007_S1Hand.tif', 'e6d06e2491d78800eb0993f8cc29e86705ced25eb03c4a97b8ef325e852128ab'], ['Mekong_1111068_S1Hand.tif', '941757942b80aa513548ebbaf1ea5ba2ade11faafdedb9eecb8ea9ac3a9bd50c'], ['Mekong_1282475_S1Hand.tif', 'a5b42c28353891e88796545aee2392e506a9b5a59c11756c22c009f03f97164c'], ['Mekong_16233_S1Hand.tif', 'f57b1198ece71528f677764275eecbc9e2bc1267b64905e08a326c0b600457c7'], ['Mekong_342411_S1Hand.tif', '12957d32721a92c7b570a669de9193e4083ecdb93430bdb573830ebdd9ab86f6'], ['Mekong_1395593_S1Hand.tif', '7e1799fed340db5d533f9d4e383bc57f71f181bcea7e85e8c9b5d5081e3cef16'], ['Mekong_922373_S1Hand.tif', '5f1d95207eded9ad5f860ec8bce509fda825a56cc941cd371640525bddf2f4ed'], ['Mekong_1396181_S1Hand.tif', 'c773065e29000e3d76d1f1c3909480e73d1aa23d856c3541b593f7ddca759538'], ['Mekong_1248200_S1Hand.tif', '3ec218c9cdfda7e8e6b6b5deff651f4c248105e131779886a559de58c07de785'], ['Nigeria_529525_S1Hand.tif', '22e11a7b67eccc9660c42c80cfa894183bea6117ab87b69e0bc93af95a462f8a'], ['Nigeria_143329_S1Hand.tif', '5c5c2401e6c0cb4aa964c77863533c3348204a0c050b48ca544c5326c06a0221'], ['Nigeria_439488_S1Hand.tif', '29a76cfbc4cb6e21e80c652d579aa5ce67612653f6485de1256657c2ea184f90'], ['Nigeria_707067_S1Hand.tif', '4c6cbdebd9dbb47dbd38eba116c11d16ebc0f77c6aca8175acf91f62c1cbdeee'], ['Nigeria_81933_S1Hand.tif', '7684c67d11d84c768ecbc104a85f99f949a6dfdf3ec3658352fa4715ef335ecb'], ['Nigeria_35845_S1Hand.tif', 'e6393a8c3a32e0fa0dc66c89be3fce3fd054b4af905ee8574a30225a805dc9fb'], ['Nigeria_598959_S1Hand.tif', '39a419e2dd295104346f44220c6d0f70adf32b9501af9a781364cdebb89ee8ff'], ['Nigeria_952958_S1Hand.tif', '9a59b1dfed76cb9931af3d9e8aa1361299fd54b58f52c6c3f06055e7c1f660e7'], ['Nigeria_78061_S1Hand.tif', 'f1fdde9f45625c8eacfbae4d75ed0413223b89ea548fe77b7bb0b1eca014dc0c'], ['Nigeria_600295_S1Hand.tif', 'e75d4ab8ef74c5724d1df0c15084e27343dc128b2e0577f197c81f7921ecbdc7'], ['Pakistan_909806_S1Hand.tif', '073778a5bc568a5bc7a1ce4e2cee8003bf53eae3082d9d1368a348c6d23b187a'], ['Pakistan_132143_S1Hand.tif', '34afe48b1e6bc526c0a44be9170434205af161b44a4a30d58897f0bdffc9d201'], ['Pakistan_712873_S1Hand.tif', '5076271e52c8d21c7d2d4995da0a51f1a96e36210aa76f7fe81ce727009d3ad4'], ['Pakistan_35915_S1Hand.tif', 'cddd6c5fc9b83db5dfaa044dd276f7670a7c4b0e96c2483c8266aa46f50de5a3'], ['Pakistan_246510_S1Hand.tif', '4bee6a02b489f6152b159bb5442620c3fa74e92b3d2b256d7585ffb8827205c9'], ['Pakistan_667363_S1Hand.tif', '81899146de5ca067421189f54252b457dd3478085956a8a2ba3f0297952b0909'], ['Pakistan_366265_S1Hand.tif', '0d26da2e84017bdd42feb27e2367506fd92d28233d59841302f0a8d9ae4d0218'], ['Pakistan_548910_S1Hand.tif', '7664eb8a1694d10c430d7b4111b21e4c9f6cfd95062f70d24800e4060ee49c0a'], ['Pakistan_740461_S1Hand.tif', 'bafffdaf4a1e08f0741e18d3b7d47e7a95378a93f1169ae6d7ca985597378d49'], ['Pakistan_211386_S1Hand.tif', 'a0ca911ebb29e32b83d82651ab147390f68cf4f79a3d8901d127c25109fd63a8'], ['Pakistan_401863_S1Hand.tif', '23ea0c8877375c79423968e95a50589530989b0aff32853872cbde39e87bd16d'], ['Pakistan_246718_S1Hand.tif', '2a51f1002309826e90aa96d51dd8a570b1617677cfe04b4e549fd877f942624f'], ['Pakistan_474121_S1Hand.tif', 'b704e92895184961dcf51122a2c5db8b479c102a448a1b0709fb5bc0b20226c0'], ['Pakistan_65724_S1Hand.tif', '20695ac852f1a5d0244382754f3223917130652b96f0a895b12695216ea26d75'], ['Pakistan_1036366_S1Hand.tif', '041bad2aa8ce0de3c4b1ea0be1231a1c5fbc3a13231ed5cb74897874f8a97ac6'], ['Pakistan_760290_S1Hand.tif', '4f81fd7470d45f95452f039c12815b22ab2bf192628c8b1680c989df0fba43a0'], ['Paraguay_721886_S1Hand.tif', '06c7d2a536f64bf5392d0fcf1fecfc2d9d13f3f9c618d60d2f14a69dd3857c34'], ['Paraguay_62897_S1Hand.tif', 'dd42145c50b35eeb450feaf750c8ae54e53a2e4ca021783098aa306c59d404ba'], ['Paraguay_36015_S1Hand.tif', '4153fed5e46cb481a26285f7b96ac71c923ed6ce3fe54dd9f9f6013c10920395'], ['Paraguay_12870_S1Hand.tif', 'a4b4640dd54162c22fc57a438c7a569139d4a803cb9bddd4f22815c2d0a59f8a'], ['Paraguay_126224_S1Hand.tif', 'b21013344f5ffa677c7d92fe5c316e646d36be80a09aab3e7fa6198a641273da'], ['Paraguay_215904_S1Hand.tif', 'b8878803d0f4fd7900adbbda0b7b2af97edb66cfead1a3327227f223f0019ade'], ['Paraguay_54421_S1Hand.tif', 'dc464c92c0b961ca5157ff4c9a6250cf1aa134747588b20144dda53be39e8936'], ['Paraguay_247656_S1Hand.tif', '4e1db6dd4e0ada240e3f2331942d4cd6e42d8ee8bd78bb1f62cbbd2aa0bea4a3'], ['Paraguay_179624_S1Hand.tif', '8a953489fa3a19ce3bc0744e2b8259923c350a8dbd720b46dc80f9b35d44c532'], ['Paraguay_1029042_S1Hand.tif', 'df0cb030e5a674075d675022da8e4e1faa147e51117222dfa7cfa5af4f56dc8b'], ['Paraguay_246154_S1Hand.tif', 'a2c8c4b34011ce028b404467e962a57ff01d6715f826e9112ef83ea1250e26d6'], ['Paraguay_892933_S1Hand.tif', '943b7b803fab9678d701b3899bf3b4cd283a3828118fe6abf4825c133b84d61f'], ['Paraguay_11869_S1Hand.tif', '6fef3ab156f3a6b4834847490cc937f9818ae3eedf9a5c8db5c9d8453b82073a'], ['Paraguay_921838_S1Hand.tif', '4a2909e7480933312dd8c0fee566d8217ac7a1321032b68687624165b1858608'], ['Paraguay_24341_S1Hand.tif', '2fc5cbabe5d22dd02d48b9234acf1a0157bd6cac04858768f507bbbff4e4fdce'], ['Paraguay_605682_S1Hand.tif', '59c611d66f8c4dd2f53b9bdd00286e34156e6a772d9ace43bb4c6c2cc7f5f3d5'], ['Paraguay_997480_S1Hand.tif', '9ef6277dbc7a5a283e4eef4b590c2f9a4c223701d470444a730d0200f85b99a3'], ['Paraguay_148318_S1Hand.tif', '5bc028b1e66282c79c5e7ebead1e3dbd1122cd5374f9284847a2908e2db67836'], ['Paraguay_191503_S1Hand.tif', '7fceff1e8844fb875ea2d5341a31aed5384d6bcfa8491b1752bca5bb226e20eb'], ['Paraguay_1076204_S1Hand.tif', 'd76479421fc80f8028e5962baade54b706533070fdb082d634321bd9b3bd2831'], ['Paraguay_198534_S1Hand.tif', '8746c884ddbd8246bf163caddb6796240906d3eb19d73314ca2e052bf84a7bcb'], ['Paraguay_470303_S1Hand.tif', 'ea4decd7db7243e29da0d0180af071c1bea7d1716b66c3eb233f0dd153e055fe'], ['Paraguay_822142_S1Hand.tif', '24bc0d2d0e01598a2dd74c8a48588054a0eac6332d7a6adc010ec88b354062ca'], ['Paraguay_795075_S1Hand.tif', '87857d6e55f883e6413ac03a1e69055119bc5387e01e8f4826c4cbfe5dc34eb1'], ['Paraguay_339807_S1Hand.tif', '10a11981306fd38db72bd4049a90ca09c1f02a32965b40e70acbb07007381c93'], ['Paraguay_1056717_S1Hand.tif', '68b6857aad121d93a4c191596da13fcb7401d9246db9283fc706c0115077654a'], ['Paraguay_403081_S1Hand.tif', '9a997c7d05c55a75e1be006b665b7eee523ae74495eee971eb5b8e3bcf507c50'], ['Paraguay_149787_S1Hand.tif', '94741726373d09dca59cadd5f39a30ca60d9f6832726aa64f0d31071564975bc'], ['Paraguay_36146_S1Hand.tif', '877a767fb0265eb72342d4faf55957628ac85d1e1e27598fcbba4b9bb53741ce'], ['Paraguay_792268_S1Hand.tif', '0973990e56c1284bc274e4b799ea87f167ac0484ac4e6777ac716373e92d56c4'], ['Paraguay_482517_S1Hand.tif', 'f6b8e552e0cf4b18e0b93542ef7e925a246f48d84dd3383ec116398400172afc'], ['Paraguay_212687_S1Hand.tif', '906126ede554df1c1834f0c166b6eb0b5233b1df731be1ddb3466ed6a07e8a6c'], ['Paraguay_791364_S1Hand.tif', 'd9a2f5861a2ab13ce46103dd9e1dcc430814efbfc3b87071e0e76053047005d9'], ['Paraguay_224845_S1Hand.tif', '46183e919fdf59081ef9c447f01db54ce0c55904caf1fbb323bdacfbe36980e5'], ['Paraguay_149830_S1Hand.tif', 'a4e986c14d708383eeffe32528c9357166562c5665fa80fed322eccff1ebd8aa'], ['Paraguay_48673_S1Hand.tif', '6ec61af8c698118b9523f8302305455072d6b5a690bba3bdb26aa31827a1c5df'], ['Paraguay_44682_S1Hand.tif', 'df90e3fe7f887aad65ce44aec79510a8f740fc12de7b225e2755483d4a918eef'], ['Paraguay_989230_S1Hand.tif', 'ccc53803cf783de24779543c4d6294e4465728809302dc4c5a9c02468cf2b865'], ['Paraguay_225187_S1Hand.tif', 'bc812bd694d05db9ae0def3f6d06dc728ed1d3190e61c5abc3a240d5abc8cda8'], ['Somalia_989553_S1Hand.tif', 'd4fd7fb0d8f4206561ec4bfabb55e552dd4d39a516fcbf822f7827a6e99b8e1f'], ['Somalia_93023_S1Hand.tif', '6641de4f98e70d97e772a1c28b3ace62aa19d8f645746fd54013134feb4dc8f0'], ['Somalia_371421_S1Hand.tif', 'e0b2817226bd77bc521bd8cbf65db85c0dba5632793b5466e1481c1c92389bff'], ['Somalia_230192_S1Hand.tif', '979fe51cf64caa09a6a80f484873b7456e6d2a7e60a856b801893563f5fd18ea'], ['Somalia_886726_S1Hand.tif', 'e5c17fc4337c97598202b549c7f09994358f682c2eae84cbd73fbf67ccadae90'], ['Somalia_992457_S1Hand.tif', '2a3844dc63d5bd1b0b30435f1710484392131d530d82c05a4cdb954a4a0f0533'], ['Somalia_7931_S1Hand.tif', '82fb4bfb535d0e4dd66e44383f4f24bf9c2af7602ad82069a2dc8b8af3e21130'], ['Somalia_195014_S1Hand.tif', 'dfa1c92ac691343383718726b5bea4e24c5b59720c75698e5664b9aefda1097e'], ['Somalia_32375_S1Hand.tif', '5e44aba5c1779146c62c01733f2ba80a378e6c70098fa3e1db10b79ce83cbb13'], ['Somalia_1087508_S1Hand.tif', 'd7bd14c7c0f9a4e5cad68c1a98ef9ad7f42657ff662cc8d7b960d1e85311dc6f'], ['Somalia_295782_S1Hand.tif', 'f06a383dfd176c2dc777ae1e6523716a54d4bba2d20a6b90a42bf8f63af652e4'], ['Somalia_970508_S1Hand.tif', '18e5754bace1cbeeae6a52878a53fd3291318260c17c6e46dc2fa8e907a31d1a'], ['Somalia_626316_S1Hand.tif', '16a211c774ebbf373b77eef7300ba9659cfb1ea948507fea5ab3014e5dca919a'], ['Somalia_1068756_S1Hand.tif', '6592019ff02ec53fbd4a99f07211b75c64eab022596a0c74499d12fff6526b1d'], ['Somalia_205466_S1Hand.tif', 'd1b3cf439a76b4c489953c5283118fe035ee250b0aa9303206fd62296cf398d6'], ['Spain_5923267_S1Hand.tif', '99c9ebecbff3b3e83f4bf093bbc86b7e5c9a8af3d7309f4710b7c44591306d42'], ['Spain_7786924_S1Hand.tif', 'b6a54849be1706c18947d232dff82dca0c62b0c42e78fa7630576c7c19a26cc1'], ['Spain_7856615_S1Hand.tif', '5c1315b5e96224e74c32f8a6301ee4ad634bdd854dcf50241a2888ac8a88f71c'], ['Spain_4915752_S1Hand.tif', 'cf322631076f9400f23b0559e0eaca362d2d52c6a4e8b7ee0cc3d74fbbba9600'], ['Spain_2472849_S1Hand.tif', '438126d5a167f0c51f7667608ffbbfffba55cbb6cea1e94643f4f2529e6d9df2'], ['Spain_8104659_S1Hand.tif', '684478fd76187222acef33e6f2da0912123065a44c283a6a6af7c97e52c88e6f'], ['Spain_5816638_S1Hand.tif', 'a766106b582cb789a6292635b466b7b699e89f67b403f9b941c0c58a7d66bbe4'], ['Spain_2523247_S1Hand.tif', '331953773f3f13aff4098c9a38c64c0f67edca89ec5c04e41d4fa4f53ae1f35b'], ['Spain_6199994_S1Hand.tif', '2cb90afec094f14676543a7b4301c7f2b3810cb29435e80413c7935f4ff0ef75'], ['Spain_8154154_S1Hand.tif', '0037b1d8be4d5e6c6f24174f15e550f959ac32dab03820b4595a964e57ff0e7b'], ['Spain_1167260_S1Hand.tif', 'e838194f1f60dca63e111ce7df7f2705a6f76779fe4bc5b6181dc224e80d1f01'], ['Spain_2938657_S1Hand.tif', 'b7569420be95719a7695f826df687d4318427af405f05993178775c68c6619f1'], ['Spain_5678382_S1Hand.tif', 'e832d73f0b27c498c6d8aa7f9302b4aca44d1321a21127a8683b8f23e3af87b1'], ['Spain_716716_S1Hand.tif', '312e11c8ffb3427e30e91190987f7c4cef32707bda241ae409134e8b5b9c2fc7'], ['Spain_3285448_S1Hand.tif', '212cf3b065313dd0c871128aab6715066be7b2b1507c5878800f5aaba61d2238'], ['Spain_8199661_S1Hand.tif', 'e338c0462755272e8eb5b172c435f903bf0772e20de7a48cd78e13ea3a8d1b6d'], ['Spain_337094_S1Hand.tif', '5a53d5a51a868733f15fcbda93fa9f1b27d0a4b7d71f8dd6cef972170dd42e47'], ['Spain_2594119_S1Hand.tif', '73b5c385f0ee42f28b3670809992ff9dc9735d12abe45120b8fbdc1dbfb9e62a'], ['Sri-Lanka_152185_S1Hand.tif', '23b1c75ca84938d5f56623da6dcb89186c2bc3fb0511915caf3237aed3d4b903'], ['Sri-Lanka_55568_S1Hand.tif', 'f56db81644bd89241bc2187aa8eac867ab0b2c6fc58f78d62c75557cd0f9d435'], ['Sri-Lanka_92824_S1Hand.tif', '2d4a0413573de528f1ac13159de8054e433ba41acaa9a12f4daa3a3376675ede'], ['Sri-Lanka_847275_S1Hand.tif', '0f20e5d8895512d59da7228a913fdb7b631db249d695f412c13a16ea50194c1a'], ['Sri-Lanka_845821_S1Hand.tif', 'f7b9475782d3f2d8e55b8ac3543d42293c7e51580237781ba8ee9f8799c23bb7'], ['Sri-Lanka_14484_S1Hand.tif', '08eb5ba71b92a4257f983abdba9d9dee332a7ac1c500331419f45df1c11d4e3b'], ['Sri-Lanka_1038087_S1Hand.tif', '67670fcc0f7d19f7f62846dbdebc5bf0ec070324e317c2d93a2635237864f16a'], ['Sri-Lanka_178753_S1Hand.tif', 'a31b6fdb473705829425bb3da871ab8400988934944c981ea0be0a3285bf17d3'], ['Sri-Lanka_163406_S1Hand.tif', 'c3cfc0a022160a1b405ea22ac4caf0967d5a12e310cb69e5705311a8fa4726e3'], ['Sri-Lanka_233609_S1Hand.tif', 'd37d3b0e556e3f87ac535b9187cfffc39b12d2f9a91ca09a45477dfb66209b98'], ['Sri-Lanka_135713_S1Hand.tif', 'f296d3e4cca319c71e02b76c4f63c8f4b14f7e5b2514e50ebec2aed853cc5c4e'], ['Sri-Lanka_748447_S1Hand.tif', '8b2e190ea77c5397431fc61d40300597de7c9eaa2a172df29d007fcae482bf47'], ['Sri-Lanka_579082_S1Hand.tif', 'd72ae9c300826740d9cbef1a35eb02cd018e6ab1102cc0f8d509fdefb4687afc'], ['Sri-Lanka_916628_S1Hand.tif', '6de3bfa843b009deb47a8ec2c67b13967c894d6fb10657ecfa0a2757425709a0'], ['Sri-Lanka_883641_S1Hand.tif', '214cab229d660c964078b853455da4ee04f4028e5393fe543015110c0c2a4337'], ['Sri-Lanka_52223_S1Hand.tif', '2211ec83f984875db15335755e7946d34ad3f214ec7424ec1e5fdfea411e3416'], ['Sri-Lanka_400518_S1Hand.tif', '715773676c26b5526a27c60404f4ee68b8da0ba33e9d17ad9a6f902f404391c6'], ['Sri-Lanka_523539_S1Hand.tif', '46fb37d615737ec564c615b131b670c4e9229a4c8c551097d59733ae03abb4f5'], ['Sri-Lanka_49764_S1Hand.tif', '9360cbdcad596c66f814a5aa14a76a9390df52048fe61aec97df3bfb46da467a'], ['Sri-Lanka_653336_S1Hand.tif', 'd47746ab1b6414e36d73580eab69162cf1b96f1ab92fea61e7cba5be94e735c9'], ['Sri-Lanka_956740_S1Hand.tif', 'ac74cea00deba88474e04384e27d9a1bbe4082343e801bccb64f45557dbde097'], ['Sri-Lanka_249079_S1Hand.tif', '90173590ac020ccebfde43685c564358d25d5cba9927336fea32f9f02a759c1f'], ['Sri-Lanka_120804_S1Hand.tif', 'd8709db16979c4204636298bd58caa3061b629e3acacc514dbeb59f0d345b1f2'], ['Sri-Lanka_551926_S1Hand.tif', 'f2d391c59a8a2d2cdec92317358422c1352bdcabc8039438c2855f0fca7a6c45'], ['USA_994009_S1Hand.tif', 'cab5273c6d8c0f88374a0c4812a232679a70d0b1e0801d50734259848ba0eccc'], ['USA_66026_S1Hand.tif', 'eebadc318d87bc01d74cff9b88167c8245d8311250556d9b4045c82015ac81f0'], ['USA_11422_S1Hand.tif', 'e51aee8cf102f3b0c3267c7ba41b0e8aca6b2269d5d116cca332d4daa41fa4f9'], ['USA_955053_S1Hand.tif', '3e68df73e8d65912b0a3f2d01c405b0c39c652fb5055cea404d1b677e8ab76d8'], ['USA_114964_S1Hand.tif', '0170f32d1dfa5c9d2e404372c5bf01edab052db6235542f625d62e74853ca157'], ['USA_693819_S1Hand.tif', 'adfef48baa75b9b8741d01901857361fca555366545ce6d825c039974715d66a'], ['USA_86502_S1Hand.tif', 'b21b9f5b4b12c67060f4fe7a26e0f6b5ee312966a03b870aacc20378d4637ea3'], ['USA_438959_S1Hand.tif', '0ea4e05f1938305294c1e4891d712bbdd44446e1d704b6ec9d32503d90589b0a'], ['USA_181263_S1Hand.tif', 'c75aaea84b0658e1e89a765a052f12ef34af66aa9d5c437f05f046165926b7a5'], ['USA_605492_S1Hand.tif', '8b46f272d39ea48a0c4ed349e61e12b29077be9b257a174de30f24bfc01acf6e'], ['USA_115033_S1Hand.tif', '6371abb66a90f977f80ca7b2d9ad6bc0cdd1857a8d0ed5005f6ac76c261d59ad'], ['USA_375183_S1Hand.tif', '49e9417945df4df0bab62597643cac1e686812e0e22fd8307dafb640c152f808'], ['USA_347609_S1Hand.tif', 'a6c6413ad36a58a31e66bbd6daa347c92e15ca254622567528d187ef420f2ebb'], ['USA_908474_S1Hand.tif', '16721fa86fda8bcc4dac032f2226de689ce658069cd42895dd30793ce2094fbf'], ['USA_211406_S1Hand.tif', '48c2ff5364efbbc3b7c10d01b7c59aef12fca28448fb77a4aba4045afeb860ce'], ['USA_831672_S1Hand.tif', '7796eff307e488ca7c820cfc850290e206793b541ba9471fb8923c92b73ae09d'], ['USA_664261_S1Hand.tif', '1de0c18ccc8ad2d489a42de27692ef99ab45d186238ee492f2c8f68cc2d6e57b'], ['USA_770353_S1Hand.tif', 'ca66089030d2ad59dfb71185f2198220f69594b219857cdbf282dd810d6c4989'], ['USA_217598_S1Hand.tif', 'd22a985119caad30f1ac18622e81d653e1b0ae65149f06e6737e594942e0eba6'], ['USA_638521_S1Hand.tif', '200451938eac9dd529ea32f113b3b8abd45d6a242a69f704c9ac9f3196b405fd'], ['USA_387945_S1Hand.tif', 'd0d397711ca030ed0f8eb509e1a442f546095d2e5dfc2176a48c5351b0b55100'], ['USA_224165_S1Hand.tif', '2d430ee862fb2cb7cdd0f6ddd4778c7cdf9feced59517fb614b20384adf2e27b'], ['USA_231124_S1Hand.tif', '16aa90d3723a6d0e8d8f1665da730c1d7721138850697b23a2c378e6acf71ea1'], ['USA_170264_S1Hand.tif', 'f7ca7d56b0f55b946fb7a73bc7d8134f7f99f994760c9b94af3e099ea9b57dda'], ['USA_58086_S1Hand.tif', 'f9fbfc6b5dec7693e1fa5c91aeb46b4eaa9ba31221741a46488c9bfecae5b9d4'], ['USA_1010394_S1Hand.tif', 'ea5b32388a30a837a0443ee2eae249370bcff2bb9127efd52a833a3d8216505f'], ['USA_198411_S1Hand.tif', '2f5e04cd476e8f0ed2751d1a760ace8129f3cedaacbbbb2befd695956c4db1d4'], ['USA_486103_S1Hand.tif', '9c9d89873ef1256754fd9f3e199675e7e496d2f2cba4c3a7ac145f4d9ee5279a'], ['USA_260929_S1Hand.tif', '6b25dd463d63835ae14ff08cc145655b5e296a1206d2f4c6fef11ec0882fe482'], ['USA_179917_S1Hand.tif', '301e0a420014596c731fc66250b0b5a8a32048b1feb1222ad28e9b4f9b5f173f'], ['USA_84195_S1Hand.tif', '8f9c81afd00c6f45e8a5845a0be025fe46a72ea4562a9ddbc15af0a2fcdea5c4'], ['USA_604222_S1Hand.tif', '97c6afe52fc662d277d8be4838b820a48a0dc8c2bd4703159beafed5a0839a5b'], ['USA_354981_S1Hand.tif', 'd9380c4999fbbcfcae9a3d313ee30390cb4b870dcc5429c5f40ce46c509c153f'], ['USA_232060_S1Hand.tif', 'f6be0b36a32afd681eb1a76136356f74beaf9c850c099224b440d60b6bc73841'], ['USA_655230_S1Hand.tif', '8eeddb9a627f678a340eda2f90c76dfd98d773d16ad11688cb1098dabf89a83e'], ['USA_652955_S1Hand.tif', 'ae16776354106c0544212dc810a85626c0b1fa988043e7ba01bb044cf9e4f5cb'], ['USA_1068362_S1Hand.tif', 'f906e4d81f982f956163ca1ab0420cd5413e05abc862f3c7916f7b2b601bec7e'], ['USA_806273_S1Hand.tif', 'e178e1cfcc7c6ba7fb87ec11161f04b78facf07441aa1c8902f0e9e2f3a422f9'], ['USA_788696_S1Hand.tif', 'a4351b3598abdbcf73383e2df4064a80e14445c2205cebee6e7abd56d2a96530'], ['USA_348639_S1Hand.tif', '4805178b0d5f241ecb1b8f60c2e37827b9ef7e663444518dcddf6bfd4d48d429'], ['USA_181503_S1Hand.tif', 'c6922a142dcf5d6c0f33960e0b204092d43eb1617ea7c28f2bba9f5639da9e12']], 'fisher_split_sha256': '57be4dc440bf8a526effa77e06d4b8cb7a8484589c0bffa201d8e0f49e994beb', 'fisher_seed': 1729, 'fisher_batches': 20, 'fisher_crop_size': 256, 'fisher_crop_batch': 8, 'adaptation_crop_size': 256, 'adaptation_crop_batch': 8, 'impactmesh_archive_sha256': 'f42dea09a71f77d40ef108ca4d4dd960f43871c6222a49e969a390c3a294209c', 'impactmesh_protocol_sha256': 'a55fd6fd1a82be756f3b22d28777f4d5f6666a94a8c054235b9dcb3b805de64f', 'impactmesh_files': {'checkpoints/resnet50/seed0.pt': 'f40b89ae719cb62e8eea9be31cf1804a7aad6a56c40fae8146547f5ae3e5e1ef', 'checkpoints/resnet50/seed1.pt': '33bcca905c2d8823f05890b7adc3658f2d811b111fd7700c27c6bcbe2c8fec76', 'checkpoints/resnet50/seed2.pt': '3c3dea77bbf41385e66d8ce3ad2f2c1ac1376571c9c22405383449f31896c452', 'src/tta_px1.py': '4aa0cf872e16c153570adbcf78830b040bd3f8fcdb6e01ec9369522c04830011', 'src/sen1floods11_unet_baseline.py': 'be007f135df0201f763eed2a1231c0c5164d08065b893d8fd555d201d22d85c2', 'src/conformal_px1.py': 'e680415c41797a7f16949ea96bb6d402e246e3185701136ff86ce8a83e34dda1', 'src/train_px1.py': 'ffcdc07c58ad62f74a165a5f547af34ccde5ee10a8e80b8f8b8d3e7b129c9b5e', 'src/hand_fetch.py': 'b68b2fab330001752f80fe5d3586a1febb2efc97f7cc0afab3c11b37818908e8', 'revision/fresh_sar_test/experiment.py': '2b0fcb3b46ce8370e9e1090c6ad51bebb5b0489273a9f9d50022eaf6ec0c55b1'}, 'adaptation_seed': 'checkpoint_seed', 'code_sha256': {'baselines_v2.py': '4dde554782cc5ad7e525b15331118f7d1ef121278db0daec92b9c9da196af452', 'eval_baselines_v2.py': '0851ee396519204f6ea9b4ac1a57bde5123ee16bb3849fe3b4e3d0198ce1bfe2', 'diagnose_bn_collapse.py': 'debc9bf913e9771980f02d6878439b9d077f3236f2ef0469f9f98b69a3645a72', 'run_geoid_resnet.py': '74e68ebe9e36beebd19fac4f0c11fa8fd1ad9cf14995f77c1605204f8f841d18', 'impactmesh_kaggle_run.py': 'b51d58bd40e63b8b43954d2c6420513707fa062e1c92ab98aa435fd4f658debd', 'external_event_baselines.py': 'b5599ff2e01087071bdc1c0c5b8cd52688fa038f54faadb135fa290b71b1f764'}, 'controls': ['source', 'adabn', 'ordinary', 'darkness', 'joint'], 'parent_protocol_sha256': '7a94cd73c9c72407a509e231ec6f6b8ac7156d53d4030d6a333df84e871c1280', 'h1_protocol_sha256': 'be4ac9addfdd63abc5320a10c3c91ab7cc5033aa4e67e6f229835144aa43be80', 'truth_sha256': {'EMSR788': '2ab44dab26fa5db68983e6c33538e985a74332e138cf2291f2272c9942d4e1d5', 'EMSR789': 'bfe830027c8c1d02306dbbec982bc02965cffa09d29600e4ec295890655ad794', 'EMSR795': '7f6007d90d7283ab6fb44ec919f626f0d2380d7c532e794bb7d033ed1e009c70', 'EMSR797': '53a9bc9da72e6d76a4c6dbe1339fdf1d049a47594c660122605131de5ee2ae0c', 'EMSR799': '77ee2b43bf0c8efd135745779d46e950c76f0526f66b616cedb28a4ac91b2a3f', 'EMSR802': '2f084e22b7c408ac58f15eb301727f5b347b21c3a6482474cced96890fe7e915', 'EMSR838': 'a535153d3dfa8ae83afb70186cb500b048ba24b9c7ec68029707bd5e622945a8', 'EMSR843': '86212f57ca72a49203ad8215f2174cb558a4a6fa0f86fcbbaf80445a08cbf646', 'EMSR845': 'e5e103372d7a479dfcf5e058c105e24732ea85657e006d6d55562bd5b3057b9d', 'EMSR848': '5f44e2a4612ebfac9caa0fd3d81595381627d1e946ee489c97b5ff455d6d19e9', 'EMSR850': 'e00fc8be9cb6264b0ccc364190cad58f70f28dcb5f49ada97c418c7ad1a00490', 'EMSR851': 'e279f0b5c3143a9bb88538707496d9ddec866423cf4165c8d9ebeb05c1e070d2', 'EMSR853': '89c1059927e2e5a35d6b4d1de12fbb28d6cfa0f27b69052c9e246053ed8b707f'}, 'analysis_status': 'post-hoc schedule-matched controls; native AdaBN initialization for self-training; same adaptation crops and post-adaptation BN as H1; all arms reported', 'pre_adabn_batches': 50, 'teacher_lr': 0.0001, 'ema': 0.99, 'teacher_hi': 0.9, 'teacher_lo': 0.1, 'source_tta_sha256': '4aa0cf872e16c153570adbcf78830b040bd3f8fcdb6e01ec9369522c04830011', 'geoid_terrain_protocol_sha256': 'ca9f4a526a738266a22be8606d9b1bac36ae8ef6089b0fc0668d067205ad8767'},'f9c325b309a9a5a82920d6737c8decaa118cdd8159b1490c45d534a7c40464ae')
