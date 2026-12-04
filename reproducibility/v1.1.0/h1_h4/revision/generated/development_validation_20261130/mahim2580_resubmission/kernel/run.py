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


def score_event(model, fisher, raw, masks, truth, ref, seed, method, out, steps=200, bn_batches=50, config=None):
    torch.manual_seed(seed)
    crops = Crops(raw, ref["mean"], ref["std"], "cuda", seed=seed)
    adapter = Adapter(model, method, config or Config(), fisher if method == "eata_v2" else None)
    augment = sar_augment(torch.as_tensor(ref["std"], device="cuda"))
    start = time.perf_counter()
    for _ in range(steps):
        adapter.step(crops(), augment)
    adaptation_stats = dict(adapter.stats)
    assert adaptation_stats["steps"] == steps
    assert adaptation_stats["updates"] + adaptation_stats["skipped"] == steps
    with torch.no_grad():
        changed_l2 = float(torch.stack([(p.detach() - adapter.initial[n]).square().sum() for n, p in adapter.parameters.items()]).sum().sqrt())
        initial_l2 = float(torch.stack([adapter.initial[n].square().sum() for n in adapter.parameters]).sum().sqrt())
    assert math.isfinite(changed_l2)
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
    row["predicted_flood_fraction"] = (row["tp"] + row["fp"]) / values.size
    # Entropy on scored pixels is a retrospective diagnostic, never a selection criterion.
    prob = np.clip(values.astype(np.float64), 1e-12, 1 - 1e-12)
    row["mean_scored_entropy"] = float(np.mean(-prob*np.log(prob)-(1-prob)*np.log1p(-prob)))
    row["parameter_delta_l2"] = changed_l2
    row["parameter_relative_l2"] = changed_l2 / max(initial_l2, 1e-12)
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



def run_development(spec, expected_sha):
    assert torch.cuda.is_available() and Path("/kaggle/input").is_dir()
    assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==expected_sha
    assert asdict(Config())==spec["adapter_config"]
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    mount=Path("/kaggle/input")
    work=Path("/tmp/px1_h3_development");work.mkdir()
    out=Path("/kaggle/working/development_validation");out.mkdir()
    code=work/"code"
    checkpoints=materialize_models(mount,code,work,spec)
    sys.path[:0]=[str(code/"revision"),str(code/"revision/fresh_sar_test"),str(code/"src")]
    from experiment import FloodResNet
    models={}
    for seed,path in sorted(checkpoints.items()):
        model=FloodResNet(cin=2).cuda()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models[seed]=model.eval()
    ref=spec["calibration"]
    fisher=source_fisher(work,spec["fisher_records"],ref,models)
    archives=list(mount.rglob("h3_development_inputs.zip"))
    if archives:
        (archive,)=archives
        assert sha(archive)==spec["development_archive_sha256"]
    else:
        # Kaggle extracts uploaded ZIPs. Repack verified individual members
        # for the common reader; metadata timestamps need not match original ZIP.
        roots=list(mount.rglob("h3_development_inputs"))
        (root,)=[x for x in roots if x.is_dir() and (x/"chips").is_dir()]
        archive=work/"h3_development_inputs.zip"
        with ZipFile(archive,"w") as z:
            for entries in spec["selected"].values():
                for entry in entries:
                    path=root/entry["archive_path"]
                    assert sha(path)==entry["source_sha256"]
                    z.write(path,entry["archive_path"])
    truth_dir=out/"truth";truth_dir.mkdir()
    variants=spec["sensitivity_variants"]
    meta=dict(status="running",spec_sha256=expected_sha,gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__),cuda=torch.version.cuda,variants=variants,
              seeds=sorted(models),analysis_status=spec["analysis_status"],expected_rows=len(spec["selected"])*27)
    save(out/"protocol.json",spec);save(out/"run.json",meta)
    rows={}
    with ZipFile(archive) as bundle:
        for family in ("tent","eata","sar"):
            folder=out/family;folder.mkdir()
            group=[v for v in variants if v["family"]==family]
            rows[family]={}
            for event,entries in spec["selected"].items():
                raw=[];masks=[];labels=[]
                mean=np.asarray(ref["mean"],dtype=np.float32)[:,None,None]
                for entry in entries:
                    import io
                    data=bundle.read(entry["archive_path"])
                    assert hashlib.sha256(data).hexdigest()==entry["source_sha256"]
                    with np.load(io.BytesIO(data),allow_pickle=False) as z:
                        vv=z["vv"].astype("float32");vh=z["vh"].astype("float32")
                        m=z["mask"];valid=(z["valid"]!=0)&np.isfinite(vv)&np.isfinite(vh)&(vv>-49.9)&(vh>-49.9)
                        keep=valid&((m==0)|(m==2))
                        raw.append(np.where(valid[None],np.clip(np.stack([vv,vh]),-50,5),mean).astype(np.float32))
                        masks.append(keep);labels.append(m[keep]==2)
                truth=np.concatenate(labels)
                assert [int(truth.sum()),int((~truth).sum())]==spec["support"][event]
                assert Crops(raw,ref["mean"],ref["std"],"cuda").size==224
                path=truth_dir/f"{event}_truth.npy"
                if path.exists():assert np.array_equal(np.load(path,allow_pickle=False),truth)
                else:np.save(path,truth,allow_pickle=False)
                row=rows[family][event]=dict(support=spec["support"][event],truth_sha256=sha(path),truth_file="../truth/"+path.name,methods={})
                for seed,model in models.items():
                    for v in group:
                        cfg=Config(**dict(spec["adapter_config"],**v["overrides"]))
                        path=folder/f"{event}_{seed}_{v['id']}.npz"
                        result=score_event(model,fisher[seed],raw,masks,truth,ref,seed,v["method"],path,steps=spec["steps"],bn_batches=spec["bn_batches"],config=cfg)
                        result.update(variant=v["id"],adapter_config=asdict(cfg),adaptation_seed=seed)
                        row["methods"][f"{seed}:{v['id']}"]=result
                        save(folder/"results.json",rows[family])
                        print("H3_ARM_DONE",family,event,seed,v["id"],round(result["seconds"],1),flush=True)
            assert sum(len(x["methods"]) for x in rows[family].values())==len(spec["selected"])*9
            save(folder/"run.json",dict(status="completed",family=family,results_sha256=sha(folder/"results.json")))
    rankings={}
    for family,events in rows.items():
        group=[v for v in variants if v["family"]==family]
        scores={}
        for v in group:
            per_event={e:float(np.mean([x["methods"][f"{seed}:{v['id']}"]["ap"] for seed in models])) for e,x in events.items()}
            scores[v["id"]]=dict(mean_event_ap=float(np.mean(list(per_event.values()))),event_ap=per_event)
        best=max(x["mean_event_ap"] for x in scores.values())
        chosen=next(v["id"] for v in group if best-scores[v["id"]]["mean_event_ap"]<=1e-12)
        rankings[family]=dict(selected=chosen,scores=scores)
    save(out/"development_selection.json",rankings)
    save(out/"run.json",dict(meta,status="completed",selection_sha256=sha(out/"development_selection.json"),
                             family_manifests={f:sha(out/f/"run.json") for f in rows}))
    print("H3_COMPLETE",meta["expected_rows"],flush=True)

run_development({'selected': {'1111009': [{'archive_path': 'chips/1111009/000.npz', 'source_path': 'test_GRD/1111009/shard-00006_10240_005903.npz', 'source_sha256': '55b824060379781d14b1da9e81c6d42fcf3bd5551ad2272917a7e394aec08999', 'footprint': 'POLYGON ((7682455 3040475, 7682455 3042715, 7684695 3042715, 7684695 3040475, 7682455 3040475))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/001.npz', 'source_path': 'test_GRD/1111009/shard-00006_2048_001186.npz', 'source_sha256': 'e43864149fe67f6ce0ded8c0e2bc4fcf582d342ead5334c8fabc742f9a568543', 'footprint': 'POLYGON ((7588375 3349595, 7588375 3351835, 7590615 3351835, 7590615 3349595, 7588375 3349595))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/002.npz', 'source_path': 'test_GRD/1111009/shard-00006_4096_002365.npz', 'source_sha256': 'b941477eb5efafb53eb6954dae664627bc083af4241087ac345bae83da2b1891', 'footprint': 'POLYGON ((7548055 3329435, 7548055 3331675, 7550295 3331675, 7550295 3329435, 7548055 3329435))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/003.npz', 'source_path': 'test_GRD/1111009/shard-00006_6144_003545.npz', 'source_sha256': '92b5852fe9fa2da8517687f1bb750b89c1aef9fe28c9d59d67f34cfd6331146c', 'footprint': 'POLYGON ((7604055 3071835, 7604055 3074075, 7606295 3074075, 7606295 3071835, 7604055 3071835))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/004.npz', 'source_path': 'test_GRD/1111009/shard-00006_8192_004724.npz', 'source_sha256': 'e4f013ecdfb0b2ab84f1ca24ef7c766a6b9e4eaea50392a28b0cef2c32be6dbd', 'footprint': 'POLYGON ((7680215 3224155, 7680215 3226395, 7682455 3226395, 7682455 3224155, 7680215 3224155))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/005.npz', 'source_path': 'test_GRD/1111009/shard-00007_0_000001.npz', 'source_sha256': '3bb492c278c2cd019501be23661133d752ffaa4f3787349cd6f7e5ca6d69a02e', 'footprint': 'POLYGON ((7720535 3255515, 7720535 3257755, 7722775 3257755, 7722775 3255515, 7720535 3255515))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/006.npz', 'source_path': 'test_GRD/1111009/shard-00007_2048_001181.npz', 'source_sha256': 'dc29f09b5bb033494ceaf3defbe2071b7298ab6ea196ecd3912d5196b7bd5004', 'footprint': 'POLYGON ((7610775 3065115, 7610775 3067355, 7613015 3067355, 7613015 3065115, 7610775 3065115))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/007.npz', 'source_path': 'test_GRD/1111009/shard-00007_3584_002071.npz', 'source_sha256': 'f845f5b2d35dc7d2812c24a02cb424e4ad51add7b6704b691ff27d8d4f7a1840', 'footprint': 'POLYGON ((7608535 3304795, 7608535 3307035, 7610775 3307035, 7610775 3304795, 7608535 3304795))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/008.npz', 'source_path': 'test_GRD/1111009/shard-00007_512_000301.npz', 'source_sha256': '0bdb108e36c15c693b6b83f06ace6eeb409e08a8129d9abd03fbbeca2ab8d437', 'footprint': 'POLYGON ((7507735 3244315, 7507735 3246555, 7509975 3246555, 7509975 3244315, 7507735 3244315))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/009.npz', 'source_path': 'test_GRD/1111009/shard-00007_7168_004136.npz', 'source_sha256': '52b654a5d1277655daf8b5d3bdf9a069df1319895f9e821f1e8536d832a3fefc', 'footprint': 'POLYGON ((7586135 3324955, 7586135 3327195, 7588375 3327195, 7588375 3324955, 7586135 3324955))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/010.npz', 'source_path': 'test_GRD/1111009/shard-00007_9216_005316.npz', 'source_sha256': '1df720515ef89c517bd7c54d56975df901a2450c136d8b416e01a1789fc721a6', 'footprint': 'POLYGON ((7530135 3239835, 7530135 3242075, 7532375 3242075, 7532375 3239835, 7530135 3239835))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/011.npz', 'source_path': 'test_GRD/1111009/shard-00008_1024_000593.npz', 'source_sha256': 'db8d78459347234f3ba39d32dd553751fab6a85002b203410ee42dff0ec123e9', 'footprint': 'POLYGON ((7536855 3114395, 7536855 3116635, 7539095 3116635, 7539095 3114395, 7536855 3114395))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/012.npz', 'source_path': 'test_GRD/1111009/shard-00008_3072_001772.npz', 'source_sha256': 'ec2caf89d3b2613501e917f0c3d0e43044027c81dc2e7d458bfa1adf6c932889', 'footprint': 'POLYGON ((7543575 3356315, 7543575 3358555, 7545815 3358555, 7545815 3356315, 7543575 3356315))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/013.npz', 'source_path': 'test_GRD/1111009/shard-00008_5120_002952.npz', 'source_sha256': 'b2ca619103b538cb463c6886343c84a557e268e4c46c9984fc66143f1d94b3ff', 'footprint': 'POLYGON ((7577175 3289115, 7577175 3291355, 7579415 3291355, 7579415 3289115, 7577175 3289115))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/014.npz', 'source_path': 'test_GRD/1111009/shard-00008_6144_003547.npz', 'source_sha256': '924923390c771d830c603602321650f02dc7f2265ff351ffc11dd6c8b42e3c12', 'footprint': 'POLYGON ((7619735 3027035, 7619735 3029275, 7621975 3029275, 7621975 3027035, 7619735 3027035))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/015.npz', 'source_path': 'test_GRD/1111009/shard-00008_8192_004726.npz', 'source_sha256': '7efc12d3e69a122e44e6d8ebc05ae83990be3a5d62bde9764a97f06a6faf429a', 'footprint': 'POLYGON ((7720535 3302555, 7720535 3304795, 7722775 3304795, 7722775 3302555, 7720535 3302555))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/016.npz', 'source_path': 'test_GRD/1111009/shard-00009_0_000004.npz', 'source_sha256': '77f8021eb437907bb00be1f9b64032f5b4d854b7e996389733572900df93ec36', 'footprint': 'POLYGON ((7590615 3183835, 7590615 3186075, 7592855 3186075, 7592855 3183835, 7590615 3183835))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/017.npz', 'source_path': 'train_GRD/1111009/shard-00001_10240_005906.npz', 'source_sha256': '34e9d88f356327389ece504ed0eb7bd479d50b7818edea90491f8313860ac8b1', 'footprint': 'POLYGON ((7523415 3217435, 7523415 3219675, 7525655 3219675, 7525655 3217435, 7523415 3217435))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/018.npz', 'source_path': 'train_GRD/1111009/shard-00001_9216_005315.npz', 'source_sha256': 'b16825faed8049570a55fbc25d17430e5349301834f5d729e979a8701ad16245', 'footprint': 'POLYGON ((7588375 3181595, 7588375 3183835, 7590615 3183835, 7590615 3181595, 7588375 3181595))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/019.npz', 'source_path': 'train_GRD/1111009/shard-00002_1536_000887.npz', 'source_sha256': '9ad8162bc24199bc3787985da2beace3a1d2ccf2b256a2bfa016e0d476815b9c', 'footprint': 'POLYGON ((7601815 2993435, 7601815 2995675, 7604055 2995675, 7604055 2993435, 7601815 2993435))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/020.npz', 'source_path': 'train_GRD/1111009/shard-00002_3584_002071.npz', 'source_sha256': 'b430685ae3b5cb518f29d403bd3ff4d333de429cf960ee2cdf30a1a100e0593d', 'footprint': 'POLYGON ((7601815 3257755, 7601815 3259995, 7604055 3259995, 7604055 3257755, 7601815 3257755))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/021.npz', 'source_path': 'train_GRD/1111009/shard-00002_5632_003249.npz', 'source_sha256': '7f4e3a2ed4433b22e85125e36950937af951762df86aa82273b8794af4293b49', 'footprint': 'POLYGON ((7639895 3192795, 7639895 3195035, 7642135 3195035, 7642135 3192795, 7639895 3192795))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/022.npz', 'source_path': 'train_GRD/1111009/shard-00002_7680_004429.npz', 'source_sha256': 'd49c49190e4c9b54f164fe7e7ba56ac1d20121d1c9818c0919ddb1b4785722f4', 'footprint': 'POLYGON ((7624215 3251035, 7624215 3253275, 7626455 3253275, 7626455 3251035, 7624215 3251035))', 'date': '2022-09-10'}, {'archive_path': 'chips/1111009/023.npz', 'source_path': 'train_GRD/1111009/shard-00002_9728_005613.npz', 'source_sha256': 'c36ae773ce6092c97ded4480c3cdc26d78007f294a5a2f311326917aaaf3b2b5', 'footprint': 'POLYGON ((7530135 3186075, 7530135 3188315, 7532375 3188315, 7532375 3186075, 7530135 3186075))', 'date': '2022-09-10'}], '492': [{'archive_path': 'chips/492/000.npz', 'source_path': 'test_GRD/492/shard-00002_10240_005903.npz', 'source_sha256': 'c1e7bfc9c138bd6ec8dec2d0b5c2a2ebdf1b943a1e5b246fe9099b1d52c860d3', 'footprint': 'POLYGON ((-118625 5417655, -118625 5419895, -116385 5419895, -116385 5417655, -118625 5417655))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/001.npz', 'source_path': 'test_GRD/492/shard-00002_10240_005904.npz', 'source_sha256': '52aa2cba0d03f45d3c58d5e889e03155bf9e9e1aff46ef642fdfdf5a631b37f8', 'footprint': 'POLYGON ((-98465 5433335, -98465 5435575, -96225 5435575, -96225 5433335, -98465 5433335))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/002.npz', 'source_path': 'test_GRD/492/shard-00002_10240_005905.npz', 'source_sha256': '7699180a390695a169e904210560fdd34f9cb707dd74d99ef323a5533b149b6d', 'footprint': 'POLYGON ((-143265 5384055, -143265 5386295, -141025 5386295, -141025 5384055, -143265 5384055))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/003.npz', 'source_path': 'test_GRD/492/shard-00002_10240_005906.npz', 'source_sha256': '6756062a068e3d14df2d3204c40e37a4737d2ccf97bb7802420676616fd0e260', 'footprint': 'POLYGON ((-136545 5384055, -136545 5386295, -134305 5386295, -134305 5384055, -136545 5384055))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/004.npz', 'source_path': 'test_GRD/492/shard-00002_10240_005907.npz', 'source_sha256': '00cac55fac22862a9db5606dc3c2407c9c4ee031300e2e61a83af1f3b0a1b1d3', 'footprint': 'POLYGON ((-87265 5451255, -87265 5453495, -85025 5453495, -85025 5451255, -87265 5451255))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/005.npz', 'source_path': 'test_GRD/492/shard-00002_10240_005908.npz', 'source_sha256': '9a5bfb29511df980fd00e060dec996fc30d5c894542def878e3b8b43e0234635', 'footprint': 'POLYGON ((-136545 5388535, -136545 5390775, -134305 5390775, -134305 5388535, -136545 5388535))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/006.npz', 'source_path': 'test_GRD/492/shard-00003_0_000000.npz', 'source_sha256': '28becdfefad9ed28d28d2cdf7b72d3f63eb36df26bceb0665e4ab0cc552d94fe', 'footprint': 'POLYGON ((-149985 5388535, -149985 5390775, -147745 5390775, -147745 5388535, -149985 5388535))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/007.npz', 'source_path': 'test_GRD/492/shard-00003_0_000001.npz', 'source_sha256': '34eefc1a0dacee8e060e752cd3d10c278e582f2b1ff5f9d33be926a959b78dee', 'footprint': 'POLYGON ((-93985 5444535, -93985 5446775, -91745 5446775, -91745 5444535, -93985 5444535))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/008.npz', 'source_path': 'test_GRD/492/shard-00003_0_000002.npz', 'source_sha256': '3251d0977c8b3d593eeb3a8f8f3573ce7d1badf52d2c934615b2163ebb7d5cd4', 'footprint': 'POLYGON ((-87265 5435575, -87265 5437815, -85025 5437815, -85025 5435575, -87265 5435575))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/009.npz', 'source_path': 'test_GRD/492/shard-00003_0_000003.npz', 'source_sha256': 'b9abdf09b4bd85bdde27b200272018b3481b164e8a9e35e34cec37c728c592f6', 'footprint': 'POLYGON ((-91745 5431095, -91745 5433335, -89505 5433335, -89505 5431095, -91745 5431095))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/010.npz', 'source_path': 'test_GRD/492/shard-00003_0_000004.npz', 'source_sha256': '873e80776007f489a75f0132b0a9e90e1f5b5bd0bbb98dff002bae6b017bc658', 'footprint': 'POLYGON ((-96225 5426615, -96225 5428855, -93985 5428855, -93985 5426615, -96225 5426615))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/011.npz', 'source_path': 'test_GRD/492/shard-00003_0_000005.npz', 'source_sha256': '50e421f43d7c6b4e159c83b3d377c97354c4711813e56f3bd07b4cc36d46827b', 'footprint': 'POLYGON ((-127585 5408695, -127585 5410935, -125345 5410935, -125345 5408695, -127585 5408695))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/012.npz', 'source_path': 'train_GRD/492/shard-00000_512_000296.npz', 'source_sha256': 'b660f34d7f82e8df37cef205fe585bf92a3ba478dbc3309c10d197025a45c4a0', 'footprint': 'POLYGON ((-132065 5395255, -132065 5397495, -129825 5397495, -129825 5395255, -132065 5395255))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/013.npz', 'source_path': 'train_GRD/492/shard-00000_512_000297.npz', 'source_sha256': 'caba4c39f2d2db0588abb5366b1ba4767627b097f4630a926ba43e9691c0dec9', 'footprint': 'POLYGON ((-58145 5453495, -58145 5455735, -55905 5455735, -55905 5453495, -58145 5453495))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/014.npz', 'source_path': 'train_GRD/492/shard-00000_512_000298.npz', 'source_sha256': '549303db4ade27b3ac0bff8b872d657fb3925c37b8fe76f5fdeeb2977eb1791a', 'footprint': 'POLYGON ((-107425 5415415, -107425 5417655, -105185 5417655, -105185 5415415, -107425 5415415))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/015.npz', 'source_path': 'train_GRD/492/shard-00000_512_000299.npz', 'source_sha256': '1228e798568a264ba1f2c4de64df14f0812b8cdd2d4033d582ced438ed383037', 'footprint': 'POLYGON ((-82785 5444535, -82785 5446775, -80545 5446775, -80545 5444535, -82785 5444535))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/016.npz', 'source_path': 'train_GRD/492/shard-00000_512_000300.npz', 'source_sha256': '17e8cd2e3888b09a1d570fc2f0f6aed2023f13369e13aeadb36d9d67f59bafa7', 'footprint': 'POLYGON ((-136545 5401975, -136545 5404215, -134305 5404215, -134305 5401975, -136545 5401975))', 'date': '2021-01-01'}, {'archive_path': 'chips/492/017.npz', 'source_path': 'train_GRD/492/shard-00000_512_000301.npz', 'source_sha256': '849e113cbe74c2af8b10bac739720e462d0096b273257de5b18c3fdf0cdae2d1', 'footprint': 'POLYGON ((-98465 5437815, -98465 5440055, -96225 5440055, -96225 5437815, -98465 5437815))', 'date': '2021-01-01'}], '497': [{'archive_path': 'chips/497/000.npz', 'source_path': 'test_GRD/497/shard-00003_1024_000591.npz', 'source_sha256': '5043501ffc1977ec97b35b576c71f7fe70ecec2fe751c7fd8c2a419afd9d54ec', 'footprint': 'POLYGON ((713435 6761175, 713435 6763415, 715675 6763415, 715675 6761175, 713435 6761175))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/001.npz', 'source_path': 'test_GRD/497/shard-00003_1024_000592.npz', 'source_sha256': '12b9fa20e7beafb5e421df8d6afaa35bf037b3ef5e48c242171b978ee7887b8b', 'footprint': 'POLYGON ((740315 6718615, 740315 6720855, 742555 6720855, 742555 6718615, 740315 6718615))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/002.npz', 'source_path': 'test_GRD/497/shard-00003_1024_000593.npz', 'source_sha256': '192a7e6904428d2d4a8dbca6c96aaf19c056fc30838e7c5793beb5f39e39800a', 'footprint': 'POLYGON ((749275 6702935, 749275 6705175, 751515 6705175, 751515 6702935, 749275 6702935))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/003.npz', 'source_path': 'test_GRD/497/shard-00003_1024_000594.npz', 'source_sha256': 'ffbf93c63098648152b3901756a2d35f457d784d12124dcc26a285e1cd591157', 'footprint': 'POLYGON ((735835 6738775, 735835 6741015, 738075 6741015, 738075 6738775, 735835 6738775))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/004.npz', 'source_path': 'test_GRD/497/shard-00003_1024_000595.npz', 'source_sha256': '4d9ea7ef4ead20ae4279f5ade0a0d09bbfe9dd103d4ba2d958b08a0406d354f3', 'footprint': 'POLYGON ((751515 6671575, 751515 6673815, 753755 6673815, 753755 6671575, 751515 6671575))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/005.npz', 'source_path': 'test_GRD/497/shard-00003_1024_000596.npz', 'source_sha256': '8afeae3a3554c1476fcec57fcd518959d1028e6c8c59c6d14e6c255c940d41de', 'footprint': 'POLYGON ((762715 6649175, 762715 6651415, 764955 6651415, 764955 6649175, 762715 6649175))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/006.npz', 'source_path': 'test_GRD/497/shard-00003_512_000296.npz', 'source_sha256': 'dcedf410712517289fe194ab60705356f5ce6f9f5ca78f903063434c8dcd7bb0', 'footprint': 'POLYGON ((753755 6676055, 753755 6678295, 755995 6678295, 755995 6676055, 753755 6676055))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/007.npz', 'source_path': 'test_GRD/497/shard-00003_512_000297.npz', 'source_sha256': 'f735af8531aec0c1101e27b867bf0fa61012bf4d94fead25508fadc5539f6a4a', 'footprint': 'POLYGON ((747035 6700695, 747035 6702935, 749275 6702935, 749275 6700695, 747035 6700695))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/008.npz', 'source_path': 'test_GRD/497/shard-00003_512_000298.npz', 'source_sha256': '60819ea9df6222bbccd35ca43ce5d451985d1988c2bf2ff517d181dd1c10d79d', 'footprint': 'POLYGON ((758235 6633495, 758235 6635735, 760475 6635735, 760475 6633495, 758235 6633495))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/009.npz', 'source_path': 'test_GRD/497/shard-00003_512_000299.npz', 'source_sha256': 'df66248a5e958ff5c0dfad627376878049acee00e7f3ae2b3807d4df5683ad93', 'footprint': 'POLYGON ((717915 6743255, 717915 6745495, 720155 6745495, 720155 6743255, 717915 6743255))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/010.npz', 'source_path': 'test_GRD/497/shard-00003_512_000300.npz', 'source_sha256': '650cc211a5d4f8733c48a1c8b6eb99c53351e2fc0716717baabf6684851626fa', 'footprint': 'POLYGON ((742555 6691735, 742555 6693975, 744795 6693975, 744795 6691735, 742555 6691735))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/011.npz', 'source_path': 'test_GRD/497/shard-00003_512_000301.npz', 'source_sha256': '13f052d724fe35efdb087ae09e9c0296b5562143e5653bfd6d743c3d66eaf4ce', 'footprint': 'POLYGON ((686555 6772375, 686555 6774615, 688795 6774615, 688795 6772375, 686555 6772375))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/012.npz', 'source_path': 'train_GRD/497/shard-00000_1024_000591.npz', 'source_sha256': '855c9a60184cd73ede56723e0b8f2ef20e6e1f7f4aaa92c320e5386975238d04', 'footprint': 'POLYGON ((749275 6660375, 749275 6662615, 751515 6662615, 751515 6660375, 749275 6660375))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/013.npz', 'source_path': 'train_GRD/497/shard-00000_1024_000592.npz', 'source_sha256': '837a45fe847719d24e489d96e981270aac3f4c51cb04b3ae62c8cd0afdeed8aa', 'footprint': 'POLYGON ((751515 6646935, 751515 6649175, 753755 6649175, 753755 6646935, 751515 6646935))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/014.npz', 'source_path': 'train_GRD/497/shard-00000_1024_000593.npz', 'source_sha256': 'f5acab3ff0d5f2a216dc001724729b54cd82647bed9675cd6f151b4c2de89c88', 'footprint': 'POLYGON ((742555 6711895, 742555 6714135, 744795 6714135, 744795 6711895, 742555 6711895))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/015.npz', 'source_path': 'train_GRD/497/shard-00000_1024_000594.npz', 'source_sha256': '0415314b1ed7c3a253caa9e4482ac5643ff32412484100b62ef02b494717fd7c', 'footprint': 'POLYGON ((738075 6711895, 738075 6714135, 740315 6714135, 740315 6711895, 738075 6711895))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/016.npz', 'source_path': 'train_GRD/497/shard-00000_1024_000595.npz', 'source_sha256': '31952596a754394b5e11468aa79850f72e4092218432295f7a614a5e2eeec526', 'footprint': 'POLYGON ((762715 6642455, 762715 6644695, 764955 6644695, 764955 6642455, 762715 6642455))', 'date': '2021-02-01'}, {'archive_path': 'chips/497/017.npz', 'source_path': 'train_GRD/497/shard-00000_1024_000596.npz', 'source_sha256': 'f5e34d53000479b9fefe66005da1fbaa67b22fd5f186e1e27da01cac446c4367', 'footprint': 'POLYGON ((706715 6763415, 706715 6765655, 708955 6765655, 708955 6763415, 706715 6763415))', 'date': '2021-02-01'}], '498': [{'archive_path': 'chips/498/000.npz', 'source_path': 'test_GRD/498/shard-00003_1536_000886.npz', 'source_sha256': 'c55960e4316b73ecdb9d4fc83c159f2a89683329711f358f6f08df36bdeaab14', 'footprint': 'POLYGON ((208495 5629495, 208495 5631735, 210735 5631735, 210735 5629495, 208495 5629495))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/001.npz', 'source_path': 'test_GRD/498/shard-00003_1536_000887.npz', 'source_sha256': 'a066c3709ab960ebd038ca574d9e0745989403885d5df4ddf204204fb315f4d5', 'footprint': 'POLYGON ((179375 5618295, 179375 5620535, 181615 5620535, 181615 5618295, 179375 5618295))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/002.npz', 'source_path': 'test_GRD/498/shard-00003_1536_000888.npz', 'source_sha256': '83dee3de92dc1bba8ba6c15ce9e0a8598e4a726d1dc6f8262dc8321b1f22b34c', 'footprint': 'POLYGON ((221935 5642935, 221935 5645175, 224175 5645175, 224175 5642935, 221935 5642935))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/003.npz', 'source_path': 'test_GRD/498/shard-00003_1536_000889.npz', 'source_sha256': 'c9870c60d39ad7493bf8faaeeaf5b5b0244a9d50e1bab847c71964b42f06b1cc', 'footprint': 'POLYGON ((208495 5620535, 208495 5622775, 210735 5622775, 210735 5620535, 208495 5620535))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/004.npz', 'source_path': 'test_GRD/498/shard-00003_1536_000890.npz', 'source_sha256': '8a542f49b5289ad8c714a6c6fedffc6f5e626820727052a9531599e22e71a124', 'footprint': 'POLYGON ((208495 5613815, 208495 5616055, 210735 5616055, 210735 5613815, 208495 5613815))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/005.npz', 'source_path': 'test_GRD/498/shard-00003_1536_000891.npz', 'source_sha256': '2126758e9afec8a8490524be24c6d982ee4ca456dc582b1f1ad1a12e911f358a', 'footprint': 'POLYGON ((246575 5631735, 246575 5633975, 248815 5633975, 248815 5631735, 246575 5631735))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/006.npz', 'source_path': 'train_GRD/498/shard-00000_1536_000886.npz', 'source_sha256': 'fdcc4b4e6ae9b87940db4c2449c9adb98cdc1947e573ece83ac6f31b40b4ebc1', 'footprint': 'POLYGON ((183855 5613815, 183855 5616055, 186095 5616055, 186095 5613815, 183855 5613815))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/007.npz', 'source_path': 'train_GRD/498/shard-00000_1536_000887.npz', 'source_sha256': 'c6b38d48fdc7e3625e1ed897c5ad5944861f3244b2f35e8ccb0a56fdac94f2a4', 'footprint': 'POLYGON ((204015 5625015, 204015 5627255, 206255 5627255, 206255 5625015, 204015 5625015))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/008.npz', 'source_path': 'train_GRD/498/shard-00000_1536_000888.npz', 'source_sha256': '4526e1eef85b2bf190dd5d6afd28e52f7557186afb49c26f6f2f3eee734fa256', 'footprint': 'POLYGON ((201775 5607095, 201775 5609335, 204015 5609335, 204015 5607095, 201775 5607095))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/009.npz', 'source_path': 'train_GRD/498/shard-00000_1536_000889.npz', 'source_sha256': '3379efd11d5c2c77a13cd9dd04bb9313f1272ca15c5bff73273632b8db048626', 'footprint': 'POLYGON ((212975 5633975, 212975 5636215, 215215 5636215, 215215 5633975, 212975 5633975))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/010.npz', 'source_path': 'train_GRD/498/shard-00000_1536_000890.npz', 'source_sha256': 'b5627aa732112df2a970133c09469f0116b10a9e8e4af7b4970500e3e6827132', 'footprint': 'POLYGON ((190575 5611575, 190575 5613815, 192815 5613815, 192815 5611575, 190575 5611575))', 'date': '2021-02-02'}, {'archive_path': 'chips/498/011.npz', 'source_path': 'train_GRD/498/shard-00000_1536_000891.npz', 'source_sha256': 'bcb8fcb1968259774b86b42e1322454284c60e311b74581137c8a59a0876a13d', 'footprint': 'POLYGON ((183855 5620535, 183855 5622775, 186095 5622775, 186095 5620535, 183855 5620535))', 'date': '2021-02-02'}], '502': [{'archive_path': 'chips/502/000.npz', 'source_path': 'test_GRD/502/shard-00003_2048_001181.npz', 'source_sha256': 'bcb52b1520dc4c745eab4f585f7b04136cc26e388ea6440d4caa67e4aa2e4900', 'footprint': 'POLYGON ((-841465 6855325, -841465 6857565, -839225 6857565, -839225 6855325, -841465 6855325))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/001.npz', 'source_path': 'test_GRD/502/shard-00003_2048_001182.npz', 'source_sha256': '0305d2ed88d948292f2f2b916b15affc6c6bb76bf6496b497372092152bc4ff1', 'footprint': 'POLYGON ((-836985 6871005, -836985 6873245, -834745 6873245, -834745 6871005, -836985 6871005))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/002.npz', 'source_path': 'test_GRD/502/shard-00003_2048_001183.npz', 'source_sha256': '1ba74ea5c037b36267ffc5802cdee5b297b5942717458c571912d0b256f8a176', 'footprint': 'POLYGON ((-877305 6850845, -877305 6853085, -875065 6853085, -875065 6850845, -877305 6850845))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/003.npz', 'source_path': 'test_GRD/502/shard-00003_2048_001185.npz', 'source_sha256': 'b2659e65e3010ecdef82c31619f895cc50d8ae61401fd18f18c76c7c178fc4cb', 'footprint': 'POLYGON ((-850425 6864285, -850425 6866525, -848185 6866525, -848185 6864285, -850425 6864285))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/004.npz', 'source_path': 'test_GRD/502/shard-00003_2048_001186.npz', 'source_sha256': 'e0dd447e304cd7bb9a7d37fe84a60e8a063d68aa15b90b9a826b6ec3d5193a41', 'footprint': 'POLYGON ((-879545 6857565, -879545 6859805, -877305 6859805, -877305 6857565, -879545 6857565))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/005.npz', 'source_path': 'test_GRD/502/shard-00003_2560_001477.npz', 'source_sha256': '07f08f9fa69c8f368e41970ac9fcf7f441b51ff8c46ed0f60c0f6563b8edcca6', 'footprint': 'POLYGON ((-906285 6824405, -906285 6826645, -904045 6826645, -904045 6824405, -906285 6824405))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/006.npz', 'source_path': 'test_GRD/502/shard-00003_2560_001478.npz', 'source_sha256': '2487417c6c751acb3160ee402ea66b6f1cbaa163b45e4dfcfb0f2ed04066a456', 'footprint': 'POLYGON ((-919725 6815445, -919725 6817685, -917485 6817685, -917485 6815445, -919725 6815445))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/007.npz', 'source_path': 'test_GRD/502/shard-00003_2560_001480.npz', 'source_sha256': '8e55de09a0237c5e56f2e5ea1439a9365a2656edd91bbecc610add64aae5f32d', 'footprint': 'POLYGON ((-933165 6831125, -933165 6833365, -930925 6833365, -930925 6831125, -933165 6831125))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/008.npz', 'source_path': 'test_GRD/502/shard-00003_2560_001481.npz', 'source_sha256': 'a764fba049677492ae847483c65cbb06560906484033791390b3abffe623c34f', 'footprint': 'POLYGON ((-942125 6831125, -942125 6833365, -939885 6833365, -939885 6831125, -942125 6831125))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/009.npz', 'source_path': 'test_GRD/502/shard-00003_3072_001772.npz', 'source_sha256': '53542a08fd5c3d3011e5bf96d0280cc702bb94e681302a9144640e128ba2fa62', 'footprint': 'POLYGON ((-1055445 6807315, -1055445 6809555, -1053205 6809555, -1053205 6807315, -1055445 6807315))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/010.npz', 'source_path': 'test_GRD/502/shard-00003_3072_001773.npz', 'source_sha256': '247bc3693a74c6e6c44185b38c12b328ef4e819bfc3f8f788573c83b9680a868', 'footprint': 'POLYGON ((-1048725 6816275, -1048725 6818515, -1046485 6818515, -1046485 6816275, -1048725 6816275))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/011.npz', 'source_path': 'test_GRD/502/shard-00003_3072_001775.npz', 'source_sha256': 'c8a4c05483217b8397229a2ececcc8349dd3a73ab856dd1483dfaf9264c6c459', 'footprint': 'POLYGON ((-1046485 6805075, -1046485 6807315, -1044245 6807315, -1044245 6805075, -1046485 6805075))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/012.npz', 'source_path': 'test_GRD/502/shard-00003_3072_001776.npz', 'source_sha256': 'd99c3b134eafdfc82a26f7a7d0485d92f7f05ccc2a0176545c95b43cec82f7ff', 'footprint': 'POLYGON ((-926645 6782035, -926645 6784275, -924405 6784275, -924405 6782035, -926645 6782035))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/013.npz', 'source_path': 'test_GRD/502/shard-00003_3584_002067.npz', 'source_sha256': '52f654bf10955e4f803dc02c57519b229c5a11b9dda3bb843153ae3cc897263c', 'footprint': 'POLYGON ((-984885 6770835, -984885 6773075, -982645 6773075, -982645 6770835, -984885 6770835))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/014.npz', 'source_path': 'test_GRD/502/shard-00003_3584_002068.npz', 'source_sha256': '3d3ee89c13d31e8370aa6bdda2b01b93122ad8ebbf363a295a1570a9ce941867', 'footprint': 'POLYGON ((-949045 6766355, -949045 6768595, -946805 6768595, -946805 6766355, -949045 6766355))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/015.npz', 'source_path': 'test_GRD/502/shard-00003_3584_002070.npz', 'source_sha256': 'b5c6b5570cddbe5674386babdca6c2d3f2a84c41a858805d2d9fb5c4ea06862b', 'footprint': 'POLYGON ((-926645 6797715, -926645 6799955, -924405 6799955, -924405 6797715, -926645 6797715))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/016.npz', 'source_path': 'test_GRD/502/shard-00003_3584_002071.npz', 'source_sha256': 'f2cc335b0c2e9a341d5621c3528e2600e01f100ee23f667a7b8864bba8c22741', 'footprint': 'POLYGON ((-942325 6795475, -942325 6797715, -940085 6797715, -940085 6795475, -942325 6795475))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/017.npz', 'source_path': 'test_GRD/502/shard-00003_4096_002362.npz', 'source_sha256': '50bd073aad7acf14674a3fa3a1d6ed97ca9e27010cd3bbc579c3504ea5a09611', 'footprint': 'POLYGON ((-960245 6761875, -960245 6764115, -958005 6764115, -958005 6761875, -960245 6761875))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/018.npz', 'source_path': 'test_GRD/502/shard-00003_4096_002363.npz', 'source_sha256': '5f4967925afedeaf03ec22c89de8a4dd43d890953692942033b275a887e99143', 'footprint': 'POLYGON ((-969205 6782035, -969205 6784275, -966965 6784275, -966965 6782035, -969205 6782035))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/019.npz', 'source_path': 'test_GRD/502/shard-00003_4096_002365.npz', 'source_sha256': '1e11ee6cf0a1f34564d3fade560e41ab2b175cc21d3eb45b244466d9e97ea30e', 'footprint': 'POLYGON ((-917685 6793235, -917685 6795475, -915445 6795475, -915445 6793235, -917685 6793235))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/020.npz', 'source_path': 'test_GRD/502/shard-00003_4096_002366.npz', 'source_sha256': 'bf312c14935b9254e5872e5e7ea8d90bb6c382166fab84e4cc042df8444bd839', 'footprint': 'POLYGON ((-935605 6784275, -935605 6786515, -933365 6786515, -933365 6784275, -935605 6784275))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/021.npz', 'source_path': 'train_GRD/502/shard-00000_2048_001183.npz', 'source_sha256': '36bf3cc5fd7e9d92f1d5f4d952250bdcb0d2b067dfd5efb8a355eb1e7989131d', 'footprint': 'POLYGON ((-924405 6782035, -924405 6784275, -922165 6784275, -922165 6782035, -924405 6782035))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/022.npz', 'source_path': 'train_GRD/502/shard-00000_2048_001184.npz', 'source_sha256': 'c42aa34e931bd8ed94a469309e54cfe536794236b5fd9ec8c02108f0ad8282e8', 'footprint': 'POLYGON ((-935605 6777555, -935605 6779795, -933365 6779795, -933365 6777555, -935605 6777555))', 'date': '2021-02-23'}, {'archive_path': 'chips/502/023.npz', 'source_path': 'train_GRD/502/shard-00000_2048_001186.npz', 'source_sha256': '6de311c392f7978f26f6183498011ae7b24cde23a53be983f902c41b4ac9b1a8', 'footprint': 'POLYGON ((-940085 6779795, -940085 6782035, -937845 6782035, -937845 6779795, -940085 6779795))', 'date': '2021-02-23'}], '518': [{'archive_path': 'chips/518/000.npz', 'source_path': 'test_GRD/518/shard-00003_4608_002657.npz', 'source_sha256': 'c7f2b254f4b4ccbf457d2d3248612b1dc1c9d94942596236b8306733bf13d2d8', 'footprint': 'POLYGON ((651035 6571185, 651035 6573425, 653275 6573425, 653275 6571185, 651035 6571185))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/001.npz', 'source_path': 'test_GRD/518/shard-00003_4608_002658.npz', 'source_sha256': 'eb2749a290fb3d76d08ea56807f90b91295ae588487d98890b3a90022c0f5d39', 'footprint': 'POLYGON ((646555 6568945, 646555 6571185, 648795 6571185, 648795 6568945, 646555 6568945))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/002.npz', 'source_path': 'test_GRD/518/shard-00003_4608_002659.npz', 'source_sha256': 'c7e1e37d8e61c8f4945764b761595e8ce9fd9be932f7a93197d21f7d785f2bac', 'footprint': 'POLYGON ((639835 6618225, 639835 6620465, 642075 6620465, 642075 6618225, 639835 6618225))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/003.npz', 'source_path': 'test_GRD/518/shard-00003_4608_002660.npz', 'source_sha256': 'f40df491bbc66e2dd0ca2550fe7fb4c749ba7901494e664d2bf045f845bdd3ed', 'footprint': 'POLYGON ((630875 6568945, 630875 6571185, 633115 6571185, 633115 6568945, 630875 6568945))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/004.npz', 'source_path': 'test_GRD/518/shard-00003_4608_002661.npz', 'source_sha256': 'a32aec63fe25c7448de9974838d9b4cda4553aa8c507c6b9362d688d9ad68f27', 'footprint': 'POLYGON ((633115 6586865, 633115 6589105, 635355 6589105, 635355 6586865, 633115 6586865))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/005.npz', 'source_path': 'test_GRD/518/shard-00003_4608_002662.npz', 'source_sha256': '2a339dd028aae4cf8352f8539117b0cdbe91e8e9918e865dd362e64a4d0be201', 'footprint': 'POLYGON ((633115 6598065, 633115 6600305, 635355 6600305, 635355 6598065, 633115 6598065))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/006.npz', 'source_path': 'test_GRD/518/shard-00003_5120_002953.npz', 'source_sha256': '7629d0127268b4ae35512ec9fd4b510f7e0b5792dedf1f8e18a5114554203ca4', 'footprint': 'POLYGON ((621915 6530865, 621915 6533105, 624155 6533105, 624155 6530865, 621915 6530865))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/007.npz', 'source_path': 'test_GRD/518/shard-00003_5120_002954.npz', 'source_sha256': '9b0a3a980e3b60e0bd44f149137d9fbfaf165bd047c720ebbf875b2cdbb57d59', 'footprint': 'POLYGON ((644315 6642865, 644315 6645105, 646555 6645105, 646555 6642865, 644315 6642865))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/008.npz', 'source_path': 'test_GRD/518/shard-00003_5120_002955.npz', 'source_sha256': '8f56e22b124b4a53b83411890a6f38353190bebbe9adbf32eacba40b03abf977', 'footprint': 'POLYGON ((633115 6568945, 633115 6571185, 635355 6571185, 635355 6568945, 633115 6568945))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/009.npz', 'source_path': 'test_GRD/518/shard-00003_5120_002956.npz', 'source_sha256': '21c6b57760d8213e9901c1e08898c574ce9888723ac1ea13eed3a8989613caf0', 'footprint': 'POLYGON ((655515 6557745, 655515 6559985, 657755 6559985, 657755 6557745, 655515 6557745))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/010.npz', 'source_path': 'test_GRD/518/shard-00003_5120_002957.npz', 'source_sha256': '1ea2e62c7ad89bf6e3588a17843704beaf46ba618bd0a6cf39493a0765927057', 'footprint': 'POLYGON ((646555 6557745, 646555 6559985, 648795 6559985, 648795 6557745, 646555 6557745))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/011.npz', 'source_path': 'test_GRD/518/shard-00003_5632_003247.npz', 'source_sha256': 'b6404cc5943994b4b3cdbe7fcc3240a0b76c9d5f99415b13c22d1f9ea9198443', 'footprint': 'POLYGON ((597715 6503555, 597715 6505795, 599955 6505795, 599955 6503555, 597715 6503555))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/012.npz', 'source_path': 'test_GRD/518/shard-00003_5632_003249.npz', 'source_sha256': 'f098b80d5d9a03c06f24daa46931ee6253bdaa51e3f79b9f8081cfc75f1ee443', 'footprint': 'POLYGON ((631315 6469955, 631315 6472195, 633555 6472195, 633555 6469955, 631315 6469955))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/013.npz', 'source_path': 'test_GRD/518/shard-00003_5632_003250.npz', 'source_sha256': '8e06a4cd1fc4805fbf1bda4bcde384f44c72fdebb37f06d33d7376df3b9b038b', 'footprint': 'POLYGON ((615635 6474435, 615635 6476675, 617875 6476675, 617875 6474435, 615635 6474435))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/014.npz', 'source_path': 'test_GRD/518/shard-00003_5632_003251.npz', 'source_sha256': 'a01966ddfcc40a2c7ef543b241fc8980f9bdfd78be4f6aa3a302d4a0fbb630df', 'footprint': 'POLYGON ((602195 6505795, 602195 6508035, 604435 6508035, 604435 6505795, 602195 6505795))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/015.npz', 'source_path': 'test_GRD/518/shard-00003_5632_003252.npz', 'source_sha256': '74d8b394cd9b4f7c5807bfcb4e7c2dda6fb5f25cbd0e9c087e3d9e5c4ec70cc9', 'footprint': 'POLYGON ((588755 6465475, 588755 6467715, 590995 6467715, 590995 6465475, 588755 6465475))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/016.npz', 'source_path': 'test_GRD/518/shard-00003_6144_003542.npz', 'source_sha256': '8faefaa2e5cf139142967e5b6be6ea52b6548844b9dd57ea346ecfba18178b22', 'footprint': 'POLYGON ((604435 6485635, 604435 6487875, 606675 6487875, 606675 6485635, 604435 6485635))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/017.npz', 'source_path': 'test_GRD/518/shard-00003_6144_003543.npz', 'source_sha256': '8c9cf5478a7316effc1481a9868478d7347e81dd4541a270d2be44a1a96e4ea1', 'footprint': 'POLYGON ((633555 6465475, 633555 6467715, 635795 6467715, 635795 6465475, 633555 6465475))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/018.npz', 'source_path': 'test_GRD/518/shard-00003_6144_003545.npz', 'source_sha256': '92a145c7168c2d64850d81a83a79d90027ef76778e219942f347aadb231b4b30', 'footprint': 'POLYGON ((597715 6481155, 597715 6483395, 599955 6483395, 599955 6481155, 597715 6481155))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/019.npz', 'source_path': 'test_GRD/518/shard-00003_6144_003546.npz', 'source_sha256': '0fe17584af992a3a0fcdf9ce7273fb47372ea6768b3acd32ff14b194038f6a0e', 'footprint': 'POLYGON ((586515 6476675, 586515 6478915, 588755 6478915, 588755 6476675, 586515 6476675))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/020.npz', 'source_path': 'test_GRD/518/shard-00003_6144_003547.npz', 'source_sha256': '1b0445ddc70481be955d22bf588625d5f1a833972b1ce22661b385a41370eec1', 'footprint': 'POLYGON ((597715 6467715, 597715 6469955, 599955 6469955, 599955 6467715, 597715 6467715))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/021.npz', 'source_path': 'train_GRD/518/shard-00000_2560_001476.npz', 'source_sha256': '895f9f864cc2efe493c677ad7079ec366ee8934f8c03ca8cc493f0af31c40b8d', 'footprint': 'POLYGON ((639835 6629425, 639835 6631665, 642075 6631665, 642075 6629425, 639835 6629425))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/022.npz', 'source_path': 'train_GRD/518/shard-00000_2560_001477.npz', 'source_sha256': 'c4b6f5597b55c35d7d2b1250ac17ff44532770a245d2c91359597be250372f6b', 'footprint': 'POLYGON ((633115 6618225, 633115 6620465, 635355 6620465, 635355 6618225, 633115 6618225))', 'date': '2021-07-14'}, {'archive_path': 'chips/518/023.npz', 'source_path': 'train_GRD/518/shard-00000_2560_001479.npz', 'source_sha256': '20974f0035fbef8f992991d8af605f4770c0bae042dd2cc149f5aaba09d2eed6', 'footprint': 'POLYGON ((644315 6636145, 644315 6638385, 646555 6638385, 646555 6636145, 644315 6636145))', 'date': '2021-07-14'}], '555': [{'archive_path': 'chips/555/000.npz', 'source_path': 'test_GRD/555/shard-00003_10240_005903.npz', 'source_sha256': 'a584600c2c37526eddadb000f37cf343a1052c8dc65f25c17e4b27ad9b2e3766', 'footprint': 'POLYGON ((-174665 5331315, -174665 5333555, -172425 5333555, -172425 5331315, -174665 5331315))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/001.npz', 'source_path': 'test_GRD/555/shard-00003_10240_005906.npz', 'source_sha256': '66e838625bdceefaa799571810bd3584d64c10767f74b90d4fa5766f62d0d4a4', 'footprint': 'POLYGON ((-188105 5252915, -188105 5255155, -185865 5255155, -185865 5252915, -188105 5252915))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/002.npz', 'source_path': 'test_GRD/555/shard-00003_6656_003837.npz', 'source_sha256': 'a78ff1a77fdda365bb26de02075ce79fbc68ae874dbd44000f7bb6e033007e0d', 'footprint': 'POLYGON ((-326985 5248435, -326985 5250675, -324745 5250675, -324745 5248435, -326985 5248435))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/003.npz', 'source_path': 'test_GRD/555/shard-00003_6656_003841.npz', 'source_sha256': '528ab2619169fc5a65e256b125d0eaa1b5c973a8a7a12133e0ee2f06c37a2efa', 'footprint': 'POLYGON ((-152265 5306675, -152265 5308915, -150025 5308915, -150025 5306675, -152265 5306675))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/004.npz', 'source_path': 'test_GRD/555/shard-00003_7168_004133.npz', 'source_sha256': '1e9d61dc98c4bed921f839c6f8cb1d495700c01a52ac44c8e698cf692f77a821', 'footprint': 'POLYGON ((-208265 5277555, -208265 5279795, -206025 5279795, -206025 5277555, -208265 5277555))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/005.npz', 'source_path': 'test_GRD/555/shard-00003_7168_004136.npz', 'source_sha256': '4b0ba87eeea86ce6b4f6289b7957e6d68b74688750e64f2579ef831d96865f3e', 'footprint': 'POLYGON ((-183625 5248435, -183625 5250675, -181385 5250675, -181385 5248435, -183625 5248435))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/006.npz', 'source_path': 'test_GRD/555/shard-00003_7680_004429.npz', 'source_sha256': 'dbc5a875c86526ae380be41588279a2e68d4709ab04d568d918f9ed5566622fc', 'footprint': 'POLYGON ((-158985 5299955, -158985 5302195, -156745 5302195, -156745 5299955, -158985 5299955))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/007.npz', 'source_path': 'test_GRD/555/shard-00003_7680_004432.npz', 'source_sha256': '4a74f01b0163582bc1568b12fccc7ce34b4e6de5be90581397c0ffd226465689', 'footprint': 'POLYGON ((-183625 5279795, -183625 5282035, -181385 5282035, -181385 5279795, -183625 5279795))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/008.npz', 'source_path': 'test_GRD/555/shard-00003_8192_004724.npz', 'source_sha256': 'bc093dda9f3261ce4ef84f5d753268f85d3d3f6e4fa22c7259536d6ed81f1a0c', 'footprint': 'POLYGON ((-152265 5154355, -152265 5156595, -150025 5156595, -150025 5154355, -152265 5154355))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/009.npz', 'source_path': 'test_GRD/555/shard-00003_8704_005018.npz', 'source_sha256': 'e1518c51668a715f0535f3cba45718f39031bb55ed4a3b300d8105e3a9913262', 'footprint': 'POLYGON ((-190345 5228275, -190345 5230515, -188105 5230515, -188105 5228275, -190345 5228275))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/010.npz', 'source_path': 'test_GRD/555/shard-00003_8704_005021.npz', 'source_sha256': '05f5bd7dce508b1864d59b5e5f467d62997dbd55b57b3bb0da46f0b360b4d102', 'footprint': 'POLYGON ((-212745 5201395, -212745 5203635, -210505 5203635, -210505 5201395, -212745 5201395))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/011.npz', 'source_path': 'test_GRD/555/shard-00003_9216_005313.npz', 'source_sha256': '629f6e5cb85e6cb1e781eba676674cfe778a678dae2a180ecc65e08b58d199d0', 'footprint': 'POLYGON ((-170185 5299955, -170185 5302195, -167945 5302195, -167945 5299955, -170185 5299955))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/012.npz', 'source_path': 'test_GRD/555/shard-00003_9216_005317.npz', 'source_sha256': '9ad6a7627af7561d63a304fbd12915d2259b8b39aff04365f5118caf2a4cd456', 'footprint': 'POLYGON ((-295625 5241715, -295625 5243955, -293385 5243955, -293385 5241715, -295625 5241715))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/013.npz', 'source_path': 'test_GRD/555/shard-00003_9728_005609.npz', 'source_sha256': '56f6a716c46486e4690ca37873c913e06a998db421d319a6c6cd4940c4a934c4', 'footprint': 'POLYGON ((-320265 5252915, -320265 5255155, -318025 5255155, -318025 5252915, -320265 5252915))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/014.npz', 'source_path': 'test_GRD/555/shard-00003_9728_005612.npz', 'source_sha256': '06586a0798e895b475f5f56d5330a6bdf642f359e0c61f5f6b23d2a76bec2cc8', 'footprint': 'POLYGON ((-286665 5228275, -286665 5230515, -284425 5230515, -284425 5228275, -286665 5228275))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/015.npz', 'source_path': 'test_GRD/555/shard-00004_0_000002.npz', 'source_sha256': '0389a0fe29b635b224a63c9894deeb555ec8efeab82a9cc6dbbdabc02f9e54b2', 'footprint': 'POLYGON ((-165705 5297715, -165705 5299955, -163465 5299955, -163465 5297715, -165705 5297715))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/016.npz', 'source_path': 'test_GRD/555/shard-00004_0_000005.npz', 'source_sha256': '0bbdb6943b570ff067ed87b380426c6f9a817d939cb8ed562fcc64ffa9eca240', 'footprint': 'POLYGON ((-163465 5313395, -163465 5315635, -161225 5315635, -161225 5313395, -163465 5313395))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/017.npz', 'source_path': 'test_GRD/555/shard-00004_1024_000593.npz', 'source_sha256': '9e3cb45fa25ae2d84477b2b0273ae9fa692ebab827590a1877e7b2ed80e6dcfe', 'footprint': 'POLYGON ((-188105 5183475, -188105 5185715, -185865 5185715, -185865 5183475, -188105 5183475))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/018.npz', 'source_path': 'test_GRD/555/shard-00004_512_000296.npz', 'source_sha256': '80a8a57495fe104dd6f69bcebc2497e813edc6a83bc9673e7ee07d1ffa86bb91', 'footprint': 'POLYGON ((-210505 5241715, -210505 5243955, -208265 5243955, -208265 5241715, -210505 5241715))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/019.npz', 'source_path': 'test_GRD/555/shard-00004_512_000299.npz', 'source_sha256': 'b66e3a772eb17745cca310affff1d176b25d3c5fedf533c70e681d3759c748b0', 'footprint': 'POLYGON ((-199305 5208115, -199305 5210355, -197065 5210355, -197065 5208115, -199305 5208115))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/020.npz', 'source_path': 'train_GRD/555/shard-00000_3584_002066.npz', 'source_sha256': '9fdcedef0874926cb531814e841e83d95b534fec729db811cb3631d50a233a9d', 'footprint': 'POLYGON ((-199305 5239475, -199305 5241715, -197065 5241715, -197065 5239475, -199305 5239475))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/021.npz', 'source_path': 'train_GRD/555/shard-00000_3584_002070.npz', 'source_sha256': '2b0c1786dbea21ee918c23c28bc6403b58169b103e84a9e721f5741d390dcccc', 'footprint': 'POLYGON ((-326985 5261875, -326985 5264115, -324745 5264115, -324745 5261875, -326985 5261875))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/022.npz', 'source_path': 'train_GRD/555/shard-00000_4096_002362.npz', 'source_sha256': '8fc06a2c990b1c8697930b4e25d76814d59dd2e2db4f94db9ecb8452cd02983a', 'footprint': 'POLYGON ((-228425 5264115, -228425 5266355, -226185 5266355, -226185 5264115, -228425 5264115))', 'date': '2021-12-10'}, {'archive_path': 'chips/555/023.npz', 'source_path': 'train_GRD/555/shard-00000_4096_002366.npz', 'source_sha256': 'f65cbf8dbf7351db5e769ff7f47523f87f834225add5057daa52d5f16caba652', 'footprint': 'POLYGON ((-183625 5176755, -183625 5178995, -181385 5178995, -181385 5176755, -183625 5176755))', 'date': '2021-12-10'}], '567': [{'archive_path': 'chips/567/000.npz', 'source_path': 'test_GRD/567/shard-00004_1536_000886.npz', 'source_sha256': '0c8df47ac1a59b958630221a28b0d0f7c29d4e0c600a57027c242733390f5f30', 'footprint': 'POLYGON ((17026015 -3462505, 17026015 -3460265, 17028255 -3460265, 17028255 -3462505, 17026015 -3462505))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/001.npz', 'source_path': 'test_GRD/567/shard-00004_1536_000887.npz', 'source_sha256': '7d02adf8345d2409088b370c7cc2f73409ebf9df7446425d22eae503e257c7af', 'footprint': 'POLYGON ((17043935 -3435625, 17043935 -3433385, 17046175 -3433385, 17046175 -3435625, 17043935 -3435625))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/002.npz', 'source_path': 'test_GRD/567/shard-00004_1536_000888.npz', 'source_sha256': '2578f0e6804ff200246856e970a50faadbc3937c944d5955adf8ba4683f84b3b', 'footprint': 'POLYGON ((17026015 -3466985, 17026015 -3464745, 17028255 -3464745, 17028255 -3466985, 17026015 -3466985))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/003.npz', 'source_path': 'test_GRD/567/shard-00004_1536_000889.npz', 'source_sha256': '9cca71c22405d69e9e31e4d3eb9d3deb22119b2d3e34ef02594d0559394a08a2', 'footprint': 'POLYGON ((17023775 -3458025, 17023775 -3455785, 17026015 -3455785, 17026015 -3458025, 17023775 -3458025))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/004.npz', 'source_path': 'test_GRD/567/shard-00004_1536_000890.npz', 'source_sha256': '3d4f5e9869270be33850405a3d172a116ade26daa604714a4e4eb2109de3facd', 'footprint': 'POLYGON ((17028255 -3458025, 17028255 -3455785, 17030495 -3455785, 17030495 -3458025, 17028255 -3458025))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/005.npz', 'source_path': 'test_GRD/567/shard-00004_1536_000891.npz', 'source_sha256': '5b4b9990d39fa4f2dfbfe6c7fbe922c572af46f2844ab9165b3f07979c8f7ba7', 'footprint': 'POLYGON ((17046175 -3444585, 17046175 -3442345, 17048415 -3442345, 17048415 -3444585, 17046175 -3444585))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/006.npz', 'source_path': 'train_GRD/567/shard-00000_4608_002657.npz', 'source_sha256': '87d366472de8e4ee420a8c1f0980979644c5fdf4a4465b24d18d8396692c30fc', 'footprint': 'POLYGON ((17026015 -3460265, 17026015 -3458025, 17028255 -3458025, 17028255 -3460265, 17026015 -3460265))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/007.npz', 'source_path': 'train_GRD/567/shard-00000_4608_002658.npz', 'source_sha256': 'fd52498f8e2688ebb5c93f543d73d39c0f3a8e60f7424a09daf4cc208e50fe9d', 'footprint': 'POLYGON ((17021535 -3464745, 17021535 -3462505, 17023775 -3462505, 17023775 -3464745, 17021535 -3464745))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/008.npz', 'source_path': 'train_GRD/567/shard-00000_4608_002659.npz', 'source_sha256': '64cf7a3aa6f9e3fe5f53537ccf9e9b3fd9a3cc13d27571a45c4580b696fad170', 'footprint': 'POLYGON ((17019295 -3460265, 17019295 -3458025, 17021535 -3458025, 17021535 -3460265, 17019295 -3460265))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/009.npz', 'source_path': 'train_GRD/567/shard-00000_4608_002660.npz', 'source_sha256': 'd56793f34f894ae0e8f2f68bc053339b20958b960516707d1eee6ec048e22b7c', 'footprint': 'POLYGON ((17032735 -3460265, 17032735 -3458025, 17034975 -3458025, 17034975 -3460265, 17032735 -3460265))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/010.npz', 'source_path': 'train_GRD/567/shard-00000_4608_002661.npz', 'source_sha256': '07f60e53729d74274907fd69dbb3b61282bb56410b8236bf6650f08221e013a5', 'footprint': 'POLYGON ((17034975 -3449065, 17034975 -3446825, 17037215 -3446825, 17037215 -3449065, 17034975 -3449065))', 'date': '2022-02-26'}, {'archive_path': 'chips/567/011.npz', 'source_path': 'train_GRD/567/shard-00000_4608_002662.npz', 'source_sha256': '48f8705a489438b31e365e44dc95e6f60ee9dd03b7d997a39b60c92fa44b1944', 'footprint': 'POLYGON ((17041695 -3444585, 17041695 -3442345, 17043935 -3442345, 17043935 -3444585, 17041695 -3444585))', 'date': '2022-02-26'}]}, 'support': {'1111009': [216241, 943364], '492': [68011, 756750], '497': [48317, 704433], '498': [10334, 511888], '502': [26784, 1086575], '518': [9416, 1073209], '555': [10737, 1177889], '567': [198782, 199801]}, 'cohort': 'kuro_siwo_development', 'steps': 200, 'bn_batches': 50, 'seeds': [0, 1, 2], 'calibration': {'mean': [-11.188689231872559, -17.89822769165039], 'std': [6.838869094848633, 6.575514793395996], 'threshold': 0.43}, 'adapter_config': {'lr': 0.001, 'teacher_lr': 0.0001, 'entropy_margin': 0.2772588722239781, 'diversity_margin': 0.05, 'fisher_weight': 2000.0, 'rho': 0.05, 'recovery_entropy': 0.2, 'ema_decay': 0.99, 'restore_probability': 0.01, 'anchor_confidence': 0.9, 'views': 32}, 'methods': ['tent_v2', 'eata_v2', 'sar_v2', 'cotta_v2'], 'fisher_records': [['Ghana_103272_S1Hand.tif', '1c46a973029c6d05ea931f7c82b1bce9f20282229cc44eb712b0fb84773fcab5'], ['Ghana_24858_S1Hand.tif', '9516e857143c4b2f47ce684dcdcae2471d1b5a2db149658deddce4b6544622e6'], ['Ghana_147015_S1Hand.tif', '0c0b1786cf1a9253a0410be894b7fe7682e51c2ba80d7bb0445e3ffdbd3b96a6'], ['Ghana_953791_S1Hand.tif', 'a89f3f732632efb34b1b5745bc6a6a182cd32bf83310da99f1f08070a860a521'], ['Ghana_154838_S1Hand.tif', '268a439ca5601acbb48029f41bc3eb382724a95d76b02b6b33c67c7393028847'], ['Ghana_134751_S1Hand.tif', '10ab55d06acb9cd737cdb67cbee5bd6179c8baae7f2f4827436df0998b5b496b'], ['Ghana_61925_S1Hand.tif', '8af21d3cc5c09af542430022dee40e30dfb77bfd104d73280c89f51d03b0e0df'], ['Ghana_156478_S1Hand.tif', '6faf9402fd5f94b32d9191bc9cb32ffe79277c815253ad290547c2c8165f5d49'], ['Ghana_144050_S1Hand.tif', '0dfbfce059a8daf5e77eabd8820912bb145e8748147bfc215421a5b32a2be138'], ['Ghana_49890_S1Hand.tif', 'f1c4a106e6c52be3b8c894ff03e0deda171944564c857bd25e074b63dc850902'], ['Ghana_97516_S1Hand.tif', 'eb4cde7af17c3a524b590cc173b8acb3fd0cf14136f747a3bc2dd7bf326767fd'], ['Ghana_168875_S1Hand.tif', '13aa61ee7a49a556fc53b514c909b49514a5ced3309ce14e5ad09707c51622d8'], ['Ghana_141910_S1Hand.tif', 'cc7251fdfa6910f76e11bb295c0a81c4865372f72e30bd73ea05dd6bddcd80b0'], ['Ghana_146222_S1Hand.tif', 'cd7be3babff5eb3ddf22e5666eb53cad42441583a9a3a658391df6bd04395367'], ['Ghana_11745_S1Hand.tif', '44e9e683f90b7b31eebf179ad431f0728285fe8e4ab6d03964422549f8364d01'], ['Ghana_161233_S1Hand.tif', 'aed12f222c03a7a0c4c2195a0c64142d6aa708b1ef5d711cce0bfa405a6d4e35'], ['Ghana_7496_S1Hand.tif', 'adbb184c54bc96f6eae27f080257aec94cafc1c10881b2b2100c1d709586ac30'], ['Ghana_128663_S1Hand.tif', 'ac8eed522f95c06403cd82699fd5de3792b827191b321fb4cecd56eac599dd27'], ['Ghana_264787_S1Hand.tif', '738540adc77ac9b61fd922acf0bfedcc6dce049e3e03a15927a49f1851385a5c'], ['Ghana_597288_S1Hand.tif', 'f9e4a0a2abb0e0b99a33996e1ab96eab98b97a86f68d97353dcef958fedb5c0d'], ['Ghana_8090_S1Hand.tif', '3c787dbaf4191295d135ed16472c7a26c9fc3dd74a22a68343e2221218b5ded7'], ['Ghana_187318_S1Hand.tif', '6de6e08127d187deeff5ed092ddb3cecb3f3b3bb28e09ed81390612b6f1808ec'], ['Ghana_362274_S1Hand.tif', '7466a38a0157eeadbdf7ad61c2133e8bc68eaf0d8d72c8170536362b82db4427'], ['Ghana_1089161_S1Hand.tif', '900e9292d7066069349970b46d07cc6e63ebc1c708db33ee3431abe44e56bffb'], ['Ghana_887131_S1Hand.tif', '3bc0409e1f5af5ea08202c1ce77dd12d89fc9150045d6244cfb8de8ef5af9170'], ['Ghana_247288_S1Hand.tif', 'd0c721df86f008c152b10ac1726142d36ce55789eb9c54236a65c8f17bb26ca3'], ['Ghana_194723_S1Hand.tif', 'd8f119dc80e4655d5f35dfbacdc56fc2a0f52eae6b5ef5cfe8f718edf61d4164'], ['Ghana_26376_S1Hand.tif', 'bf41fee1cd0f50d634c8cd797adade28e2e755e3b1ec6b990bcc601503e7c1d7'], ['Ghana_45911_S1Hand.tif', 'f8ffa315ac8a9cfef0a32ee1d4c4a601d5b4f1033b88329fbefd68c6b48a6364'], ['Ghana_83200_S1Hand.tif', 'd0e2d33df5338bffd7031723ee37ec51dff23433154b5fa1fd6fab1d445a707b'], ['Ghana_135389_S1Hand.tif', 'e662ed6c06adf8abc6598a12e4a74fec7765f6f22e6b619fba2c8288895c04f9'], ['India_285297_S1Hand.tif', 'd720e440668b59affe70047b8e3694d04917abe10309c0a342ecdb000f14319f'], ['India_1072277_S1Hand.tif', 'a77bd81e7735a427634f2a745937943d2bc6c9d3be272a14ce7e7dd5cc97dd23'], ['India_324254_S1Hand.tif', '2f8789d42a2cafa15ee49252004a9a2defec98ba895ad1949ef78028324efd1e'], ['India_177319_S1Hand.tif', '5afa85ff59ab4bd5db9e3eb96f6473724eae5883de2f7ff7dfb777a21a3fdb4b'], ['India_391908_S1Hand.tif', '0eb7787d56e12aa2ff643a1e7304f2b18ae68cf883c58cd0951511f74293403f'], ['India_166709_S1Hand.tif', '33603416eb7ca6b601a7d88e952a3fe2d91419b862a241dc495e8cd4f9264654'], ['India_534470_S1Hand.tif', 'c9f77bf8a8ee5d51bf2bafc6867180c193f0f2d6a2657fd6d8958b89a4d8f41f'], ['India_773682_S1Hand.tif', '53e1bfc6af232f5a1cdb3893b0b6b06c4e70ca9b6e141740e1d27a6dd5efded0'], ['India_956930_S1Hand.tif', '6d092ee7c30d0f7bc58396fba3b426303af495cf08a8269a1d53095843460359'], ['India_979278_S1Hand.tif', '2a6457391987f87dbb39037f1d3270f20bca2e39453050bd4a5256fc203415f8'], ['India_664410_S1Hand.tif', 'e60bddb7ed7f9c38f681193a183e49261d9792e3cdf37cb76491e7be2243dda9'], ['India_747970_S1Hand.tif', '516465bdaa35ceea8d46abe65f4198c63b3aad8360e174d79b1d0024d3b98092'], ['India_207862_S1Hand.tif', '22b353fe3c68edc2b4aafc8bb0a079de157377ac3d7867719427f6f2e77fdd44'], ['India_500266_S1Hand.tif', 'a278f76fe2f3fab425705bb17ebdead4fd58473a0d8eff6c49ff7b8977089b40'], ['India_179238_S1Hand.tif', '66f9fb02d4a6233269bd82ec9dbdcaa97c46e4f0a201f4030829a6bdd4a774c3'], ['India_287642_S1Hand.tif', '77e7343fbe818c3be93f3732d2f057ebdfc1aa202245a59ae30aaaf38594154a'], ['India_774689_S1Hand.tif', 'f0d5171ed0eea8297595db3489015b562d1e120c70806cf226994d4395d585c2'], ['India_383430_S1Hand.tif', 'c90e092e5995577cff25789d6dd3e568bd7a52e8e1cf565c294d4872cc9f260d'], ['India_373039_S1Hand.tif', '10088c37b464d500149e803f3ad743155e73b4eaa51942ced05643d61ab71a12'], ['India_698338_S1Hand.tif', 'd6381f7c72e560e4f44de164f9689bd88457e0f39adb89c0c0e21606581575de'], ['India_1017769_S1Hand.tif', '3db2f06ab052abea0dd47612a918c81e21bb2451a9573399abbc7fa4a3a320ec'], ['India_981708_S1Hand.tif', '241cdcceeb5984a47018232a75e5286cb0b4c64e04506330aaa40bb2d94deeb4'], ['India_91379_S1Hand.tif', 'bee1213abf087c670e479e9c1c9c029efb3d0cf714943d0bff04a88185ddc149'], ['India_59460_S1Hand.tif', '83456b355e9ec267de8543a677deb8c2f2b1a7241a7b910d77c473324aa16f53'], ['India_624341_S1Hand.tif', '0bd99dd05d6832e520f7d267eeecdb13fd13e6443a6a50f1ff97ea9092b71bf6'], ['India_566697_S1Hand.tif', '31d091773343b692cf7d72481c2bd7d27df520c42a26dd2c2c7fbd4ee35bbcbd'], ['India_804466_S1Hand.tif', '6ab387987072e405fb5fb18884340e6d78e235a9b0b5439866a0d055190e8e2a'], ['India_103447_S1Hand.tif', '5827b63630493152fe45660f33fe3d111bd5e8e9e9573cb18ac73704a4cc14a9'], ['India_136196_S1Hand.tif', '1b78a066ef0786aa470bd798006c1a5ff8d1117239ceb04600c042322e5197be'], ['India_842775_S1Hand.tif', 'faf120f0c8e4b3e4deac373c46c2e90d5402050d01ab513f75a765aed58ba6de'], ['India_25540_S1Hand.tif', '23c56172d1d9a32425e75f048397b4199f069d0fa720befc4b315535cecd9a37'], ['India_56450_S1Hand.tif', '22d6ebd641bf53dac257316be74c96afb548bbbe75adf764daf1827bdfed4832'], ['India_135434_S1Hand.tif', '6eddaf8da77935639fd066bc5c31a40201166434b60b29e6e9c8a9b2c8bb1cc5'], ['India_652725_S1Hand.tif', '4a6147de10d7454c959856bdc7deb2f203cc093030925b06b44a091e16c591be'], ['India_943439_S1Hand.tif', 'ab689f300cd381eb64372f41afc257d5b8bf718f91b80483c4f3cb074e1ac441'], ['India_73419_S1Hand.tif', '927b00f697d4ce8edf4cf1bdd86e59e86d3269c34255b947df8ce1029059f684'], ['India_591549_S1Hand.tif', '3674bfdcadea7af73f81153a637aedc76d13e0ddcc5e8010d5d981a590629444'], ['India_273873_S1Hand.tif', '77c63db8985f36f4f22db169d63ead884c72920f782e7eefac695863753d4367'], ['India_707886_S1Hand.tif', '034d001cf35b3284a5d2392d95af342d0d3029646fa829b6b2263ccf9f67a2e2'], ['India_265762_S1Hand.tif', '602309e9df326715a216e6115c3cb24010d6cf34d65fa974b6eaedf6ecb3c400'], ['Mekong_221789_S1Hand.tif', 'cd471fbd9b56deb10fed00f12f8fc70e86e405e98b2702adf684cc6288e7987b'], ['Mekong_52610_S1Hand.tif', 'd0eff70dd549f914a09f10c29f50184f8d5998ceef16a655bda5fa46d61dd91e'], ['Mekong_596495_S1Hand.tif', '9a65b8f124989a3944b9c3b436e02e01c7c67268b4330144e7c4c74b05082fde'], ['Mekong_1439641_S1Hand.tif', '8bb3895655b0a4895b8e9f4ef65efb2f623136036dcfb670574f20642225722b'], ['Mekong_1191208_S1Hand.tif', 'e73a8e62fa7fd0349fe881a36f6d5c944a57b6e6f9484ef6c7dc3c011c5dde04'], ['Mekong_774566_S1Hand.tif', '1f682a591666578a05eed752248e4d135638d8df3576701871ae07a93610faed'], ['Mekong_213094_S1Hand.tif', 'b808fbb37b5e054017fa399cb6508bcd8b1523f6ea46fda3260a69d9ad9d8d37'], ['Mekong_119477_S1Hand.tif', 'ecd01674f580dc4b5c5ad5ab05aed2b45606982f5ea5bd67f6043d7ac5625f3d'], ['Mekong_269835_S1Hand.tif', '6eed0d7ff2be9059b741b7d4321bd5f5c1603b297e31b101bac612bb97682e69'], ['Mekong_846007_S1Hand.tif', 'e6d06e2491d78800eb0993f8cc29e86705ced25eb03c4a97b8ef325e852128ab'], ['Mekong_1111068_S1Hand.tif', '941757942b80aa513548ebbaf1ea5ba2ade11faafdedb9eecb8ea9ac3a9bd50c'], ['Mekong_1282475_S1Hand.tif', 'a5b42c28353891e88796545aee2392e506a9b5a59c11756c22c009f03f97164c'], ['Mekong_16233_S1Hand.tif', 'f57b1198ece71528f677764275eecbc9e2bc1267b64905e08a326c0b600457c7'], ['Mekong_342411_S1Hand.tif', '12957d32721a92c7b570a669de9193e4083ecdb93430bdb573830ebdd9ab86f6'], ['Mekong_1395593_S1Hand.tif', '7e1799fed340db5d533f9d4e383bc57f71f181bcea7e85e8c9b5d5081e3cef16'], ['Mekong_922373_S1Hand.tif', '5f1d95207eded9ad5f860ec8bce509fda825a56cc941cd371640525bddf2f4ed'], ['Mekong_1396181_S1Hand.tif', 'c773065e29000e3d76d1f1c3909480e73d1aa23d856c3541b593f7ddca759538'], ['Mekong_1248200_S1Hand.tif', '3ec218c9cdfda7e8e6b6b5deff651f4c248105e131779886a559de58c07de785'], ['Nigeria_529525_S1Hand.tif', '22e11a7b67eccc9660c42c80cfa894183bea6117ab87b69e0bc93af95a462f8a'], ['Nigeria_143329_S1Hand.tif', '5c5c2401e6c0cb4aa964c77863533c3348204a0c050b48ca544c5326c06a0221'], ['Nigeria_439488_S1Hand.tif', '29a76cfbc4cb6e21e80c652d579aa5ce67612653f6485de1256657c2ea184f90'], ['Nigeria_707067_S1Hand.tif', '4c6cbdebd9dbb47dbd38eba116c11d16ebc0f77c6aca8175acf91f62c1cbdeee'], ['Nigeria_81933_S1Hand.tif', '7684c67d11d84c768ecbc104a85f99f949a6dfdf3ec3658352fa4715ef335ecb'], ['Nigeria_35845_S1Hand.tif', 'e6393a8c3a32e0fa0dc66c89be3fce3fd054b4af905ee8574a30225a805dc9fb'], ['Nigeria_598959_S1Hand.tif', '39a419e2dd295104346f44220c6d0f70adf32b9501af9a781364cdebb89ee8ff'], ['Nigeria_952958_S1Hand.tif', '9a59b1dfed76cb9931af3d9e8aa1361299fd54b58f52c6c3f06055e7c1f660e7'], ['Nigeria_78061_S1Hand.tif', 'f1fdde9f45625c8eacfbae4d75ed0413223b89ea548fe77b7bb0b1eca014dc0c'], ['Nigeria_600295_S1Hand.tif', 'e75d4ab8ef74c5724d1df0c15084e27343dc128b2e0577f197c81f7921ecbdc7'], ['Pakistan_909806_S1Hand.tif', '073778a5bc568a5bc7a1ce4e2cee8003bf53eae3082d9d1368a348c6d23b187a'], ['Pakistan_132143_S1Hand.tif', '34afe48b1e6bc526c0a44be9170434205af161b44a4a30d58897f0bdffc9d201'], ['Pakistan_712873_S1Hand.tif', '5076271e52c8d21c7d2d4995da0a51f1a96e36210aa76f7fe81ce727009d3ad4'], ['Pakistan_35915_S1Hand.tif', 'cddd6c5fc9b83db5dfaa044dd276f7670a7c4b0e96c2483c8266aa46f50de5a3'], ['Pakistan_246510_S1Hand.tif', '4bee6a02b489f6152b159bb5442620c3fa74e92b3d2b256d7585ffb8827205c9'], ['Pakistan_667363_S1Hand.tif', '81899146de5ca067421189f54252b457dd3478085956a8a2ba3f0297952b0909'], ['Pakistan_366265_S1Hand.tif', '0d26da2e84017bdd42feb27e2367506fd92d28233d59841302f0a8d9ae4d0218'], ['Pakistan_548910_S1Hand.tif', '7664eb8a1694d10c430d7b4111b21e4c9f6cfd95062f70d24800e4060ee49c0a'], ['Pakistan_740461_S1Hand.tif', 'bafffdaf4a1e08f0741e18d3b7d47e7a95378a93f1169ae6d7ca985597378d49'], ['Pakistan_211386_S1Hand.tif', 'a0ca911ebb29e32b83d82651ab147390f68cf4f79a3d8901d127c25109fd63a8'], ['Pakistan_401863_S1Hand.tif', '23ea0c8877375c79423968e95a50589530989b0aff32853872cbde39e87bd16d'], ['Pakistan_246718_S1Hand.tif', '2a51f1002309826e90aa96d51dd8a570b1617677cfe04b4e549fd877f942624f'], ['Pakistan_474121_S1Hand.tif', 'b704e92895184961dcf51122a2c5db8b479c102a448a1b0709fb5bc0b20226c0'], ['Pakistan_65724_S1Hand.tif', '20695ac852f1a5d0244382754f3223917130652b96f0a895b12695216ea26d75'], ['Pakistan_1036366_S1Hand.tif', '041bad2aa8ce0de3c4b1ea0be1231a1c5fbc3a13231ed5cb74897874f8a97ac6'], ['Pakistan_760290_S1Hand.tif', '4f81fd7470d45f95452f039c12815b22ab2bf192628c8b1680c989df0fba43a0'], ['Paraguay_721886_S1Hand.tif', '06c7d2a536f64bf5392d0fcf1fecfc2d9d13f3f9c618d60d2f14a69dd3857c34'], ['Paraguay_62897_S1Hand.tif', 'dd42145c50b35eeb450feaf750c8ae54e53a2e4ca021783098aa306c59d404ba'], ['Paraguay_36015_S1Hand.tif', '4153fed5e46cb481a26285f7b96ac71c923ed6ce3fe54dd9f9f6013c10920395'], ['Paraguay_12870_S1Hand.tif', 'a4b4640dd54162c22fc57a438c7a569139d4a803cb9bddd4f22815c2d0a59f8a'], ['Paraguay_126224_S1Hand.tif', 'b21013344f5ffa677c7d92fe5c316e646d36be80a09aab3e7fa6198a641273da'], ['Paraguay_215904_S1Hand.tif', 'b8878803d0f4fd7900adbbda0b7b2af97edb66cfead1a3327227f223f0019ade'], ['Paraguay_54421_S1Hand.tif', 'dc464c92c0b961ca5157ff4c9a6250cf1aa134747588b20144dda53be39e8936'], ['Paraguay_247656_S1Hand.tif', '4e1db6dd4e0ada240e3f2331942d4cd6e42d8ee8bd78bb1f62cbbd2aa0bea4a3'], ['Paraguay_179624_S1Hand.tif', '8a953489fa3a19ce3bc0744e2b8259923c350a8dbd720b46dc80f9b35d44c532'], ['Paraguay_1029042_S1Hand.tif', 'df0cb030e5a674075d675022da8e4e1faa147e51117222dfa7cfa5af4f56dc8b'], ['Paraguay_246154_S1Hand.tif', 'a2c8c4b34011ce028b404467e962a57ff01d6715f826e9112ef83ea1250e26d6'], ['Paraguay_892933_S1Hand.tif', '943b7b803fab9678d701b3899bf3b4cd283a3828118fe6abf4825c133b84d61f'], ['Paraguay_11869_S1Hand.tif', '6fef3ab156f3a6b4834847490cc937f9818ae3eedf9a5c8db5c9d8453b82073a'], ['Paraguay_921838_S1Hand.tif', '4a2909e7480933312dd8c0fee566d8217ac7a1321032b68687624165b1858608'], ['Paraguay_24341_S1Hand.tif', '2fc5cbabe5d22dd02d48b9234acf1a0157bd6cac04858768f507bbbff4e4fdce'], ['Paraguay_605682_S1Hand.tif', '59c611d66f8c4dd2f53b9bdd00286e34156e6a772d9ace43bb4c6c2cc7f5f3d5'], ['Paraguay_997480_S1Hand.tif', '9ef6277dbc7a5a283e4eef4b590c2f9a4c223701d470444a730d0200f85b99a3'], ['Paraguay_148318_S1Hand.tif', '5bc028b1e66282c79c5e7ebead1e3dbd1122cd5374f9284847a2908e2db67836'], ['Paraguay_191503_S1Hand.tif', '7fceff1e8844fb875ea2d5341a31aed5384d6bcfa8491b1752bca5bb226e20eb'], ['Paraguay_1076204_S1Hand.tif', 'd76479421fc80f8028e5962baade54b706533070fdb082d634321bd9b3bd2831'], ['Paraguay_198534_S1Hand.tif', '8746c884ddbd8246bf163caddb6796240906d3eb19d73314ca2e052bf84a7bcb'], ['Paraguay_470303_S1Hand.tif', 'ea4decd7db7243e29da0d0180af071c1bea7d1716b66c3eb233f0dd153e055fe'], ['Paraguay_822142_S1Hand.tif', '24bc0d2d0e01598a2dd74c8a48588054a0eac6332d7a6adc010ec88b354062ca'], ['Paraguay_795075_S1Hand.tif', '87857d6e55f883e6413ac03a1e69055119bc5387e01e8f4826c4cbfe5dc34eb1'], ['Paraguay_339807_S1Hand.tif', '10a11981306fd38db72bd4049a90ca09c1f02a32965b40e70acbb07007381c93'], ['Paraguay_1056717_S1Hand.tif', '68b6857aad121d93a4c191596da13fcb7401d9246db9283fc706c0115077654a'], ['Paraguay_403081_S1Hand.tif', '9a997c7d05c55a75e1be006b665b7eee523ae74495eee971eb5b8e3bcf507c50'], ['Paraguay_149787_S1Hand.tif', '94741726373d09dca59cadd5f39a30ca60d9f6832726aa64f0d31071564975bc'], ['Paraguay_36146_S1Hand.tif', '877a767fb0265eb72342d4faf55957628ac85d1e1e27598fcbba4b9bb53741ce'], ['Paraguay_792268_S1Hand.tif', '0973990e56c1284bc274e4b799ea87f167ac0484ac4e6777ac716373e92d56c4'], ['Paraguay_482517_S1Hand.tif', 'f6b8e552e0cf4b18e0b93542ef7e925a246f48d84dd3383ec116398400172afc'], ['Paraguay_212687_S1Hand.tif', '906126ede554df1c1834f0c166b6eb0b5233b1df731be1ddb3466ed6a07e8a6c'], ['Paraguay_791364_S1Hand.tif', 'd9a2f5861a2ab13ce46103dd9e1dcc430814efbfc3b87071e0e76053047005d9'], ['Paraguay_224845_S1Hand.tif', '46183e919fdf59081ef9c447f01db54ce0c55904caf1fbb323bdacfbe36980e5'], ['Paraguay_149830_S1Hand.tif', 'a4e986c14d708383eeffe32528c9357166562c5665fa80fed322eccff1ebd8aa'], ['Paraguay_48673_S1Hand.tif', '6ec61af8c698118b9523f8302305455072d6b5a690bba3bdb26aa31827a1c5df'], ['Paraguay_44682_S1Hand.tif', 'df90e3fe7f887aad65ce44aec79510a8f740fc12de7b225e2755483d4a918eef'], ['Paraguay_989230_S1Hand.tif', 'ccc53803cf783de24779543c4d6294e4465728809302dc4c5a9c02468cf2b865'], ['Paraguay_225187_S1Hand.tif', 'bc812bd694d05db9ae0def3f6d06dc728ed1d3190e61c5abc3a240d5abc8cda8'], ['Somalia_989553_S1Hand.tif', 'd4fd7fb0d8f4206561ec4bfabb55e552dd4d39a516fcbf822f7827a6e99b8e1f'], ['Somalia_93023_S1Hand.tif', '6641de4f98e70d97e772a1c28b3ace62aa19d8f645746fd54013134feb4dc8f0'], ['Somalia_371421_S1Hand.tif', 'e0b2817226bd77bc521bd8cbf65db85c0dba5632793b5466e1481c1c92389bff'], ['Somalia_230192_S1Hand.tif', '979fe51cf64caa09a6a80f484873b7456e6d2a7e60a856b801893563f5fd18ea'], ['Somalia_886726_S1Hand.tif', 'e5c17fc4337c97598202b549c7f09994358f682c2eae84cbd73fbf67ccadae90'], ['Somalia_992457_S1Hand.tif', '2a3844dc63d5bd1b0b30435f1710484392131d530d82c05a4cdb954a4a0f0533'], ['Somalia_7931_S1Hand.tif', '82fb4bfb535d0e4dd66e44383f4f24bf9c2af7602ad82069a2dc8b8af3e21130'], ['Somalia_195014_S1Hand.tif', 'dfa1c92ac691343383718726b5bea4e24c5b59720c75698e5664b9aefda1097e'], ['Somalia_32375_S1Hand.tif', '5e44aba5c1779146c62c01733f2ba80a378e6c70098fa3e1db10b79ce83cbb13'], ['Somalia_1087508_S1Hand.tif', 'd7bd14c7c0f9a4e5cad68c1a98ef9ad7f42657ff662cc8d7b960d1e85311dc6f'], ['Somalia_295782_S1Hand.tif', 'f06a383dfd176c2dc777ae1e6523716a54d4bba2d20a6b90a42bf8f63af652e4'], ['Somalia_970508_S1Hand.tif', '18e5754bace1cbeeae6a52878a53fd3291318260c17c6e46dc2fa8e907a31d1a'], ['Somalia_626316_S1Hand.tif', '16a211c774ebbf373b77eef7300ba9659cfb1ea948507fea5ab3014e5dca919a'], ['Somalia_1068756_S1Hand.tif', '6592019ff02ec53fbd4a99f07211b75c64eab022596a0c74499d12fff6526b1d'], ['Somalia_205466_S1Hand.tif', 'd1b3cf439a76b4c489953c5283118fe035ee250b0aa9303206fd62296cf398d6'], ['Spain_5923267_S1Hand.tif', '99c9ebecbff3b3e83f4bf093bbc86b7e5c9a8af3d7309f4710b7c44591306d42'], ['Spain_7786924_S1Hand.tif', 'b6a54849be1706c18947d232dff82dca0c62b0c42e78fa7630576c7c19a26cc1'], ['Spain_7856615_S1Hand.tif', '5c1315b5e96224e74c32f8a6301ee4ad634bdd854dcf50241a2888ac8a88f71c'], ['Spain_4915752_S1Hand.tif', 'cf322631076f9400f23b0559e0eaca362d2d52c6a4e8b7ee0cc3d74fbbba9600'], ['Spain_2472849_S1Hand.tif', '438126d5a167f0c51f7667608ffbbfffba55cbb6cea1e94643f4f2529e6d9df2'], ['Spain_8104659_S1Hand.tif', '684478fd76187222acef33e6f2da0912123065a44c283a6a6af7c97e52c88e6f'], ['Spain_5816638_S1Hand.tif', 'a766106b582cb789a6292635b466b7b699e89f67b403f9b941c0c58a7d66bbe4'], ['Spain_2523247_S1Hand.tif', '331953773f3f13aff4098c9a38c64c0f67edca89ec5c04e41d4fa4f53ae1f35b'], ['Spain_6199994_S1Hand.tif', '2cb90afec094f14676543a7b4301c7f2b3810cb29435e80413c7935f4ff0ef75'], ['Spain_8154154_S1Hand.tif', '0037b1d8be4d5e6c6f24174f15e550f959ac32dab03820b4595a964e57ff0e7b'], ['Spain_1167260_S1Hand.tif', 'e838194f1f60dca63e111ce7df7f2705a6f76779fe4bc5b6181dc224e80d1f01'], ['Spain_2938657_S1Hand.tif', 'b7569420be95719a7695f826df687d4318427af405f05993178775c68c6619f1'], ['Spain_5678382_S1Hand.tif', 'e832d73f0b27c498c6d8aa7f9302b4aca44d1321a21127a8683b8f23e3af87b1'], ['Spain_716716_S1Hand.tif', '312e11c8ffb3427e30e91190987f7c4cef32707bda241ae409134e8b5b9c2fc7'], ['Spain_3285448_S1Hand.tif', '212cf3b065313dd0c871128aab6715066be7b2b1507c5878800f5aaba61d2238'], ['Spain_8199661_S1Hand.tif', 'e338c0462755272e8eb5b172c435f903bf0772e20de7a48cd78e13ea3a8d1b6d'], ['Spain_337094_S1Hand.tif', '5a53d5a51a868733f15fcbda93fa9f1b27d0a4b7d71f8dd6cef972170dd42e47'], ['Spain_2594119_S1Hand.tif', '73b5c385f0ee42f28b3670809992ff9dc9735d12abe45120b8fbdc1dbfb9e62a'], ['Sri-Lanka_152185_S1Hand.tif', '23b1c75ca84938d5f56623da6dcb89186c2bc3fb0511915caf3237aed3d4b903'], ['Sri-Lanka_55568_S1Hand.tif', 'f56db81644bd89241bc2187aa8eac867ab0b2c6fc58f78d62c75557cd0f9d435'], ['Sri-Lanka_92824_S1Hand.tif', '2d4a0413573de528f1ac13159de8054e433ba41acaa9a12f4daa3a3376675ede'], ['Sri-Lanka_847275_S1Hand.tif', '0f20e5d8895512d59da7228a913fdb7b631db249d695f412c13a16ea50194c1a'], ['Sri-Lanka_845821_S1Hand.tif', 'f7b9475782d3f2d8e55b8ac3543d42293c7e51580237781ba8ee9f8799c23bb7'], ['Sri-Lanka_14484_S1Hand.tif', '08eb5ba71b92a4257f983abdba9d9dee332a7ac1c500331419f45df1c11d4e3b'], ['Sri-Lanka_1038087_S1Hand.tif', '67670fcc0f7d19f7f62846dbdebc5bf0ec070324e317c2d93a2635237864f16a'], ['Sri-Lanka_178753_S1Hand.tif', 'a31b6fdb473705829425bb3da871ab8400988934944c981ea0be0a3285bf17d3'], ['Sri-Lanka_163406_S1Hand.tif', 'c3cfc0a022160a1b405ea22ac4caf0967d5a12e310cb69e5705311a8fa4726e3'], ['Sri-Lanka_233609_S1Hand.tif', 'd37d3b0e556e3f87ac535b9187cfffc39b12d2f9a91ca09a45477dfb66209b98'], ['Sri-Lanka_135713_S1Hand.tif', 'f296d3e4cca319c71e02b76c4f63c8f4b14f7e5b2514e50ebec2aed853cc5c4e'], ['Sri-Lanka_748447_S1Hand.tif', '8b2e190ea77c5397431fc61d40300597de7c9eaa2a172df29d007fcae482bf47'], ['Sri-Lanka_579082_S1Hand.tif', 'd72ae9c300826740d9cbef1a35eb02cd018e6ab1102cc0f8d509fdefb4687afc'], ['Sri-Lanka_916628_S1Hand.tif', '6de3bfa843b009deb47a8ec2c67b13967c894d6fb10657ecfa0a2757425709a0'], ['Sri-Lanka_883641_S1Hand.tif', '214cab229d660c964078b853455da4ee04f4028e5393fe543015110c0c2a4337'], ['Sri-Lanka_52223_S1Hand.tif', '2211ec83f984875db15335755e7946d34ad3f214ec7424ec1e5fdfea411e3416'], ['Sri-Lanka_400518_S1Hand.tif', '715773676c26b5526a27c60404f4ee68b8da0ba33e9d17ad9a6f902f404391c6'], ['Sri-Lanka_523539_S1Hand.tif', '46fb37d615737ec564c615b131b670c4e9229a4c8c551097d59733ae03abb4f5'], ['Sri-Lanka_49764_S1Hand.tif', '9360cbdcad596c66f814a5aa14a76a9390df52048fe61aec97df3bfb46da467a'], ['Sri-Lanka_653336_S1Hand.tif', 'd47746ab1b6414e36d73580eab69162cf1b96f1ab92fea61e7cba5be94e735c9'], ['Sri-Lanka_956740_S1Hand.tif', 'ac74cea00deba88474e04384e27d9a1bbe4082343e801bccb64f45557dbde097'], ['Sri-Lanka_249079_S1Hand.tif', '90173590ac020ccebfde43685c564358d25d5cba9927336fea32f9f02a759c1f'], ['Sri-Lanka_120804_S1Hand.tif', 'd8709db16979c4204636298bd58caa3061b629e3acacc514dbeb59f0d345b1f2'], ['Sri-Lanka_551926_S1Hand.tif', 'f2d391c59a8a2d2cdec92317358422c1352bdcabc8039438c2855f0fca7a6c45'], ['USA_994009_S1Hand.tif', 'cab5273c6d8c0f88374a0c4812a232679a70d0b1e0801d50734259848ba0eccc'], ['USA_66026_S1Hand.tif', 'eebadc318d87bc01d74cff9b88167c8245d8311250556d9b4045c82015ac81f0'], ['USA_11422_S1Hand.tif', 'e51aee8cf102f3b0c3267c7ba41b0e8aca6b2269d5d116cca332d4daa41fa4f9'], ['USA_955053_S1Hand.tif', '3e68df73e8d65912b0a3f2d01c405b0c39c652fb5055cea404d1b677e8ab76d8'], ['USA_114964_S1Hand.tif', '0170f32d1dfa5c9d2e404372c5bf01edab052db6235542f625d62e74853ca157'], ['USA_693819_S1Hand.tif', 'adfef48baa75b9b8741d01901857361fca555366545ce6d825c039974715d66a'], ['USA_86502_S1Hand.tif', 'b21b9f5b4b12c67060f4fe7a26e0f6b5ee312966a03b870aacc20378d4637ea3'], ['USA_438959_S1Hand.tif', '0ea4e05f1938305294c1e4891d712bbdd44446e1d704b6ec9d32503d90589b0a'], ['USA_181263_S1Hand.tif', 'c75aaea84b0658e1e89a765a052f12ef34af66aa9d5c437f05f046165926b7a5'], ['USA_605492_S1Hand.tif', '8b46f272d39ea48a0c4ed349e61e12b29077be9b257a174de30f24bfc01acf6e'], ['USA_115033_S1Hand.tif', '6371abb66a90f977f80ca7b2d9ad6bc0cdd1857a8d0ed5005f6ac76c261d59ad'], ['USA_375183_S1Hand.tif', '49e9417945df4df0bab62597643cac1e686812e0e22fd8307dafb640c152f808'], ['USA_347609_S1Hand.tif', 'a6c6413ad36a58a31e66bbd6daa347c92e15ca254622567528d187ef420f2ebb'], ['USA_908474_S1Hand.tif', '16721fa86fda8bcc4dac032f2226de689ce658069cd42895dd30793ce2094fbf'], ['USA_211406_S1Hand.tif', '48c2ff5364efbbc3b7c10d01b7c59aef12fca28448fb77a4aba4045afeb860ce'], ['USA_831672_S1Hand.tif', '7796eff307e488ca7c820cfc850290e206793b541ba9471fb8923c92b73ae09d'], ['USA_664261_S1Hand.tif', '1de0c18ccc8ad2d489a42de27692ef99ab45d186238ee492f2c8f68cc2d6e57b'], ['USA_770353_S1Hand.tif', 'ca66089030d2ad59dfb71185f2198220f69594b219857cdbf282dd810d6c4989'], ['USA_217598_S1Hand.tif', 'd22a985119caad30f1ac18622e81d653e1b0ae65149f06e6737e594942e0eba6'], ['USA_638521_S1Hand.tif', '200451938eac9dd529ea32f113b3b8abd45d6a242a69f704c9ac9f3196b405fd'], ['USA_387945_S1Hand.tif', 'd0d397711ca030ed0f8eb509e1a442f546095d2e5dfc2176a48c5351b0b55100'], ['USA_224165_S1Hand.tif', '2d430ee862fb2cb7cdd0f6ddd4778c7cdf9feced59517fb614b20384adf2e27b'], ['USA_231124_S1Hand.tif', '16aa90d3723a6d0e8d8f1665da730c1d7721138850697b23a2c378e6acf71ea1'], ['USA_170264_S1Hand.tif', 'f7ca7d56b0f55b946fb7a73bc7d8134f7f99f994760c9b94af3e099ea9b57dda'], ['USA_58086_S1Hand.tif', 'f9fbfc6b5dec7693e1fa5c91aeb46b4eaa9ba31221741a46488c9bfecae5b9d4'], ['USA_1010394_S1Hand.tif', 'ea5b32388a30a837a0443ee2eae249370bcff2bb9127efd52a833a3d8216505f'], ['USA_198411_S1Hand.tif', '2f5e04cd476e8f0ed2751d1a760ace8129f3cedaacbbbb2befd695956c4db1d4'], ['USA_486103_S1Hand.tif', '9c9d89873ef1256754fd9f3e199675e7e496d2f2cba4c3a7ac145f4d9ee5279a'], ['USA_260929_S1Hand.tif', '6b25dd463d63835ae14ff08cc145655b5e296a1206d2f4c6fef11ec0882fe482'], ['USA_179917_S1Hand.tif', '301e0a420014596c731fc66250b0b5a8a32048b1feb1222ad28e9b4f9b5f173f'], ['USA_84195_S1Hand.tif', '8f9c81afd00c6f45e8a5845a0be025fe46a72ea4562a9ddbc15af0a2fcdea5c4'], ['USA_604222_S1Hand.tif', '97c6afe52fc662d277d8be4838b820a48a0dc8c2bd4703159beafed5a0839a5b'], ['USA_354981_S1Hand.tif', 'd9380c4999fbbcfcae9a3d313ee30390cb4b870dcc5429c5f40ce46c509c153f'], ['USA_232060_S1Hand.tif', 'f6be0b36a32afd681eb1a76136356f74beaf9c850c099224b440d60b6bc73841'], ['USA_655230_S1Hand.tif', '8eeddb9a627f678a340eda2f90c76dfd98d773d16ad11688cb1098dabf89a83e'], ['USA_652955_S1Hand.tif', 'ae16776354106c0544212dc810a85626c0b1fa988043e7ba01bb044cf9e4f5cb'], ['USA_1068362_S1Hand.tif', 'f906e4d81f982f956163ca1ab0420cd5413e05abc862f3c7916f7b2b601bec7e'], ['USA_806273_S1Hand.tif', 'e178e1cfcc7c6ba7fb87ec11161f04b78facf07441aa1c8902f0e9e2f3a422f9'], ['USA_788696_S1Hand.tif', 'a4351b3598abdbcf73383e2df4064a80e14445c2205cebee6e7abd56d2a96530'], ['USA_348639_S1Hand.tif', '4805178b0d5f241ecb1b8f60c2e37827b9ef7e663444518dcddf6bfd4d48d429'], ['USA_181503_S1Hand.tif', 'c6922a142dcf5d6c0f33960e0b204092d43eb1617ea7c28f2bba9f5639da9e12']], 'fisher_split_sha256': '57be4dc440bf8a526effa77e06d4b8cb7a8484589c0bffa201d8e0f49e994beb', 'fisher_seed': 1729, 'fisher_batches': 20, 'fisher_crop_size': 256, 'fisher_crop_batch': 8, 'adaptation_crop_size': 224, 'adaptation_crop_batch': 8, 'impactmesh_archive_sha256': 'f42dea09a71f77d40ef108ca4d4dd960f43871c6222a49e969a390c3a294209c', 'impactmesh_protocol_sha256': 'a55fd6fd1a82be756f3b22d28777f4d5f6666a94a8c054235b9dcb3b805de64f', 'impactmesh_files': {'checkpoints/resnet50/seed0.pt': 'f40b89ae719cb62e8eea9be31cf1804a7aad6a56c40fae8146547f5ae3e5e1ef', 'checkpoints/resnet50/seed1.pt': '33bcca905c2d8823f05890b7adc3658f2d811b111fd7700c27c6bcbe2c8fec76', 'checkpoints/resnet50/seed2.pt': '3c3dea77bbf41385e66d8ce3ad2f2c1ac1376571c9c22405383449f31896c452', 'src/tta_px1.py': '4aa0cf872e16c153570adbcf78830b040bd3f8fcdb6e01ec9369522c04830011', 'src/sen1floods11_unet_baseline.py': 'be007f135df0201f763eed2a1231c0c5164d08065b893d8fd555d201d22d85c2', 'src/conformal_px1.py': 'e680415c41797a7f16949ea96bb6d402e246e3185701136ff86ce8a83e34dda1', 'src/train_px1.py': 'ffcdc07c58ad62f74a165a5f547af34ccde5ee10a8e80b8f8b8d3e7b129c9b5e', 'src/hand_fetch.py': 'b68b2fab330001752f80fe5d3586a1febb2efc97f7cc0afab3c11b37818908e8', 'revision/fresh_sar_test/experiment.py': '2b0fcb3b46ce8370e9e1090c6ad51bebb5b0489273a9f9d50022eaf6ec0c55b1'}, 'adaptation_seed': 'checkpoint_seed', 'code_sha256': {'baselines_v2.py': '4dde554782cc5ad7e525b15331118f7d1ef121278db0daec92b9c9da196af452', 'eval_baselines_v2.py': '0851ee396519204f6ea9b4ac1a57bde5123ee16bb3849fe3b4e3d0198ce1bfe2', 'diagnose_bn_collapse.py': 'debc9bf913e9771980f02d6878439b9d077f3236f2ef0469f9f98b69a3645a72', 'run_geoid_resnet.py': '74e68ebe9e36beebd19fac4f0c11fa8fd1ad9cf14995f77c1605204f8f841d18', 'impactmesh_kaggle_run.py': 'b51d58bd40e63b8b43954d2c6420513707fa062e1c92ab98aa435fd4f658debd', 'external_event_baselines.py': 'b5599ff2e01087071bdc1c0c5b8cd52688fa038f54faadb135fa290b71b1f764'}, 'sensitivity_variants': [{'family': 'tent', 'id': 'tent_original', 'method': 'tent_v2', 'overrides': {}}, {'family': 'tent', 'id': 'tent_lr5e4', 'method': 'tent_v2', 'overrides': {'lr': 0.0005}}, {'family': 'tent', 'id': 'tent_lr1e4', 'method': 'tent_v2', 'overrides': {'lr': 0.0001}}, {'family': 'eata', 'id': 'eata_original', 'method': 'eata_v2', 'overrides': {}}, {'family': 'eata', 'id': 'eata_div050', 'method': 'eata_v2', 'overrides': {'diversity_margin': 0.5}}, {'family': 'eata', 'id': 'eata_div090', 'method': 'eata_v2', 'overrides': {'diversity_margin': 0.9}}, {'family': 'sar', 'id': 'sar_original', 'method': 'sar_v2', 'overrides': {}}, {'family': 'sar', 'id': 'sar_rec005', 'method': 'sar_v2', 'overrides': {'recovery_entropy': 0.05}}, {'family': 'sar', 'id': 'sar_rec002', 'method': 'sar_v2', 'overrides': {'recovery_entropy': 0.02}}], 'analysis_status': 'post-hoc development-only selection; no H1/H2 outcome accessed; previously studied Kuro Siwo, not a new blind external validation', 'source_training_latest_s1_date': '2019-09-17', 'source_metadata_sha256': '29790ad85135d03ebc73af1e582907901e43c3aa411b6f571a8a32ac7f1db536', 'source_split_sha256': {'flood_bolivia_data.csv': '4775d100fae1f1ca66a842b8af6d2a97b8bfc5847f29d88ff0affff2c1e22768', 'flood_test_data.csv': '8b598c9438042f3ed8aed4484268387fae1aa5b660882e1c5b4c1218eba63d67', 'flood_train_data.csv': '57be4dc440bf8a526effa77e06d4b8cb7a8484589c0bffa201d8e0f49e994beb', 'flood_valid_data.csv': '04999b82b93e393c32a54ac85b2bf8a18b671f7a6f43a9478b340e8a9b9647fb'}, 'kurosiwo_index_sha256': 'ee9d47c520e74655737aab10acea9dd745c14c8803b51d939aba453914f3eac2', 'kurosiwo_event_metadata_sha256': '59f4ad0d8d588c6b627c7460d54e03e11c7396cfe0616e81f16ee83fc920ea70', 'development_archive_sha256': '017148639a35803b590d220e2fc0855df60027e07b1a676d6687e06f0f662430', 'excluded': {'554': 'fewer than 8 unique indexed footprints'}, 'selection_rule': '2021-2022 indexed GRD activations, >=8 unique footprints, first lexicographic file per identical geometry, up to 24 evenly spaced sorted files, exclude undefined two-class support; no predictions used', 'selection_endpoint': 'mean AP over events of within-event mean over 3 checkpoint seeds; ties within 1e-12 favor original, then variant order; no test labels used', 'source_pretraining_overlap': 'not verified', 'h1_protocol_sha256': 'be4ac9addfdd63abc5320a10c3c91ab7cc5033aa4e67e6f229835144aa43be80', 'campaign': 'development_validation_20261130'},'227f1f0ad1d3c5a6473fcdbfba3c784f1543ab311a5111c6863dcc629902dd64')
