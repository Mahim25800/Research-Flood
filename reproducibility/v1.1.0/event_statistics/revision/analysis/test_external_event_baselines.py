"""CPU-only preflight on synthetic inputs for the two frozen Kaggle scripts."""

import ast
from pathlib import Path
import unittest

import torch
from torch import nn


class EventBatchNormTest(unittest.TestCase):
    def test_frozen_jobs_use_fixed_stats(self):
        torch.set_num_threads(2)
        directory = Path(__file__).resolve().parents[1] / "generated/external_baselines_event_20261125"
        for cohort in ("impactmesh", "geoid"):
            path = directory / cohort / "run.py"
            script = ast.parse(path.read_text(encoding="utf-8"))
            self.assertEqual(script.body.pop().value.func.id, "run")
            scope = {}
            exec(compile(script, str(path), "exec"), scope)
            torch.manual_seed(0)
            model = nn.Sequential(nn.Conv2d(2, 4, 1), nn.BatchNorm2d(4), nn.ReLU(), nn.Conv2d(4, 2, 1)).eval()
            batch = torch.randn(2, 2, 16, 16)
            fisher = scope["estimate_source_fisher"](model, [batch])
            augment = scope["sar_augment"](torch.ones(2))
            for method in scope["METHODS"]:
                with self.subTest(cohort=cohort, method=method):
                    adapter = scope["Adapter"](model, method, scope["Config"](views=2, anchor_confidence=1), fisher)
                    adapter.step(batch, augment)
                    self.assertEqual(adapter.stats["updates"] + adapter.stats["skipped"], 1)
                    hashes = scope["calibrate_adapter"](adapter, model, lambda: batch, 3)
                    self.assertEqual(len(hashes), 2 if method == "cotta_v2" else 1)

                    def identity(x):
                        return x, lambda y: y

                    alone = adapter.predict(batch[:1], identity)
                    paired = adapter.predict(torch.cat((batch[:1], batch[1:] + 10)), identity)
                    torch.testing.assert_close(alone, paired[:1], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
