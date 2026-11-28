from types import SimpleNamespace

import numpy as np
import pytest
import SimpleITK as sitk  # noqa: N813
import torch

pytest.importorskip("ants")
from scipy import ndimage

from experiments.contrast_syn import coverage, syn_residual
from experiments.contrast_syn_pilot import METRICS, comparison, design, routes
from tools.analysis.run_artifacts import atomic_write_json, sha256_file
from tools.analysis.tests.contrasts.contrast_runner_fixture import contrast_dispatch as contrast_dispatch
from tools.analysis.tests.runner_fixture import dispatch as dispatch
from utils.field import compose_flows


def test_syn_identity_translation_and_composition(tmp_path):
    shape = (40, 44, 48)
    geometry = {"direction": [0, 0, 1, -1, 0, 0, 0, -1, 0], "origin": [5, -3, 7], "spacing": [0.8, 1.2, 1.6]}
    grid = np.indices(shape).astype(np.float32)
    moving = ndimage.gaussian_filter(np.random.default_rng(12).normal(size=shape), 1.5).astype(np.float32)
    mask = np.zeros_like(moving)
    mask[5:-5, 5:-5, 5:-5] = 1

    def solve(fixed):
        return syn_residual(fixed, moving, fixed, moving, (mask, mask), geometry, tmp_path)

    identity = solve(moving)
    base = torch.from_numpy(0.5 * np.sin(grid / 5))[None]
    torch.testing.assert_close(compose_flows(identity, base), base, atol=2e-5, rtol=0)
    expected = np.array([1, -1, 2])
    flow = solve(ndimage.shift(moving, -expected, order=1))
    central = flow[0, :, 10:-10, 10:-10, 10:-10].numpy()
    np.testing.assert_allclose(np.median(central, axis=(1, 2, 3)), expected, atol=0.6)


def test_second_channel_resolves_shift_invisible_in_first(tmp_path):
    rng = np.random.default_rng(37)
    shape = (40, 44, 48)
    t2 = ndimage.gaussian_filter(rng.normal(size=shape), 1.5).astype(np.float32)
    t1 = np.broadcast_to(t2[20], shape).copy()
    coverage = np.zeros(shape, np.float32)
    coverage[6:-6, 6:-6, 6:-6] = 1
    geometry = {"spacing": [1, 1, 1], "origin": [0, 0, 0], "direction": np.eye(3).ravel().tolist()}
    ref = ndimage.shift(t2, (-2, 0, 0), order=1)
    for second, moving, expected in ((t1, t1, 0), (ref, t2, 2)):
        residual = syn_residual(t1, t1, second, moving, (coverage, coverage), geometry, tmp_path)
        assert abs(float(residual[0, 0, 10:-10, 10:-10, 10:-10].median()) - expected) < 0.6


def test_physical_coverage(tmp_path):
    raw = tmp_path / "IXI-foo-T2.nii.gz"
    shape = (14, 15, 16)
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros(shape, np.float32)), str(raw))
    geom = {"direction": np.eye(3).ravel().tolist(), "spacing": [1.0, 1.0, 1.0], "origin": [0.0, 0.0, 0.0]}
    for name, dx in (("processed_to_t1", 2.0), ("t1_to_t2", 1.0)):
        sitk.WriteTransform(sitk.TranslationTransform(3, (dx, 0.0, 0.0)), str(tmp_path / f"{name}.tfm"))
    atomic_write_json(
        tmp_path / "qc.json",
        {"binding": {"geometry": geom, "sources": {str(raw): sha256_file(raw)}}, "qc": {"brain_coverage": 13 / 16}},
    )
    support, _ = coverage({"id": "i", "t2": str(tmp_path / "t2.npy")}, np.ones(shape, np.float32), tmp_path)
    assert support[:, :, :13].all() and not support[:, :, 13:].any()


def test_comparison_counts_reciprocal_pairs_once(tmp_path):
    pairs = [("a", "b"), ("c", "d"), ("b", "a"), ("d", "c")]
    args = SimpleNamespace(out=tmp_path, split="discovery")
    for pair, delta in zip(pairs, (0.01, 0.02, -0.01, 0.02), strict=True):
        for arm, value in (("real", 0.8 + delta), ("duplicate", 0.8)):
            row = {key: value for cols in METRICS.values() for key in cols}
            atomic_write_json(
                tmp_path / "discovery" / "__".join(pair) / "main" / arm / "result.json", {"scores": {"REP": row}}
            )
    result = comparison(args, pairs, ("main", "real"), ("main", "duplicate"))["macro"]
    assert result["n"] == 2 and result["mean"] == pytest.approx(0.01)
    assert result["ci95"][0] < 0 < result["ci95"][1]


def test_disjoint_design_and_gates():
    ids = [f"s{i}" for i in range(397)]

    def pairs(sub):
        p = list(zip(sub[::2], sub[1::2], strict=True))
        return p + [(b, a) for a, b in p]

    split = {
        "subjects": {"discovery": ids[:237], "selection": ids[237:317], "sealed": ids[317:]},
        "pairs": {"discovery": pairs(ids[:40]), "selection": pairs(ids[237:317])},
    }
    plan = design(split, set(ids))
    bank_ids = {s for p in plan["pairs"]["bank"] for s in p}
    assert len(bank_ids) == 64 and not bank_ids.intersection(ids[:40] + ids[237:] + plan["synthesis_training"])
    split["pairs"]["selection"].pop()
    with pytest.raises(ValueError):
        design(split, set(ids))
    d = {
        k: {m: {"mean": v} for m, v in zip(("left", "right", "deep", "macro"), values, strict=True)}
        for k, values in [
            ("real-b0", (0, 0, 0.009, 0.006)),
            ("real-duplicate", (0, 0, 0.006, 0.006)),
            ("b1-b0", (0, 0, 0.01, 0.007)),
            ("real-b1", (0, 0, -0.001, -0.0005)),
        ]
    }
    assert routes(d) == {"global": True, "regional": True}
    d["real-b0"]["right"]["mean"] = -0.002
    assert not any(routes(d).values())


@pytest.mark.parametrize("hold", ["discovery", "selection", "none"])
def test_syn_queue_and_resume(contrast_dispatch, hold):
    root, run = contrast_dispatch
    template = (root / "experiments/contrast_t2_pilot.py").read_text()
    (root / "experiments/contrast_syn_pilot.py").write_text(
        template
        + """
if stage == "decision":
    split = option("--split", "discovery")
    (out / (split+".continue")).write_text("no" if os.environ["HOLD"] == split else "yes")
""",
        newline="\n",
    )
    opts = {"WORKFLOW": "syn", "HOLD": hold}
    result = run(**opts)
    assert result.returncode == 0, result.stdout + result.stderr
    exits = root / "results/contrasts/unit/exit_codes"
    assert (exits / "summary.txt").read_text().strip() == "0"
    assert (exits / "selection_synthetic_7.txt").exists() == (hold != "discovery")
    assert (exits / "bank_main_7.txt").exists() == (hold == "none")
    if hold == "none":
        result = run(**opts, GPUS="0 1 2 3 4 5 6 7")
        assert result.returncode == 0 and "SKIP bank_main_7" in result.stdout
