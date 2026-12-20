"""Frozen IXI Test analysis. Run on a verified, unpacked V1 report, never a table of successes."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from experiments.certificate.spectral_validation import INPUTS, MODELS
from tools.analysis.run_artifacts import sha256_file

PASS = "GLOBAL_HOMEOMORPHISM"
G, C = "gblind_10", "sblind_10"


def compare(fields, tag, ref):
    """New minus reference; local errors in percentage points, distances in voxels."""
    a, b = fields.get(tag, {}), fields.get(ref, {})
    if a.get("status") != PASS or b.get("status") != ("RAW" if ref == "raw" else PASS):
        return {"preserved": False}
    dif = {}
    for key in ("dice", "hd95"):
        if a.get(key) is not None and b.get(key) is not None:
            dif[key] = a[key] - b[key]
    dif["preserved"] = dif.get("dice", -math.inf) >= -0.0005 and dif.get("hd95", math.inf) <= 0.05
    if a["H"] >= 1000:
        dif["H_pp"] = 100 * (a["H_errors"] - b["H_errors"]) / a["H"]
        dif["soft_pp"] = a["H_soft"] - b["H_soft"]
    if a["mixed"]:
        dif["mixed_pp"] = 100 * sum(a[k] - b[k] for k in ("H_errors", "other_errors")) / a["mixed"]
    for key, worst in [("dice", min), ("hd95", max)]:
        labels = {s["fs_id"]: s[key] for s in b["structures"]}
        changes = {
            s["fs_id"]: s[key] - labels[s["fs_id"]]
            for s in a["structures"]
            if s[key] is not None and labels[s["fs_id"]] is not None
        }
        for label, change in changes.items():
            dif[f"fs{label}_{key}"] = change
        if len(changes) == 30:
            dif["worst_" + key] = worst(changes.values())
    return dif


def outcomes(report):
    fields = report.get("fields", {})
    flags, values = {}, {}
    for tag, ref, name in [
        (G, "normal", "G_normal"),
        (G, "raw", "G_raw"),
        (C, "normal", "C_normal"),
        (C, "raw", "C_raw"),
        ("normal", "raw", "normal_raw"),
        (G, C, "G_C"),
    ]:
        delta = compare(fields, tag, ref)
        flags[name] = delta.pop("preserved")
        values.update({name + "_" + k: v for k, v in delta.items()})
    for tag, row in fields.items():
        for k in ("seconds", "verify_seconds", "crosscheck_seconds"):
            if k in row:
                values[tag + "_" + k] = row[k]
    for k in ("geometry_seconds", "assessment_seconds", "total_seconds", "peak_allocated_bytes"):
        if k in report:
            values[k] = report[k]
    for tag, name in [(G, "G"), (C, "C")]:
        row = fields.get(tag, {})
        flags[name + "_admitted"] = row.get("status") == PASS
        if flags[name + "_admitted"]:
            for k in ("moved", "rms"):
                values[name + "_" + k] = row["vs_normal"][k]
    if "G_rms" in values and "C_rms" in values:
        for k in ("rms", "moved"):
            values["G_C_" + k] = values["G_" + k] - values["C_" + k]
    if values.get("C_rms", 0) > 0 and "G_rms" in values:
        values["rms_gain_pct"] = 100 * (1 - values["G_rms"] / values["C_rms"])
    # Keep ineligible cases in all success denominators; expose the reason separately.
    raw = fields.get("raw", {})
    flags["small_H"] = raw.get("H") is not None and raw["H"] < 1000
    flags["zero_C_rms"] = values.get("C_rms") == 0
    flags["A4_evaluable"] = all(
        k in values for k in ("G_C_dice", "G_C_hd95", "G_C_H_pp", "G_C_soft_pp", "rms_gain_pct")
    )
    flags["rms10"] = "rms_gain_pct" in values and values["G_rms"] <= 0.9 * values["C_rms"]
    flags["nearest_gain"] = values.get("G_C_H_pp", math.inf) <= -0.25
    flags["soft_gain"] = values.get("G_C_soft_pp", math.inf) <= -0.25
    flags["local_gain"] = flags["nearest_gain"] and flags["soft_gain"]
    flags["A4"] = flags["G_C"] and flags["rms10"] and flags["local_gain"]
    flags["local_residual"] = all(values.get("G_normal_" + k, math.inf) <= 0.5 for k in ("H_pp", "soft_pp"))
    flags["mixed_gain"] = values.get("G_C_mixed_pp", math.inf) <= -0.05
    geo = report.get("geometry", {})
    for region in ("all", "labels"):
        if region not in geo:
            continue
        d = geo[region]
        values[region + "_sample_n"] = d["sample"]
        if d["sample"]:
            for test in ("G27", "C64"):
                assert sum(d[test]) == d["sample"]
                values[region + "_" + test + "_invalid"] = d[test][2]
                values[region + "_" + test + "_undecided"] = d[test][3]
                values[region + "_" + test + "_tight_pct"] = 100 * d[test][0] / d["sample"]
            values[region + "_tight_gain_pp"] = 100 * (d["G27"][0] - d["C64"][0]) / d["sample"]
        bad = sum(d[k] for k in ("inverse_only", "forward_only", "both", "miss"))
        for test in ("G1", "C1"):
            excess = d[test] - bad - d[test + "_unknown"]
            assert 0 <= excess <= d["n"] - bad - d["unknown"]
            values[region + "_" + test + "_refused"] = d[test]
            values[region + "_" + test + "_excess"] = excess
        values[region + "_confirmed_bad"] = bad
        values[region + "_confirmed_good"] = d["n"] - bad - d["unknown"]
        values[region + "_miss"] = d["miss"]
        values[region + "_unknown"] = d["unknown"]
        hidden = [h for h in geo["hidden"] if region == "all" or h["labels"]]
        assert len(hidden) == d["miss"]
        values[region + "_edge_caught"] = sum(h["depth"] > 0 for h in hidden)
        values[region + "_edge_unknown"] = sum(h["depth"] < 0 for h in hidden)
    return flags, values


def summarize(by_model):
    """Wilson for binary outcomes. Common subject draws across models and endpoints."""
    n = len(by_model[MODELS[0]])
    assert all(len(by_model[m]) == n for m in MODELS)
    rng = np.random.Generator(np.random.PCG64(20261220))
    draws = rng.integers(0, n, size=(10000, n))
    # The same subjects (including misses) are drawn across all endpoints.
    weights = np.array([np.bincount(sample, minlength=n) for sample in draws], dtype=float)
    z = 1.959963984540054
    for key in by_model[MODELS[0]][0][0]:
        hits = np.array([[f[key] for f, _ in by_model[m]] for m in MODELS])
        for model, row in zip((*MODELS, "joint"), [*hits, hits.all(axis=0)], strict=True):
            k = int(row.sum())
            p = k / n
            mid = (k + z * z / 2) / (n + z * z)
            rad = z * math.sqrt(k * (1 - p) + z * z / 4) / (n + z * z)
            yield model, key, "Wilson", k, n, p, max(0, mid - rad), min(1, mid + rad)
    for key in sorted({k for rows in by_model.values() for _, v in rows for k in v}):
        for model in MODELS:
            x = np.array([v.get(key, np.nan) for _, v in by_model[model]], dtype=float)
            assert not np.isinf(x).any()
            valid = np.isfinite(x)
            if not valid.any():
                yield model, key, "mean", 0, n, None, None, None
                continue
            count = np.einsum("ij,j->i", weights, valid)
            total = np.einsum("ij,j->i", weights, np.where(valid, x, 0.0))
            lo, hi = np.percentile(total[count > 0] / count[count > 0], [2.5, 97.5])
            yield model, key, "mean", int(valid.sum()), n, x[valid].mean(), lo, hi


def read_panel(root):
    """Only use indexed, byte-verified Test reports in the frozen subject order."""
    if not __debug__:
        raise RuntimeError("Assertions required")
    manifest = json.loads((root / "run_manifest.json").read_bytes())
    assert manifest["schema"] == "ctcf-native-manifest-v1" and manifest["exit_code"] == 0
    assert manifest["status"] == "COMPLETE" and manifest["execution"]["mode"] == "CERT-A-V1-Test"
    index = root / "outputs.tsv"
    if sha256_file(index) != manifest["files"]["outputs_sha256"]:
        raise ValueError("Report index hash mismatch")
    with index.open() as f:
        digests = {r["relative_path"]: r["sha256"] for r in csv.DictReader(f, delimiter="\t")}
    data = root / "datasets.tsv"
    with INPUTS.open() as f:
        atlas, *targets = csv.DictReader(f)
    expected = [{"path": "../IXI_data/" + r["path"], "sha256": r["sha256"]} for r in [atlas, *targets]]
    with data.open() as f:
        if sha256_file(data) != digests[data.name] or list(csv.DictReader(f, delimiter="\t")) != expected:
            raise ValueError("Wrong IXI cohort, order or input hashes")
    cases = [Path(t["path"]).stem.split("_")[1] for t in targets]
    assert len(set(cases)) == len(cases) == 115
    panel = {}
    for model in MODELS:
        panel[model] = []
        for case in cases:
            path = root / model / (case + ".json")
            if sha256_file(path) != digests[path.relative_to(root).as_posix()]:
                raise ValueError(f"Changed report: {path}")
            report = json.loads(path.read_bytes())
            assert (report["model"], report["case"]) == (model, case)
            panel[model].append(outcomes(report))
    return panel


if __name__ == "__main__":
    panel = read_panel(Path(sys.argv[1]))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "endpoint", "statistic", "success_or_available", "targets", "estimate", "lo95", "hi95"])
    writer.writerows(summarize(panel))
