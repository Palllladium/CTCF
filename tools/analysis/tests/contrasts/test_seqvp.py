import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from experiments.contrast_seqvp import PAIRS, paired_effect, smoke_has_final, summary
from experiments.seqvp_native import ctcf_flow, native_flow, to_native


def test_smoke_accepts_only_documented_b0_transfer_rejection():
    result = dict(stages={}, status="transfer_rejected", native_commits=0)
    levels = [dict(level=3, event="transfer_rejected")]
    assert not smoke_has_final("b0", result, levels)
    for arm, events in (("native", levels), ("b0", [])):
        with pytest.raises(RuntimeError, match="Missing final field"):
            smoke_has_final(arm, result, events)


@pytest.mark.parametrize("shift", [(0, 0, 0), (1, -2, 3)])
def test_pullback_across_ras(shift):
    volume = np.arange(7 * 9 * 11).reshape(7, 9, 11)
    flow = np.broadcast_to(np.array(shift)[:, None, None, None], (3, *volume.shape))
    field = native_flow(flow)
    ras = to_native(volume)
    moved = map_coordinates(
        ras, np.indices(ras.shape) + field[..., ::-1].transpose(3, 0, 1, 2), order=0, mode="nearest"
    )
    np.testing.assert_array_equal(
        moved, to_native(map_coordinates(volume, np.indices(volume.shape) + flow, order=0, mode="nearest"))
    )
    np.testing.assert_array_equal(ctcf_flow(field), flow)
    np.testing.assert_array_equal(field[2, 3, 1], [-shift[0], shift[2], -shift[1]])


def test_paired_decision_counts_missing_directions():
    base = dict(certified=True, dice=0.8)
    win = dict(certified=True, dice=0.82)
    good = [(base, win), (base, win)]
    assert paired_effect([good] * 50)["decision"] == "advance"
    result = paired_effect([good] * 49 + [[(base, win), (base, None)]])
    assert result["complete_pairs"] == 49 and result["coverage"] == [100, 99]
    assert result["decision"] == "uncertain"


def test_summary_reads_both_directions_of_frozen_cohort(tmp_path):
    args = SimpleNamespace(out=tmp_path)
    for case in json.loads(PAIRS.read_text())["cases"]:
        name = "__".join("p_" + case[key].split("_P")[1] for key in ("moving_subject_id", "fixed_subject_id"))
        for arm, dice in (("base", 0.8), ("native", 0.82), ("b0", 0.8)):
            directory = tmp_path / "cases" / name / arm
            directory.mkdir(parents=True)
            state = dict(certified=True, dice=dice)
            payload = (
                state
                if arm == "base"
                else dict(
                    stages={"final": state},
                    status="ok",
                    before_taper=None,
                    cold_final_seconds=95,
                    delivered_rep30=False,
                )
            )
            (directory / "result.json").write_text(json.dumps(payload))
    summary(args)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["native"]["complete_pairs"] == 50 and report["native"]["decision"] == "advance"
    assert report["b0"]["decision"] == "below_target"
    with (tmp_path / "directions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1000 and len({r["case"] for r in rows}) == 100
    assert all(r["dice"] == "" for r in rows if r["stage"] == "step2")


def test_long_checkpoints_use_only_visible_accepted_fields():
    from experiments.contrast_seqvp_long import checkpoints

    start = dict(event="level_prepared", level=3, visible_seconds=62)
    updates = [dict(native=True, visible_seconds=t) for t in (89, 91, 150)]
    result = checkpoints([start], updates)
    assert "60" not in result
    assert result["handoff"] == (start, 0)
    assert result["90"] == (updates[0], 1)
    assert result["120"] == (updates[1], 2)
    assert checkpoints([], []) == {}
