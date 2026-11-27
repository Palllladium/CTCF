import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from datasets.OASIS import OASISBrainDataset, OASISBrainInferDataset
from experiments.core.data_loaders import oasis_subject_paths, oasis_validation_pairs
from utils import NumpyType


def test_subject_manifest_filters_both_training_sides_and_dev_pairs(tmp_path):
    image = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    for i in range(1, 5):
        (tmp_path / f"p_{i:04d}.pkl").write_bytes(pickle.dumps((image + i, np.ones_like(image, dtype=np.int16))))
    split = {
        "training": [{"subject_id": f"OASIS_ALL_P{i:04d}"} for i in (1, 2)],
        "development": [{"subject_id": f"OASIS_ALL_P{i:04d}"} for i in (3, 4)],
    }
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split))
    (tmp_path / "pair_manifest.json").write_text(
        json.dumps(
            {
                "cases": [
                    {"moving_subject_id": "OASIS_ALL_P0003", "fixed_subject_id": "OASIS_ALL_P0004"},
                    {"moving_subject_id": "OASIS_ALL_P0004", "fixed_subject_id": "OASIS_ALL_P0003"},
                ]
            }
        )
    )
    training, development = oasis_subject_paths(tmp_path, path)
    dataset = OASISBrainDataset(training, NumpyType((np.float32, np.int16)), return_ids=True)
    assert {value for i in range(len(dataset)) for value in dataset[i][-2:]} == {"p_0001", "p_0002"}
    dev = OASISBrainInferDataset([(development[0], development[1])], NumpyType((np.float32, np.int16)))
    x, y, _, _ = dev[0]
    torch.testing.assert_close(y - x, torch.ones_like(x))
    split["development"][0] = split["training"][0]
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="disjoint"):
        oasis_subject_paths(tmp_path, path)


def test_real_dev_pairs_match_frozen_manifest_including_direction():
    root = Path(__file__).resolve().parents[3] / "datasets/splits/oasis_subject_disjoint_v2"
    split = json.loads((root / "split_manifest.json").read_text())
    paths = [f"All/p_{row['subject_id'].rsplit('_P', 1)[1]}.pkl" for row in split["development"]]
    records = json.loads((root / "pair_manifest.json").read_text())["cases"]
    actual = oasis_validation_pairs(paths, root / "pair_manifest.json")
    assert actual == [
        (
            f"All/p_{r['moving_subject_id'].rsplit('_P', 1)[1]}.pkl",
            f"All/p_{r['fixed_subject_id'].rsplit('_P', 1)[1]}.pkl",
        )
        for r in records
    ]
    assert len(actual) == 100
    with pytest.raises(ValueError, match="Dev manifest"):
        oasis_validation_pairs(paths[2:], root / "pair_manifest.json")
