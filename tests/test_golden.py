"""The consolidated code must behave like the original per-modality scripts did.

tests/golden/baseline.json was recorded by running the original modules unmodified (see
tests/golden/record_legacy.py). Each case compares losses, logged metrics, CNN outputs and
per-parameter gradients over a train / optimizer step / train / validate sequence.
"""
import json
from pathlib import Path

import pytest
import torch

from imunne.config import get_config
from imunne.models import MODELS, convert_legacy_state_dict
from tests.golden.common import MODELS as MODEL_NAMES
from tests.golden.common import SCENARIOS, run_scenario, scan_for, seeded_init

BASELINE = json.loads((Path(__file__).parent / "golden" / "baseline.json").read_text())
RELATIVE_TOLERANCE = 1e-3  # gradients vary by up to 4e-5 between machines and CI runs
LEGACY_DEFAULT_LR = 1e-3  # the recording ran the legacy classes with their constructor default
CASES = [(m, n) for m in SCENARIOS for n in MODEL_NAMES]


def assert_matches(actual, expected, path="result"):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), f"{path}: different keys"
        for key in expected:
            assert_matches(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"{path}: different lengths"
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_matches(a, e, f"{path}[{i}]")
    elif expected is None:
        assert actual is None, path
    else:
        assert actual == pytest.approx(expected, rel=RELATIVE_TOLERANCE, abs=1e-5), path


def build(modality, model_name):
    torch.manual_seed(0)
    model = MODELS[model_name](get_config(modality), lr=LEGACY_DEFAULT_LR, vgg_weights=None)
    cnn = model.cs.cnn if model_name == "imunne" else model.cnn
    seeded_init(cnn)
    seeded_init(model.vgg, seed=99, std=0.05)
    return model, cnn


def batches(modality):
    scan = scan_for(modality)

    def batch():
        out = {key: scan[key].clone()[None] for key in ("kspace", "smaps", "target")}
        if "traj" in scan:
            out["traj"] = scan["traj"].clone()[None]
        out["name"] = ["phantom"]
        return out

    return batch


@pytest.mark.slow
@pytest.mark.parametrize("modality,model_name", CASES)
def test_matches_legacy_behaviour(modality, model_name):
    torch.set_num_threads(4)
    model, cnn = build(modality, model_name)
    batch = batches(modality)
    expected = dict(BASELINE[f"{modality}/{model_name}"])
    expected.pop("state_dict_keys")
    actual = run_scenario(model, cnn, batch, batch)

    if (modality, model_name) == ("gre", "imunne"):
        # The legacy solver also registered a frozen cs.t that its fixed step never read. Only
        # that unused parameter is gone; the 50 trained ones remain.
        assert expected["optimizer_groups"][0]["n_params"] == 51
        expected["optimizer_groups"] = [dict(expected["optimizer_groups"][0], n_params=50)]
        assert expected["extra_grads"] == {"t": None}
        expected["extra_grads"] = {}

    assert_matches(actual, expected)


@pytest.mark.parametrize("modality,model_name", CASES)
def test_legacy_checkpoint_keys_are_accepted(modality, model_name):
    """Everything a legacy checkpoint stores either loads or is recomputed from the size."""
    model = MODELS[model_name](get_config(modality, image_size=32), vgg_weights=None)
    new_keys = set(model.state_dict())
    legacy = dict.fromkeys(BASELINE[f"{modality}/{model_name}"]["state_dict_keys"])
    converted = set(convert_legacy_state_dict(legacy, model))
    assert converted <= new_keys, sorted(converted - new_keys)[:5]
    leftover = new_keys - converted
    assert all(".forward_op." in key or ".adj_op." in key for key in leftover), sorted(leftover)[:5]
