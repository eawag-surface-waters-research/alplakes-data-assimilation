"""A binding whose forcing noise OpenDA makes (noise_in_openda): the pipeline leaves the members'
forcing alone, copies none to OpenDA, and hands the config's perturbation block to the binding."""
import json
import os

import pandas as pd
import pytest

import assimilator
from assimilator.models import MODELS, get_model
from test_engine_toy_model import _cfg
from toy_model import ToyModel

NOISE = {"variables": {"windu": {"sigma_mps": 1.1, "temporal_correlation_h": 6.0, "spatial_correlation_m": 5000}}}


class _NoiseBinding(type(get_model("simstrat").openda_binding())):
    noise_in_openda = True

    def render_model(self, openda_dir, plan, run):
        super().render_model(openda_dir, plan, run)
        with open(os.path.join(openda_dir, "stochModel", "noise.json"), "w") as f:
            json.dump(run["perturbations"], f)


class _ToyNoise(ToyModel):
    name = "toynoise"

    def openda_binding(self):
        return _NoiseBinding()


@pytest.fixture
def toy_noise():
    assimilator.register_model(_ToyNoise)
    yield
    MODELS.pop("toynoise", None)


def test_openda_makes_the_noise(tmp_path, toy_noise):
    cfg = dict(_cfg(tmp_path, "EnKF"), model="toynoise", engine="openda", perturbations=NOISE)
    assimilator.run(cfg, skip_oda=True)

    openda_dir = tmp_path / "openda_toynoise_toylake_enkf"
    assert json.loads((openda_dir / "stochModel" / "noise.json").read_text()) == NOISE
    assert not (openda_dir / "forcings").exists()
    control = pd.read_csv(tmp_path / "inputs" / "forcing.csv")
    member = pd.read_csv(tmp_path / "run" / "ensemble1" / "forcing.csv")
    pd.testing.assert_frame_equal(member, control)              # not perturbed
