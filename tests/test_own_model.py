"""A device on its own model scores with it and stays outside federation."""
import numpy as np

from bcfl_ids.config import NUM_FEATURES
from live.edge import EdgeAgent
from live.own_model import fit_own, save_own
from live.scoring import ModelBundle


def test_own_model_round_trip_and_federation_exclusion(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, NUM_FEATURES)).astype(np.float32)
    w, mean, std, thr, meta = fit_own(x, epochs=2, seed=0, q=0.999)
    d = save_own(tmp_path / "own", w, mean, std, thr, meta)
    b = ModelBundle.load(d)
    assert b.threshold == thr and len(b.weights) == len(w)

    agent = EdgeAgent(4, b, own_model=True)
    shared = ModelBundle.load(d)
    shared.threshold = thr * 10
    version = agent.scorer.version
    assert agent.install(shared) == version            # shared model not installed
    assert agent.scorer.threshold == thr
    assert not agent.ready()                           # never takes part in a round

    normal = EdgeAgent(5, b)
    assert normal.install(shared) == version + 1       # ordinary agents still take shared models
