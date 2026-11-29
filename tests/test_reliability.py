"""The verdict warnings: a share of earlier verdicts that were right, and a check for records unlike the training ones."""
import numpy as np

from bcfl_ids import config as C
from bcfl_ids.reliability import Reliability, fit


def _data():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, (400, 5)).astype(np.float32)
    y = np.repeat([0, 1], 200)
    x[y == 1] += 3
    p = np.zeros((400, C.NUM_CLASSES))
    p[np.arange(400), y] = 1.0
    return x, y, p


def test_a_class_that_was_often_wrong_is_warned_about_and_named():
    x, y, p = _data()
    truth = y.copy()
    truth[200:300] = 2  # half of the verdicts "class 1" were really class 2
    r = fit(x, y, x, truth, p)
    right = r.assess(x[0], p[0])
    assert right["right_share"] == 1.0 and not right["warn"]
    doubtful = r.assess(x[250], p[250])
    assert doubtful["right_share"] == 0.5 and doubtful["warn"]
    assert doubtful["often_actually"] == [{"class": C.CLASSES[2], "share": 0.5}]


def test_a_record_unlike_training_is_unfamiliar_and_a_saved_copy_agrees():
    x, y, p = _data()
    r = fit(x, y, x, y, p)
    odd = np.full(5, 9.0, np.float32)
    assert r.assess(odd, p[0])["unfamiliar"] and r.assess(odd, p[0])["warn"]
    again = Reliability.from_dict(r.to_dict())
    assert again.assess(odd, p[0]) == r.assess(odd, p[0])
