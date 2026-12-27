"""The change checks of ``scripts/`` must fail when something changed.

A check that passes with a changed bit, or with a result that is absent, gives no proof. Each test
compares a small record with a copy that has one change.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fingerprint  # noqa: E402
import task_fingerprint  # noqa: E402
import wrapper_fingerprint  # noqa: E402

ARRAYS = {"a/b/x": np.array([0.0, 1.0, np.nan]), "a/b/n": np.array([1, 2]), "a/c/text": np.array("abc")}


def changed(name, value):
    return {**ARRAYS, name: value}


CHANGES = {
    "one bit": changed("a/b/x", np.array([0.0, np.nextafter(1.0, 2.0), np.nan])),
    "sign of zero": changed("a/b/x", np.array([-0.0, 1.0, np.nan])),
    "type": changed("a/b/n", np.array([1, 2], np.int32)),
    "shape": changed("a/b/n", np.array([[1, 2]])),
    "text": changed("a/c/text", np.array("abd")),
    "absent": {k: v for k, v in ARRAYS.items() if k != "a/b/n"},
    "extra": changed("a/b/more", np.array(1.0)),
    "empty": {},
}


@pytest.mark.parametrize("script", [task_fingerprint, wrapper_fingerprint])
@pytest.mark.parametrize("change", [None, *CHANGES])
def test_strict_comparison_of_arrays(tmp_path, script, change):
    paths = tmp_path / "a.npz", tmp_path / "b.npz"
    for path, arrays in zip(paths, (ARRAYS, ARRAYS if change is None else CHANGES[change])):
        np.savez(path, _info=np.array("test"), **arrays)
    args = {} if script is task_fingerprint else {"strict": True}
    assert script.compare(*paths, **args) == (change is None)
    assert script.compare(*paths[::-1], **args) == (change is None)


def test_strict_comparison_of_two_empty_records(tmp_path):
    np.savez(tmp_path / "a.npz", _info=np.array("test"))
    assert not task_fingerprint.compare(tmp_path / "a.npz", tmp_path / "a.npz")
    assert not wrapper_fingerprint.compare(tmp_path / "a.npz", tmp_path / "a.npz", strict=True)


@pytest.mark.parametrize("change", [None, "sha256", "state", "absent"])
def test_strict_comparison_of_flights(tmp_path, change):
    episode = {"decisions": 1, "counters": {"flight_time": [1.0]}, "flags_sha256": "f", "sha256": "s",
               "state": {k: [1.0] for k in fingerprint.STATE}}
    info = {"name": "n", "backend": "cpu", "devices": [], "jax": "0"}
    a = {"info": info, "episodes": {"one": episode, "two": episode}}
    b = copy.deepcopy(a)
    if change == "sha256":
        b["episodes"]["one"]["sha256"] = "t"
    elif change == "state":
        b["episodes"]["one"]["state"]["lat"] = [float(np.nextafter(1.0, 2.0))]
    elif change == "absent":
        del b["episodes"]["two"]
    paths = tmp_path / "a.json", tmp_path / "b.json"
    for path, content in zip(paths, (a, b)):
        path.write_text(json.dumps(content))
    assert fingerprint.compare(*paths, strict=True) == (change is None)
    assert fingerprint.compare(*paths)                # the default mode checks counters and flags only


def test_program_record_sees_a_constant_that_the_text_rounds():
    record = task_fingerprint.program
    x = np.float64(1.0)
    one = record(lambda v: v * 1.1, x)
    other = record(lambda v: v * float(np.nextafter(1.1, 2.0)), x)
    assert one == record(lambda v: v * 1.1, x)
    assert one["constants"] != other["constants"]
