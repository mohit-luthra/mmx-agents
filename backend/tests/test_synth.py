import math

from mmx.synth.generator import generate


def test_same_seed_is_identical():
    a, b = generate(11), generate(11)
    assert a.files.keys() == b.files.keys()
    assert all(a.files[k].equals(b.files[k]) for k in a.files)
    assert a.truth["brands"]["A"]["national_media"]["TV"]["roas"] == b.truth["brands"]["A"]["national_media"]["TV"]["roas"]


def test_different_seeds_differ():
    assert not generate(1).files["media_national.csv"].equals(generate(2).files["media_national.csv"])


def test_truth_is_finite_and_brand_level():
    t = generate(3).truth
    for b, d in t["brands"].items():
        for m, v in d["national_media"].items():
            if v["spend"] > 0:
                assert math.isfinite(v["roas"]) and v["roas"] >= 0
            assert "contribution_by_cell" in v  # national media: contribution by cell, ROAS at brand level only
        for v in d["retail_media"].values():
            assert v["roas"] is None or v["roas"] >= 0


def test_stress_mode_runs():
    g = generate(5, "stress")
    assert g.truth["mode"] == "stress" and len(g.planted) == 13
