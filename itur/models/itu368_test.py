"""Tests for groundwave.py.  Run: pytest -v test_groundwave.py

If NTIA's LFMF_Examples.csv is in the same folder, the model is also compared
with the reference results; otherwise that test is skipped.
"""
import csv
from pathlib import Path
import pytest
import os.path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models import itu368 as g

SEA, LAND, DRY = (70, 5.0), (22, 0.003), (7, 0.0003)


@pytest.mark.parametrize("f", [0.1, 0.5, 1.0])
def test_short_range_over_sea_is_300mv_per_m_at_1km(f):
    assert g.field(1, *SEA, f)[0] == pytest.approx(109.54, abs=0.2)


@pytest.mark.parametrize("ground", [SEA, LAND, DRY])
@pytest.mark.parametrize("f", [0.01, 0.1, 1, 5, 30])
def test_two_methods_agree_at_switch(monkeypatch, ground, f):
    # find the distance where the code changes method
    k = 2 * g.np.pi * f * 1e6 / g.C
    a_e = g.A_EARTH / (1 - 0.04665 * g.np.exp(0.005577 * 301))
    d = g.X_SWITCH / (a_e * k / 2) ** (1 / 3) * a_e / 1000
    monkeypatch.setattr(g, "X_SWITCH", 1e9)
    flat = g.field(d, *ground, f)[0]
    monkeypatch.setattr(g, "X_SWITCH", 0)
    residue = g.field(d, *ground, f)[0]
    assert flat == pytest.approx(residue, abs=0.1)


def test_field_falls_with_distance():
    values = [g.field(d, *LAND, 1.0)[0] for d in (1, 5, 10, 50, 100, 500, 1000)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_power_scaling():
    e1, l1 = g.field(100, *LAND, 1.0, p_w=1000)
    e2, l2 = g.field(100, *LAND, 1.0, p_w=100)
    assert e1 - e2 == pytest.approx(10)
    assert l1 == pytest.approx(l2)


def test_swapping_antenna_heights_changes_nothing():
    a = g.field(100, *LAND, 3.0, h_tx=30, h_rx=2)
    b = g.field(100, *LAND, 3.0, h_tx=2, h_rx=30)
    assert a == pytest.approx(b)


def test_mixed_path_with_equal_sections_is_homogeneous():
    mixed = g.millington([(40, *LAND), (60, *LAND)], 1.0)
    assert mixed == pytest.approx(g.field(100, *LAND, 1.0)[0])


def test_mixed_path_is_reciprocal():
    path = [(40, *LAND), (60, *SEA)]
    assert g.millington(path, 1.0) == pytest.approx(g.millington(path[::-1], 1.0))


@pytest.mark.parametrize("kw", [dict(f_mhz=40), dict(h_tx=60), dict(d_km=0)])
def test_invalid_input(kw):
    args = dict(d_km=10, eps=22, sigma=0.003, f_mhz=1.0) | kw
    with pytest.raises(ValueError):
        g.field(**args)


def test_against_ntia_reference():
    path = Path(__file__).with_name("LFMF_Examples.csv")
    if not path.exists():
        pytest.skip("LFMF_Examples.csv not present")
    checked, bad = 0, []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            r = {key.strip().lower(): val.strip() for key, val in row.items()}
            if int(r["pol"]) != 1:          # only vertical is implemented
                continue
            loss = g.field(float(r["d__km"]), float(r["epsilon"]), float(r["sigma"]),
                           float(r["f__mhz"]), float(r["h_tx__meter"]),
                           float(r["h_rx__meter"]), float(r["p_tx__watt"]),
                           float(r["n_s"]))[1]
            checked += 1
            if abs(loss - float(r["a_btl__db"])) > 1.0:
                bad.append((r, loss))
    assert checked, "no vertical-polarisation rows found"
    assert not bad, f"{len(bad)}/{checked} rows differ by >1 dB, first: {bad[0]}"