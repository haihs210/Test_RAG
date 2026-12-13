from coverage_intelligence.rca import _score_patterns


def _top(row, peak, imb, deg, imp, src="own"):
    s = _score_patterns(row, peak, imb, deg, imp, src)
    raw = s.pop("_raw")
    return sorted(s.items(), key=lambda kv: (kv[1], raw[kv[0]]), reverse=True)[0][0], s


def test_overshoot_beats_azimuth_when_radius_grows_and_signal_improves_broadly():
    row = {"rsrp_drop_db": -1.5, "radius_change_signed": 0.9, "sample_drop_pct": 0.0, "ssi": 0.7}
    top, s = _top(row, peak=30.0, imb=8.0, deg=0.02, imp=0.6, src="peer")
    assert top == "OVERSHOOT"
    assert all(0 <= v <= 1 for v in s.values())


def test_azimuth_drift_is_redistribution_without_radius_change():
    row = {"rsrp_drop_db": 0.5, "radius_change_signed": 0.05, "sample_drop_pct": 0.0, "ssi": 0.8}
    top, _ = _top(row, peak=50.0, imb=12.0, deg=0.3, imp=0.3)
    assert top == "AZIMUTH_DRIFT"


def test_shadowing_only_degrades():
    row = {"rsrp_drop_db": 4.0, "radius_change_signed": -0.05, "sample_drop_pct": 0.05, "ssi": 0.85}
    top, _ = _top(row, peak=5.0, imb=2.0, deg=0.3, imp=0.0)
    assert top == "SHADOWING"
