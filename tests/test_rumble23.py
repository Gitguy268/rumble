"""Run: python -m pytest tests (needs the project requirements)."""
import pyarrow as pa
import pyarrow.parquet as pq

import local23


def test_choose_skips_checks_that_drift():
    base = {"guard_errors": 100}
    history = [dict(step=1, select=30.0, guard_errors=110),  # best cy+sw, but drifted
               dict(step=2, select=31.0, guard_errors=102),
               dict(step=3, select=33.0, guard_errors=99)]
    assert local23.choose(history, base)["step"] == 2
    assert local23.choose(history[:1], base)["step"] == 1  # nothing within the guard: the safest check


def test_gate_23():
    report = {"cy_gb": {"rumble-2.3": {}, "reference": "rumble-2.1", "delta_95pct_points": [-3.0, -1.0]},
              "sw_ke": {"rumble-2.3": {}, "reference": "rumble-2.1", "delta_95pct_points": [-1.0, 0.5]},
              "hi_in": {"rumble-2.3": {}, "reference": "base", "delta_95pct_points": [0.1, 1.0]},
              "tr_tr": {"rumble-2.3": {}, "reference": "base", "delta_95pct_points": [-0.5, 0.4]}}
    assert local23.gate(report) == {"passed": False, "failures": [
        "sw_ke: not clearly better than rumble-2.1", "hi_in: worse than base (95% interval above 0)"]}


def test_batches_read_in_file_order(tmp_path, monkeypatch):
    rows = [dict(audio=b"x", text=str(i), language="Welsh", path=str(i)) for i in range(40)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "t.parquet", row_group_size=16)
    monkeypatch.setattr(local23, "TRAIN", tmp_path / "t.parquet")
    every = list(local23.batches())
    assert [r["raw_transcription"] for b in every for r in b] == [str(i) for i in range(40)]
    for start in range(len(every)):  # a resumed run sees exactly the batches it had not trained on
        assert list(local23.batches(start)) == every[start:]
