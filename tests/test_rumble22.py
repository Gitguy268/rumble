"""Run: python -m pytest tests (needs the project requirements)."""
from distill import chunks, agreement
from mix import gate, paired_interval


def test_chunks_merge_close_lines_and_drop_long_spans():
    lines = {"v-00000-00000190-00000388": "a b", "v-00001-00000390-00000503": "c",
             "v-00002-00002000-00002500": "d e f", "v-00003-00002510-00004700": "g"}
    assert chunks(lines) == [(1.9, 5.03, "a b c"), (20.0, 25.0, "d e f")]


def test_agreement_counts_token_edits():
    assert agreement("Hello, world!", "hello world", False) == 0
    assert agreement("abcd", "abce", True) == 0.25


def test_interval_and_gate():
    a = [dict(path=str(i), errors=1, words=10) for i in range(50)]
    b = [dict(path=str(i), errors=0, words=10) for i in range(50)]
    assert paired_interval(a, b) == [-10.0, -10.0]
    report = {"ru_ru": {"base": {"errors": 5}, "rumble-2.2": {"errors": 9}, "reference": "base",
                        "delta_95pct_points": [0.2, 1.0]}}
    assert gate(report) == {"passed": False, "failures": ["ru_ru: worse than base (95% interval above 0)"]}
