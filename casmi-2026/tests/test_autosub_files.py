"""tools/autosub.has_submission (11-17): every page of a notebook's outputs is read, 429 is retried, other errors are raised."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import autosub as A


class Api:
    def __init__(self, pages, fail=()):
        self.pages = pages
        self.fail = list(fail)
        self.calls = 0

    def kernels_list_files(self, ref, page_token=None, page_size=200):
        self.calls += 1
        if self.fail:
            raise self.fail.pop(0)
        i = int(page_token or 0)
        return NS(
            files=[NS(name=n) for n in self.pages[i]],
            next_page_token=str(i + 1) if i + 1 < len(self.pages) else "",
        )


def test_found_on_a_late_page():
    api = Api(
        [["a.nbc"] * 3, ["b.csv", "work/submission.csv"], ["submission.csv"]]
    )
    assert (
        A.has_submission(api, "x/y", _sleep=lambda s: None) and api.calls == 3
    )


def test_absent_and_nested_only():
    assert not A.has_submission(
        Api([["a"], ["dir/submission.csv", "baseline_submission.csv"]]),
        "x/y",
        _sleep=lambda s: None,
    )


def test_rate_limit_is_retried_other_errors_raise():
    api = Api(
        [["submission.csv"]],
        fail=[RuntimeError("429 Client Error: Too Many Requests")],
    )
    waits = []
    assert A.has_submission(api, "x/y", _sleep=waits.append) and waits == [30]
    with pytest.raises(RuntimeError, match="403"):
        A.has_submission(
            Api([["submission.csv"]], fail=[RuntimeError("403 Forbidden")]),
            "x/y",
            _sleep=lambda s: None,
        )


def test_refused_versions_are_remembered(tmp_path):
    """11-19: Kaggle refuses notebooks with non-versioned datasets (FAILED_PRECONDITION); such a version is skipped later, not retried"""
    import autosub as A

    p = tmp_path / "pub_refused.tsv"
    assert not A.refused("a/b", 2, p)
    assert (
        A.refusal_reason(
            "400 ... Submission not allowed:  Your Notebook uses non-versioned datasets [/datasets/x/y] (see Dataset Settings)."
        )
        == "non-versioned datasets"
    )
    assert A.refusal_reason("500 Server Error") == ""
    # 12-05: a version whose output has no submission file (omerfarukmerey 0.524 v2)
    assert (
        A.refusal_reason(
            '{"error":{"code":400,"message":"Submission not allowed:  Internal Error: Could not get Notebook Run information. Did not find provided Notebook Output File.","status":"FAILED_PRECONDITION"}}'
        )
        == "no output file"
    )
    A.remember_refused("a/b", 2, "non-versioned datasets", p)
    assert (
        A.refused("a/b", 2, p)
        and not A.refused("a/b", 3, p)
        and not A.refused("a/c", 2, p)
    )
