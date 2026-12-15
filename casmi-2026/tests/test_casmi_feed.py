"""tools/casmi_feed.py (11-16): the backlog format, the choice of the next jobs, the counter and the circuit breaker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import casmi_feed as F


def test_parse_backlog_skips_bad_lines():
    b, bad = F.parse_backlog(
        "# comment\n\nfp_a\tany\t$PY tools/fpmodel.py train --tag fp_a\nfp_b\tdlbox\t$PY x\n"
        "x y\tany\tcmd\na\tgpu\tcmd\na any cmd\nfp_c\tany\t$PY tools/fpmodel.py train --tag other\n"
    )
    assert b == [
        ("fp_a", "any", "$PY tools/fpmodel.py train --tag fp_a"),
        ("fp_b", "dlbox", "$PY x"),
    ]
    assert len(bad) == 4  # incl. a --tag that is not the line's name


def test_next_items_respects_machine_order_and_fed():
    b, _ = F.parse_backlog("a\tany\tc\nb\tlocal\tc\nc\tdlbox\tc\nd\tany\tc\n")
    assert [x[0] for x in F.next_items(b, set(), "dlbox", 3)] == [
        "a",
        "c",
        "d",
    ]
    assert [x[0] for x in F.next_items(b, {"a"}, "local", 3)] == ["b", "d"]
    assert F.next_items(b, {"a", "b", "c", "d"}, "local", 2) == []
    assert F.fed_names("a\tlocal\t11-16 11:00\t0001_a.sh\n\n") == {"a"}


def test_job_text_names_and_counter(tmp_path):
    t = F.job_text(
        "fp_a", "dlbox", "$PY tools/fpmodel.py train --tag fp_a", "11-16 11:30"
    )
    assert (
        t.startswith("#!/bin/bash\n")
        and "# machine: dlbox\n" in t
        and t.rstrip().endswith("--tag fp_a")
    )
    assert F.job_file(7, "fp_a") == "0007_fp_a.sh"
    s = tmp_path / "seq"
    assert [F.next_seq(s) for _ in range(3)] == [1, 2, 3]
    s.write_text("41")
    assert F.next_seq(s) == 42  # never reused, whatever fed.tsv says


def test_recent_failures_and_timeout_safe_sh():
    assert F.recent_failures([100.0, 3000.0, 3500.0, 9000.0], 4000.0) == 3
    r = F.sh(["sleep", "5"], timeout=1)
    assert r.returncode == 124


def test_pick_takes_the_backlog_first_then_the_sweep():
    import casmi_feed as F

    b = [("b1", "any", "x"), ("b2", "dlbox", "x")]
    s = [("s1", "local", "y"), ("s2", "any", "y"), ("b1", "any", "dup")]
    assert [x[0] for x in F.pick(b, s, set(), "dlbox", 3)] == [
        "b1",
        "b2",
        "s2",
    ]
    assert [x[0] for x in F.pick(b, s, {"b1"}, "local", 3)] == [
        "s1",
        "s2",
    ]  # a sweep line with a fed name is never fed again
    assert [
        x[0] for x in F.pick(b, s, {"b1", "b2", "s1", "s2"}, "local", 2)
    ] == []
    assert F.pick(b, s, set(), "dlbox", 0) == []


def test_seed_rows_are_new_valid_backlog_lines():
    import casmi_feed as F

    rows, judge = F.seed_rows({"sf_fr10k_s5"}, n=4)
    b, bad = F.parse_backlog("\n".join(rows))
    assert not bad and len(b) == 4 and len(judge) == 4
    assert [x[0] for x in b] == [
        "sf_ft_f0_s5",
        "sf_fr10k_s6",
        "sf_ft_f1_s6",
        "sf_fr10k_s7",
    ]
    assert (
        all("--seed" in x[2] for x in b)
        and b[0][1] == "dlbox"
        and b[1][1] == "any"
    )
    names = {f"sf_fr10k_s{s}" for s in range(5, 100)} | {
        f"sf_ft_f{s % 5}_s{s}" for s in range(5, 100)
    }
    assert F.seed_rows(names) == ([], [])


def test_seed_fill_is_off_while_the_switch_file_exists(tmp_path):
    """11-18 (user: 「seed違いの効果が薄そうな実験ではなく…」): jobq/NO_SEEDFILL turns the seed fill off; only the alert remains."""
    import casmi_feed as F

    assert F.seed_fill_on(tmp_path) is True
    (tmp_path / "jobq").mkdir()
    (tmp_path / "jobq/NO_SEEDFILL").write_text("x")
    assert F.seed_fill_on(tmp_path) is False


def test_idle_tracking_counts_minutes_since_the_gpu_went_quiet():
    """11-18 (user: 「GPUが1つ空いています。常にGPUを使うよう監視する仕組みを整えて…」): per-GPU idle-since, reset by any load."""
    import casmi_feed as F

    rows = [("dlbox:0", 96, 20987), ("dlbox:1", 0, 15), ("local:0", 3, 400)]
    st = F.idle_update({}, rows, 1000.0)
    assert st == {"dlbox:1": 1000.0, "local:0": 1000.0}
    st = F.idle_update(st, [("dlbox:1", 0, 15), ("local:0", 80, 9000)], 1600.0)
    assert st == {
        "dlbox:1": 1000.0
    }  # local:0 is busy again; dlbox:0 not reported -> dropped
    assert F.idle_minutes(st, 1600.0) == {"dlbox:1": 10.0}
    assert F.parse_smi(
        "0, 96 %, 20987 MiB\n1, 0 %, 15 MiB\n\nbad\n", "dlbox"
    ) == [("dlbox:0", 96, 20987), ("dlbox:1", 0, 15)]
    assert F.parse_smi("92 %, 20213 MiB\n", "local") == [
        ("local:0", 92, 20213)
    ]


def test_runway_counts_unfed_items_a_machine_can_take():
    import casmi_feed as F

    b = [("b1", "any", "x"), ("b2", "dlbox", "x"), ("b3", "local", "x")]
    s = [("s1", "dlbox", "y")]
    assert (
        F.runway(b, s, set(), "dlbox") == 3
        and F.runway(b, s, {"b1", "s1"}, "dlbox") == 1
        and F.runway(b, s, {"b3", "b1"}, "local") == 0
    )


def test_idle_state_survives_a_silent_machine_and_bad_entries():
    """11-18 review: a machine whose nvidia-smi/ssh failed keeps its idle timer; malformed entries are dropped; a missing binary is not fatal"""
    import casmi_feed as F

    st = F.idle_update(
        {"dlbox:1": 100.0, "local:0": 50.0, "x": "bad", 3: 1.0},
        [("local:0", 90, 9000)],
        700.0,
        silent=["dlbox"],
    )
    assert st == {"dlbox:1": 100.0}
    assert (
        F.sh(["/no/such/binary"]).returncode == 127
        and F.sh_nowait(["/no/such/binary"]).returncode == 127
    )
    assert F.sh_nowait(["sleep", "5"], timeout=1).returncode == 124
