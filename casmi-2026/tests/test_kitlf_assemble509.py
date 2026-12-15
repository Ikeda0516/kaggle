"""11-27 H-509LF: exp/2026-11-27/kitlf_assemble509.sh builds kitlf_v2_T (bgunshui v2 with the retrained v80 model) and kitlf_x1_T (x1full with
the retrained x1 model) next to the kitlf_v1_T / kitlf_v80_T of kitlf_assemble.sh; everything else byte-identical; refuses missing inputs."""

import hashlib, os, subprocess
from pathlib import Path

R = Path(__file__).resolve().parent.parent
S = R / "exp/2026-11-27/kitlf_assemble509.sh"


def w(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)


def layout(base, T="cv2a", x1=True):
    i = base / "in"
    w(
        i
        / "sanpier__casmi-spectrum-model-v1/casmi_spectrum_model_v1/final_model.pt",
        b"pub_v1",
    )
    w(
        i
        / "sanpier__casmi-spectrum-model-v1/casmi_spectrum_model_v1/config.json",
        b"{}",
    )
    w(
        i
        / "kernel__popwenman__casmi26-scorer-train-v80/casmi_spectrum_model_ours_v80/final_model.pt",
        b"pub_v80",
    )
    w(
        i
        / "kernel__popwenman__casmi26-scorer-train-v80/casmi_spectrum_model_ours_v80/config_used.json",
        b"{}",
    )
    w(
        i
        / "kernel__popwenman__casmi26-scorer-train-v80/kit_staged/final_model.pt",
        b"pub_v1",
    )
    w(i / "bgunshui__casmi26-scorer-v2-model/final_model.pt", b"pub_v2")
    w(i / "bgunshui__casmi26-scorer-v2-model/config_used.json", b'{"v2": 1}')
    w(i / "ishankarnick__casmi-scorer-x1full/final_model.pt", b"pub_x1")
    w(i / "ishankarnick__casmi-scorer-x1full/config_used.json", b'{"x1": 1}')
    w(i / f"kitout_kitlf_v1_{T}/final_model.pt", b"lf_v1")
    w(i / f"kitout_kitlf_v80_{T}/final_model.pt", b"lf_v80")
    w(i / f"kitout_kitlf_v80_{T}/config_used.json", b"{}")
    if x1:
        w(i / f"kitout_kitlf_x1_{T}/final_model.pt", b"lf_x1")
    return i


def run(base, *a):
    return subprocess.run(
        ["bash", str(S), *a],
        capture_output=True,
        text=True,
        env={**os.environ, "DBOX_BASE": str(base)},
    )


def test_builds_v2_and_x1_with_the_retrained_models(tmp_path):
    i = layout(tmp_path)
    r = run(tmp_path, "cv2a")
    assert r.returncode == 0, r.stderr
    assert (i / "kitlf_v2_cv2a/final_model.pt").read_bytes() == b"lf_v80"
    assert (
        i / "kitlf_v2_cv2a/config_used.json"
    ).read_bytes() == b'{"v2": 1}'  # the original config stays
    assert (i / "kitlf_x1_cv2a/final_model.pt").read_bytes() == b"lf_x1"
    assert (i / "kitlf_x1_cv2a/config_used.json").read_bytes() == b'{"x1": 1}'
    assert (
        i / "kitlf_v1_cv2a/casmi_spectrum_model_v1/final_model.pt"
    ).read_bytes() == b"lf_v1"  # kitlf_assemble.sh ran too
    assert (
        i / "bgunshui__casmi26-scorer-v2-model/final_model.pt"
    ).read_bytes() == b"pub_v2"  # the originals untouched
    assert (
        i / "ishankarnick__casmi-scorer-x1full/final_model.pt"
    ).read_bytes() == b"pub_x1"
    assert (
        hashlib.sha256(b"lf_x1").hexdigest()
        in (i / "kitlf_x1_cv2a/BUILT").read_text()
    )
    r2 = run(tmp_path, "cv2a")
    assert r2.returncode == 0, r2.stderr  # idempotent


def test_refuses_without_the_x1_model_or_a_bad_set(tmp_path):
    i = layout(tmp_path, x1=False)
    r = run(tmp_path, "cv2a")
    assert r.returncode != 0
    assert not (i / "kitlf_x1_cv2a").exists()
    for bad in ([], ["np3"], ["../cv2a"], ["cv2a;x"]):
        assert run(tmp_path, *bad).returncode != 0, bad
