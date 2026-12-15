"""12-07 H-ISO: FIORA-OS v1.0.0 cosines for the same-formula candidates of a list (runs INSIDE tools/dbox.sh's box).

usage (box, env_all):
    PYTHONPATH=/kaggle/input/fiora_os/site:/kaggle/input/fiora_os/code/BAMeScience-fiora-21dc75b \
    python fiora_run.py LIST.csv TEST.parquet OUT.json [--dev cuda:0] [--ce 30]

For each molecule: the top 25 of LIST, their formulas, and for the candidates whose formula occurs at least twice in the top 25, the
cosines (sqrt intensities, with and without the precursor) between FIORA's predicted spectrum and each [M+H]+ / [M-H]- spectrum of the
molecule (CE = the spectrum's mean collision_energy_ev, else --ce). Output {mid: [[smiles, formula, cos_max, cos_mean, cosw_max,
cosw_mean] or [smiles, formula] ...]}. Only the list's strings and the test file are read; nothing is written but OUT.
"""

import argparse
import csv
import json
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
MODES = ("[M+H]+", "[M-H]-")
TOP = 25


def read_list(path):
    """Return {mid: [smiles]} (top 25)."""
    csv.field_size_limit(1 << 20)
    out = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = csv.reader(f)
        head = next(rows)
        m_at, s_at = head.index("molecule_id"), head.index("smiles")
        for row in rows:
            if len(row) > max(m_at, s_at) and row[m_at] not in out:
                out[row[m_at]] = [x.strip() for x in row[s_at].split(";")[:TOP] if x.strip()]
    return out


def formula(s):
    """Return the formula or None."""
    m = Chem.MolFromSmiles(s) if len(s) < 2000 else None
    return CalcMolFormula(m) if m else None


def setup(model_params):
    """Return the encoders as fiora-predict builds them."""
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder

    sets = model_params.get("setup_features_categorical_set")
    node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    cov = ["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"]
    st = CovariateFeatureEncoder(feature_list=cov, sets_overwrite=sets)
    rt = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets)
    st.normalize_features["collision_energy"]["max"] = 100.0
    st.normalize_features["molecular_weight"]["max"] = 1000.0
    rt.normalize_features["molecular_weight"]["max"] = 1000.0
    return node, bond, st, rt


def simulate(smiles, mode, ce, enc, fw, model):
    """Return FIORA's predicted peaks {mz, intensity} or None."""
    from fiora.MOL.Metabolite import Metabolite

    node, bond, st, rt = enc
    try:
        m = Metabolite(smiles)
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(node, bond)
        m.add_metadata({"name": "q", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": mode}, st, rt)
        m.fragment_MOL(depth=1)
        with torch.no_grad():
            stats = fw.simulate_and_score(m, model, query_peaks=None)
        p = stats["sim_peaks"]
        return {"mz": list(p["mz"]), "intensity": list(p["intensity"])}, m.get_theoretical_precursor_mz(ion_type=mode)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list")
    ap.add_argument("test")
    ap.add_argument("out")
    ap.add_argument("--dev", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ce", type=float, default=30.0)
    ap.add_argument("--model", default="/kaggle/input/fiora_os/code/BAMeScience-fiora-21dc75b/models/fiora_OS_v1.0.0.pt")
    a = ap.parse_args()
    import sys
    import types

    # the plotting module (spectrum_utils, pyteomics) is imported by SimulationFramework but not used for prediction
    import fiora

    vis = types.ModuleType("fiora.visualization")
    vis.spectrum_visualizer = types.ModuleType("fiora.visualization.spectrum_visualizer")
    vis.__path__ = []
    sys.modules["fiora.visualization"] = vis
    sys.modules["fiora.visualization.spectrum_visualizer"] = vis.spectrum_visualizer
    fiora.visualization = vis
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MS.SimulationFramework import SimulationFramework
    from fiora.MS.spectral_scores import spectral_cosine

    t0 = time.time()
    model = FioraModel.load_from_state_dict(a.model)
    model.eval()
    model = model.to(a.dev)
    fw = SimulationFramework(None, dev=a.dev)
    enc = setup(model.model_params)
    lists = read_list(a.list)
    test = pd.read_parquet(a.test)
    spec = {}
    for r in test.itertuples():
        if r.adduct not in MODES:
            continue
        ce = np.asarray(r.collision_energy_ev, dtype=float)
        ce = float(ce.mean()) if ce.size and np.isfinite(ce).all() else a.ce
        q = {"mz": [float(x) for x in r.ms2_mzs], "intensity": [float(x) for x in r.ms2_normalized_intensities]}
        spec.setdefault(r.molecule_id, []).append((r.adduct, round(ce), q))
    out, n_sim, n_fail = {}, 0, 0
    for mid, g in lists.items():
        forms = [formula(s) for s in g]
        cnt = Counter(f for f in forms if f)
        row = []
        for s, f in zip(g, forms):
            if not f or cnt[f] < 2 or mid not in spec:
                row.append([s, f])
                continue
            cs, cw, memo = [], [], {}
            for mode, ce, q in spec[mid]:
                if (mode, ce) not in memo:
                    memo[(mode, ce)] = simulate(s, mode, ce, enc, fw, model)
                    n_sim += 1
                got = memo[(mode, ce)]
                if got is None:
                    continue
                sim, prec = got
                cs.append(float(spectral_cosine(q, sim, transform=np.sqrt)))
                cw.append(float(spectral_cosine(q, sim, transform=np.sqrt, remove_mz=prec)))
            if not cs:
                n_fail += 1
                row.append([s, f])
                continue
            row.append([s, f, max(cs), float(np.mean(cs)), max(cw), float(np.mean(cw))])
        out[mid] = row
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print(f"molecules {len(out)} simulations {n_sim} failed candidates {n_fail} seconds {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
