# ---- CASMI own post-processing: H-ISO (PLAN.md 12-07) = FIORA-OS v1.0.0 re-orders same-formula candidates of submission.csv ----
# Runs from the private dataset ikeda0516/casmi-fiora-os (casmi_fiora.json = the marker and the settings; code/ = FIORA 21dc75b,
# MIT, weights CC BY 4.0; site/ = torch_geometric 2.6.1 + treelib 1.7.1). On any error submission.csv stays as the pipeline wrote it.
# Same steps as exp/2026-12-07/fiora_run.py + fiso.reorder (tests/test_fiso.py). Molecules after the time budget keep their lists.
try:
    import csv as _csv, glob as _g, json as _j, math as _m, os as _o, sys as _s, time as _t, types as _ty
    from collections import Counter as _Counter
    import numpy as _np, pandas as _pd, torch as _torch
    from rdkit import Chem as _Chem, RDLogger as _RDL
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _formula
    _RDL.DisableLog('rdApp.*')
    _T0 = _t.time()
    _mk = sorted(_g.glob('/kaggle/input/**/casmi_fiora.json', recursive=True)); assert _mk, 'no casmi_fiora.json among the inputs'
    _D = _o.path.dirname(_mk[0]); _cfg = _j.load(open(_mk[0]))
    _LAM, _KEEP1, _COL, _BUDGET, _CE = float(_cfg['lam']), bool(_cfg['keep1']), int(_cfg['col']), float(_cfg['budget_s']), float(_cfg['ce'])
    _s.path[:0] = [_o.path.join(_D, 'site'), _o.path.join(_D, 'code')]
    import fiora as _fiora
    _vis = _ty.ModuleType('fiora.visualization'); _vis.__path__ = []
    _vis.spectrum_visualizer = _ty.ModuleType('fiora.visualization.spectrum_visualizer')
    _s.modules['fiora.visualization'] = _vis; _s.modules['fiora.visualization.spectrum_visualizer'] = _vis.spectrum_visualizer
    _fiora.visualization = _vis
    from fiora.GNN.FioraModel import FioraModel as _FM
    from fiora.MS.SimulationFramework import SimulationFramework as _SF
    from fiora.MS.spectral_scores import spectral_cosine as _cos
    from fiora.MOL.Metabolite import Metabolite as _Met
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder as _AE
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder as _BE
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder as _CE_ENC
    _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
    _model = _FM.load_from_state_dict(_o.path.join(_D, 'code', 'models', 'fiora_OS_v1.0.0.pt')).eval().to(_dev)
    _fw = _SF(None, dev=_dev)
    _sets = _model.model_params.get('setup_features_categorical_set')
    _node = _AE(feature_list=['symbol', 'num_hydrogen', 'ring_type']); _bond = _BE(feature_list=['bond_type', 'ring_type'])
    _st = _CE_ENC(feature_list=['collision_energy', 'molecular_weight', 'precursor_mode', 'instrument', 'element_composition'], sets_overwrite=_sets)
    _rt = _CE_ENC(feature_list=['molecular_weight', 'precursor_mode', 'instrument'], sets_overwrite=_sets)
    _st.normalize_features['collision_energy']['max'] = 100.0; _st.normalize_features['molecular_weight']['max'] = 1000.0
    _rt.normalize_features['molecular_weight']['max'] = 1000.0

    def _sim(smi, mode, ce):
        try:
            m = _Met(smi); m.create_molecular_structure_graph(); m.compute_graph_attributes(_node, _bond)
            m.add_metadata({'name': 'q', 'collision_energy': float(ce), 'instrument': 'HCD', 'precursor_mode': mode}, _st, _rt)
            m.fragment_MOL(depth=1)
            with _torch.no_grad():
                p = _fw.simulate_and_score(m, _model, query_peaks=None)['sim_peaks']
            return {'mz': list(p['mz']), 'intensity': list(p['intensity'])}, m.get_theoretical_precursor_mz(ion_type=mode)
        except Exception:
            return None

    def _z(v):
        v = _np.asarray(v, float); sd = v.std()
        return (v - v.mean()) / sd if sd > 1e-12 else _np.zeros_like(v)

    def _reorder(entries, lam, keep1, col):
        groups = {}
        for i, e in enumerate(entries):
            if len(e) > col and e[col] is not None and _m.isfinite(e[col]):
                groups.setdefault(e[1], []).append(i)
        order = list(range(len(entries)))
        for g in groups.values():
            if keep1 and 0 in g:
                g = [i for i in g if i != 0]
            if len(g) < 2:
                continue
            sc = _z([-i for i in g]) + lam * _z([entries[i][col] for i in g])
            best = [g[j] for j in _np.argsort(-sc, kind='stable')]
            for slot, i in zip(g, best):
                order[slot] = i
        return order

    _tp = [p for p in _g.glob('/kaggle/input/**/test.parquet', recursive=True) if 'molecule-id-mass-spectra' in p.lower()]
    assert _tp, 'no competition test.parquet'
    _test = _pd.read_parquet(min(_tp, key=len))
    _spec = {}
    for _r in _test.itertuples():
        if _r.adduct not in ('[M+H]+', '[M-H]-'):
            continue
        _ce = _np.asarray(_r.collision_energy_ev, dtype=float)
        _ce = float(_ce.mean()) if _ce.size and _np.isfinite(_ce).all() else _CE
        _spec.setdefault(str(_r.molecule_id), []).append((_r.adduct, round(_ce),
                         {'mz': [float(x) for x in _r.ms2_mzs], 'intensity': [float(x) for x in _r.ms2_normalized_intensities]}))
    _sub = _pd.read_csv('/kaggle/working/submission.csv')
    _new, _changed, _done, _late = [], 0, 0, 0
    for _mid, _v in zip(_sub.molecule_id.astype(str), _sub.smiles.fillna('').astype(str)):
        _L = [x.strip() for x in _v.split(';')[:25] if x.strip()]
        if _t.time() - _T0 > _BUDGET or _mid not in _spec:
            _late += _t.time() - _T0 > _BUDGET
            _new.append(_v); continue
        _forms = []
        for x in _L:
            mol = _Chem.MolFromSmiles(x) if len(x) < 2000 else None
            _forms.append(_formula(mol) if mol else None)
        _cnt = _Counter(f for f in _forms if f)
        _ent = []
        for x, f in zip(_L, _forms):
            if not f or _cnt[f] < 2:
                _ent.append([x, f]); continue
            cs, cw, memo = [], [], {}
            for mode, ce, q in _spec[_mid]:
                if (mode, ce) not in memo:
                    memo[(mode, ce)] = _sim(x, mode, ce)
                got = memo[(mode, ce)]
                if got is None:
                    continue
                cs.append(float(_cos(q, got[0], transform=_np.sqrt)))
                cw.append(float(_cos(q, got[0], transform=_np.sqrt, remove_mz=got[1])))
            _ent.append([x, f, max(cs), float(_np.mean(cs)), max(cw), float(_np.mean(cw))] if cs else [x, f])
        _o2 = _reorder(_ent, _LAM, _KEEP1, _COL)
        _L2 = [_L[i] for i in _o2]
        _rest = [x.strip() for x in _v.split(';')[25:] if x.strip()]
        _done += 1; _changed += _L2 != _L
        _new.append(';'.join(_L2 + _rest))
    _out = _sub.copy(); _out['smiles'] = _new
    assert len(_out) == len(_sub) and list(_out.molecule_id) == list(_sub.molecule_id) and _out.smiles.str.len().min() > 0
    _sub.to_csv('/kaggle/working/submission_before_fiora.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    _msg = f'H-ISO applied: {_done} molecules scored, {_changed} lists changed, {_late} after the budget, {_t.time() - _T0:.0f} s'
    print('own post-processing', _msg); open('/kaggle/working/own_fiora_status.txt', 'w').write(_msg + '\n')
except Exception as _ex:
    print('own post-processing (H-ISO) skipped, submission.csv left as it was:', repr(_ex))
