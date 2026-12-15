#!/usr/bin/env python3
"""Our submission notebook (11-16): a public notebook's cells UNCHANGED plus ONE appended cell that post-processes /kaggle/working/submission.csv.
The appended cell carries its code inline (tools/postrank.py's source + a driver), needs no extra dataset, keeps a copy of the untouched
file (submission_before_post.csv) and restores nothing on purpose: on ANY error it leaves submission.csv exactly as the pipeline wrote it.
The kernel metadata keeps the base notebook's inputs, GPU, no internet and image; the kernel is private and under our user.
  mknb.py --base DIR_WITH_IPYNB_AND_METADATA --slug casmi-own-<name> --post window --param b=0.57 --param W=2.69 --out DIR [--user ikeda0516]
Posts: "window" = H-POST1 (tools/postrank.apply: candidates inside the timsTOF mass window first).
Then, by hand or tools: `kaggle kernels push -p DIR`, wait for the run, `kaggle competitions submit ... -k user/slug -v N`.
Tests: tests/test_mknb.py."""

import argparse, ast, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVERS = {
    "window": """
# ---- CASMI own post-processing: the timsTOF mass window first (H-POST1; b = {b}, W = {W} ppm) ----
try:
    import glob as _glob, pandas as _pd
    _tests = [p for p in _glob.glob('/kaggle/input/**/test.parquet', recursive=True) if 'enveda' in p.lower()]
    _sub = _pd.read_csv('/kaggle/working/submission.csv'); _t = _pd.read_parquet(min(_tests, key=len), columns=['molecule_id', 'adduct', 'precursor_mz'])
    _out = apply(_sub, molecule_masses(_t), b={b}, W={W})
    assert list(_out.molecule_id) == list(_sub.molecule_id) and len(_out) == len(_sub) and _out.smiles.str.len().min() > 0
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    print('own post-processing applied:', int((_out.smiles != _sub.smiles).sum()), 'of', len(_sub), 'lists changed')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
""",
    "p5drop": """
# ---- CASMI own post-processing: drop the candidates added after scoring (the P5 tail's generated candidates), refill from the scored ones (EXP-121) ----
try:
    import pandas as _pd
    _sub = _pd.read_csv('/kaggle/working/submission.csv'); _ours = _pd.read_parquet('/kaggle/working/neural_ours.parquet', columns=['molecule_id', 'smiles'])
    _out = apply(_sub[['molecule_id', 'smiles']], _ours)
    assert list(_out.molecule_id) == list(_sub.molecule_id.astype(str)) and len(_out) == len(_sub) and _out.smiles.str.len().min() > 0
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    _msg = ' '.join(map(str, ['applied:', int((_out.smiles != _sub.smiles.astype(str)).sum()), 'of', len(_sub), 'lists changed;',
          int((_out.smiles.str.split(';').str[0] != _sub.smiles.astype(str).str.split(';').str[0]).sum()), 'new rank 1']))
    print('own post-processing', _msg)
    open('/kaggle/working/own_post_status.txt', 'w').write(_msg + '\\n')  # 12-05: readable when the log is not
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
    try:
        open('/kaggle/working/own_post_status.txt', 'w').write('skipped: ' + repr(_e)[:300] + '\\n')
    except Exception:
        pass
""",
    "dual": """
# ---- CASMI own post-processing: chain B (casmi-own-p5d1, from ikeda0516/casmi-dual-b) fused into this list (H-P5FUSE / H-RAWFUSE; k = {k}, w = {w}) ----
try:
    import glob as _glob
    _bnb = sorted(p for d in ('*', '*/*', '*/*/*') for p in _glob.glob('/kaggle/input/' + d + '/casmi_dual_b.ipynb'))
    if _bnb:
        dual('/kaggle/working', _bnb[0], {k}, {w})
    else:
        print('own dual skipped: no B notebook in the inputs')
except Exception as _e:
    print('own dual skipped, submission.csv left as A wrote it:', repr(_e))
""",
    "npblock": """
# ---- CASMI own post-processing: natural-product keys first inside rank 1's formula block of the top 5 (H-NPBLOCK, EXP-071) ----
try:
    import glob as _glob, pandas as _pd
    _kp = [p for p in _glob.glob('/kaggle/input/**/np_keys.parquet', recursive=True) if 'casmi-np-keys' in p]
    _keys = set(_pd.read_parquet(_kp[0]).k.astype(str))
    _sub = _pd.read_csv('/kaggle/working/submission.csv'); _out = apply(_sub, _keys)
    assert list(_out.molecule_id) == list(_sub.molecule_id) and len(_out) == len(_sub) and _out.smiles.str.len().min() > 0
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    print('own post-processing applied:', int((_out.smiles != _sub.smiles).sum()), 'of', len(_sub), 'lists changed')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
""",
    "nplast": """
# ---- CASMI own post-processing: natural-product keys LAST inside rank 1's formula block of the top 5 (H-NPLAST, the reverse of EXP-073) ----
try:
    import glob as _glob, pandas as _pd
    _kp = [p for p in _glob.glob('/kaggle/input/**/np_keys.parquet', recursive=True) if 'casmi-np-keys' in p]
    _keys = set(_pd.read_parquet(_kp[0]).k.astype(str))
    _sub = _pd.read_csv('/kaggle/working/submission.csv'); _out = apply(_sub, _keys, np_first=False)
    assert list(_out.molecule_id) == list(_sub.molecule_id) and len(_out) == len(_sub) and _out.smiles.str.len().min() > 0
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    print('own post-processing applied:', int((_out.smiles != _sub.smiles).sum()), 'of', len(_sub), 'lists changed')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
""",
    "pubex": """
# ---- CASMI own post-processing: the published Enveda examples' structures go to the end of every list (H-PUBEX, PLAN.md 12-08) ----
try:
    import glob as _glob, pandas as _pd, pyarrow.parquet as _pq
    from rdkit import Chem as _Ch, RDLogger as _RL
    _RL.DisableLog('rdApp.*')
    _tr = sorted(p for p in _glob.glob('/kaggle/input/**/train.parquet', recursive=True)
                 if 'molecule-id-mass-spectra' in p.lower() and {{'inchikey14', 'ingest_lib'}} <= set(_pq.read_schema(p).names))
    assert _tr, 'no competition train.parquet with inchikey14 and ingest_lib'
    _ex = _pq.read_table(min(_tr, key=len), columns=['inchikey14'], filters=[('ingest_lib', '=', 'enveda-np-examples')])
    _bad = set(_ex.column('inchikey14').to_pylist()) - {{None, ''}}
    assert 200 <= len(_bad) <= 300, f'expected about 250 example structures, got {{len(_bad)}}'
    _memo = {{}}
    def _k14(_s):
        if _s not in _memo:
            _m = _Ch.MolFromSmiles(_s)
            _memo[_s] = _Ch.MolToInchiKey(_m)[:14] if _m is not None else None
        return _memo[_s]
    _sub = _pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _out, _n = apply(_sub, _bad, _k14)
    assert list(_out.molecule_id) == list(_sub.molecule_id) and len(_out) == len(_sub)
    assert ((_out.smiles.str.len() > 0) | (_sub.smiles.str.len() == 0)).all()
    assert all(sorted(a.split(';')) == sorted([x.strip() for x in b.split(';') if x.strip()][:25]) for a, b in zip(_out.smiles, _sub.smiles) if a)
    _first = int((_out.smiles.str.split(';').str[0] != _sub.smiles.str.split(';').str[0].str.strip()).sum())
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    _msg = f'applied: {{_n}} of {{len(_sub)}} lists changed; {{_first}} new rank 1; {{len(_bad)}} example structures'
    print('own post-processing', _msg)
    open('/kaggle/working/own_post_status.txt', 'w').write(_msg + '\\n')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
    try:
        open('/kaggle/working/own_post_status.txt', 'w').write('skipped: ' + repr(_e)[:300] + '\\n')
    except Exception:
        pass
""",
    "extd": """
# ---- CASMI own post-processing: Source D, the declared extra libraries' structures the chain cannot find (H-EXTLIB, PLAN.md 12-08) ----
try:
    _msg = run('/kaggle/working', '/kaggle/input')
    print('own post-processing', _msg)
    open('/kaggle/working/own_post_status.txt', 'w').write(_msg + '\\n')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
    try:
        open('/kaggle/working/own_post_status.txt', 'w').write('skipped: ' + repr(_e)[:300] + '\\n')
    except Exception:
        pass
""",
    "isdb": """
# ---- CASMI own post-processing: ISDB-LOTUS in-silico spectra re-rank the final 25 (H-ISDB, PLAN.md 12-09) ----
try:
    _msg = run('/kaggle/working', '/kaggle/input')
    print('own post-processing isdb', _msg)
    open('/kaggle/working/own_post_status.txt', 'a').write('isdb ' + _msg + '\\n')
except Exception as _e:
    print('own post-processing isdb skipped, submission.csv left as it was:', repr(_e))
    try:
        open('/kaggle/working/own_post_status.txt', 'a').write('isdb skipped: ' + repr(_e)[:300] + '\\n')
    except Exception:
        pass
""",
}
LIBS = {
    "isdb": "isdb_post.py",
    "extd": "extd.py",
    "pubex": "pubex.py",
    "window": "postrank.py",
    "npblock": "npblock.py",
    "nplast": "npblock.py",
    "p5drop": "p5drop.py",
    "dual": "dualfuse.py",
}
EXTRA_DATA = {
    "dual": ["ikeda0516/casmi-dual-b"],
    "npblock": ["ikeda0516/casmi-np-keys"],
    "nplast": ["ikeda0516/casmi-np-keys"],
    "stack": ["ikeda0516/casmi-stack505-w"],
    "stacknovel": ["ikeda0516/casmi-stack505-w"],
    "stacknovel_ext": ["ikeda0516/casmi-stack505-w"],
    "contrast_ext": ["ikeda0516/casmi-contrast-v1"],
    "contrast_drop_ext": ["ikeda0516/casmi-contrast-v1"],
    "contrast_iso_ext": ["ikeda0516/casmi-contrast-iso"],
    "contrast_iso_drop_ext": ["ikeda0516/casmi-contrast-iso"],
    "ranklab_ext": ["ikeda0516/casmi-ranklab"],
    "extd": ["ikeda0516/casmi-extlib-d"],
    "isdb": ["hemantkumarbk/isdb-np-insilico-msms-library"],
    "pcfwd_ext": ["ikeda0516/casmi-pcfwd"],
}


def netprop_cell():
    """12-11 H-NET3 (PLAN.md): tools/netprop_cell.py runs in a namespace of its own (its names cannot touch the notebook's).

    Put it before extd ("netprop,extd,pubex") and attach nothing: an extra ext_meta.parquet changes which library the
    chain's Stage 7 and extd load (they take the shortest path; PLAN.md 12-11 15:14)."""
    import base64  # noqa: PLC0415
    import lzma  # noqa: PLC0415

    # 12-11 20:01: packed (lzma + b85, as the chain packs its own cells) so that pcfwd_ext + netprop + extd + pubex stays well
    # under 1 MiB; unpacked it is tools/netprop_cell.py byte for byte (tests/test_mknb.py)
    packed = base64.b85encode(lzma.compress((HERE / "netprop_cell.py").read_bytes())).decode("ascii")
    return (
        "# ---- CASMI own post-processing: H-NET3, the test's own spectral network re-ranks the top 5 (PLAN.md 12-11) ----\n"
        "# Past 8.8 h of the session (the chain's clock NB_T0) the cell does nothing, so extd and pubex still finish in time.\n"
        "# The code is tools/netprop_cell.py of the CASMI repo, lzma + b85 packed.\n"
        "import time as _netprop_time\n"
        "try:\n"
        "    _netprop_h = (_netprop_time.time() - float(globals().get('NB_T0', _netprop_time.time()))) / 3600\n"
        "    if _netprop_h > 8.8:\n"
        "        print('own post-processing netprop skipped: the session is at %.2f h' % _netprop_h)\n"
        "    else:\n"
        "        import base64 as _netprop_b64, lzma as _netprop_lzma\n"
        f"        _netprop_src = _netprop_lzma.decompress(_netprop_b64.b85decode({packed!r})).decode('utf-8')\n"
        "        exec(compile(_netprop_src, 'netprop_cell', 'exec'), {'__name__': '__main__'})\n"
        "except Exception as _e:\n"
        "    print('own post-processing netprop skipped, submission.csv left as it was:', repr(_e))\n"
    )

def netlib_cell():
    """12-12 H-NET4 (PLAN.md): netprop with the library's analogs (tools/netlib_cell.py on top of tools/netprop_cell.py). Takes the place of
    "netprop" in the same position and attaches nothing; on any error, or late in the session, it does what netprop does."""
    import base64  # noqa: PLC0415
    import lzma  # noqa: PLC0415

    two = json.dumps([(HERE / f).read_text() for f in ("netprop_cell.py", "netlib_cell.py")])
    packed = base64.b85encode(lzma.compress(two.encode(), preset=9 | lzma.PRESET_EXTREME)).decode("ascii")
    return (
        "# ---- CASMI own post-processing: H-NET4, the test's spectral network and the library's analogs re-rank the top 5 (PLAN.md 12-12) ----\n"
        "# tools/netprop_cell.py and tools/netlib_cell.py of the CASMI repo, lzma + b85 packed. Past 8.8 h of the session it does nothing.\n"
        "import time as _netlib_time\n"
        "try:\n"
        "    _netlib_h = (_netlib_time.time() - float(globals().get('NB_T0', _netlib_time.time()))) / 3600\n"
        "    if _netlib_h > 8.8:\n"
        "        print('own post-processing netlib skipped: the session is at %.2f h' % _netlib_h)\n"
        "    else:\n"
        "        import base64 as _netlib_b64, json as _netlib_json, lzma as _netlib_lzma, types as _netlib_types\n"
        f"        _netlib_src = _netlib_json.loads(_netlib_lzma.decompress(_netlib_b64.b85decode({packed!r})))\n"
        "        _netlib_c = _netlib_types.ModuleType('netprop_cell')\n"
        "        exec(compile(_netlib_src[0], 'netprop_cell', 'exec'), _netlib_c.__dict__)\n"
        "        exec(compile(_netlib_src[1], 'netlib_cell', 'exec'), {'__name__': '__main__', 'C': _netlib_c, 'SESSION_H': _netlib_h})\n"
        "except Exception as _e:\n"
        "    print('own post-processing netlib skipped, submission.csv left as it was:', repr(_e))\n"
    )


# 12-09 H-PCLOUD: the point-cloud forward model's re-rank (tools/pc_post.py); the code (pcfwd.py, pc_post.py), the weights
# (model.pt) and the registered choice (pc_choice.json) come from the private dataset ikeda0516/casmi-pcfwd
PCFWD_CELL = """# ---- CASMI own post-processing: the point-cloud forward model re-ranks the final 25 (H-PCLOUD, PLAN.md 12-09) ----
try:
    import glob as _pg, os as _po, sys as _ps
    _pmk = sorted(_pg.glob('/kaggle/input/**/pc_choice.json', recursive=True), key=len)
    assert _pmk, 'no pc_choice.json among the inputs'
    _pdir = _po.path.dirname(_pmk[0])
    if _pdir not in _ps.path:
        _ps.path.insert(0, _pdir)
    import pc_post as _pp
    _pmsg = _pp.run('/kaggle/working', '/kaggle/input', _pdir)
    print('own post-processing pcfwd', _pmsg)
    open('/kaggle/working/own_post_pcfwd.txt', 'w').write(_pmsg + '\\n')
    open('/kaggle/working/own_post_status.txt', 'a').write('pcfwd ' + _pmsg + '\\n')
except Exception as _e:
    print('own post-processing pcfwd skipped, submission.csv left as it was:', repr(_e))
    try:
        open('/kaggle/working/own_post_pcfwd.txt', 'w').write('skipped: ' + repr(_e)[:300] + '\\n')
        open('/kaggle/working/own_post_status.txt', 'a').write('pcfwd skipped: ' + repr(_e)[:300] + '\\n')
    except Exception:
        pass
"""

# 11-29 H-RANKLAB: the frozen models (dataset: casmi_ranklab.json with lam
# and drop, pkg/casmi/lab/{chem,net,apply}.py, models/<id>/model.pt)
RANKLAB_CELL = """# ---- CASMI own post-processing: H-RANKLAB ----
try:
    import glob as _g, json as _j, os as _o, sys as _s
    import pandas as _pd, torch as _t
    _in = '/kaggle/input'
    _mk = sorted(_g.glob(_in + '/**/casmi_ranklab.json', recursive=True))
    assert _mk, 'no casmi_ranklab.json among the inputs'
    _dir = _o.path.dirname(_mk[0])
    _cfg = _j.load(open(_mk[0]))
    _s.path.insert(0, _o.path.join(_dir, 'pkg'))
    from casmi.lab import apply as _ap
    _tp = _g.glob(_in + '/**/test.parquet', recursive=True)
    _tp = [p for p in _tp if 'molecule-id-mass-spectra' in p.lower()]
    assert _tp, 'no competition test.parquet'
    _c = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities']
    _q = _pd.read_parquet(min(_tp, key=len),
                          columns=_c + ['precursor_mz', 'adduct'])
    _w = '/kaggle/working/'
    _sub = _pd.read_csv(_w + 'submission.csv')
    _ours = _pd.read_parquet(
        _w + 'neural_ours.parquet',
        columns=['molecule_id', 'smiles', 'baseline_rank'])
    _dev = 'cuda' if _t.cuda.is_available() else 'cpu'
    _m = _ap.load(_o.path.join(_dir, 'models'), _dev)
    _out = _ap.rerank(_sub, _ours, _q, _m, float(_cfg['lam']),
                      bool(_cfg['drop']), _dev)
    assert list(_out.molecule_id) == list(_sub.molecule_id)
    assert _out.smiles.str.len().min() > 0
    assert _out.attrs['failed'] <= len(_out) // 10, 'too many failures'
    _sub.to_csv(_w + 'submission_before_post.csv', index=False)
    _out.to_csv(_w + 'submission.csv', index=False)
    print('own post-processing applied:',
          int((_out.smiles != _sub.smiles.astype(str)).sum()),
          'of', len(_sub), 'lists changed')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:',
          repr(_e))
"""


STACK_DRIVER = """
# ---- CASMI own post-processing: H-STACK (EXP-082): the chain's own evidence re-ranks rank 1's formula block (5 listwise MLPs) ----
try:
    import glob as _glob
    _wp = sorted(_glob.glob('/kaggle/input/**/stack505_w.json', recursive=True)); assert _wp, 'no stack505_w.json among the inputs'
    _W = json.load(open(_wp[0]))
    _sub = pd.read_csv('/kaggle/working/submission.csv')
    _d = from_workdir('/kaggle/working', '/kaggle/working/submission.csv', ik14)
    _miss = [f for f in _W["feats"] if not f.endswith("_na") and f not in _d.columns]
    assert not _miss, f"features missing from the chain's files: {_miss[:5]}"          # e.g. no variants/: do not guess
    _out = apply(_sub, _d, _W, X=matrix(_d, _W["feats"]))
    assert list(_out.molecule_id) == list(_sub.molecule_id) and len(_out) == len(_sub) and _out.smiles.str.len().min() > 0
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(_out.smiles, _sub.smiles))     # a permutation of each list
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    print('own post-processing applied:', int((_out.smiles != _sub.smiles).sum()), 'of', len(_sub), 'lists changed;',
          int((_out.smiles.str.split(';').str[0] != _sub.smiles.str.split(';').str[0]).sum()), 'new rank 1')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
"""


# 11-27 H-STACK-NOVEL (PLAN.md): the same cell, but molecules whose rank 1 is a train structure (raw InChIKey14 in the competition's
# train.parquet) are left as the chain wrote them. Without a readable train.parquet the cell refuses (submission unchanged).
STACK_DRIVER_NOVEL = STACK_DRIVER.replace(
    "H-STACK (EXP-082):", "H-STACK-NOVEL (rank 1 in train is kept):"
).replace(
    """    _out = apply(_sub, _d, _W, X=matrix(_d, _W["feats"]))\n""",
    """    import pyarrow.parquet as _pq
    from rdkit import Chem as _Ch
    _T = set()
    for _f in sorted(_glob.glob('/kaggle/input/**/train.parquet', recursive=True)):
        if {'inchikey14', 'ingest_lib'} <= set(_pq.read_schema(_f).names): _T |= set(pd.read_parquet(_f, columns=['inchikey14'])['inchikey14'].dropna().astype(str))
    assert len(_T) > 0, 'no competition train.parquet with inchikey14'
    def _raw14(_s):
        _m = _Ch.MolFromSmiles(_s) if isinstance(_s, str) and _s else None
        return _Ch.MolToInchiKey(_m)[:14] if _m is not None else None
    _keep = {str(_m) for _m, _s in zip(_sub.molecule_id, _sub.smiles.fillna('')) if _raw14(str(_s).split(';')[0].strip()) in _T}
    print('H-STACK-NOVEL: train structures', len(_T), '| molecules kept (rank 1 in train):', len(_keep), 'of', len(_sub))
    _out = apply(_sub, _d, _W, X=matrix(_d, _W["feats"]), keep=_keep)\n""",
)
assert STACK_DRIVER_NOVEL != STACK_DRIVER


# 11-27: the 0.509 notebook alone is 1,037,754 bytes, so the H-STACK-NOVEL cell (16 KB in the notebook JSON) would push the kernel over 1 MiB.
# stacknovel_ext appends only this loader; the code itself (exactly post_cell("stacknovel")) is the file {name} of the private dataset
# ikeda0516/casmi-stack505-w (python -c "import mknb; print(mknb.post_cell('stacknovel', {}), end='')" > DIR/stacknovel_cell.py). Without it the submission is left as the pipeline wrote it.
EXT_CELL = """# ---- CASMI own post-processing: the code of {name} (private dataset ikeda0516/casmi-stack505-w; the kernel must stay < 1 MiB) ----
try:
    import glob as _gx
    _px = sorted(_gx.glob('/kaggle/input/**/{name}', recursive=True)); assert _px, 'no {name} among the inputs'
    exec(compile(open(_px[0]).read(), _px[0], 'exec'), {{}})
except Exception as _ex:
    print('own post-processing skipped, submission.csv left as it was:', repr(_ex))
"""


# 11-28 H-CONTRAST-SUB (PLAN.md): tools/contrast.py + its trained weights come from the private dataset ikeda0516/casmi-contrast-v1
# (contrast.py, model.pt, config.json, casmi_contrast.json = the marker); keep mode, lam = contrast.LAM.
CONTRAST_CELL = """# ---- CASMI own post-processing: H-CONTRAST-SUB (peak cloud <-> atom graph contrastive re-rank of the chain's list, keep mode) ----
try:
    import glob as _glob, os as _os, importlib.util as _ilu, pandas as _pd
    _mk = sorted(_glob.glob('/kaggle/input/**/casmi_contrast.json', recursive=True)); assert _mk, 'no casmi_contrast.json among the inputs'
    _dir = _os.path.dirname(_mk[0]); _spec = _ilu.spec_from_file_location('casmi_contrast', _os.path.join(_dir, 'contrast.py'))
    _ct = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_ct)
    _tp = [p for p in _glob.glob('/kaggle/input/**/test.parquet', recursive=True) if 'molecule-id-mass-spectra' in p.lower()]; assert _tp, 'no competition test.parquet'
    _q = _pd.read_parquet(min(_tp, key=len), columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct'])
    _sub = _pd.read_csv('/kaggle/working/submission.csv'); _ours = _pd.read_parquet('/kaggle/working/neural_ours.parquet', columns=['molecule_id', 'smiles'])
    try:
        import torch as _torch; _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
    except Exception:
        _dev = 'cpu'
    _out = _ct.apply(_sub[['molecule_id', 'smiles']], _ours, _q, _ct.load_all(_dir, device=_dev), lam=_ct.LAM, device=_dev, mode='keep')
    assert list(_out.molecule_id) == list(_sub.molecule_id.astype(str)) and len(_out) == len(_sub) and _out.smiles.str.len().min() > 0
    _sub.to_csv('/kaggle/working/submission_before_post.csv', index=False); _out.to_csv('/kaggle/working/submission.csv', index=False)
    print('own post-processing applied:', int((_out.smiles != _sub.smiles.astype(str)).sum()), 'of', len(_sub), 'lists changed;',
          int((_out.smiles.str.split(';').str[0] != _sub.smiles.astype(str).str.split(';').str[0]).sum()), 'new rank 1')
except Exception as _e:
    print('own post-processing skipped, submission.csv left as it was:', repr(_e))
"""


def source_body(text):
    """11-29 (H-TOOLING): the source from its first statement after the module docstring (found in the syntax tree, so a formatter cannot move it)"""
    nodes = ast.parse(text).body
    if ast.get_docstring(ast.Module(nodes[:1], []), clean=False) is not None:
        nodes = nodes[1:]
    return "".join(text.splitlines(keepends=True)[nodes[0].lineno - 1 :])


def stack_cell(driver=None):
    """11-25 H-STACK-SUB: metric.ik14 + tools/stackfeat.py + tools/stackapply.py inline; the weights (exp/2026-11-25/stack_train.py, 198 KB)
    come from the private dataset ikeda0516/casmi-stack505-w (the kernel source must stay under 1 MB; the 0.505 notebook alone is 0.94 MB)"""

    def body(f):
        return source_body((HERE / f).read_text())

    return (
        "import json\n"
        + body("metric.py")
        + "\n"
        + body("stackfeat.py")
        + "\n"
        + body("stackapply.py")
        + (driver or STACK_DRIVER)
    )


def post_cell(post, params):
    if post == "stack":
        return stack_cell()
    if post == "stacknovel":
        return stack_cell(STACK_DRIVER_NOVEL)
    if post == "stacknovel_ext":
        return EXT_CELL.format(name="stacknovel_cell.py")
    if post == "ranklab_ext":
        return RANKLAB_CELL
    if post == "pcfwd_ext":
        return PCFWD_CELL
    if post == "netprop":
        return netprop_cell()
    if post == "netlib":
        return netlib_cell()
    if post == "contrast_ext":
        return CONTRAST_CELL
    if post in (
        "contrast_iso_ext",
        "contrast_iso_drop_ext",
    ):  # 11-28 H-CONTRAST-ISO: the same cells, weights from casmi-contrast-iso
        return post_cell(post.replace("_iso", ""), params)
    if (
        post == "contrast_drop_ext"
    ):  # 11-28 EXP-118: the research run's list (late candidates dropped)
        return CONTRAST_CELL.replace(
            "keep mode) ----",
            "drop mode: the chain's post-scoring candidates are dropped) ----",
        ).replace("mode='keep'", "mode='drop'")
    if post == "none":
        return "# CASMI own control (11-22): the base notebook unchanged, no post-processing\nprint('own control: no post-processing')\n"
    return source_body((HERE / LIBS[post]).read_text()) + DRIVERS[post].format(
        **params
    )  # the functions, without the module docstring


def build(base_ipynb, base_meta, out, slug, title, user, post, params):
    nb = json.loads(Path(base_ipynb).read_text())
    meta = json.loads(Path(base_meta).read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    posts = post.split(",")  # 11-28 H-COMBO: several cells, in this order
    for p in posts:
        nb["cells"].append(
            dict(
                cell_type="code",
                metadata={},
                outputs=[],
                execution_count=None,
                source=post_cell(p, params).splitlines(keepends=True),
            )
        )
    (out / f"{slug}.ipynb").write_text(json.dumps(nb))
    m = {k: v for k, v in meta.items() if k != "id_no"}
    m.update(
        id=f"{user}/{slug}",
        title=title,
        code_file=f"{slug}.ipynb",
        is_private=True,
        enable_internet=False,
    )
    m["dataset_sources"] = list(m.get("dataset_sources", []))
    for p in posts:
        m["dataset_sources"] += [
            d for d in EXTRA_DATA.get(p, []) if d not in m["dataset_sources"]
        ]
    (out / "kernel-metadata.json").write_text(json.dumps(m, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--post", default="window")
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--user", default="ikeda0516")
    a = ap.parse_args(argv)
    base = Path(a.base)
    ipynb = next(base.glob("*.ipynb"))
    params = dict(p.split("=", 1) for p in a.param)
    build(
        ipynb,
        base / "kernel-metadata.json",
        a.out,
        a.slug,
        a.title or a.slug,
        a.user,
        a.post,
        params,
    )
    print("built", a.out, os.listdir(a.out))


if __name__ == "__main__":
    main()
