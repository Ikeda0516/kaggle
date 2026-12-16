# 12-12: a look at the CV sets (shape, instrument, adducts, spectra per molecule) and the args of seven fingerprint models (DL-BoxII)
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
import pandas as pd, numpy as np, json, os
B="/var/tmp/casmi_base/in/"
for s in ("np2b2f","np3","nk2f","nkf","ev250"):
    t=pd.read_parquet(B+s+"_comp/test.parquet"); print(s,t.shape)
    if s=="np2b2f": print(t.dtypes.to_string()); print(t.iloc[0].to_string()[:900])
    print("  inst",t.filter(like="instr").iloc[:,0].astype(str).str.lower().value_counts().head(4).to_dict(),"| adduct",t.adduct.value_counts().head(6).to_dict(),"| per mol",t.groupby("molecule_id").size().describe()[["50%","max"]].tolist())
W=os.path.expanduser("~/kg/casmi/")
import torch
for p in ("work_p10k/fp/frbig2_e12","work_p10k/fp/frpcm_e8","work_p10k/fp/fl_big_pcm_e12","work_p10k/fp/gft_d384_ft2","work_p10k/fp/pc_d384_e8r","work_p10k/fp/hy_d384_ft2","work_p10k/fp/fgpm_big_e12"):
    a=json.load(open(W+p+"/args.json")); print(p,{k:v for k,v in a.items() if v not in (None,False,0,0.0) and k not in("cmd","gen_file")})
