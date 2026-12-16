# 12-12: how many CV answers are in the train structures, the sim-strict structures and the pool db (DL-BoxII)
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
import sys,os,json
sys.path[:0]=["src","tools","exp/2026-12-03","exp/2026-12-04","exp/2026-12-08","exp/2026-12-09","exp/2026-12-11"]
import numpy as np, pandas as pd
import allnb_hold as H
from stagewise import answers_of
W=os.path.expanduser("~/kg/casmi/")
st=pd.read_parquet(W+"work_sim10k_strict/structs.parquet"); print(st.columns.tolist(), len(st)); k=st.ik14c.astype(str)
sim=k.str.contains("#"); print("rows with #sim",int(sim.sum()))
base=pd.read_parquet(W+"work/structs.parquet"); bk=set(base.ik14c.astype(str)); sk=set(k.str.split("#").str[0])
m=np.load(W+"work_sim10k_strict/train_meta.npz"); print({x:m[x].shape for x in m.files})
n0=np.load(W+"work/train_meta.npz")["struct"].shape[0]; print("real spectra",n0,"total",m["struct"].shape[0])
z=np.load(W+"work/pool/db_v2.npz"); print({x:z[x].shape for x in z.files}); db=set(z["key"].astype(str).tolist())
for s in ("np2b2f","np3","nk2f","nkf","ev250"):
    a=answers_of(s); v=[str(x) for x in a.values()]
    print(s,len(v),"key e.g.",v[0],"| in train structs",sum(x in bk for x in v),"| in sim-strict structs",sum(x in sk for x in v),"| in pool db",sum(x in db for x in v))
