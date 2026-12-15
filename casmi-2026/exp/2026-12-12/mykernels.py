# 12-12: my 12 most recently run Kaggle notebooks and their status.
from kaggle.api.kaggle_api_extended import KaggleApi
a=KaggleApi(); a.authenticate()
ks=a.kernels_list(mine=True,sort_by="dateRun",page_size=12)
for k in ks:
    r=getattr(k,"ref",None)
    try: s=a.kernels_status(r); s=getattr(s,"status",s)
    except Exception as e: s=type(e).__name__
    print(r, getattr(k,"last_run_time",None), s)
