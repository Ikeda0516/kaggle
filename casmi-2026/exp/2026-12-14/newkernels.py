# 12-14: public notebooks of the competition run since 12-11 (three sort orders, two pages), with title and votes.
from kaggle.api.kaggle_api_extended import KaggleApi
a=KaggleApi(); a.authenticate(); seen=set()
for sort in ("dateRun","dateCreated","scoreDescending"):
    for p in (1,2):
        try: ks=a.kernels_list(competition="enveda-CASMI26-molecule-id-mass-spectra",sort_by=sort,page=p,page_size=50)
        except Exception as e: print(sort,p,repr(e)[:100]); break
        for k in ks or []:
            r=getattr(k,"ref",None); t=str(getattr(k,"last_run_time",getattr(k,"lastRunTime","")))[:16]
            if r not in seen and t>="2026-12-11": seen.add(r); print(t,r,"|",getattr(k,"title","")[:80],"| votes",getattr(k,"total_votes",getattr(k,"totalVotes","")))
