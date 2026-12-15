"""12-14: does the Kaggle API show which submissions are selected for the final score? (read only)"""
import inspect, pkgutil, importlib
from kaggle.api.kaggle_api_extended import KaggleApi
a = KaggleApi(); a.authenticate()
s = [x for x in a.competition_submissions("enveda-CASMI26-molecule-id-mass-spectra", page_size=20)]
print("fields", [f for f in dir(s[0]) if not f.startswith("_") and not callable(getattr(s[0], f))])
for x in s:
    if x.ref in (59779401, 59828241): print(x.to_dict() if hasattr(x, "to_dict") else vars(x))
import kagglesdk.competitions.types as T
for m in pkgutil.iter_modules(T.__path__):
    src = inspect.getsource(importlib.import_module("kagglesdk.competitions.types." + m.name))
    for i, l in enumerate(src.splitlines()):
        if "select" in l.lower(): print(m.name, i, l.strip()[:150])
from kagglesdk.competitions.types.competition_enums import SubmissionGroup
print(inspect.signature(a.competition_submissions)); print([g.name for g in SubmissionGroup])
for g in (SubmissionGroup.SUBMISSION_GROUP_SELECTED, SubmissionGroup.SUBMISSION_GROUP_ALL):
    r = a.competition_submissions("enveda-CASMI26-molecule-id-mass-spectra", group=g, page_size=20)
    print("==", g.name, len(r)); [print("  ", x.ref, x.public_score, x.url.split("/")[-1].split("?")[0]) for x in r]
