# 11-24 (user request): submit the newest version of the public notebook heliosli/public-inference-pipeline-v4-final (Public 0.508) as is, via tools/autosub.py.
import sys

sys.path.insert(0, "tools")
from kaggle.api.kaggle_api_extended import KaggleApi
import autosub as A

api = KaggleApi()
api.authenticate()
ref = "heliosli/public-inference-pipeline-v4-final"
v = A.version(api, ref)
print("version", v, flush=True)
msg = f"Notebook Public Inference Pipeline v4 Final (user request 11-24; heliosli/public-inference-pipeline-v4-final v{v}, public 0.508)"
print("refusal:", A.api_refusal(ref, v, msg))
