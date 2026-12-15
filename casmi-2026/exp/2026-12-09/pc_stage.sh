#!/bin/bash
# 12-09 H-PCLOUD / H-PCISO (PLAN.md): stage the private dataset ikeda0516/casmi-pcfwd from a registered CV's choice and upload it.
# usage: bash exp/2026-12-09/pc_stage.sh [CV json on DL-BoxII, default kg/casmi/work/pc/pc_cv.json] [create|version] [TAG W]
#   TAG W: a model and weight the registered rule chose outside the CV's own choice (12-09 H-PCISO: pciso_ctl 2.0)
# The dataset holds pcfwd.py, pc_post.py (the cell's code), model.pt (the chosen model) and pc_choice.json (tag, w, verdict).
set -euo pipefail
R=/mnt/c/Users/xlq/large/kg/casmi
CV=${1:-kg/casmi/work/pc/pc_cv.json}
MODE=${2:-create}
TAG_SET=${3:-}
W_SET=${4:-}
S=/home/yuma/kg/casmi/work/kds/casmi-pcfwd
mkdir -p $S
scp -q dlbox:$CV $S/cv.json
TAG=${TAG_SET:-$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1]))['choice']['arm'])" $S/cv.json)}
scp -q dlbox:kg/casmi/work/pc/$TAG/model.pt $S/model.pt
cp $R/tools/pcfwd.py $R/tools/pc_post.py $S/
python3 -I - $S "$TAG" "$W_SET" <<'PY'
import json, sys
from pathlib import Path
s = Path(sys.argv[1])
cv = json.loads((s / "cv.json").read_text())
ch = cv["choice"]
tag, w = sys.argv[2], (float(sys.argv[3]) if sys.argv[3] else float(ch["w"]))
if tag != ch["arm"] or w != float(ch["w"]):  # chosen by the registered rule outside the CV's own choice: its own hold at w
    hold = {c: dict(d=v["table"][str(w)]["hold"]["d"], se=v["table"][str(w)]["hold"]["se"]) for c, v in cv["arms"][tag].items()}
    verdict = "chosen by the registered rule outside the CV's choice (" + ch["arm"] + ": " + str(cv.get("verdict")) + ")"
else:
    hold, verdict = {c: dict(d=v["d"], se=v["se"]) for c, v in ch["hold"].items()}, cv.get("verdict")
(s / "pc_choice.json").write_text(json.dumps(dict(tag=tag, w=w, verdict=verdict, note=cv.get("note"), hold=hold), indent=1))
(s / "dataset-metadata.json").write_text(json.dumps({"title": "casmi-pcfwd", "id": "ikeda0516/casmi-pcfwd",
                                                     "licenses": [{"name": "CC-BY-NC-4.0"}]}))
print("staged", sorted(p.name for p in s.iterdir()), (s / "pc_choice.json").read_text())
PY
rm -f $S/cv.json
cd $R
if [ "$MODE" = create ]; then
  timeout 900 tools/dock.sh run kaggle datasets create -p $S 2>&1 | grep -v outdated | tail -3
else
  timeout 900 tools/dock.sh run kaggle datasets version -p $S -m "pcfwd $(date '+%m-%d %H:%M')" 2>&1 | grep -v outdated | tail -3
fi
