#!/bin/bash
# 11-20 H-ICEFT: the training environment for ms-pred (installs packages only; no ms-pred code runs here)
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
set -x
cd /var/tmp/casmi_base || exit 1
U=~/.local/bin/uv; P=env_mspred/bin/python
$U venv --python 3.11 env_mspred
$U pip install --python $P torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
$U pip install --python $P dgl -f https://data.dgl.ai/wheels/torch-2.6/cu124/repo.html
$U pip install --python $P torch_scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
$U pip install --python $P pytorch-lightning==2.6.6 rdkit==2025.3.6 h5py pandas numpy scipy einops pygmtools pyyaml tqdm networkx
$P -c "import torch, dgl, torch_scatter, pytorch_lightning, rdkit; print(torch.__version__, dgl.__version__, rdkit.__version__, torch.cuda.is_available())"
echo ENV_DONE > env_mspred.done
