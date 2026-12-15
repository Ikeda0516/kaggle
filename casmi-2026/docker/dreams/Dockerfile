# 11-26 H-DREAMSNET (PLAN.md): DreaMS (pluskal-lab, MIT; weights Zenodo 10997887 CC-BY-4.0) needs py3.10+/torch 2.2.1, which the
# casmi:cu128 image (py3.13) cannot hold. Code is pinned to commits; the weights (a Lightning pickle) are NOT in the image: they are
# mounted read-only at run time into a container with --network none (tools/dreams_box.sh), like the lbox runs of public notebooks.
FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime
RUN apt-get update && apt-get install -y --no-install-recommends git libxrender1 libxext6 libsm6 libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "git+https://github.com/roman-bushuiev/dreams_legacy_architectures.git@d35b34b0caee38348098cda852bff30d8b25cd25" \
 && pip install --no-cache-dir "git+https://github.com/pluskal-lab/DreaMS.git@dbec3a0b514a99e5056cfccde4559fda8cfe8129"
RUN python -c "import dreams.api"
