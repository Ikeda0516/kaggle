# CASMI (11-16): the NTL image (Python 3.13.5, torch 2.11.0+cu128, pandas, pyarrow, scikit-learn, lightgbm) + RDKit pinned to the metric's
# version (Evaluation page: "RDKit's tautomer canonicalization (pinned at 2026.03.3)"). Add packages here only after checking version and source.
FROM ntl:cu128
RUN pip install --no-cache-dir rdkit==2026.3.3 && python -c "import rdkit; print(rdkit.__version__)"
# 11-29 (H-TOOLING): uv, and the development tools of pyproject.toml (group "tools"; the file comes from `uv export`, see docs/tooling.md).
# Only additions: the packages above keep their versions (pyproject's constraint-dependencies; the lines the image has already
# are skipped, the rest is installed without dependency resolution; tools/image_next.sh compares before the tag moves).
RUN pip freeze | grep -E '^[A-Za-z0-9_.-]+==' > /tmp/constraints.txt
COPY requirements-tools.txt /tmp/requirements-tools.txt
USER root
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends make && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --root-user-action=ignore uv==0.13.10 \
 && { grep -vixF -f /tmp/constraints.txt /tmp/requirements-tools.txt || true; } > /tmp/new.txt \
 && uv pip install --system --no-cache --no-deps -r /tmp/new.txt
USER yuma
