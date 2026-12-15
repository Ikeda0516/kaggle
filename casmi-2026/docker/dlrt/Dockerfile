# 11-29 (PLAN.md H-DLRT): the resident container casmi-dlrt on DL-BoxII (tools/dlrt.py). Python for the standby loop, ps and flock for
# tools/gside.sh. torch and RDKit come from the host's read-only venv (~/ntl/.venv) and ~/casmi/pylib, mounted at the same paths.
FROM python:3.13-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends procps rsync && rm -rf /var/lib/apt/lists/*
