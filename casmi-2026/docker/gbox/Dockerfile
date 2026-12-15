# 11-24 tools/gbox.sh: casmi:cu128 + the X render libraries RDKit's drawing module needs (datamol imports it)
FROM casmi:cu128
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libxrender1 libxext6 && rm -rf /var/lib/apt/lists/*
USER yuma
