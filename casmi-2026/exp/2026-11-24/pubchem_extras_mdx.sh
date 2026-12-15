#!/bin/bash
# 11-24 user: large downloads to the lab server. PubChem Extras (CID -> InChIKey / PMID / Patent / SMILES / synonyms, ~17 GB) for
# E-05 (popularity prior) and E-16 (recall beyond 25). The lab server has no internet: download here, push, verify md5, drop the local copy.
set -euo pipefail
ST=/home/yuma/kg/casmi/stage_pubchem; R=/large/GROUP/aaa/mm/data/pubchem_extras; U=https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras
mkdir -p $ST; ssh mdx-cpu "mkdir -p $R"
for f in CID-SMILES.gz CID-Synonym-filtered.gz CID-Patent.gz CID-InChI-Key.gz; do
  curl -sSfL --retry 5 -C - -o $ST/$f $U/$f
  gzip -t $ST/$f
  rsync -a $ST/$f mdx-cpu:$R/$f
  a=$(md5sum < $ST/$f); b=$(ssh mdx-cpu "md5sum < $R/$f")
  [ "$a" = "$b" ] || { echo "MISMATCH $f" >&2; exit 1; }
  rm -f $ST/$f; echo "$(date '+%m-%d %H:%M') $f -> mdx-cpu:$R ($a)"
done
ssh mdx-cpu "du -sh $R; df -h /large | tail -1"
