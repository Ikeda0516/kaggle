#!/bin/bash
# H-TOOLING (11-29): build the next image under a temporary tag and compare before casmi:cu128 moves (user 11-29: 「試してから casmi:cu128 を更新」).
#   image_next.sh build     docker build -> casmi:cu128-next; the pip freeze difference must be additions only
#   image_next.sh adopt     refuse unless `build` passed for this very image and the full tests passed on it; the old image stays as casmi:cu128-prev
set -u; R=/mnt/c/Users/xlq/large/kg/casmi; L=$R/logs/tooling; mkdir -p "$L"; cd "$R" || exit 1
fz() { docker run --rm --pull=never "$1" bash -c 'pip freeze 2>/dev/null | LC_ALL=C sort'; }
case "${1:-}" in
build)
  (cd docker/casmi && docker build -q -t casmi:cu128-next .) || exit 1
  fz casmi:cu128 > "$L/freeze_now.txt" && fz casmi:cu128-next > "$L/freeze_next.txt" || exit 1
  gone=$(LC_ALL=C comm -23 "$L/freeze_now.txt" "$L/freeze_next.txt"); new=$(LC_ALL=C comm -13 "$L/freeze_now.txt" "$L/freeze_next.txt")
  echo "added:"; echo "$new"; [ -z "$gone" ] || { echo "REFUSED, changed or removed:"; echo "$gone"; rm -f "$L/image_next.ok"; exit 1; }
  a=$(docker run --rm --pull=never casmi:cu128 bash -c 'id -un; python --version; echo $PATH'); b=$(docker run --rm --pull=never casmi:cu128-next bash -c 'id -un; python --version; echo $PATH')
  [ "$a" = "$b" ] || { echo "REFUSED: user, python or PATH differ"; exit 1; }
  docker image inspect --format '{{.Id}}' casmi:cu128-next > "$L/image_next.ok"; echo "additions only: $(cat "$L/image_next.ok")";;
adopt)
  id=$(docker image inspect --format '{{.Id}}' casmi:cu128-next) && [ "$id" = "$(cat "$L/image_next.ok" 2>/dev/null)" ] || { echo "REFUSED: run build first"; exit 1; }
  [ "$(cat "$L/image_next.tested" 2>/dev/null)" = "$id" ] || { echo "REFUSED: the full tests did not pass on this image (image_next.sh test)"; exit 1; }
  docker tag casmi:cu128 casmi:cu128-prev && docker tag casmi:cu128-next casmi:cu128 && echo "casmi:cu128 -> $id (before: casmi:cu128-prev)";;
test)
  id=$(docker image inspect --format '{{.Id}}' casmi:cu128-next) || exit 1; rm -f "$L/image_next.tested"
  CASMI_IMG=casmi:cu128-next bash tools/dock.sh run python -m pytest -q -p no:cacheprovider tests > "$L/image_next_tests.log" 2>&1; rc=$?; tail -3 "$L/image_next_tests.log"
  [ $rc = 0 ] && echo "$id" > "$L/image_next.tested"; exit $rc;;
*) echo "usage: image_next.sh build | test | adopt"; exit 2;;
esac
