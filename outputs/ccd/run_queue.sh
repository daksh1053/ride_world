#!/bin/bash
# Runs every line of outputs/ccd/${QUEUE:-queue.txt} ("city policy seed days"), 6 at a time; skips finished runs.
cd /home/daksh/Desktop/btp/ride_world
job() {
  set -- $1
  out=outputs/ccd/$1/$2_s$3.csv
  if [ -f "$out" ] && [ $(($(wc -l < "$out") - 1)) -ge $4 ]; then return; fi
  .venv/bin/python scripts/49_ccd_season.py --city $1 --policy $2 --seed $3 --days $4 > outputs/ccd/logs/$1_$2_s$3.log 2>&1
}
export -f job
cat outputs/ccd/${QUEUE:-queue.txt} | xargs -P ${PAR:-6} -I{} bash -c 'job "{}"'
echo done > outputs/ccd/logs/${DONE:-ALL_DONE}
