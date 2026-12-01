#!/bin/bash
# Runs every line of outputs/lafa/queue.txt ("city policy seed days"), 6 at a time.
cd /home/daksh/Desktop/btp/ride_world
job() {
  set -- $1
  out=outputs/lafa/$1/$2_s$3.csv
  if [ -f "$out" ] && [ $(($(wc -l < "$out") - 1)) -ge $4 ]; then return; fi
  .venv/bin/python scripts/47_lafa_season.py --city $1 --policy $2 --seed $3 --days $4 > outputs/lafa/logs/$1_$2_s$3.log 2>&1
}
export -f job
cat outputs/lafa/queue.txt | xargs -P 6 -I{} bash -c 'job "{}"'
echo ALL_DONE > outputs/lafa/logs/ALL_DONE
