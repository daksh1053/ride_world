#!/bin/bash
# One aggregated OD file per day: weekday, hour, pickup / drop-off community area, trips.
cd "$(dirname "$0")"
fetch() {
  d=$1; f=day_$d.csv
  [ -s "$f" ] && return
  for try in 1 2 3; do
    timeout 900 curl -s -G "https://data.cityofchicago.org/resource/6dvr-xwnh.csv" \
      --data-urlencode "\$select=date_extract_dow(trip_start_timestamp) as dow, date_extract_hh(trip_start_timestamp) as hh, pickup_community_area as o, dropoff_community_area as d, count(*) as n" \
      --data-urlencode "\$where=trip_start_timestamp between '${d}T00:00:00' and '${d}T23:59:59'" \
      --data-urlencode "\$group=dow,hh,o,d" --data-urlencode "\$limit=500000" -o $f.tmp && [ $(wc -l < $f.tmp) -gt 1000 ] && mv $f.tmp $f && return
  done
}
export -f fetch
for i in $(seq 0 27); do date -d "2025-03-03 + $i day" +%F; done | xargs -P 4 -I{} bash -c 'fetch {}'
ls day_*.csv | wc -l > FETCH_DONE
