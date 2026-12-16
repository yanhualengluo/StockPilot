#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD/.runtime
mkdir -p "$root"/{ops,logs,dl}
export STOCKPILOT_LOG=$root/logs/stockpilot.jsonl SINCE_DB=$root/logs/sincedb ES_URL=http://127.0.0.1:19257
touch "$STOCKPILOT_LOG"
version=8.17.4
for name in elasticsearch logstash kibana; do
 if [[ ! -x "$root/ops/$name-$version/bin/$name" ]];then
   url=https://artifacts.elastic.co/downloads/$name/$name-$version-linux-x86_64.tar.gz
   curl -fsSL --retry 3 "$url.sha512" -o "$root/dl/$name.sha512"
   curl -fsSL --retry 3 "$url" -o "$root/dl/$name.tar.gz"
   echo "$(cut -d' ' -f1 "$root/dl/$name.sha512")  $root/dl/$name.tar.gz" |sha512sum -c -
   tar -xzf "$root/dl/$name.tar.gz" -C "$root/ops"
 fi
done
pids=()
stop_stack(){ kill -TERM "${pids[@]}" 2>/dev/null || true;wait || true; }
trap stop_stack EXIT
trap 'exit 130' INT TERM
ES_JAVA_OPTS='-Xms768m -Xmx768m -XX:ActiveProcessorCount=3' "$root/ops/elasticsearch-$version/bin/elasticsearch" -Enetwork.host=127.0.0.1 -Ehttp.port=19257 -Etransport.port=19357 -Ediscovery.type=single-node -Expack.security.enabled=false -Expack.ml.enabled=false -Eingest.geoip.downloader.enabled=false -Ecluster.name=stockpilot > "$root/logs/es.log" 2>&1 &
pids+=("$!")
for _ in $(seq 1 150);do
 if curl --noproxy '*' -fs "$ES_URL" >/dev/null;then break;fi
 kill -0 "${pids[0]}" || { tail -16 "$root/logs/es.log";exit 1; }
 sleep 1
done
curl --noproxy '*' -fs "$ES_URL" >/dev/null
"$root/ops/kibana-$version/bin/kibana" --server.host=127.0.0.1 --server.port=15657 --elasticsearch.hosts="[\"$ES_URL\"]" --telemetry.enabled=false --newsfeed.enabled=false --xpack.fleet.isAirGapped=true > "$root/logs/kibana.log" 2>&1 &
pids+=("$!")
LS_JAVA_OPTS='-Xms384m -Xmx512m -XX:ActiveProcessorCount=2' "$root/ops/logstash-$version/bin/logstash" -w 1 -f "$PWD/ops/logstash.conf" --api.http.host 127.0.0.1 --api.http.port 19657 >"$root/logs/logstash.log" 2>&1 &
pids+=("$!")
printf '%s\n' "${pids[@]}" > "$root/logs/elk.pids"
wait -n
