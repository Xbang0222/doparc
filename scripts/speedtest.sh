#!/usr/bin/env bash
# Run inside an allocated runtime, not on the laptop. No project data is sent.
set -euo pipefail
destination=${1:-/content/speed.log}
tmp="${destination}.$$.partial"
trap 'rm -f "$tmp"' EXIT
opts=(-fsSL -o /dev/null --max-time 70 --connect-timeout 10)
for i in 1 2 3; do
    curl "${opts[@]}" -w 'down %{http_code} %{time_total} %{size_download} %{speed_download}\n' \
        "https://speed.cloudflare.com/__down?bytes=50000000&round=$i" >> "$tmp" || true
    head -c 20000000 /dev/zero | curl "${opts[@]}" --data-binary @- \
        -w 'up %{http_code} %{time_total} %{size_upload} %{speed_upload}\n' \
        'https://speed.cloudflare.com/__up' >> "$tmp" || true
done
mv "$tmp" "$destination"
cat "$destination"
awk '$2==200 && $1=="down" && $4==50000000{d++} $2==200 && $1=="up" && $4==20000000{u++}
     END{exit !(d && u)}' "$destination"
