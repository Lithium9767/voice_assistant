#!/bin/sh
set -eu
sink=voice_assistant_speaker
attempt=0
while [ "$attempt" -lt 32 ]; do
    id=$(wpctl status -n | awk -v n="$sink" '$0 ~ ("[0-9]+\\. " n "[[:space:]]") {for (i=1;i<NF;i++) if ($(i+1)==n) {gsub(/\\./,"",$i);print $i;exit}}')
    [ -n "$id" ] && break
    attempt=$((attempt+1))
    sleep .15
done
[ -n "$id" ]
# Wake the virtual sink so its volume property can be applied while idle.
pw-record --raw -P '{ stream.capture.sink = true }' --target "$sink" --rate 16000 --channels 1 --format s16 - >/dev/null &
monitor=$!
trap 'kill -INT "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
for attempt in 1 2 3 4 5 6 7 8; do
    wpctl set-volume "$id" 0.75
    sleep .20
    [ "$(wpctl get-volume "$id")" = 'Volume: 0.75' ] && exit 0
done
exit 1
