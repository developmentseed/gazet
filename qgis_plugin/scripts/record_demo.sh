#!/usr/bin/env bash
# Record the plugin demo: real QGIS in a virtual display, driven by demo_driver.py, recorded with ffmpeg.
#
#   qgis_plugin/scripts/record_demo.sh OUT_DIR      # needs xvfb, ffmpeg, qgis; test layers from make_testdata.py
#
# Writes OUT_DIR/NN_step.png screenshots, OUT_DIR/demo.mp4 and OUT_DIR/demo.gif. Models, DuckDB and llama.cpp
# come from ~/.cache/gazet-qgis (the plugin's data folder is linked to it), so nothing is downloaded twice.
set -euo pipefail
OUT=$(realpath -m "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
PLUGIN=$(cd "$HERE/../gazet_qgis" && pwd)
DATA=${GAZET_DATA:-$HOME/.cache/gazet-qgis}
PROFILES=$(mktemp -d "$HOME/.cache/gazet-demo-profiles.XXXX")  # on disk, not /tmp
SIZE=1440x900
DISP=:99
mkdir -p "$OUT" "$PROFILES/profiles/default/python/plugins"
rm -f "$OUT"/*.png "$OUT/done"
ln -s "$PLUGIN" "$PROFILES/profiles/default/python/plugins/gazet_qgis"
ln -s "$DATA" "$PROFILES/profiles/default/gazet"
mkdir -p "$PROFILES/profiles/default/QGIS"
cat > "$PROFILES/profiles/default/QGIS/QGIS3.ini" <<EOF
[PythonPlugins]
gazet_qgis=true
[qgis]
checkVersion=false
showTips340=false
[core]
NewsFeed\\httpsfeedqgisorg\\disabled=true
EOF

Xvfb $DISP -screen 0 ${SIZE}x24 >/dev/null 2>&1 &
XPID=$!
cleanup() { kill "$QPID" "$FPID" 2>/dev/null || true; kill "$XPID" 2>/dev/null || true; rm -rf "$PROFILES"; }
trap cleanup EXIT
sleep 1
unset WAYLAND_DISPLAY  # else Qt picks the desktop's Wayland and the virtual display stays black
export DISPLAY=$DISP QT_QPA_PLATFORM=xcb GAZET_DEMO_OUT="$OUT" GAZET_DEMO_DATA="$DATA/testdata"
ffmpeg -loglevel error -y -f x11grab -framerate 10 -video_size $SIZE -i $DISP -c:v libx264 -preset veryfast \
  -pix_fmt yuv420p "$OUT/demo_raw.mp4" &
FPID=$!
qgis --profiles-path "$PROFILES" --nologo --noversioncheck --code "$HERE/demo_driver.py" >"$OUT/qgis.log" 2>&1 &
QPID=$!
for _ in $(seq 600); do [ -f "$OUT/done" ] && break; kill -0 $QPID 2>/dev/null || break; sleep 1; done
sleep 2
kill -INT $FPID; wait $FPID 2>/dev/null || true
[ -f "$OUT/done" ] || { echo "demo did not finish, see $OUT/qgis.log"; exit 1; }
# Skip QGIS start-up, then a GIF at full size.
ffmpeg -loglevel error -y -ss 4 -i "$OUT/demo_raw.mp4" -c copy "$OUT/demo.mp4"
ffmpeg -loglevel error -y -i "$OUT/demo.mp4" -vf "fps=8,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$OUT/demo.gif"
rm -f "$OUT/demo_raw.mp4" "$OUT/done"
ls -la "$OUT"
