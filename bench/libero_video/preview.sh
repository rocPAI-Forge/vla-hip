#!/usr/bin/env bash
# Small previews of a grid video for the docs: a 4x-speed 1280-wide H.264 MP4 (~1 MB
# for an 80 s grid) and, with a .gif target, an 8x-speed 960-wide GIF (~2 MB; GIF
# has no inter-frame compression, so at full size and speed it is twice the MP4).
#
#   bench/libero_video/preview.sh IN.mp4 OUT.mp4|OUT.gif
set -euo pipefail
IN=${1:?usage: preview.sh IN.mp4 OUT.mp4|OUT.gif} OUT=$2
case $OUT in
    *.gif) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/8,fps=5,scale=960:-1:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
        "$OUT" ;;
    *) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/4,scale=1280:-2" -an -c:v libx264 -crf 28 \
        -preset slow -pix_fmt yuv420p -r 15 -movflags +faststart "$OUT" ;;
esac
du -h "$OUT"
