#!/usr/bin/env bash
# Small previews of a grid video for the docs, by the target's extension:
#   .webp  animated WebP, full 1920 width, 4x speed, 8 fps: ~3.2 MB for an 80 s grid;
#          inline in GitHub's markdown, full color
#   .gif   1280 wide, 8x speed, 5 fps, 256 colors: ~4.9 MB; GIF has no
#          inter-frame compression and 256 colors, so it needs half the pixels
#          and twice the speed of the WebP for a larger file
#   other  H.264 MP4, 1280 wide, 4x speed: ~0.8 MB
#
#   bench/libero_video/preview.sh IN.mp4 OUT.webp|OUT.gif|OUT.mp4
set -euo pipefail
IN=${1:?usage: preview.sh IN.mp4 OUT.webp|OUT.gif|OUT.mp4} OUT=$2
case $OUT in
    *.webp) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/4,fps=8" -c:v libwebp_anim -lossless 0 \
        -quality 70 -compression_level 6 -loop 0 "$OUT" ;;
    *.gif) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/8,fps=5,scale=1280:-1:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=256:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle" \
        "$OUT" ;;
    *) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/4,scale=1280:-2" -an -c:v libx264 -crf 28 \
        -preset slow -pix_fmt yuv420p -r 15 -movflags +faststart "$OUT" ;;
esac
du -h "$OUT"
