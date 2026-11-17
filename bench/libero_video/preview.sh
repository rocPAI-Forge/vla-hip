#!/usr/bin/env bash
# Small previews of a grid video for the docs, by the target's extension:
#   .webp  animated WebP, full 1920 width, 4x speed, 8 fps: ~3.2 MB for an 80 s grid;
#          inline in GitHub's markdown, full color
#   .gif   960 wide, 8x speed, 5 fps, 128 colors with ordered dithering: ~2.2 MB;
#          GIF has no inter-frame compression and 256 colors at most, so it needs
#          half the width and twice the speed of the WebP; for slides and mail
#   other  H.264 MP4, 1280 wide, 4x speed: ~0.8 MB
# SPEED overrides the speed-up (the G1 grid of bench/gr00t_sonic_grid.py: SPEED=2, 3.7 MB WebP).
#
#   [SPEED=N] bench/libero_video/preview.sh IN.mp4 OUT.webp|OUT.gif|OUT.mp4
set -euo pipefail
IN=${1:?usage: preview.sh IN.mp4 OUT.webp|OUT.gif|OUT.mp4} OUT=$2
case $OUT in
    *.webp) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/${SPEED:-4},fps=8" -c:v libwebp_anim -lossless 0 \
        -quality 70 -compression_level 6 -loop 0 "$OUT" ;;
    *.gif) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/${SPEED:-8},fps=5,scale=960:-1:flags=lanczos,split[a][b];\
[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
        "$OUT" ;;
    *) ffmpeg -v error -y -i "$IN" -vf "setpts=PTS/${SPEED:-4},scale=1280:-2" -an -c:v libx264 -crf 28 \
        -preset slow -pix_fmt yuv420p -r 15 -movflags +faststart "$OUT" ;;
esac
du -h "$OUT"
