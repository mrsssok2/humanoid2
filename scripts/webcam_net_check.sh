#!/usr/bin/env bash
# 14:45 camera / network check (no ROS stack, no GPU, no lock): a listener on UDP 9871 inside the session container
# with the SAME published port as the live session (compose `ports: 9871:9871/udp`), so Windows `body_cam.py --host
# 127.0.0.1` takes exactly the live path. It acks every 30th frame, so the Windows preview shows "rtt ... ms" when
# packets arrive. Prints receiver stats every second and a FINAL line.  scripts/webcam_net_check.sh [SECONDS=90]
set -uo pipefail
cd "$(dirname "$0")/.."
S=${1:-90}; NAME=humanoid2_webcam_net_check
if [ -n "$(timeout 5 docker ps -q --filter name=humanoid)" ]; then echo "a humanoid container is already running"; exit 1; fi
trap 'timeout 20 docker rm -f $NAME >/dev/null 2>&1; exit 130' INT TERM
echo "== listening $S s on udp/9871 (container, published port). Windows: python body_cam.py --camera 0 --host 127.0.0.1"
timeout --kill-after=10 $((S + 30)) docker compose run --rm -T --service-ports --name $NAME sim \
  python3 scripts/landmark_stream.py listen --any --port 9871 --seconds "$S" < /dev/null
timeout 20 docker rm -f $NAME >/dev/null 2>&1 || true
