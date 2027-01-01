#!/bin/bash
# Compile locally, pass a complete image to the Jetson over SSH.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  --reinstall|--check|"") ;;
  *) echo "Usage: $0 [--check|--reinstall]" >&2; exit 2 ;;
esac
pio_bin="$(command -v pio || echo "$HOME/.platformio/penv/bin/pio")"
"$pio_bin" run -d src/mcu -e esp32dev
ssh -T -o ServerAliveInterval=10 turtlebot "cd ~/active_release && python3 -u mcu_update.py ${1:-} -" <src/mcu/.pio/build/esp32dev/firmware.bin
