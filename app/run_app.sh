#!/usr/bin/env bash
# Start the Laya web interface. Local only by default; pass --lan to make it reachable from your wifi.
cd "$(dirname "$0")/.." && exec .venv/bin/python app/laya_app.py "$@"
