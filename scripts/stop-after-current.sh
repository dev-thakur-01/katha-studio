#!/bin/bash
# Ask a running scripts/overnight.sh to stop once the current video is finished.
cd "$(dirname "$0")/.." || exit 1
touch workspace/STOP
echo "Stop requested: the queue ends after the current video. Cancel with: rm workspace/STOP"
