#!/bin/bash
# Make one video per line of a queue file, unattended, while the Mac stays awake.
#
#   scripts/overnight.sh queue.txt                 # run in this terminal
#   nohup scripts/overnight.sh queue.txt &          # keeps running if the terminal is closed
#
# queue.txt: one video per line, "URL | your tweaks" (tweaks optional, # starts a comment).
# Re-running the same queue resumes unfinished videos and skips finished ones.
# Providers default to the free local ones; override e.g. IMAGES=gemini scripts/overnight.sh q.txt
#
# To stop after the video that is being made now:  scripts/stop-after-current.sh
# (creates workspace/STOP; the run ends before starting the next video and lets the Mac sleep).
# Start again later with the same command; it resumes where it stopped.
set -u
cd "$(dirname "$0")/.." || exit 1
QUEUE="${1:-queue.txt}"
IMAGES="${IMAGES:-local}"
VOICE="${VOICE:-kokoro}"
STOP_FILE="workspace/STOP"
LOG="workspace/_logs/overnight-$(date +%Y%m%d-%H%M).log"
mkdir -p workspace/_logs
rm -f "$STOP_FILE"   # a leftover stop request from an earlier run must not stop this one
[ -f "$QUEUE" ] || { echo "Queue file not found: $QUEUE"; exit 1; }

# Keep the Mac and its display awake for as long as this script runs: local image generation
# on the GPU stalls (Metal GPU timeout) if the Mac sleeps mid-picture.
caffeinate -d -i -s -w $$ &

echo "$(date '+%F %T') overnight run started: $QUEUE (images=$IMAGES voice=$VOICE)" | tee -a "$LOG"
while IFS='|' read -r url notes || [ -n "$url" ]; do
  url="$(echo "$url" | xargs)"
  notes="$(echo "${notes:-}" | sed -e 's/^ *//' -e 's/ *$//')"
  if [ -z "$url" ] || [ "${url:0:1}" = "#" ]; then continue; fi
  if [ -f "$STOP_FILE" ]; then
    rm -f "$STOP_FILE"
    echo "$(date '+%F %T') STOPPED before $url (stop requested). Re-run the queue to continue." | tee -a "$LOG"
    exit 0
  fi
  echo "$(date '+%F %T') START $url" | tee -a "$LOG"
  if .venv/bin/katha --log-file "$LOG" make "$url" --images "$IMAGES" --voice "$VOICE" --notes "$notes" </dev/null; then
    echo "$(date '+%F %T') OK    $url" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAIL  $url (re-run the queue to resume it)" | tee -a "$LOG"
  fi
done < "$QUEUE"
echo "$(date '+%F %T') overnight run finished. Log: $LOG" | tee -a "$LOG"
