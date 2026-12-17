#!/bin/bash
# Make one video from a reference YouTube video, in the background, while the Mac stays awake.
#
#   scripts/make-video.sh <youtube-url> <project-name> ["your tweaks"]
#
# Returns at once and prints where to follow the progress. The project is
# workspace/<project-name>/, and the video ends up in workspace/<project-name>/output/final.mp4.
# Running the same command again resumes where it stopped and never redoes finished work.
#
# Pictures and voice (defaults: real photos only, free Kokoro voice):
#   IMAGES=photos  real photos from Wikimedia Commons and workspace/<name>/media/; nothing drawn
#   IMAGES=local   drawn on this Mac (free, slow)        IMAGES=gemini  drawn by Gemini (paid)
#   VOICE=kokoro   free, on this Mac                      VOICE=gemini   paid
#   e.g. IMAGES=local scripts/make-video.sh <url> my-video
set -u
cd "$(dirname "$0")/.." || exit 1

if [ $# -lt 2 ]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi
URL="$1"
NAME="$(echo "$2" | tr '[:upper:]' '[:lower:]' | sed -e 's/[^a-z0-9]\{1,\}/-/g' -e 's/^-//' -e 's/-$//')"
NOTES="${3:-}"
IMAGES="${IMAGES:-photos}"
VOICE="${VOICE:-kokoro}"

if [ "${KATHA_IN_BACKGROUND:-}" != "1" ]; then
  mkdir -p workspace/_logs
  LOG="workspace/_logs/${NAME}-$(date +%Y%m%d-%H%M).log"
  KATHA_IN_BACKGROUND=1 KATHA_LOG="$LOG" IMAGES="$IMAGES" VOICE="$VOICE" \
    nohup "$0" "$URL" "$NAME" "$NOTES" >>"$LOG" 2>&1 </dev/null &
  echo "Started '$NAME' in the background (images=$IMAGES, voice=$VOICE)."
  echo "Follow it:   tail -f $PWD/$LOG"
  echo "Video:       $PWD/workspace/$NAME/output/final.mp4"
  echo "Stop it:     pkill -f 'katha.*--slug $NAME'"
  exit 0
fi

LOG="$KATHA_LOG"
caffeinate -i -s -w $$ &   # no idle or system sleep while this runs (keep the lid open)
echo "$(date '+%F %T') START $NAME <- $URL (images=$IMAGES voice=$VOICE)"
if .venv/bin/katha make "$URL" --slug "$NAME" --images "$IMAGES" --voice "$VOICE" --notes "$NOTES"; then
  echo "$(date '+%F %T') OK    $NAME -> workspace/$NAME/output/final.mp4"
else
  echo "$(date '+%F %T') FAIL  $NAME (run the same command again to resume)"
fi
