#!/usr/bin/env bash
# Upload a video from the terminal.  Usage: upload.sh <file> [title]
set -euo pipefail
FILE=${1:?usage: upload.sh <file> [title]}
TITLE=${2:-}
curl -s -X POST "${UPLOAD_URL:-http://localhost:8101}/videos" -F "file=@${FILE}" ${TITLE:+-F "title=${TITLE}"}
echo

