#!/usr/bin/env bash
# Register the daily report as a launchd agent.
#
#   ./schedule_macos.sh            # every day at 08:15 local time
#   ./schedule_macos.sh 09 00      # different time (HH MM)
#   ./schedule_macos.sh --remove   # unload and delete
#
# 08:15 Brisbane is ~2h after the US close in northern summer (16:00 EDT =
# 06:00 AEST next day) and ~1h in winter (16:00 EST = 07:00 AEST) — both are
# clear of the 16:15 ET settle buffer the script itself enforces.
#
# The plist is generated from this file's actual location, so the repo can be
# moved without hand-editing paths (unlike the committed com.zoez.*.plist,
# which has /Users/zoez/... baked in).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABEL="com.zoez.cta-replicator"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if [[ "${1:-}" == "--remove" ]]; then
    launchctl unload "$PLIST" 2>/dev/null || true
    rm -f "$PLIST"
    echo "Removed $LABEL."
    exit 0
fi

HOUR="${1:-8}"
MIN="${2:-15}"
PYTHON="$ROOT/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "venv not found at $PYTHON" >&2
    echo "run: python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt" >&2
    exit 1
fi

mkdir -p "$ROOT/reports" "$HOME/Library/LaunchAgents"

cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$PYTHON</string>
        <string>$ROOT/cta_replicator.py</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$ROOT</string>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>$HOUR</integer>
        <key>Minute</key>
        <integer>$MIN</integer>
    </dict>
    <key>StandardOutPath</key>
    <string>$ROOT/reports/scheduled.log</string>
    <key>StandardErrorPath</key>
    <string>$ROOT/reports/scheduled.err</string>
</dict>
</plist>
PLIST_EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"

printf "Registered %s — daily at %02d:%02d.\n" "$LABEL" "$HOUR" "$MIN"
echo "  log:    $ROOT/reports/scheduled.log"
echo "  test:   launchctl start $LABEL"
echo "  status: launchctl list | grep ${LABEL}"
