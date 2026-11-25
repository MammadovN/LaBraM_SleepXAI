#!/bin/bash
# Waits until experiments/hparam_search.sh has finished, then runs stage 4-6 (main_experiments.sh) and
# stage 7 (xai_experiments.sh). Stops - without starting anything - if the search ended without writing
# results/hparam_search/hparam_table.csv (a failed run), or if a stage fails.
# Usage (detached, survives closing the terminal): see PROGRESS.md; log in runs/queue.log
cd "$(dirname "$0")/.."
T=results/hparam_search/hparam_table.csv
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

search_running() {
  powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'bash\.exe\"?\s+(\S*/)?experiments/hparam_search\.sh\s*$' }).Count" \
    | tr -d '\r' | grep -qv '^0$'
}

log "waiting for experiments/hparam_search.sh"
while search_running; do sleep 300; done
if [ ! -f $T ]; then
  log "hparam_search.sh is no longer running but $T is missing - search failed or was stopped; nothing started"
  exit 1
fi
log "stage 3 done: $(head -2 $T | tail -1)"

log "starting main_experiments.sh (stages 4-6)"
bash experiments/main_experiments.sh || { log "main_experiments.sh FAILED - xai_experiments.sh not started"; exit 1; }
log "starting xai_experiments.sh (stage 7)"
bash experiments/xai_experiments.sh || { log "xai_experiments.sh FAILED"; exit 1; }
log "ALL QUEUED STAGES DONE"
