#!/bin/bash
# memwatch-selfkill.sh — on-node memory watchdog.
# Every INTERVAL seconds it reads MemAvailable. Two consecutive readings below
# THRESH_MB kill the named container. GB10 has unified memory: when it runs out
# the whole node hangs, and a watcher on another machine cannot save it.
# Usage: NAME=vllm_ergo_r22 THRESH_MB=4096 nohup setsid bash memwatch-selfkill.sh > /var/tmp/memwatch-$NAME.log 2>&1 &
# Exits by itself once the container is gone. PID file: /var/tmp/memwatch-$NAME.pid
NAME=${NAME:?NAME}; THRESH_MB=${THRESH_MB:-8192}; INTERVAL=${INTERVAL:-2}
echo $$ > /var/tmp/memwatch-$NAME.pid; trap 'rm -f /var/tmp/memwatch-'$NAME'.pid' EXIT
low=0; started=$(date +%s)
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "memwatch start NAME=$NAME THRESH_MB=$THRESH_MB"
while true; do
  sleep $INTERVAL
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    [ $(( $(date +%s) - started )) -gt 120 ] && { log "container gone - exit"; exit 0; }
    continue
  fi
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$a" -lt "$THRESH_MB" ]; then
    low=$((low+1)); log "LOW avail=${a}M ($low)"
    if [ $low -ge 2 ]; then
      log "KILL $NAME avail=${a}M"; docker kill "$NAME" >/dev/null 2>&1; sync
      sleep 5; log "after kill avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)M"; exit 3
    fi
  else
    low=0
  fi
done
