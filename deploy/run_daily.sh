#!/bin/zsh
# 每个交易日美东收盘后运行一次（由 launchd 调用）。日志写入 logs/run_daily_YYYYMMDD.log
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
LOG="logs/run_daily_$(date +%Y%m%d).log"
{
  echo "===== $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
  "$ROOT/.venv/bin/python" -m rule_markets.run_daily
  echo "exit=$?"
} >> "$LOG" 2>&1
