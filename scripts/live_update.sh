#!/usr/bin/env bash
# ADR 0075: refresh prospective events and read any new calls. Never evaluates.
# Needs WRDS (Duo) and the course proxy key in COURSE_API_KEY.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-backtest/bin/python
$PY -B -m quant_ai.call_reader_v3 build --sample live
for i in 1 2 3; do
  $PY -B -m quant_ai.call_study_v2 score --sample live || true
  $PY -B -m quant_ai.call_study_v2 score --sample live --retry-errors || true
done
$PY -B -c "from quant_ai import call_study_v2 as v2, call_reader_v3 as v3
e=v2.events('live'); r=v3.reads(); print(len(e),'events;',e.transcriptid.isin(r.transcriptid).sum(),'read')"
