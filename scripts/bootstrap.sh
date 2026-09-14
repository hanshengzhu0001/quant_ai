#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Drive uploads may omit Git metadata. Restore the exact upstream checkout
# into a fresh location; never overwrite an existing source tree.
if [ ! -e "${PROJECT_ROOT}/vendor/TradingAgents/.git" ]; then
    if [ -d "${PROJECT_ROOT}/vendor/TradingAgents" ]; then
        echo 'Upstream source exists without Git metadata. Upload with .git metadata or use a Git clone.' >&2
        exit 1
    fi
    git clone --branch v0.3.1 --depth 1 https://github.com/TauricResearch/TradingAgents.git "${PROJECT_ROOT}/vendor/TradingAgents"
fi
python -m pip install --upgrade pip
python -m pip install -e "${PROJECT_ROOT}/vendor/TradingAgents"
python -m pip install -e "${PROJECT_ROOT}[dev]"

python - <<'PY'
import quant_ai
import tradingagents

print(f"quant_ai={quant_ai.__version__}")
print(f"tradingagents={tradingagents.__file__}")
PY
