#!/bin/zsh
set -eu
umask 077
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PIP_CACHE_DIR="$PWD/.venv/pip-cache"

print 'One-time setup. This step needs internet; normal use does not.'
if ! command -v python3 >/dev/null; then
  print 'Install Python 3.11 or later, then run this setup again.'
  exit 1
fi
python3 -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11 or later is required"'
[[ -x .venv/bin/python ]] || python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

if ! command -v ollama >/dev/null; then
  print 'Install Ollama from https://ollama.com/download, open it, then run this setup again.'
  exit 1
fi
open -a Ollama || true
for attempt in {1..15}; do
  if .venv/bin/python -c 'import httpx; httpx.get("http://127.0.0.1:11434/api/tags", trust_env=False, timeout=2).raise_for_status()' 2>/dev/null; then break; fi
  sleep 1
done
OLLAMA_HOST=http://127.0.0.1:11434 ollama pull qwen3:4b
OLLAMA_HOST=http://127.0.0.1:11434 ollama pull qwen3-embedding:4b
print '\nSetup complete. You can turn Wi-Fi off and open Start.command.\n'

