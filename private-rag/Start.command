#!/bin/zsh
set -eu
umask 077
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export DO_NOT_TRACK=1 OTEL_SDK_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [[ ! -x .venv/bin/python ]]; then
  print 'The initial setup is missing. Run Setup.command once with internet access.'
  read 'reply?Press Enter to close. '
  exit 1
fi

if ! .venv/bin/python -c 'import httpx; httpx.get("http://127.0.0.1:11434/api/tags", trust_env=False, timeout=3).raise_for_status()' 2>/dev/null; then
  print 'Opening the local Ollama app…'
  open -a Ollama || true
  for attempt in {1..15}; do
    if .venv/bin/python -c 'import httpx; httpx.get("http://127.0.0.1:11434/api/tags", trust_env=False, timeout=2).raise_for_status()' 2>/dev/null; then break; fi
    sleep 1
  done
fi

if .venv/bin/python -c 'import httpx; r=httpx.get("http://127.0.0.1:8766/api/status", trust_env=False, timeout=2); assert r.json().get("offline_only")' 2>/dev/null; then
  open 'http://127.0.0.1:8766'
  exit 0
fi

print '\nLocal Library is starting at http://127.0.0.1:8766'
print 'All chat, embeddings, documents and search stay on this Mac.'
print 'Keep this Terminal window open. Press Control+C here to stop the app.\n'
(sleep 2; open 'http://127.0.0.1:8766') &
exec .venv/bin/python -m local_rag

