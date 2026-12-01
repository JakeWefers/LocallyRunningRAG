import json
from datetime import datetime
from pathlib import Path
import signal
import subprocess
import sys

import httpx

root = Path(__file__).resolve().parent
results = root / 'results'
results.mkdir(exist_ok=True)

with httpx.Client(base_url='http://127.0.0.1:11434', trust_env=False, timeout=1) as local, (results / 'pressure.jsonl').open('a') as log:
    process = subprocess.Popen([sys.executable, '-B', str(root / 'run_benchmark.py'), *sys.argv[1:]])
    previous = None
    max_pressure = 0
    while True:
        try:
            code = process.wait(timeout=1)
            print('Maximum macOS kernel memory pressure level:', max_pressure or 'unknown', flush=True)
            sys.exit(code)
        except subprocess.TimeoutExpired:
            pass
        try:
            pressure = int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], timeout=1))
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        max_pressure = max(max_pressure, pressure)
        if pressure != previous:
            try:
                loaded = [{'name': m.get('name'), 'bytes': m.get('size')} for m in local.get('/api/ps').raise_for_status().json()['models']]
            except httpx.HTTPError:
                loaded = []
            event = {'at': datetime.now().astimezone().isoformat(), 'pressure': pressure, 'models': loaded}
            log.write(json.dumps(event)+'\n')
            log.flush()
            print('Memory pressure:', pressure, 'Models:', loaded, flush=True)
            previous = pressure
        if pressure >= 4:
            process.send_signal(signal.SIGINT)
            print('Interrupted at critical memory pressure.', flush=True)
            process.wait()
            sys.exit(4)
