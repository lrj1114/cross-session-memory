"""Detached transfer supervisor. No passwords in arguments or logs."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
lock = (AUDIT/'job.lock').open('a')
try:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit('Another download supervisor is already running')


def state(stage, **extra):
    value = dict(stage=stage, pid=os.getpid(), attempt=attempt,
                 updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 **extra)
    tmp = AUDIT/'background-job.tmp'
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(AUDIT/'background-job.json')


attempt = 0
while True:
    attempt += 1
    state('running')
    with (AUDIT/'background.log').open('a') as log:
        log.write('\nTransfer attempt '+str(attempt)+'\n')
        log.flush()
        process = subprocess.Popen(
            [sys.executable, '-u', str(ROOT/'scripts/download_original_recordings.py')],
            cwd=str(ROOT), stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT)
        state('running', child_pid=process.pid)
        code = process.wait()
    if code == 0:
        status = json.loads((AUDIT/'status.json').read_text())
        if status.get('stage') == 'complete' and len(status.get('verified_sessions', [])) == 26:
            state('complete', verified_sessions=26)
            break
    delay = min(600, 30 * 2**min(attempt-1, 5))
    state('retry_wait', last_exit_code=code, retry_delay_seconds=delay)
    time.sleep(delay)
