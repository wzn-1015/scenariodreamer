"""Run the existing resumable evaluation independently and record process exits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def status(**fields):
    fields.update(supervisor_pid=os.getpid(), time_unix=time.time())
    temporary = HERE / 'supervisor_status.json.tmp'
    temporary.write_text(json.dumps(fields, indent=2) + '\n', encoding='utf-8')
    temporary.replace(HERE / 'supervisor_status.json')


def main():
    for attempt in range(1, 4):
        failures = [name for name in ('job_failure.json', 'technical_failure.json')
                    if (HERE / name).exists()]
        if failures:
            status(state='needs_diagnosis', failure_files=failures)
            return 1
        with (HERE / 'resume.log').open('a', encoding='utf-8', buffering=1) as log:
            print(f'\nResume attempt {attempt} at {time.ctime()}', file=log, flush=True)
            child = subprocess.Popen(
                [sys.executable, '-u', str(HERE / 'continue_job.py')],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
            while child.poll() is None:
                status(state='running', child_pid=child.pid, attempt=attempt)
                time.sleep(10)
            result = child.returncode
        status(state='completed' if result == 0 else 'process_exited',
               returncode=result, attempt=attempt)
        if result == 0:
            return 0
        failures = [name for name in ('job_failure.json', 'technical_failure.json')
                    if (HERE / name).exists()]
        if failures:
            status(state='needs_diagnosis', returncode=result, failure_files=failures)
            return result
        # Retry abrupt process termination only; scientific exceptions halt above.
        time.sleep(10)
    status(state='retry_limit_reached', returncode=result)
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        status(state='supervisor_error', traceback=traceback.format_exc())
        raise
