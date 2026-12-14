"""Continue the authorized evaluation after the generation stage finishes.

This only orchestrates existing stages, never changes scientific settings.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    print('Waiting for the 500-scene paired generation manifest.', flush=True)
    while not (HERE / 'scene_manifest.json').exists():
        if (HERE / 'job_failure.json').exists():
            raise RuntimeError('Generation stopped; inspect job_failure.json before resuming.')
        time.sleep(5)
    with (HERE / 'continuation.log').open('a', encoding='utf-8', buffering=1) as log:
        # Protocol and fingerprints are checked again in every stage. The
        # completed generation is reused and episode records are resumable.
        for stage in ('static', 'closed_loop', 'report'):
            print('Starting stage:', stage, flush=True)
            completed = subprocess.run([sys.executable, '-u', str(HERE / 'run.py'), '--stage', stage],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                print('Stage failed; no automatic scientific changes:', stage, flush=True)
                return completed.returncode
        verified = subprocess.run([sys.executable, '-u', str(HERE / 'check_completion.py')],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if verified.returncode:
            return verified.returncode
    print('All evaluation stages completed. See RESULTS.md.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
