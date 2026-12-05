"""Resumable chunked downloader for public Google Drive files (v2).

Improvements over v1:
  - short connect/read timeouts so hung proxy connections fail fast
  - per-chunk retry with tiny backoff
  - live speed + ETA reporting
  - safe fallback when server ignores the Range header
"""
import os
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
BASE = ("https://drive.usercontent.google.com/download"
        "?id={fid}&export=download&confirm=t")


def get_total(fid, log):
    s = requests.Session()
    r = s.get(BASE.format(fid=fid), stream=True, timeout=(15, 45))
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    if "text/html" in ctype:
        raise RuntimeError("Got HTML instead of file content (quota/permission page).")
    total = int(r.headers["Content-Length"])
    log(f"total size = {total} bytes ({total/1e9:.2f} GB)")
    r.close()
    return total


def fetch_range(fid, a, b, dest, log):
    want = b - a
    if os.path.exists(dest) and os.path.getsize(dest) == want:
        return True
    tmp = dest + ".tmp"
    for attempt in range(6):
        try:
            headers = {"Range": f"bytes={a}-{b-1}"}
            r = requests.get(BASE.format(fid=fid), headers=headers,
                             stream=True, timeout=(15, 45))
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            written = 0
            with open(tmp, "wb") as f:
                for piece in r.iter_content(1024 * 256):
                    f.write(piece)
                    written += len(piece)
                    if written > want:  # server ignored Range and streams whole file
                        raise RuntimeError("server ignored Range header")
            if os.path.getsize(tmp) != want:
                raise RuntimeError(f"short read {os.path.getsize(tmp)} != {want}")
            os.replace(tmp, dest)
            return True
        except Exception as e:
            if attempt == 5:
                log(f"FAILED range {a}-{b}: {e}")
                return False
            time.sleep(1 + attempt)
    return False


def download(fid, out_path, threads=8, log=print):
    total = get_total(fid, log)
    chunk_dir = out_path + "_chunks"
    os.makedirs(chunk_dir, exist_ok=True)
    n_chunks = (total + CHUNK - 1) // CHUNK
    tasks = []
    for i in range(n_chunks):
        a, b = i * CHUNK, min((i + 1) * CHUNK, total)
        tasks.append((i, a, b, os.path.join(chunk_dir, f"{i:06d}.bin")))

    have = sum(1 for t in tasks
               if os.path.exists(t[3]) and os.path.getsize(t[3]) == t[2] - t[1])
    todo = [t for t in tasks if not (os.path.exists(t[3]) and
                                     os.path.getsize(t[3]) == t[2] - t[1])]
    log(f"{n_chunks} chunks total, {have} done, {len(todo)} to fetch")
    if not todo:
        log("nothing to fetch, assembling")
    cursor = {"i": 0}
    lock = threading.Lock()
    done = {"n": 0}
    t0 = time.time()
    failed = []

    def worker():
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            ok = fetch_range(fid, t[1], t[2], t[3], log)
            with lock:
                if ok:
                    done["n"] += t[2] - t[1]
                else:
                    failed.append(t)

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(15)
        el = max(time.time() - t0, 1e-6)
        sp = done["n"] / 1e6 / el
        left = (len(todo) * CHUNK - done["n"]) / 1e6
        eta = left / sp / 60 if sp > 0.01 else -1
        log(f"{done['n']/1e9:.2f} GB this run  {sp:.2f} MB/s  "
            f"eta {eta:.0f} min" if eta >= 0 else
            f"{done['n']/1e9:.2f} GB this run  {sp:.2f} MB/s")
    if failed:
        raise RuntimeError(f"{len(failed)} chunks failed; rerun to resume")
    if not os.path.exists(out_path) or os.path.getsize(out_path) != total:
        log("assembling final file...")
        with open(out_path, "wb") as out:
            for i, a, b, p in tasks:
                with open(p, "rb") as f:
                    while True:
                        buf = f.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
    assert os.path.getsize(out_path) == total, "final size mismatch"
    log(f"DONE -> {out_path} ({os.path.getsize(out_path)} bytes)")
    return out_path


if __name__ == "__main__":
    fid, out_path = sys.argv[1], sys.argv[2]
    nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(fid, out_path, threads=nthr, log=log)
