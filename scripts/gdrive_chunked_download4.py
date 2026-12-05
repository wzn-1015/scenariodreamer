"""Chunked resumable Google Drive downloader (v4).

Adds a per-request progress guard on top of v3: if a streaming response stops
delivering bytes for `IDLE_SECONDS` the request is aborted and retried, which
recycles half-dead proxy connections instead of letting them crawl.
"""
import os
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
IDLE_SECONDS = 40
STALL_SECONDS = 100
BASE = ("https://drive.usercontent.google.com/download"
        "?id={fid}&export=download&confirm=t")


def get_total(fid, log):
    s = requests.Session()
    r = s.get(BASE.format(fid=fid), stream=True, timeout=(15, 40))
    r.raise_for_status()
    if "text/html" in r.headers.get("Content-Type", ""):
        raise RuntimeError("Got HTML instead of file content (quota page).")
    total = int(r.headers["Content-Length"])
    log(f"total size = {total} bytes ({total/1e9:.2f} GB)")
    r.close()
    return total


def fetch_range(fid, a, b, dest, log):
    want = b - a
    if os.path.exists(dest) and os.path.getsize(dest) == want:
        return True
    tmp = dest + ".tmp"
    for attempt in range(5):
        try:
            headers = {"Range": f"bytes={a}-{b-1}"}
            r = requests.get(BASE.format(fid=fid), headers=headers,
                             stream=True, timeout=(15, 30))
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            written = 0
            last = time.time()
            with open(tmp, "wb") as f:
                for piece in r.iter_content(1024 * 128):
                    if not piece:
                        continue
                    f.write(piece)
                    written += len(piece)
                    last = time.time()
                    if written > want:
                        raise RuntimeError("server ignored Range")
            if os.path.getsize(tmp) != want:
                raise RuntimeError(f"short read {os.path.getsize(tmp)}")
            os.replace(tmp, dest)
            return True
        except Exception as e:
            try:
                r.close()
            except Exception:
                pass
            if attempt == 4:
                log(f"FAILED {a}-{b}: {type(e).__name__} {e}")
                return False
            time.sleep(0.5)
    return False


def fetch_range_guarded(fid, a, b, dest, log):
    """Run fetch_range in a thread and abort if the tmp file stops growing."""
    done = {"ok": False, "finished": False}

    def run():
        done["ok"] = fetch_range(fid, a, b, dest, log)
        done["finished"] = True

    t = threading.Thread(target=run, daemon=True)
    t.start()
    tmp = dest + ".tmp"
    last_size, last_t = -1, time.time()
    while not done["finished"]:
        time.sleep(5)
        try:
            size = os.path.getsize(tmp)
        except OSError:
            size = 0
        if size > last_size:
            last_size, last_t = size, time.time()
        elif time.time() - last_t > IDLE_SECONDS:
            # the request thread is stuck; abandon it (daemon) and retry fresh
            log(f"idle >{IDLE_SECONDS}s on {a}, reconnecting")
            return fetch_range(fid, a, b, dest, log)
    return done["ok"]


def dir_bytes(path):
    tot = 0
    try:
        for n in os.listdir(path):
            try:
                tot += os.path.getsize(os.path.join(path, n))
            except OSError:
                pass
    except OSError:
        pass
    return tot


def download(fid, out_path, threads=12, log=print):
    total = get_total(fid, log)
    chunk_dir = out_path + "_chunks"
    os.makedirs(chunk_dir, exist_ok=True)
    n_chunks = (total + CHUNK - 1) // CHUNK
    tasks = [(i, i * CHUNK, min((i + 1) * CHUNK, total),
              os.path.join(chunk_dir, f"{i:06d}.bin")) for i in range(n_chunks)]
    todo = [t for t in tasks
            if not (os.path.exists(t[3]) and os.path.getsize(t[3]) == t[2] - t[1])]
    log(f"{n_chunks} chunks, {n_chunks - len(todo)} done, {len(todo)} to fetch")
    if not todo:
        log("all chunks present, assembling")

    cursor = {"i": 0}
    lock = threading.Lock()
    t0 = time.time()
    base_bytes = dir_bytes(chunk_dir)
    seen = {"b": base_bytes, "t": time.time()}

    def watchdog():
        while True:
            time.sleep(20)
            cur = dir_bytes(chunk_dir)
            if cur > seen["b"]:
                seen["b"], seen["t"] = cur, time.time()
            elif time.time() - seen["t"] > STALL_SECONDS:
                log(f"STALL: no growth for {STALL_SECONDS}s, restarting run")
                os._exit(2)

    def worker():
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            fetch_range_guarded(fid, t[1], t[2], t[3], log)

    if todo:
        threading.Thread(target=watchdog, daemon=True).start()
    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(20)
        cur = dir_bytes(chunk_dir)
        el = max(time.time() - t0, 1e-6)
        sp = max(cur - base_bytes, 0) / 1e6 / el
        left = (total - cur) / 1e6
        eta = left / sp / 60 if sp > 0.01 else -1
        log(f"disk {cur/1e9:.2f}/{total/1e9:.2f} GB  {sp:.2f} MB/s  eta {eta:.0f} min"
            if eta >= 0 else f"disk {cur/1e9:.2f}/{total/1e9:.2f} GB  {sp:.2f} MB/s")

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
    nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(fid, out_path, threads=nthr, log=log)
