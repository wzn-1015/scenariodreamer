"""Chunked resumable Google Drive downloader (v5).

Each 16 MB chunk is assembled from short 1 MB ranged requests, so every
connection stays short-lived (long-lived proxy connections throttle to a
trickle). Chunk files stay byte-compatible with v2-v4 for resume.
"""
import os
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
PIECE = 1024 * 1024
STALL_SECONDS = 120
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


def fetch_piece(sess, fid, a, b, log):
    """Fetch a short range; returns bytes or raises."""
    for attempt in range(4):
        try:
            r = sess.get(BASE.format(fid=fid),
                         headers={"Range": f"bytes={a}-{b-1}"},
                         timeout=(10, 25))
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.content
            if len(data) != b - a:
                raise RuntimeError(f"short {len(data)} != {b-a}")
            return data
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(0.3)


def fetch_chunk(sess, fid, a, b, dest, log):
    """Assemble chunk [a,b) from PIECE-sized short requests."""
    want = b - a
    if os.path.exists(dest) and os.path.getsize(dest) == want:
        return True
    tmp = dest + ".tmp"
    for round_ in range(3):
        try:
            done = 0
            if os.path.exists(tmp):
                done = (os.path.getsize(tmp) // PIECE) * PIECE
                if done > want:
                    done = 0
            with open(tmp, "ab") as f:
                f.truncate(done)
                while done < want:
                    e = min(done + PIECE, want)
                    data = fetch_piece(sess, fid, a + done, a + e, log)
                    f.write(data)
                    f.flush()
                    done = e
            if os.path.getsize(tmp) != want:
                raise RuntimeError("chunk size mismatch")
            os.replace(tmp, dest)
            return True
        except Exception as ex:
            if round_ == 2:
                log(f"FAILED chunk {a}: {type(ex).__name__} {ex}")
                return False
            time.sleep(0.5)
    return False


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


def download(fid, out_path, threads=16, log=print):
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
            time.sleep(30)
            cur = dir_bytes(chunk_dir)
            if cur > seen["b"]:
                seen["b"], seen["t"] = cur, time.time()
            elif time.time() - seen["t"] > STALL_SECONDS:
                log(f"STALL: no growth for {STALL_SECONDS}s, restarting run")
                os._exit(2)

    def worker():
        sess = requests.Session()
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            fetch_chunk(sess, fid, t[1], t[2], t[3], log)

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
    nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(fid, out_path, threads=nthr, log=log)
