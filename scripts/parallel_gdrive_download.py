"""Multi-threaded ranged downloader for public Google Drive files.

Single-connection gdown is slow (~1 MB/s here); this splits the file into
byte ranges and fetches them with N threads, which is typically 4-8x faster.
"""
import os
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024


def resolve(file_id):
    """Return (session, response) for a streaming download of the file."""
    s = requests.Session()
    url = (
        "https://drive.usercontent.google.com/download"
        f"?id={file_id}&export=download&confirm=t"
    )
    r = s.get(url, stream=True, allow_redirects=True, timeout=60)
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    if "text/html" in ctype:
        raise RuntimeError("Got HTML instead of file content (quota/permission page).")
    return s, r


def download(file_id, out_path, threads=12, log=print):
    s, r = resolve(file_id)
    total = int(r.headers["Content-Length"])
    accept_ranges = r.headers.get("Accept-Ranges", "none")
    log(f"size={total/1e9:.2f} GB accept-ranges={accept_ranges}")

    if accept_ranges == "none" or threads <= 1:
        with open(out_path, "wb") as f:
            done = 0
            t0 = time.time()
            for chunk in r.iter_content(1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if done % (64 * 1024 * 1024) < 1024 * 1024:
                    log(f"{done/1e9:.2f}/{total/1e9:.2f} GB "
                        f"{(done/1e6)/max(time.time()-t0,1e-6):.1f} MB/s")
        return out_path
    r.close()

    with open(out_path, "wb") as f:
        f.truncate(total)

    ranges = [(i, min(i + CHUNK, total)) for i in range(0, total, CHUNK)]
    cursor = {"idx": 0}
    lock = threading.Lock()
    done_bytes = {"n": 0}
    t0 = time.time()
    errors = []

    def worker():
        sess = requests.Session()
        while True:
            with lock:
                if cursor["idx"] >= len(ranges):
                    return
                a, b = ranges[cursor["idx"]]
                cursor["idx"] += 1
            for attempt in range(6):
                try:
                    headers = {"Range": f"bytes={a}-{b-1}"}
                    rr = sess.get(
                        f"https://drive.usercontent.google.com/download?id={file_id}"
                        f"&export=download&confirm=t",
                        headers=headers, stream=True, timeout=120,
                    )
                    if rr.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {rr.status_code}")
                    buf = bytearray()
                    for piece in rr.iter_content(1024 * 256):
                        buf += piece
                    if len(buf) != (b - a):
                        raise RuntimeError(f"short read {len(buf)} != {b-a}")
                    with open(out_path, "r+b") as f:
                        f.seek(a)
                        f.write(buf)
                    with lock:
                        done_bytes["n"] += len(buf)
                    break
                except Exception as e:  # retry with backoff
                    if attempt == 5:
                        errors.append(f"range {a}-{b}: {e}")
                        return
                    time.sleep(2 * (attempt + 1))

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(5)
        d = done_bytes["n"]
        log(f"{d/1e9:.2f}/{total/1e9:.2f} GB  "
            f"{(d/1e6)/max(time.time()-t0,1e-6):.1f} MB/s")
    if errors:
        raise RuntimeError("; ".join(errors[:3]))
    log(f"done in {time.time()-t0:.0f}s")
    return out_path


if __name__ == "__main__":
    file_id, out_path = sys.argv[1], sys.argv[2]
    nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(file_id, out_path, threads=nthr, log=log)
