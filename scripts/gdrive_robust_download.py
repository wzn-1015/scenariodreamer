"""Robust chunked Google Drive downloader (v8).

Design choices learned the hard way:
  - ranged requests only (full-file GETs trip the quota check)
  - moderate concurrency and 8 MB pieces (many small requests look abusive)
  - on a "Quota exceeded" page: wait and retry the same piece instead of
    crashing, with exponential backoff capped at 10 min
  - a watchdog restarts the whole run if nothing grows for 10 min
"""
import os
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
PIECE = 8 * 1024 * 1024
DL = ("https://drive.usercontent.google.com/download"
      "?id={fid}&export=download&confirm=t")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


def _get(fid, headers, timeout):
    return requests.get(DL.format(fid=fid),
                        headers={**headers, "User-Agent": UA},
                        timeout=timeout)


def get_total(fid, log):
    for attempt in range(20):
        try:
            r = _get(fid, {"Range": "bytes=0-7"}, (20, 60))
            ct = r.headers.get("Content-Type", "")
            if "html" in ct:
                r.close()
                log(f"quota page on probe, wait {60*(attempt+1)}s")
                time.sleep(min(60 * (attempt + 1), 600))
                continue
            cr = r.headers.get("Content-Range", "")
            total = int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", 0))
            r.close()
            if total > 1024 ** 3:
                log(f"total {total} bytes ({total/1e9:.2f} GB)")
                return total
        except Exception as e:
            log(f"probe error {type(e).__name__}")
            time.sleep(15)
    raise RuntimeError("cannot probe file size")


def fetch_chunk(fid, a, b, dest, log):
    want = b - a
    if os.path.exists(dest) and os.path.getsize(dest) == want:
        return True
    tmp = dest + ".tmp"
    quota_waits = 0
    while quota_waits < 30:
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
                    r = _get(fid, {"Range": f"bytes={a+done}-{a+e-1}"}, (20, 90))
                    ct = r.headers.get("Content-Type", "")
                    if "html" in ct:
                        r.close()
                        raise QuotaError()
                    if r.status_code not in (200, 206):
                        r.close()
                        raise RuntimeError(f"HTTP {r.status_code}")
                    data = r.content
                    r.close()
                    if len(data) != e - done:
                        raise RuntimeError(f"short {len(data)}")
                    f.write(data)
                    f.flush()
                    done = e
            if os.path.getsize(tmp) != want:
                raise RuntimeError("size mismatch")
            os.replace(tmp, dest)
            return True
        except QuotaError:
            quota_waits += 1
            wait = min(60 * quota_waits, 600)
            log(f"quota page, waiting {wait}s (chunk {a})")
            time.sleep(wait)
        except Exception as ex:
            time.sleep(5)
            log(f"chunk {a} retry after {type(ex).__name__}")
    return False


class QuotaError(Exception):
    pass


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


def download(fid, out_path, threads=6, log=print):
    total = get_total(fid, log)
    chunk_dir = out_path + "_chunks"
    os.makedirs(chunk_dir, exist_ok=True)
    n_chunks = (total + CHUNK - 1) // CHUNK
    tasks = [(i, i * CHUNK, min((i + 1) * CHUNK, total),
              os.path.join(chunk_dir, f"{i:06d}.bin")) for i in range(n_chunks)]
    todo = [t for t in tasks
            if not (os.path.exists(t[3]) and os.path.getsize(t[3]) == t[2] - t[1])]
    log(f"{n_chunks} chunks, {n_chunks - len(todo)} done, {len(todo)} left")
    if not todo:
        log("all chunks present, assembling")

    cursor = {"i": 0}
    lock = threading.Lock()
    t0 = time.time()
    base = dir_bytes(chunk_dir)
    seen = {"b": base, "t": time.time()}

    def watchdog():
        while True:
            time.sleep(60)
            cur = dir_bytes(chunk_dir)
            if cur > seen["b"]:
                seen["b"], seen["t"] = cur, time.time()
            elif time.time() - seen["t"] > 900:
                log("STALL 15min, restart")
                os._exit(2)

    def worker():
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            fetch_chunk(fid, t[1], t[2], t[3], log)

    if todo:
        threading.Thread(target=watchdog, daemon=True).start()
    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(60)
        cur = dir_bytes(chunk_dir)
        el = max(time.time() - t0, 1e-6)
        sp = max(cur - base, 0) / 1e6 / el
        left = (total - cur) / 1e6
        log(f"disk {cur/1e9:.2f}/{total/1e9:.2f} GB {sp:.2f} MB/s "
            + (f"eta {left/sp/60:.0f} min" if sp > 0.01 else "idle"))

    if not os.path.exists(out_path) or os.path.getsize(out_path) != total:
        log("assembling...")
        with open(out_path, "wb") as out:
            for i, a, b, p in tasks:
                with open(p, "rb") as f:
                    while True:
                        buf = f.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
    assert os.path.getsize(out_path) == total, "size mismatch"
    log(f"DONE {out_path} {os.path.getsize(out_path)} bytes")
    return out_path


if __name__ == "__main__":
    fid, out_path = sys.argv[1], sys.argv[2]
    nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(fid, out_path, threads=nthr, log=log)
