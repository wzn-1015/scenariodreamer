"""Rate-limited chunked GDrive downloader (v9).

Google throttles a public file per client IP once the transfer rate exceeds an
undocumented threshold (observed: bursts to ~3 GB/h get cut off, sustained
0.3-0.5 MB/s survives). This version enforces a global token-bucket rate limit
so the download keeps flowing instead of being blocked.
"""
import os
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
PIECE = int(os.environ.get("GD_PIECE_KB", "0")) * 1024 \
    or int(os.environ.get("GD_PIECE_MB", "4")) * 1024 * 1024
RATE_BPS = float(os.environ.get("GD_RATE_MBPS", "0.45")) * 1024 * 1024
THREADS = int(os.environ.get("GD_THREADS", "4"))
DL = ("https://drive.usercontent.google.com/download"
      "?id={fid}&export=download&confirm=t")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


class Throttle:
    """Global token bucket."""

    def __init__(self, rate_bps):
        self.rate = rate_bps
        self.tokens = 0.0
        self.last = time.time()
        self.lock = threading.Lock()

    def consume(self, n):
        while True:
            with self.lock:
                now = time.time()
                self.tokens = min(self.tokens + (now - self.last) * self.rate,
                                  self.rate * 2)
                self.last = now
                if self.tokens >= n:
                    self.tokens -= n
                    return
                need = (n - self.tokens) / self.rate
            time.sleep(min(need, 2.0))


THROTTLE = Throttle(RATE_BPS)


def _get(fid, headers, timeout):
    return requests.get(DL.format(fid=fid),
                        headers={**headers, "User-Agent": UA}, timeout=timeout)


def get_total(fid, log):
    for attempt in range(30):
        try:
            r = _get(fid, {"Range": "bytes=0-7"}, (20, 60))
            if "html" in r.headers.get("Content-Type", ""):
                r.close()
                log("probe: throttle page, wait 5 min")
                time.sleep(300)
                continue
            cr = r.headers.get("Content-Range", "")
            total = int(cr.split("/")[-1])
            r.close()
            if total > 1024 ** 3:
                log(f"total {total} bytes ({total/1e9:.2f} GB)")
                return total
        except Exception as e:
            log(f"probe error {type(e).__name__}")
            time.sleep(30)
    raise RuntimeError("cannot probe size")


def fetch_chunk(fid, a, b, dest, log):
    want = b - a
    if os.path.exists(dest) and os.path.getsize(dest) == want:
        return True
    tmp = dest + ".tmp"
    while True:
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
                    THROTTLE.consume(e - done)
                    r = _get(fid, {"Range": f"bytes={a+done}-{a+e-1}"}, (20, 120))
                    if "html" in r.headers.get("Content-Type", ""):
                        r.close()
                        raise Quota()
                    data = r.content
                    r.close()
                    if len(data) != e - done:
                        raise RuntimeError("short")
                    f.write(data)
                    f.flush()
                    done = e
            if os.path.getsize(tmp) != want:
                raise RuntimeError("size mismatch")
            os.replace(tmp, dest)
            return True
        except Quota:
            log(f"throttled at chunk {a}, cool down 240s")
            time.sleep(240)
        except Exception as ex:
            log(f"chunk {a} {type(ex).__name__}, retry in 15s")
            time.sleep(15)


class Quota(Exception):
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


def download(fid, out_path, log=print):
    total = get_total(fid, log)
    chunk_dir = out_path + "_chunks"
    os.makedirs(chunk_dir, exist_ok=True)
    n_chunks = (total + CHUNK - 1) // CHUNK
    tasks = [(i, i * CHUNK, min((i + 1) * CHUNK, total),
              os.path.join(chunk_dir, f"{i:06d}.bin")) for i in range(n_chunks)]
    todo = [t for t in tasks
            if not (os.path.exists(t[3]) and os.path.getsize(t[3]) == t[2] - t[1])]
    log(f"{n_chunks} chunks, {n_chunks - len(todo)} done, {len(todo)} left "
        f"(rate cap {RATE_BPS/1e6:.2f} MB/s, {THREADS} threads)")
    if not todo:
        log("all chunks present, assembling")

    cursor = {"i": 0}
    lock = threading.Lock()
    t0 = time.time()
    base = dir_bytes(chunk_dir)

    def worker():
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            fetch_chunk(fid, t[1], t[2], t[3], log)

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(THREADS)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(60)
        cur = dir_bytes(chunk_dir)
        el = max(time.time() - t0, 1e-6)
        sp = max(cur - base, 0) / 1e6 / el
        left = (total - cur) / 1e6
        log(f"disk {cur/1e9:.2f}/{total/1e9:.2f} GB {sp:.2f} MB/s"
            + (f" eta {left/sp/60:.0f} min" if sp > 0.01 else ""))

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
    assert os.path.getsize(out_path) == total
    log(f"DONE {out_path}")
    return out_path


if __name__ == "__main__":
    fid, out_path = sys.argv[1], sys.argv[2]
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(fid, out_path, log=log)
