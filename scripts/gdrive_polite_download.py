"""Polite chunked resumable Google Drive downloader (v7).

Google starts serving "Quota exceeded" pages when a client hammers a file with
many small ranged requests. v7 keeps the request rate low:
  - few worker threads
  - large 8 MB range pieces (fewer requests)
  - exponential backoff (5 -> 60 min) whenever a quota page shows up
"""
import os
import re
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
PIECE = 8 * 1024 * 1024
STALL_SECONDS = 600
UC_PAGE = "https://drive.google.com/uc?export=download&id={fid}&confirm=t"
DL = ("https://drive.usercontent.google.com/download"
      "?id={fid}&export=download&confirm=t&uuid={uuid}")


class GDriveSession:
    def __init__(self, fid, log):
        self.fid = fid
        self.log = log
        self.uuid = None
        self.lock = threading.Lock()
        self.backoff = 300
        self.refresh_uuid()

    def wait_backoff(self, reason):
        delay = self.backoff
        self.log(f"{reason}; retrying in {delay}s")
        time.sleep(delay)
        self.backoff = min(self.backoff * 2, 3600)

    def refresh_uuid(self):
        while True:
            try:
                r = requests.get(UC_PAGE.format(fid=self.fid),
                                 timeout=(15, 30), allow_redirects=True)
                m = re.search(r'name="uuid"\s+value="([^"]+)"', r.text)
                if m:
                    self.uuid = m.group(1)
                    self.log(f"uuid ok {self.uuid[:8]} (backoff {self.backoff}s)")
                    return
            except Exception as e:
                self.log(f"uuid fetch error {type(e).__name__}")
            self.wait_backoff("quota/blocked")

    def get(self, headers, timeout):
        while True:
            if self.uuid is None:
                self.refresh_uuid()
            try:
                r = requests.get(DL.format(fid=self.fid, uuid=self.uuid),
                                 headers=headers, timeout=timeout)
            except requests.RequestException as e:
                self.uuid = None
                self.wait_backoff(f"download request failed ({type(e).__name__})")
                continue
            if "text/html" not in r.headers.get("Content-Type", ""):
                self.backoff = 300
                return r
            r.close()
            self.uuid = None
            # Google may include a fresh UUID on the quota page itself. Do
            # not mistake that token for an open download slot: wait before
            # asking for another token, or this loop hammers Drive forever.
            self.wait_backoff("quota HTML response")
            self.refresh_uuid()


def get_total(gs, log):
    """Probe the total size with a Range request (full-file GETs trip the
    quota check far more often than ranged ones)."""
    r = gs.get({"Range": "bytes=0-7"}, timeout=(20, 60))
    cr = r.headers.get("Content-Range", "")
    m = re.search(r"/(\d+)$", cr)
    total = int(m.group(1)) if m else int(r.headers.get("Content-Length", "0"))
    r.close()
    if total < 1024 ** 3:
        raise RuntimeError(f"bogus size {total}")
    log(f"total {total} bytes ({total/1e9:.2f} GB)")
    return total


def fetch_chunk(gs, a, b, dest, log):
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
                    r = gs.get({"Range": f"bytes={a+done}-{a+e-1}"}, (20, 120))
                    if r.status_code != 206:
                        r.close()
                        raise RuntimeError(f"HTTP {r.status_code}")
                    content_range = r.headers.get("Content-Range", "")
                    expected_range = f"bytes {a+done}-{a+e-1}/"
                    if not content_range.startswith(expected_range):
                        r.close()
                        raise RuntimeError(f"unexpected Content-Range {content_range[:80]}")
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
        except Exception as ex:
            log(f"chunk {a} err {type(ex).__name__} {str(ex)[:60]}")
            gs.wait_backoff("chunk retry")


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


def download(fid, out_path, threads=5, log=print):
    gs = GDriveSession(fid, log)
    total = get_total(gs, log)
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

    def worker():
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            fetch_chunk(gs, t[1], t[2], t[3], log)

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(30)
        cur = dir_bytes(chunk_dir)
        el = max(time.time() - t0, 1e-6)
        sp = max(cur - base, 0) / 1e6 / el
        left = (total - cur) / 1e6
        log(f"disk {cur/1e9:.2f}/{total/1e9:.2f} GB {sp:.2f} MB/s "
            f"eta {left/sp/60:.0f} min" if sp > 0.01 else
            f"disk {cur/1e9:.2f}/{total/1e9:.2f} GB idle")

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
    nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    logf = open(out_path + ".log", "a", buffering=1, encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    download(fid, out_path, threads=nthr, log=log)
