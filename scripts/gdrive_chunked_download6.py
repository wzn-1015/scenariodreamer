"""Chunked resumable Google Drive downloader (v6).

Bypasses per-session download quota by obtaining a fresh download uuid from
the "Virus scan warning" page whenever a request starts returning HTML.
Each 16 MB chunk is assembled from short 1 MB ranged requests.
"""
import os
import re
import sys
import time
import threading
import requests

CHUNK = 16 * 1024 * 1024
PIECE = 1024 * 1024
STALL_SECONDS = 120
UC_PAGE = "https://drive.google.com/uc?export=download&id={fid}&confirm=t"
DL = "https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t&uuid={uuid}"


class GDriveSession:
    def __init__(self, fid, log):
        self.fid = fid
        self.log = log
        self.uuid = None
        self.lock = threading.Lock()
        self.refresh_uuid()

    def refresh_uuid(self):
        for attempt in range(10):
            try:
                r = requests.get(UC_PAGE.format(fid=self.fid),
                                 timeout=(15, 30))
                m = re.search(r'name="uuid"\s+value="([^"]+)"', r.text)
                if m:
                    self.uuid = m.group(1)
                    self.log(f"got download uuid {self.uuid}")
                    return
                if "Quota exceeded" in r.text:
                    self.log("quota page on uc endpoint, retrying in 30s")
                else:
                    self.log(f"no uuid in uc page ({len(r.text)} bytes), retrying")
            except Exception as e:
                self.log(f"uuid fetch error: {type(e).__name__} {e}")
            time.sleep(30)
        raise RuntimeError("could not obtain download uuid")

    def get(self, headers, timeout):
        """GET with automatic uuid refresh when quota HTML appears."""
        for attempt in range(6):
            if self.uuid is None:
                self.refresh_uuid()
            r = requests.get(DL.format(fid=self.fid, uuid=self.uuid),
                             headers=headers, timeout=timeout)
            if "text/html" in r.headers.get("Content-Type", ""):
                r.close()
                self.log("HTML response -> refreshing uuid")
                self.refresh_uuid()
                continue
            return r
        raise RuntimeError("persistent HTML (quota) after 6 attempts")


def get_total(gs, log):
    r = gs.get({}, timeout=(15, 40))
    r.raise_for_status()
    total = int(r.headers["Content-Length"])
    if total < 1024 * 1024 * 1024:
        r.close()
        raise RuntimeError(f"bogus total size {total} (quota page?)")
    log(f"total size = {total} bytes ({total/1e9:.2f} GB)")
    r.close()
    return total


def fetch_chunk(gs, a, b, dest, log):
    want = b - a
    if os.path.exists(dest) and os.path.getsize(dest) == want:
        return True
    tmp = dest + ".tmp"
    for round_ in range(3):
        try:
            done = 0
            if os.path.exists(tmp):
                done = (os.path.getsize(tmp) // 1024 * 1024 // 1048576) * 1048576
                done = (os.path.getsize(tmp) // PIECE) * PIECE
                if done > want:
                    done = 0
            with open(tmp, "ab") as f:
                f.truncate(done)
                while done < want:
                    e = min(done + PIECE, want)
                    r = gs.get({"Range": f"bytes={a+done}-{a+e-1}"},
                               timeout=(10, 25))
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    data = r.content
                    r.close()
                    if len(data) != e - done:
                        raise RuntimeError(f"short {len(data)}")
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
            time.sleep(1)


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
    gs = GDriveSession(fid, log)
    total = get_total(gs, log)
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
        while True:
            with lock:
                if cursor["i"] >= len(todo):
                    return
                t = todo[cursor["i"]]
                cursor["i"] += 1
            fetch_chunk(gs, t[1], t[2], t[3], log)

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
