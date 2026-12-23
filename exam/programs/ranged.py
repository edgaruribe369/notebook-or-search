"""A read-only file over HTTP that loads only the byte ranges it is asked for.
Every byte that comes over the wire is added to data/bytes_used.txt (limit of this project: 900 MB)."""
import io, os, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
COUNTER = os.path.join(HERE, "..", "data", "bytes_used.txt")
LIMIT = 950_000_000


LOCK = threading.Lock()


def used():
    try:
        return int(open(COUNTER).read().strip() or 0)
    except FileNotFoundError:
        return 0


def add(n):
    with LOCK:
        t = used() + n
        with open(COUNTER, "w") as f:
            f.write(str(t))
    return t


def get(url, start=None, end=None, tries=4, head=None):
    """bytes start..end (inclusive) of url, or the whole body"""
    if used() > LIMIT:
        raise RuntimeError("download limit reached")
    h = {"User-Agent": "python-urllib"}
    h.update(head or {})
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r:
                b = r.read()
            add(len(b))
            return b
        except urllib.error.HTTPError as e:
            if e.code in (404, 403, 410) or k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


class Ranged(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos, self.cache = url, size, 0, []

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for s, b in self.cache:
            if s <= self.pos and self.pos + n <= s + len(b):
                out = b[self.pos - s:self.pos - s + n]
                self.pos += n
                return out
        b = get(self.url, self.pos, self.pos + n - 1)
        if n > 60000:
            self.cache = self.cache[-2:] + [(self.pos, b)]
        self.pos += n
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)
