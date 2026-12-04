"""Append-only image packs: many encoded images in one file, addressed by (offset, nbytes).

/scratch is NFS on compute nodes, where every file create/open is a network round trip
(~7 creates/s, ~20 opens/s per process measured on 2026-12-01). One pack per render shard turns
~100k file creates into a few dozen sequential writes, and training reads a blob with one pread.
"""
import os
from pathlib import Path

import cv2
import numpy as np


def _remap_rules():
    """SEV10D_REMAP="old_prefix=new_prefix[;old2=new2]" moves every absolute path written into manifests,
    packs refs and configs on one server to where the data lives on another, without editing any file."""
    rules = []
    for item in os.environ.get("SEV10D_REMAP", "").replace(",", ";").split(";"):
        if "=" in item:
            old, new = item.split("=", 1)
            if old.strip():
                rules.append((old.strip().rstrip("/"), new.strip().rstrip("/")))
    return rules


def remap(path):
    """Apply SEV10D_REMAP to one path (str or Path); unchanged when the variable is unset."""
    text = str(path)
    for old, new in _remap_rules():
        if text == old or text.startswith(old + "/"):
            return new + text[len(old):]
    return text


def remap_text(text):
    """Apply SEV10D_REMAP to every occurrence in a config or manifest text."""
    for old, new in _remap_rules():
        text = text.replace(old + "/", new + "/")
    return text


def encode_png(image_uint8, compression=3):
    img = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR) if image_uint8.ndim == 3 else image_uint8
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, compression])
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


class PackWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + ".partial")
        self.handle = self.tmp.open("wb")
        self.offset = 0

    def add_png(self, image_uint8, compression=3):
        """RGB (HxWx3) or gray (HxW) uint8."""
        return self.add_bytes(encode_png(image_uint8, compression))

    def add_bytes(self, data):
        self.handle.write(data)
        offset, self.offset = self.offset, self.offset + len(data)
        return offset, len(data)

    def close(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        os.replace(self.tmp, self.path)


class PackReader:
    """Keeps one open handle per pack (per process); safe across DataLoader workers after fork."""

    def __init__(self):
        self._handles, self._pid = {}, os.getpid()

    def read_bytes(self, pack, offset, nbytes):
        pack = remap(pack)
        if os.getpid() != self._pid:            # forked worker: do not share file offsets
            self._handles, self._pid = {}, os.getpid()
        handle = self._handles.get(pack)
        if handle is None:
            handle = self._handles[pack] = open(pack, "rb")
        return os.pread(handle.fileno(), int(nbytes), int(offset))

    def read_rgb(self, pack, offset, nbytes):
        data = np.frombuffer(self.read_bytes(pack, offset, nbytes), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"undecodable blob {pack}@{offset}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def read_gray(self, pack, offset, nbytes):
        data = np.frombuffer(self.read_bytes(pack, offset, nbytes), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"undecodable blob {pack}@{offset}")
        return img.astype(np.float32) / 255.0

    def read(self, ref, gray=False):
        """ref = [pack, offset, nbytes] or a plain file path."""
        if isinstance(ref, (list, tuple)):
            return self.read_gray(*ref) if gray else self.read_rgb(*ref)
        img = cv2.imread(remap(ref), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(ref)
        img = img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / 255.0
