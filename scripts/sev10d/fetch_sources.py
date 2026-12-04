#!/usr/bin/env python3
"""Fetch Sev10D raw sources from options/sev10d/sources_v1.yml.

* hf_zip        : remote, selective extraction from a Hugging Face zip (byte-range reads),
                  including zips split into byte-parts (read as one virtual file).
                  No archive is stored locally.
* hf_snapshot   : huggingface_hub.snapshot_download with allow_patterns.
* gdrive_targz  : streaming download + extraction of a public Google Drive .tar.gz.

Resumable: files that already exist with the expected size are skipped.
Each entry writes <dest>/_fetch_report.json; the process exits non-zero if any entry fails.
"""
import argparse
import bisect
import fnmatch
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
BLOCK = 64 * 2**20


def log(**kv):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **kv}), flush=True)


def selected(name, include, exclude, keep):
    if not any(fnmatch.fnmatch(name, p) for p in include):
        return False
    if exclude and any(fnmatch.fnmatch(name, p) for p in exclude):
        return False
    return keep is None or name.rsplit("/", 1)[-1] in keep


def target_path(dest, name, strip):
    rel = name[len(strip):] if strip and name.startswith(strip) else name
    if not rel or rel.endswith("/") or ".." in Path(rel).parts:
        return None
    return dest / rel


class ConcatRemote(io.RawIOBase):
    """Read-only seekable view over one or more remote files concatenated in order."""

    def __init__(self, fs, paths):
        self.fs, self.paths = fs, paths
        self.offs = [0]
        for p in paths:
            self.offs.append(self.offs[-1] + fs.info(p)["size"])
        self.pos, self.handles = 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.offs[-1] + offset}[whence]
        return self.pos

    def readinto(self, buf):
        want, done = len(buf), 0
        while done < want and self.pos < self.offs[-1]:
            i = bisect.bisect_right(self.offs, self.pos) - 1
            if i not in self.handles:
                self.handles[i] = self.fs.open(self.paths[i], "rb", block_size=BLOCK)
            h = self.handles[i]
            h.seek(self.pos - self.offs[i])
            chunk = h.read(min(want - done, self.offs[i + 1] - self.pos))
            if not chunk:
                break
            buf[done:done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done


def write_atomic(src_stream, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as out:
        shutil.copyfileobj(src_stream, out, 4 * 2**20)
    os.replace(partial, path)


def _open_archive(entry, block):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    paths = [f"datasets/{entry['repo']}/{f}" for f in entry["files"]]
    global BLOCK
    BLOCK = block
    return zipfile.ZipFile(io.BufferedReader(ConcatRemote(fs, paths), buffer_size=min(block, 8 * 2**20)))


def _extract_chunk(entry, dest, names, block, tag):
    """One thread: own connection + own ZipFile, a contiguous run of members."""
    archive = _open_archive(entry, block)
    written = skipped = 0
    for n, name in enumerate(names, 1):
        info = archive.getinfo(name)
        path = target_path(dest, name, entry.get("strip", ""))
        if path is None:
            continue
        if path.is_file() and path.stat().st_size == info.file_size:
            skipped += 1
            continue
        for attempt in range(5):
            try:
                with archive.open(info) as stream:
                    write_atomic(stream, path)
                break
            except Exception as error:   # transient network error: reopen and retry this member
                log(entry=entry["name"], chunk=tag, retry=attempt + 1, member=name, error=repr(error)[:200])
                time.sleep(5 * (attempt + 1))
                archive = _open_archive(entry, block)
        else:
            raise RuntimeError(f"failed member {name}")
        written += 1
        if written % 1000 == 0:
            log(entry=entry["name"], chunk=tag, written=written, of=len(names))
    return written, skipped


def fetch_hf_zip(entry, dest, keep, threads=8):
    from concurrent.futures import ThreadPoolExecutor

    # sparse subsets (keep list) use small blocks so gaps between wanted members are not downloaded
    block = (8 if keep is not None else 32) * 2**20
    archive = _open_archive(entry, block)
    infos = [i for i in archive.infolist() if not i.is_dir()
             and selected(i.filename, entry["include"], entry.get("exclude"), keep)]
    infos.sort(key=lambda i: i.header_offset)          # sequential remote reads inside each chunk
    names = [i.filename for i in infos]
    threads = max(1, min(threads, len(names) // 50 or 1))
    size = -(-len(names) // threads)
    chunks = [names[i:i + size] for i in range(0, len(names), size)]
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(lambda t: _extract_chunk(entry, dest, t[1], block, t[0]), enumerate(chunks)))
    return {"selected": len(infos), "written": sum(r[0] for r in results),
            "skipped_existing": sum(r[1] for r in results), "threads": len(chunks)}


def fetch_hf_snapshot(entry, dest, keep):
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=entry["repo"], repo_type="dataset", allow_patterns=entry["allow_patterns"],
                      local_dir=str(dest), local_dir_use_symlinks=False, max_workers=8)
    return {"snapshot": entry["repo"]}


def gdrive_stream(file_id):
    import requests

    session = requests.Session()
    resp = session.get("https://drive.google.com/uc", params={"export": "download", "id": file_id},
                       stream=True, timeout=120)
    if "text/html" in resp.headers.get("Content-Type", ""):
        page = resp.text
        action = re.search(r'<form[^>]+action="([^"]+)"', page)
        if not action:
            raise RuntimeError("Google Drive confirmation form not found (quota or permission change?)")
        params = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"', page))
        resp = session.get(action.group(1).replace("&amp;", "&"), params=params, stream=True, timeout=120)
    resp.raise_for_status()
    if "text/html" in resp.headers.get("Content-Type", ""):
        raise RuntimeError("Google Drive still returned HTML after confirmation")
    resp.raw.decode_content = False
    return resp


def fetch_gdrive_targz(entry, dest, keep):
    resp = gdrive_stream(entry["file_id"])
    written = skipped = seen = 0
    with tarfile.open(fileobj=resp.raw, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            seen += 1
            if not selected(member.name, entry["include"], entry.get("exclude"), keep):
                continue
            path = target_path(dest, member.name, entry.get("strip", ""))
            if path is None:
                continue
            if path.is_file() and path.stat().st_size == member.size:
                skipped += 1
                continue
            write_atomic(archive.extractfile(member), path)
            written += 1
            if written % 5000 == 0:
                log(entry=entry["name"], written=written, seen=seen)
    return {"archive_files_seen": seen, "written": written, "skipped_existing": skipped}


def fetch_hf_tar(entry, dest, keep):
    """Stream a (possibly huge) tar from the HF hub and extract selected members; nothing stored."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    written = skipped = seen = 0
    with fs.open(f"datasets/{entry['repo']}/{entry['files'][0]}", "rb", block_size=16 * 2**20) as handle:
        with tarfile.open(fileobj=handle, mode="r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                seen += 1
                if not selected(member.name, entry["include"], entry.get("exclude"), keep):
                    continue
                path = target_path(dest, member.name, entry.get("strip", ""))
                if path is None:
                    continue
                if path.is_file() and path.stat().st_size == member.size:
                    skipped += 1
                    continue
                write_atomic(archive.extractfile(member), path)
                written += 1
                if written % 5000 == 0:
                    log(entry=entry["name"], written=written, seen=seen)
    return {"archive_files_seen": seen, "written": written, "skipped_existing": skipped}


def run_entry(entry, root):
    dest = Path(root) / entry["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    keep = None
    if entry.get("keep_basenames"):
        keep = {l.strip() for l in (REPO / entry["keep_basenames"]).open() if l.strip()}
    start = time.time()
    log(entry=entry["name"], status="start", dest=str(dest))
    try:
        fn = {"hf_zip": fetch_hf_zip, "hf_snapshot": fetch_hf_snapshot, "hf_tar": fetch_hf_tar,
              "gdrive_targz": fetch_gdrive_targz}[entry["kind"]]
        stats = fn(entry, dest, keep)
        files = [p for p in dest.rglob("*") if p.is_file() and not p.name.startswith("_fetch_report")
                 and not p.name.endswith(".partial") and ".cache" not in p.parts]
        ok = entry.get("expect") is None or len(files) == entry["expect"]
        report = {"entry": entry["name"], "ok": ok, "files_on_disk": len(files), "expect": entry.get("expect"),
                  "bytes_on_disk": sum(p.stat().st_size for p in files), "seconds": round(time.time() - start),
                  "source": {k: entry[k] for k in ("kind", "repo", "files", "file_id") if k in entry}, **stats}
    except Exception as error:  # report and continue with other entries
        report = {"entry": entry["name"], "ok": False, "error": repr(error), "trace": traceback.format_exc()[-2000:]}
    (dest / "_fetch_report.json").write_text(json.dumps(report, indent=2) + "\n")
    log(**{k: v for k, v in report.items() if k != "trace"})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, default=REPO / "options/sev10d/sources_v1.yml")
    parser.add_argument("--group", required=True)
    parser.add_argument("--only", nargs="*", help="entry names to run (default: whole group)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    spec = yaml.safe_load(args.spec.open())
    entries = [e for e in spec["groups"][args.group] if not args.only or e["name"] in args.only]
    # largest archives first so they overlap with the many small ones
    order = {"ots_hazy": 0, "flickr2k": 1, "snow100k_train": 0, "snow100k_test_L": 1, "dpdd_train": 2}
    entries.sort(key=lambda e: order.get(e["name"], 9))
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_entry, e, spec["standard_root"]) for e in entries]
        for future in as_completed(futures):
            reports.append(future.result())
    failed = [r["entry"] for r in reports if not r.get("ok")]
    log(group=args.group, done=len(reports), failed=failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
