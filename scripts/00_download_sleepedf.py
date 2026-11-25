"""Step 0 – download the Sleep Cassette part of Sleep-EDF Expanded (v1.0.0) with SHA-256 verification.

Files come from PhysioNet's open-data mirror on AWS (identical content to physionet.org, which is often
very slow); every file is checked against PhysioNet's SHA256SUMS.txt before it is kept. Files are stored
under <raw_dir>/physionet-sleep-data/ with their original names, i.e. exactly where MNE's
sleep_physionet.age.fetch_data looks for them, so later steps find them without downloading again.

All 78 SC subjects (0-82; 39, 68, 69, 78, 79 do not exist), both nights where available
(36 and 52 lack night 1, 13 lacks night 2) -> 153 recordings = 306 files, ~6.6 GB.
Files already present with the right checksum are skipped, so the script can be rerun to resume.

Example
  python scripts/00_download_sleepedf.py --raw_dir data/SleepEDF_Raw
"""
import argparse
import hashlib
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import _common  # noqa: F401

MIRROR = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/"
N_SC_FILES = 306


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def download(name, digest, dest_dir, retries):
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest) and sha256(dest) == digest:
        return name, "present"
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(MIRROR + "sleep-cassette/" + name, timeout=120) as r, open(tmp, "wb") as f:
                for block in iter(lambda: r.read(1 << 20), b""):
                    f.write(block)
            if sha256(tmp) != digest:
                raise IOError("checksum mismatch")
            os.replace(tmp, dest)
            return name, "downloaded"
        except Exception as e:  # network hiccup or corrupt transfer: retry, then report
            print(f"  {name}: attempt {attempt} failed ({type(e).__name__}: {e})", flush=True)
            time.sleep(10 * attempt)
    if os.path.exists(tmp):
        os.remove(tmp)
    return name, "FAILED"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default="data/SleepEDF_Raw")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=6)
    a = p.parse_args()
    dest_dir = os.path.join(a.raw_dir, "physionet-sleep-data")
    os.makedirs(dest_dir, exist_ok=True)

    sums = {}
    for line in fetch(MIRROR + "SHA256SUMS.txt").decode().splitlines():
        digest, path = line.split()
        if path.startswith("sleep-cassette/") and path.endswith(".edf"):
            sums[path.split("/", 1)[1]] = digest
    if len(sums) != N_SC_FILES:
        raise SystemExit(f"expected {N_SC_FILES} Sleep Cassette files in SHA256SUMS.txt, found {len(sums)}")

    t0, status = time.time(), {}
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(download, n, d, dest_dir, a.retries) for n, d in sorted(sums.items())]
        for i, job in enumerate(as_completed(jobs), 1):
            name, st = job.result()
            status[name] = st
            print(f"  [{i:3d}/{len(jobs)}] {st:10s} {name}   ({time.time() - t0:.0f} s)", flush=True)
    failed = sorted(n for n, st in status.items() if st == "FAILED")
    print(f"--> {len(status) - len(failed)}/{len(status)} files verified in {dest_dir}")
    if failed:
        raise SystemExit(f"download failed for {failed} - rerun the script to resume")


if __name__ == "__main__":
    main()
