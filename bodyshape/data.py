"""Download the official SkillCorner Analytics Cup data.

Nothing is committed to this repository. Everything is fetched from the two
places SkillCorner publishes it:

* events, phases and match sheets from ``github.com/SkillCorner/opendata``
* body pose archives from ``huggingface.co/datasets/SkillCorner/opendata-bodypose``

Downloads are skipped when a file of the right size already exists, and the
pose archives are checked against the SHA256 published in SkillCorner's
``MANIFEST.json``.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

#: The two matches that have body pose.
POSE_MATCHES: tuple[int, ...] = (1925299, 1996435)

GITHUB_RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches"
HF_BASE = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw"

#: SHA256 and size of each pose archive, from SkillCorner's MANIFEST.json.
POSE_FILES: dict[int, tuple[int, str]] = {
    1925299: (623408231, "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"),
    1996435: (644327811, "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b"),
}

DEFAULT_DATA_DIR = Path("data")

SAMPLE_URL = ("https://raw.githubusercontent.com/SkillCorner/opendata/master/data/bodypose/"
              "sample_1925299_phase406.jsonl.gz")
SAMPLE_MATCH = 1925299


def _fetch(url: str, dest: Path, attempts: int = 3) -> Path:
    """Download ``url`` to ``dest``, retrying if the connection drops or the file arrives short."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
                expected = resp.headers.get("Content-Length")
                shutil.copyfileobj(resp, out, length=1 << 20)
            if expected is not None and tmp.stat().st_size != int(expected):
                raise OSError(f"incomplete download ({tmp.stat().st_size} of {expected} bytes)")
            tmp.replace(dest)
            return dest
        except OSError as err:
            tmp.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(f"Could not download {url} after {attempts} attempts: {err}") from err
            print(f"  download interrupted ({err}); retrying ({attempt + 1}/{attempts}) ...", flush=True)
    return dest


def sha256(path: Path) -> str:
    """Return the hex SHA256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def match_dir(match_id: int, data_dir: Path | str = DEFAULT_DATA_DIR) -> Path:
    return Path(data_dir) / str(match_id)


def download_events(match_id: int, data_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, Path]:
    """Fetch the dynamic events CSV and match JSON for one match."""
    out = {}
    for kind, name in (("events", f"{match_id}_dynamic_events.csv"),
                       ("match", f"{match_id}_match.json")):
        dest = match_dir(match_id, data_dir) / name
        if not dest.exists() or dest.stat().st_size == 0:
            _fetch(f"{GITHUB_RAW}/{match_id}/{name}", dest)
        out[kind] = dest
    return out


def download_pose(match_id: int, data_dir: Path | str = DEFAULT_DATA_DIR,
                  verify: bool = True) -> Path:
    """Fetch one match's body pose archive (~620 MB) and verify it."""
    size, digest = POSE_FILES[match_id]
    dest = match_dir(match_id, data_dir) / f"{match_id}.jsonl.zip"
    for attempt in range(1, 4):
        if not (dest.exists() and dest.stat().st_size == size):
            print(f"  downloading pose for {match_id} (~{size / 1e6:.0f} MB)...", flush=True)
            _fetch(f"{HF_BASE}/{match_id}.jsonl.zip", dest)
        if not verify or sha256(dest) == digest:
            return dest
        dest.unlink()   # a damaged copy: remove it and download again
        print(f"  checksum mismatch for {dest.name}; downloading again ({attempt + 1}/3) ...", flush=True)
    raise RuntimeError(f"Checksum mismatch for {dest} after 3 downloads; check your connection and run again.")


def download_all(data_dir: Path | str = DEFAULT_DATA_DIR,
                 matches: tuple[int, ...] = POSE_MATCHES, tracking: bool = False) -> None:
    """Fetch the pose matches (about 1.3 GB) and, with ``tracking``, the
    20 matches' tracking for the pitch-control study (about 1.8 GB more)."""
    for match_id in matches:
        print(f"Match {match_id}", flush=True)
        download_events(match_id, data_dir)
        download_pose(match_id, data_dir)
    if tracking:
        download_aggregates(data_dir)
        for match_id in ALL_MATCHES:
            download_events(match_id, data_dir)
            download_tracking(match_id, data_dir)


def download_sample(data_dir: Path | str = DEFAULT_DATA_DIR) -> dict[str, Path]:
    """SkillCorner's 12-second body pose sample (1.9 MB) plus that match's events.

    Enough to try the package in seconds, without the 1.3 GB full download.
    """
    paths = download_events(SAMPLE_MATCH, data_dir)
    dest = match_dir(SAMPLE_MATCH, data_dir) / "sample_1925299_phase406.jsonl.gz"
    if not dest.exists():
        _fetch(SAMPLE_URL, dest)
    paths["pose_sample"] = dest
    return paths


#: All 20 open-data matches (tracking + events). Body pose exists for POSE_MATCHES only.
ALL_MATCHES: tuple[int, ...] = (
    1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996435, 1996436,
    2006229, 2006363, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213, 2016236, 2017461,
)
GITHUB_LFS = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches"
GITHUB_DATA = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"


def download_tracking(match_id: int, data_dir: Path | str = DEFAULT_DATA_DIR) -> Path:
    """Fetch one match's 10 fps tracking file (~90 MB, stored in Git LFS upstream)."""
    name = f"{match_id}_tracking_extrapolated.jsonl"
    dest = match_dir(match_id, data_dir) / name
    if not dest.exists() or dest.stat().st_size < 1_000_000:  # a Git LFS pointer is ~130 bytes
        print(f"  downloading tracking for {match_id} (~90 MB)...", flush=True)
        _fetch(f"{GITHUB_LFS}/{match_id}/{name}", dest)
    return dest


def download_aggregates(data_dir: Path | str = DEFAULT_DATA_DIR) -> Path:
    """Season physical aggregates (players' peak speeds)."""
    dest = Path(data_dir) / "aus1league_physicalaggregates_20242025.csv"
    if not dest.exists():
        _fetch(f"{GITHUB_DATA}/aggregates/{dest.name}", dest)
    return dest
