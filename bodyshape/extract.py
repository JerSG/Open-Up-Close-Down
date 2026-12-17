"""Pull the receiver's body pose around every pass reception.

The pose archives are ~3.3 GB of JSON per match. We stream them once, read
the frame number from the first bytes of each line, and only decode the
frames we need, so a match takes about a minute in constant memory.
"""

from __future__ import annotations

import gzip
import json
import re
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .orientation import torso_heading

POSE_FPS = 25
TRACKING_FPS = 10

#: Offsets (in 10 fps tracking frames) around the reception we keep.
#: -10 = one second before the ball arrives, +5 = half a second after.
WINDOW = tuple(range(-10, 6))

_FRAME_RE = re.compile(rb'"frame":\s*(\d+)')

#: Joints kept near the reception for uncertainty propagation (x, y and published error).
TORSO_JOINTS = ("lShoulder", "rShoulder", "lHip", "rHip")


def torso_joint_columns(joints) -> dict:
    """Flat x, y and p90 error (cm) of the four torso joints, NaN when missing."""
    out = {}
    for j in TORSO_JOINTS:
        v = (joints or {}).get(j)
        out[f"{j}_x"] = float(v["xyz"][0]) if v else np.nan
        out[f"{j}_y"] = float(v["xyz"][1]) if v else np.nan
        out[f"{j}_err"] = float(v["p90_mae_cm"]) if v and v.get("p90_mae_cm") is not None else np.nan
    return out


def to_pose_frame(tracking_frame: int | float) -> int:
    """Nearest 25 fps pose frame to a 10 fps tracking frame."""
    return int(round(tracking_frame * POSE_FPS / TRACKING_FPS))


def receptions(events: pd.DataFrame) -> pd.DataFrame:
    """Player possessions that start with a completed pass reception."""
    pp = events[(events["event_type"] == "player_possession")
                & (events["start_type"] == "pass_reception")].copy()
    return pp.reset_index(drop=True)


def _lines(path: Path | str):
    path = str(path)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".jsonl") and "MACOSX" not in n)
            with zf.open(name) as fh:
                yield from fh
    elif path.endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            yield from fh
    else:
        with open(path, "rb") as fh:
            yield from fh


def iter_pose_frames(archive: Path | str, wanted: set[int] | None = None) -> Iterable[dict]:
    """Yield decoded pose frames whose frame number is in ``wanted`` (all if None).

    Accepts SkillCorner's full-match ``.jsonl.zip``, the committed
    ``sample_*.jsonl.gz``, or a plain ``.jsonl``.
    """
    last = max(wanted) if wanted else None
    for line in _lines(archive):
        m = _FRAME_RE.search(line, 0, 40)
        if not m:
            continue
        f = int(m.group(1))
        if wanted is None or f in wanted:
            yield json.loads(line)
        elif last is not None and f > last:
            break


def opponent_context(players: list[dict], receiver: dict, opp_team: set[int],
                     attacking_sign: float, pitch_length: float) -> dict:
    """Where the defenders are, relative to the receiver and the goal they attack.

    Works in the attacking frame (team attacks +x). "Goal-side" opponents are
    within 60 degrees of the line from the receiver to the goal centre: the
    defenders a receiver would have to turn into.
    """
    rx, ry = attacking_sign * receiver["x"], attacking_sign * receiver["y"]
    goal = np.degrees(np.arctan2(-ry, pitch_length / 2 - rx))
    d_all, d_goal, n5 = [], [], 0
    marker, marker_d = None, np.inf
    for p in players:
        if p["player_id"] not in opp_team or p.get("x") is None:
            continue
        dx, dy = attacking_sign * p["x"] - rx, attacking_sign * p["y"] - ry
        d = float(np.hypot(dx, dy))
        d_all.append(d)
        n5 += d <= 5
        if abs((np.degrees(np.arctan2(dy, dx)) - goal + 180) % 360 - 180) <= 60:
            d_goal.append(d)
            if d < marker_d:
                marker, marker_d = p["player_id"], d
    cap = 30.0
    return {"opp_nearest_m": min(d_all + [cap]), "opp_goalside_m": min(d_goal + [cap]),
            "opp_within_5m": n5, "goalside_marker_id": marker}


def extract_windows(rec: pd.DataFrame, archive: Path | str,
                    window: tuple[int, ...] = WINDOW, team_of: dict[int, int] | None = None,
                    pitch_length: float = 105.0) -> pd.DataFrame:
    """Receiver heading, position and ball position around each reception.

    Returns one row per (reception, offset) with the torso heading (or the
    gate that rejected it), the receiver's x/y and the ball's x/y. When
    ``team_of`` (player_id -> team_id) is given, rows at offset 0 also carry
    the opponent context from :func:`opponent_context`.
    """
    need: dict[int, list[tuple[int, int, int]]] = {}
    for i, r in rec.iterrows():
        for off in window:
            pf = to_pose_frame(r["frame_start"] + off)
            need.setdefault(pf, []).append((i, off, int(r["player_id"])))
    opp_team = {}
    if team_of is not None:
        for i, r in rec.iterrows():
            opp_team[i] = {pid for pid, tid in team_of.items() if tid != r["team_id"]}
    sign = np.where(rec["attacking_side"].eq("right_to_left"), -1.0, 1.0)

    rows = []
    for frame in iter_pose_frames(archive, set(need)):
        plist = frame.get("player_data") or []
        players = {p["player_id"]: p for p in plist}
        ball = frame.get("ball_data") or {}
        for i, off, pid in need[frame["frame"]]:
            p = players.get(pid)
            h = torso_heading(p.get("joints") if p else None)
            row = {
                "rec_idx": i, "offset": off, "pose_frame": frame["frame"],
                "heading": h.heading, "shoulder": h.shoulder, "hip": h.hip,
                "head_dir": h.head, "twist": h.twist, "err_cm": h.max_err_cm,
                "reason": h.reason if p else "player_absent",
                "px": p.get("x") if p else np.nan, "py": p.get("y") if p else np.nan,
                "bx": ball.get("x"), "by": ball.get("y"),
            }
            if abs(off) <= 2:
                row.update(torso_joint_columns(p.get("joints") if p else None))
            if off == 0 and p is not None and p.get("x") is not None and opp_team:
                row.update(opponent_context(plist, p, opp_team[i], sign[i], pitch_length))
            rows.append(row)
    return pd.DataFrame(rows)


def read_frame(archive: Path | str, pose_frame: int) -> dict:
    """Decode a single pose frame (streams until it is found)."""
    for frame in iter_pose_frames(archive, {pose_frame}):
        return frame
    raise KeyError(pose_frame)
