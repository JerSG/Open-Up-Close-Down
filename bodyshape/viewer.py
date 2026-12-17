"""Build the Reception Lab: a zero-install, single-file interactive viewer.

    python -m bodyshape.viewer            # writes outputs/reception_lab.html

Open the file in any browser (double-click it). Every reception in the
analysis sample plays from 1.2 s before the ball arrives to 1.2 s after, from
above or in 3D (drag to orbit), with the receiver's and the goal-side marker's
skeletons, chest direction and body-to-goal angle. Each clip shows how sure the
body-shape label is given the pose error, a what-if panel re-predicts it with
the marker moved or the receiver turned, and the training plan links each drill
to example clips. Filters and the live charts recompute for the selection.

The page is generated locally from the SkillCorner data you downloaded; no
match data is stored in this repository.
"""

from __future__ import annotations

import argparse
import json
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, data, extract
from .orientation import torso_heading

#: Pose frames kept around each reception (25 fps clock): -1.2 s ... +1.2 s, every 3rd frame.
CLIP_OFFSETS = tuple(range(-30, 31, 3))
JOINTS = ("nose", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist", "rWrist",
          "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle")


def _r(v, k=10):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(round(v * k))


def _joints3d(J: dict, sgn: float) -> list | None:
    """Joints as a flat [x, y, z, ...] list in cm: x, y relative to the hip centre, z above the ground."""
    if not all(J.get(j) for j in ("lHip", "rHip")):
        return None
    cx = (J["lHip"]["xyz"][0] + J["rHip"]["xyz"][0]) / 2
    cy = (J["lHip"]["xyz"][1] + J["rHip"]["xyz"][1]) / 2
    out = []
    for j in JOINTS:
        v = J.get(j)
        out += ([_r(sgn * (v["xyz"][0] - cx), 100), _r(sgn * (v["xyz"][1] - cy), 100), _r(v["xyz"][2], 100)]
                if v else [None, None, None])
    return out


def build_clips(s: pd.DataFrame, data_dir: Path | str = data.DEFAULT_DATA_DIR,
                extras: dict | None = None) -> list[dict]:
    """Positions, receiver and marker joints and headings for every reception in ``s``.

    Coordinates are rotated so the receiver's team always attacks towards +x and
    stored as flat integer lists to keep the page small: positions in decimetres
    ([x0, y0, x1, y1, ...]), joints in centimetres (see :func:`_joints3d`), ball
    [x, y] in decimetres plus height in centimetres. ``extras`` maps a clip id
    (``"match-event"``) to extra fields merged into that clip (shape
    probabilities, what-if terms).
    """
    extras = extras or {}
    clips = []
    for m, sm in s.groupby("match_id"):
        meta = json.loads((data.match_dir(m, data_dir) / f"{m}_match.json").read_text(encoding="utf-8"))
        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        number = {p["id"]: p.get("number") for p in meta["players"]}
        archive = data.match_dir(m, data_dir) / f"{m}.jsonl.zip"
        want: dict[int, list[tuple[int, int]]] = {}
        for i, r in sm.iterrows():
            f0 = extract.to_pose_frame(r["frame_start"])
            for k, off in enumerate(CLIP_OFFSETS):
                want.setdefault(f0 + off, []).append((i, k))
        frames: dict[int, list] = {i: [None] * len(CLIP_OFFSETS) for i in sm.index}
        for fr in extract.iter_pose_frames(archive, set(want)):
            for i, k in want[fr["frame"]]:
                frames[i][k] = fr
        for i, r in sm.iterrows():
            sgn = -1.0 if r["attacking_side"] == "right_to_left" else 1.0
            mine = r["team_id"]
            ids = sorted({p["player_id"] for fr in frames[i] if fr for p in fr["player_data"]
                          if p.get("x") is not None and p["player_id"] in team_of})
            idx = {pid: j for j, pid in enumerate(ids)}
            marker_id = int(r["goalside_marker_id"]) if pd.notna(r.get("goalside_marker_id")) else None
            seq = []
            for fr in frames[i]:
                if fr is None:
                    seq.append(None)
                    continue
                pos = [None] * (2 * len(ids))
                rec_j, mark_j, head = None, None, None
                for p in fr["player_data"]:
                    if p.get("x") is None or p["player_id"] not in idx:
                        continue
                    k = idx[p["player_id"]]
                    pos[2 * k], pos[2 * k + 1] = _r(sgn * p["x"]), _r(sgn * p["y"])
                    if p["player_id"] == r["player_id"] and p.get("joints"):
                        h = torso_heading(p["joints"])
                        if h.heading is not None:
                            head = round(float((h.heading + (180 if sgn < 0 else 0) + 180) % 360 - 180), 1)
                        rec_j = _joints3d(p["joints"], sgn)
                    elif p["player_id"] == marker_id and p.get("joints"):
                        mark_j = _joints3d(p["joints"], sgn)
                b = fr.get("ball_data") or {}
                ball = ([_r(sgn * b["x"]), _r(sgn * b["y"]), _r(b.get("z") or 0.0, 100)]
                        if b.get("x") is not None else None)
                f = {"p": pos, "b": ball, "j": rec_j, "h": head}
                if mark_j:
                    f["m"] = mark_j
                seq.append(f)
            clips.append({
                "id": f"{m}-{r['event_id']}", "match": int(m),
                "fixture": f"{meta['home_team']['short_name']} v {meta['away_team']['short_name']}",
                "minute": int(r["minute_start"]), "second": int(r["second_start"]),
                "player": r["player_name"], "team": r["team_shortname"], "position": r["position_group"],
                "players": ids, "mine": [int(team_of[p] == mine) for p in ids],
                "numbers": [number.get(p) for p in ids], "receiver": ids.index(r["player_id"]) if r["player_id"] in idx else -1,
                "marker": (ids.index(int(r["goalside_marker_id"])) if pd.notna(r.get("goalside_marker_id"))
                           and int(r["goalside_marker_id"]) in idx else -1),
                "shape": r["shape"], "angle": round(float(r["body_to_goal"]), 1),
                "open_up": None if pd.isna(r["open_up_1s"]) else round(float(r["open_up_1s"]), 1),
                "pressure": r["overall_pressure_start"] if isinstance(r["overall_pressure_start"], str) else "no_pressure",
                "pressured": r["pressured"] == "Pressured",
                "nearest": None if pd.isna(r["opp_nearest_m"]) else round(float(r["opp_nearest_m"]), 1),
                "goalside": None if pd.isna(r["opp_goalside_m"]) else round(float(r["opp_goalside_m"]), 2),
                "forward": bool(r["played_forward"]), "beat": bool(r["beat_opponent"]), "lost": bool(r["lost_ball"]),
                "end": r["end_type"], "pass_dir": r["pass_direction"] if isinstance(r["pass_direction"], str) else None,
                "half": float(meta.get("pitch_length", 105)) / 2, "width": float(meta.get("pitch_width", 68)) / 2,
                "frames": seq,
                **extras.get(f"{m}-{r['event_id']}", {}),
            })
    return clips


def lab_extras(s: pd.DataFrame, data_dir: Path | str = data.DEFAULT_DATA_DIR,
               per_reception: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """Per-clip extras and page-level data for the Reception Lab.

    * per clip: shape probabilities under pose error (``ps``, from
      :func:`bodyshape.uncertainty.run`) and the angle's spread (``sd``), and the
      what-if model's linear predictors (``se``, ``oe``);
    * page: the what-if coefficients (``sim``) and the training plan (``drills``).
    """
    from . import drills, simulate
    models = simulate.fit(s)
    ex = simulate.export_for_viewer(models, s)
    ids = [f"{int(m)}-{e}" for m, e in zip(s["match_id"], s["event_id"])]
    extras = {i: {"se": se, "oe": oe} for i, se, oe in zip(ids, ex["shape_eta"], ex["outcome_eta"])}
    if per_reception is not None:
        cols = ["p_Facing forward", "p_Half-turned", "p_Back to goal"]
        for m, e, sd, *ps in per_reception[["match_id", "event_id", "angle_sd"] + cols].itertuples(index=False):
            k = f"{int(m)}-{e}"
            if k in extras and not np.isnan(sd):
                extras[k].update(ps=[round(float(v), 3) for v in ps], sd=round(float(sd), 1))
    page = {"sim": {k: ex[k] for k in ("shape_coef", "outcome_coef")}, "drills": drills.build(s, data_dir)}
    return extras, page


def write_viewer(clips: list[dict], out: Path | str, data_file: Path | str | None = None,
                 page: dict | None = None) -> Path:
    """Write the page. With ``data_file`` the data goes beside it as JSON; otherwise it is inlined.
    ``page`` adds page-level data (see :func:`lab_extras`)."""
    template = resources.files("bodyshape").joinpath("reception_lab.html").read_text(encoding="utf-8")
    payload = json.dumps({"offsets_s": [o / 25 for o in CLIP_OFFSETS], "joints": JOINTS, "clips": clips,
                          **(page or {})}, separators=(",", ":"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if data_file:  # page body only (for hosts that add their own document skeleton) + data beside it
        Path(data_file).write_text(payload, encoding="utf-8")
        html = template.replace("/*__DATA__*/", "")
    else:          # a complete, standalone file you can double-click
        body = template.replace("/*__DATA__*/", "window.__RECEPTIONS__=" + payload.replace("</", "<\\/") + ";")
        html = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
                "</head><body>\n" + body + "\n</body></html>\n")
    out.write_text(html, encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bodyshape.viewer", description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="outputs/reception_lab.html")
    a = ap.parse_args(argv)
    df = analysis.build_dataset(a.data_dir)
    s = analysis.analysis_sample(df)
    print(f"Building {len(s)} reception clips ...", flush=True)
    from . import uncertainty
    unc = uncertainty.run(df, a.data_dir, data.POSE_MATCHES, n_boot=20)
    extras, page = lab_extras(s, a.data_dir, unc["per_reception"])
    path = write_viewer(build_clips(s, a.data_dir, extras), a.out, page=page)
    print(f"Open {Path(path).resolve()} in a browser.")


if __name__ == "__main__":
    main()
