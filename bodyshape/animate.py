"""Animate a reception from above: players, ball, receiver's skeleton and chest arrow.

    python -m bodyshape.animate --match 1925299 --event 12_34 --out clip.mp4

Needs ``ffmpeg`` on the PATH for .mp4 (falls back to .gif via Pillow).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

from . import data, extract  # noqa: E402
from .orientation import torso_heading  # noqa: E402
from .plots import ATTACK, BONES, DEFEND, INK, INK2, MUTED, SHAPE_COLOURS, SURFACE  # noqa: E402

SKELETON_SCALE = 6.0  # draw the skeleton this many times life size so it reads


def _shape_of(angle: float) -> str:
    return "Facing forward" if angle < 60 else "Half-turned" if angle < 120 else "Back to goal"


def animate_reception(row: pd.Series, data_dir: Path | str, out: Path | str,
                      before_s: float = 1.2, after_s: float = 1.0, title: str | None = None) -> Path:
    m = int(row["match_id"])
    archive = data.match_dir(m, data_dir) / f"{m}.jsonl.zip"
    meta = json.loads((data.match_dir(m, data_dir) / f"{m}_match.json").read_text(encoding="utf-8"))
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    half = meta.get("pitch_length", 105) / 2
    sgn = -1.0 if row["attacking_side"] == "right_to_left" else 1.0

    f0 = extract.to_pose_frame(row["frame_start"])
    wanted = set(range(f0 - int(before_s * 25), f0 + int(after_s * 25) + 1))
    frames = list(extract.iter_pose_frames(archive, wanted))
    rx, ry = row["x_start"], row["y_start"]

    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    def draw(k):
        fr = frames[k]
        ax.clear()
        ax.set_facecolor("#eef3ec")
        ax.set_xlim(rx - 18, rx + 18), ax.set_ylim(ry - 12, ry + 12)
        ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        b = fr.get("ball_data") or {}
        for p in fr["player_data"]:
            if p["player_id"] == row["player_id"]:
                continue
            mine = team_of.get(p["player_id"]) == row["team_id"]
            ax.scatter(sgn * p["x"], sgn * p["y"], s=70, color=ATTACK if mine else DEFEND,
                       edgecolor=SURFACE, lw=1.5, zorder=3)
        me = next((p for p in fr["player_data"] if p["player_id"] == row["player_id"]), None)
        t = (fr["frame"] - f0) / 25
        label = "ball arrives" if abs(t) < 0.06 else (f"{t:+.1f} s")
        if me is not None:
            px, py = sgn * me["x"], sgn * me["y"]
            h = torso_heading(me.get("joints"))
            if me.get("joints"):
                J = {n: np.array(v["xyz"][:2]) * sgn for n, v in me["joints"].items()}
                c = (J["lHip"] + J["rHip"]) / 2
                for a, bb in BONES:
                    if a in J and bb in J:
                        pa = (J[a] - c) * SKELETON_SCALE + (px, py)
                        pb = (J[bb] - c) * SKELETON_SCALE + (px, py)
                        ax.plot(*zip(pa, pb), color=INK2, lw=2, zorder=4, solid_capstyle="round")
            if h.heading is not None:
                hd = h.heading + (180 if sgn < 0 else 0)
                ang = abs((hd - np.degrees(np.arctan2(-py, half - px)) + 180) % 360 - 180)
                col = SHAPE_COLOURS[_shape_of(ang)]
                ax.annotate("", xy=(px + 4 * np.cos(np.radians(hd)), py + 4 * np.sin(np.radians(hd))),
                            xytext=(px, py), zorder=6,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=3, mutation_scale=18))
                ax.text(0.98, 0.04, f"{_shape_of(ang)}  ·  {ang:.0f}° from goal", transform=ax.transAxes,
                        ha="right", fontsize=13, color=INK, bbox=dict(fc=SURFACE, ec=col, lw=2, pad=5))
        if b.get("x") is not None:
            ax.scatter(sgn * b["x"], sgn * b["y"], s=40, color="#ffffff", edgecolor=INK, lw=1.5, zorder=7)
        ax.text(0.02, 0.95, title or f"{row['player_name']} · {row['team_shortname']}", transform=ax.transAxes,
                fontsize=13, color=INK, va="top")
        ax.text(0.02, 0.04, label, transform=ax.transAxes, fontsize=12, color=INK2)
        ax.text(0.98, 0.95, "attacking →", transform=ax.transAxes, ha="right", va="top", fontsize=11, color=MUTED)

    anim = FuncAnimation(fig, draw, frames=len(frames))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        anim.save(out, writer=FFMpegWriter(fps=12, bitrate=3000))  # ~half speed: easier to follow
    except (FileNotFoundError, RuntimeError):
        out = out.with_suffix(".gif")
        anim.save(out, writer=PillowWriter(fps=12))
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bodyshape.animate")
    ap.add_argument("--match", type=int, required=True)
    ap.add_argument("--event", required=True, help="event_id of the player_possession")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="outputs/reception.mp4")
    a = ap.parse_args(argv)
    rec = pd.read_csv(Path(a.data_dir) / str(a.match) / f"{a.match}_dynamic_events.csv", low_memory=False)
    row = rec[(rec["event_id"] == a.event) & (rec["event_type"] == "player_possession")].iloc[0]
    print(animate_reception(row, a.data_dir, a.out))


if __name__ == "__main__":
    main()
