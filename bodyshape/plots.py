"""The two README figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Wedge  # noqa: E402

from . import data, extract  # noqa: E402
from .features import SHAPE_LABELS  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
SHAPE_COLOURS = dict(zip(SHAPE_LABELS, ("#2a78d6", "#eb6834", "#1baf7a")))
ATTACK, DEFEND = "#2a78d6", "#b9b8b2"
BOX = dict(fc=SURFACE, ec="none", alpha=0.85, pad=1.5)

BONES = (("neck", "lShoulder"), ("neck", "rShoulder"), ("neck", "midHip"), ("midHip", "lHip"), ("midHip", "rHip"),
         ("lHip", "lKnee"), ("lKnee", "lAnkle"), ("rHip", "rKnee"), ("rKnee", "rAnkle"),
         ("lAnkle", "lBigToe"), ("rAnkle", "rBigToe"), ("nose", "neck"))


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
    })


def pick_example(s: pd.DataFrame) -> pd.Series:
    """A clean, typical half-turned reception that led to a forward pass."""
    c = s[(s["shape"] == "Half-turned") & s["body_to_goal"].between(75, 95)
          & (s["body_to_ball"] < 60) & (s["played_forward"] == 1)
          & s["position_group"].isin(["CM", "AM"])]
    return c.sort_values(["match_id", "index"]).iloc[0]


def _arrow(ax, x, y, deg, length, colour, label=None, lw=2.2, **kw):
    dx, dy = length * np.cos(np.radians(deg)), length * np.sin(np.radians(deg))
    ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw, mutation_scale=14), zorder=6)
    if label:
        ax.text(x + dx * 1.12, y + dy * 1.12, label, color=INK, fontsize=9, ha="center", va="center",
                zorder=8, bbox=BOX, **kw)


def figure_method(s: pd.DataFrame, data_dir: Path | str, out: Path) -> Path:
    """Figure 1: how body shape is measured, on a real reception."""
    _style()
    ex = pick_example(s)
    m = int(ex["match_id"])
    archive = data.match_dir(m, data_dir) / f"{m}.jsonl.zip"
    frame = extract.read_frame(archive, extract.to_pose_frame(ex["frame_start"]))
    meta = json.loads((data.match_dir(m, data_dir) / f"{m}_match.json").read_text(encoding="utf-8"))
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    sgn = -1.0 if ex["attacking_side"] == "right_to_left" else 1.0  # rotate to attack +x
    half = meta.get("pitch_length", 105) / 2

    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1], wspace=0.25)

    # A: the scene
    ax = fig.add_subplot(gs[0])
    rx, ry = ex["x_start"], ex["y_start"]
    for p in frame["player_data"]:
        x, y = sgn * p["x"], sgn * p["y"]
        mine = team_of.get(p["player_id"]) == ex["team_id"]
        if p["player_id"] == ex["player_id"]:
            continue
        ax.scatter(x, y, s=46, color=ATTACK if mine else DEFEND, edgecolor=SURFACE, lw=1.5, zorder=4)
    ax.scatter(rx, ry, s=90, color=SHAPE_COLOURS["Half-turned"], edgecolor=SURFACE, lw=2, zorder=5)
    goal_dir = np.degrees(np.arctan2(-ry, half - rx))
    ball_from = ex["pass_angle_received"] + 180
    _arrow(ax, rx, ry, ex["heading_n"], 6, SHAPE_COLOURS["Half-turned"])
    _arrow(ax, rx, ry, goal_dir, 8, INK2, "to goal")
    _arrow(ax, rx, ry, ball_from, 9, MUTED, lw=1.4)
    for deg, length, text, side in ((ex["heading_n"], 6, "chest", "left"), (ball_from, 9, "pass came\nfrom here", "right")):
        tx, ty = rx + length * np.cos(np.radians(deg)), ry + length * np.sin(np.radians(deg))
        ax.text(tx + (0.8 if side == "left" else -0.8), ty, text, fontsize=9, color=INK,
                ha=side, va="center", zorder=8, bbox=BOX)
    ax.set_xlim(rx - 16, rx + 16)
    ax.set_ylim(ry - 11, ry + 11)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("A  A real reception, attacking →", loc="left", fontsize=11, color=INK)
    ax.text(0.01, 0.01, f"{ex['player_name']}, {ex['team_shortname']}. Blue = teammates, grey = opponents.",
            transform=ax.transAxes, fontsize=8, color=INK2, zorder=8, bbox=BOX)

    # B: the joints that matter, zoomed (shoulders, hips, head)
    bx = fig.add_subplot(gs[1])
    me = next(p for p in frame["player_data"] if p["player_id"] == ex["player_id"])
    J = {k: np.array(v["xyz"][:2]) * sgn for k, v in me["joints"].items()}
    c = (J["lHip"] + J["rHip"] + J["lShoulder"] + J["rShoulder"]) / 4
    S = 3.2  # enlarge the body so the lines read; directions are unchanged
    g = np.array([np.cos(np.radians(goal_dir)), np.sin(np.radians(goal_dir))])
    for pair, col, lab in ((("lShoulder", "rShoulder"), INK, "shoulders"), (("lHip", "rHip"), INK2, "hips")):
        a_, b_ = (J[pair[0]] - c) * S, (J[pair[1]] - c) * S
        bx.plot(*zip(a_, b_), color=col, lw=4, zorder=3, solid_capstyle="round")
        end, other = (a_, b_) if a_ @ g < b_ @ g else (b_, a_)  # label the end away from the goal arrow
        away = (end - other) / np.linalg.norm(end - other)
        bx.text(*(end + away * 0.12), lab, fontsize=9, color=col, zorder=8, bbox=BOX,
                ha="right" if away[0] < 0 else "left", va="center")
    lo_a, hi_a = sorted((ex["heading_n"], goal_dir))
    if hi_a - lo_a > 180:
        lo_a, hi_a = hi_a, lo_a + 360
    from matplotlib.patches import Arc
    bx.add_patch(Arc((0, 0), 1.6, 1.6, theta1=lo_a, theta2=hi_a, color=INK, lw=1.2, zorder=2))
    mid = np.radians((lo_a + hi_a) / 2)
    bx.text(1.05 * np.cos(mid), 1.05 * np.sin(mid), f"{ex['body_to_goal']:.0f}°", fontsize=12,
            color=INK, ha="center", va="center", zorder=8, bbox=BOX)
    _arrow(bx, 0, 0, ex["heading_n"], 1.45, SHAPE_COLOURS["Half-turned"], "chest")
    _arrow(bx, 0, 0, goal_dir, 1.6, INK2, "to goal")
    bx.set_xlim(-2.0, 2.0), bx.set_ylim(-2.0, 2.0), bx.set_aspect("equal")
    bx.set_xticks([]), bx.set_yticks([])
    bx.set_title("B  Shoulders and hips, from above", loc="left", fontsize=11, color=INK)

    # C: the three shapes
    cx = fig.add_subplot(gs[2])
    for (lo, hi), lab in zip(((0, 60), (60, 120), (120, 180)), SHAPE_LABELS):
        for sign in (1, -1):
            a, b = sorted((sign * lo, sign * hi))
            cx.add_patch(Wedge((0, 0), 1, a, b, width=0.42, color=SHAPE_COLOURS[lab], alpha=0.9, lw=2, ec=SURFACE))
        mid = np.radians((lo + hi) / 2)
        cx.text(1.12 * np.cos(mid), 1.12 * np.sin(mid), lab, fontsize=9, va="center",
                ha="left" if lo == 0 else "right" if lo == 120 else "center")
    _arrow(cx, -0.25, 0, 0, 0.5, INK2)
    cx.text(0, -0.14, "to goal", fontsize=8, color=INK2, ha="center", va="top")
    cx.set_xlim(-2.0, 2.0), cx.set_ylim(-1.3, 1.3), cx.set_aspect("equal"), cx.axis("off")
    cx.set_title("C  Body-to-goal angle", loc="left", fontsize=11, color=INK)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_results(curve: pd.DataFrame, marking: pd.DataFrame, s: pd.DataFrame, robust: pd.DataFrame,
                   within: pd.DataFrame, out: Path) -> Path:
    """Figure 2: what follows each body shape, how defenders force it, and how robust the gap is."""
    _style()
    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 0.95], wspace=0.3, hspace=0.5)

    ax = fig.add_subplot(gs[0, 0])
    names = {"beat_opponent": "Beat at least one opponent", "played_forward": "Played the ball forward"}
    for outcome, col in (("beat_opponent", INK), ("played_forward", INK2)):
        c = curve[curve["outcome"] == outcome]
        ax.fill_between(c["angle_mid"], c["lo"], c["hi"], color=col, alpha=0.10, lw=0)
        ax.plot(c["angle_mid"], c["rate"], color=col, lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
        lx, ly = (70, 0.625) if outcome == "beat_opponent" else (4, 0.375)
        ax.text(lx, ly, names[outcome], fontsize=9, color=col)
    for (lo, hi), lab in zip(((0, 60), (60, 120), (120, 180)), SHAPE_LABELS):
        ax.axvspan(lo, hi, ymin=0, ymax=0.025, color=SHAPE_COLOURS[lab], lw=0)
    ax.set_xlim(0, 180), ax.set_ylim(0, 0.75), ax.set_xticks(range(0, 181, 30))
    ax.set_xlabel("Body-to-goal angle at reception (°)")
    ax.set_ylabel("Share of receptions")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
    ax.set_title("A  Attacking: turn away from goal, progress less", loc="left", fontsize=10.5)

    # B: the defensive side - tight goal-side marking forces a closed body shape
    ax = fig.add_subplot(gs[0, 1])
    labels = list(marking["nearest_goal_side_opponent"])
    x = np.arange(len(labels))
    s = s.assign(_b=(s["shape"] == "Back to goal").astype(int),
                 _m=pd.cut(s["opp_goalside_m"].fillna(30), [0, 3, 5, 8, 30.001], labels=labels, include_lowest=True))
    for col, key, colour, name, ly in (("_b", "back_to_goal", SHAPE_COLOURS["Back to goal"], "Received back to goal", 0.75),
                                       ("played_forward", "played_forward", INK2, "Played forward", 0.03)):
        lo, hi = [], []
        for lab in labels:
            g = s.loc[s["_m"] == lab, col]
            k, n, z = g.sum(), len(g), 1.96
            p_ = k / n; ctr = (p_ + z * z / (2 * n)) / (1 + z * z / n)
            h = z * np.sqrt(p_ * (1 - p_) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            lo.append(ctr - h), hi.append(ctr + h)
        ax.fill_between(x, lo, hi, color=colour, alpha=0.12, lw=0)
        ax.plot(x, marking[key], color=colour, lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
        ax.text(0.15, ly, name, fontsize=9, color=colour, ha="left")
    ax.set_xticks(x, labels), ax.set_xlim(-0.3, len(labels) - 0.7), ax.set_ylim(0, 0.8)
    ax.set_xlabel("Nearest goal-side defender at reception")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
    ax.set_title("B  Defending: tight marking closes the receiver", loc="left", fontsize=10.5)

    # C: the back-to-goal gap under every alternative analysis
    ax = fig.add_subplot(gs[1, :])
    w = within[(within["outcome"] == "played_forward") & (within["shape_vs_half_turned"] == "Back to goal")].iloc[0]
    labels = list(robust["variant"]) + ["Same player only (player fixed effects)"]
    vals = list(robust["played_forward_gap"]) + [w["difference"]]
    ys = np.arange(len(labels))[::-1]
    ax.axvline(0, color=INK2, lw=1)
    ax.plot([w["lo"] * 100, w["hi"] * 100], [ys[-1]] * 2, color=SHAPE_COLOURS["Back to goal"], lw=2,
            solid_capstyle="round")
    ax.scatter(np.array(vals) * 100, ys, s=55, color=SHAPE_COLOURS["Back to goal"], edgecolor=SURFACE, lw=2, zorder=3)
    ax.set_yticks(ys, labels, fontsize=8.5)
    ax.set_xlim(-25, 5)
    ax.set_xlabel("Back to goal minus half-turned: chance of playing forward (percentage points)")
    ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False), ax.tick_params(axis="y", length=0)
    ax.set_title("C  The gap survives every check (adjusted for pressure, defenders, position, zone, pass)",
                 loc="left", fontsize=10.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
