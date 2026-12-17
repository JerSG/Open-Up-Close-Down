"""Turn raw headings into body-shape features for each reception.

All angles are moved into SkillCorner's event frame, where the team in
possession always attacks towards +x (the opponent goal is at x = +L/2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .orientation import wrap_deg

#: Body-to-goal angle bins, in degrees. 0 = chest facing the opponent goal.
SHAPE_BINS = (0, 60, 120, 180.001)
SHAPE_LABELS = ("Facing forward", "Half-turned", "Back to goal")

#: Search order for the reception frame when the exact frame has no pose.
_NEAREST = (0, -1, 1, -2, 2)

POSITION_GROUP = {
    "GK": "GK",
    "LCB": "CB", "RCB": "CB", "CB": "CB",
    "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "LDM": "CM", "RDM": "CM", "DM": "CM", "LM": "CM", "RM": "CM", "CM": "CM",
    "AM": "AM", "LW": "W", "RW": "W", "CF": "CF", "LF": "CF", "RF": "CF",
}


def _angle_to(src_x, src_y, dst_x, dst_y):
    return np.degrees(np.arctan2(dst_y - src_y, dst_x - src_x))


def _unsigned(a):
    return np.abs(wrap_deg(a))


def by_off_any(w: pd.DataFrame, offset: int) -> pd.Series:
    """Heading at one exact offset (tracking frames) from the reception."""
    return w[w.offset == offset].set_index("rec_idx")["heading"]


def reception_features(rec: pd.DataFrame, windows: pd.DataFrame,
                       pitch_length: float = 105.0) -> pd.DataFrame:
    """Join pose windows onto receptions and compute body-shape features.

    Adds:
        heading_n: torso heading in the attacking frame (0 = towards goal).
        body_to_goal: unsigned angle between torso and the opponent goal centre.
        body_to_ball: unsigned angle between torso and where the pass came from.
        ball_from_behind: True when the pass travelled forward or sideways
            (it arrives from the receiver's own half of the compass).
        shape: three-way bin of ``body_to_goal``.
        open_up_1s: how many degrees the receiver turned towards goal in the
            last second before the ball arrived (positive = opened up).
    """
    w = windows[windows["heading"].notna()]
    flip = rec["attacking_side"].eq("right_to_left").to_numpy()

    # heading at reception: nearest usable frame within +/-0.2 s
    by_off = {o: w[w.offset == o].set_index("rec_idx")["heading"] for o in _NEAREST + (-10,)}
    h0 = pd.Series(np.nan, index=rec.index)
    for o in _NEAREST:
        h0 = h0.fillna(by_off[o].reindex(rec.index))
    h_before = by_off[-10].reindex(rec.index)
    ctx_cols = ["opp_nearest_m", "opp_goalside_m", "opp_within_5m", "goalside_marker_id"]
    at0 = (windows[windows.offset == 0].set_index("rec_idx")
           .reindex(columns=ctx_cols + ["err_cm", "twist", "heading"]))
    ctx = at0.reindex(columns=ctx_cols)
    # quality of the exact reception frame, for robustness checks
    ctx["err_cm_rec"] = at0["err_cm"].where(at0["heading"].notna())
    ctx["twist_rec"] = at0["twist"].where(at0["heading"].notna())

    out = rec.copy()
    rot = np.where(flip, 180.0, 0.0)
    out["heading_n"] = wrap_deg(h0.to_numpy() + rot)
    heading_before = wrap_deg(h_before.to_numpy() + rot)

    goal_dir = _angle_to(out["x_start"], out["y_start"], pitch_length / 2, 0.0)
    ball_from = wrap_deg(out["pass_angle_received"] + 180.0)

    out["body_to_goal"] = _unsigned(out["heading_n"] - goal_dir)
    out["body_to_ball"] = _unsigned(out["heading_n"] - ball_from)
    out["body_to_goal_1s_before"] = _unsigned(heading_before - goal_dir)
    out["open_up_1s"] = out["body_to_goal_1s_before"] - out["body_to_goal"]
    for o, name in ((-2, "body_to_goal_m02s"), (2, "body_to_goal_p02s")):
        h = wrap_deg(by_off_any(w, o).reindex(rec.index).to_numpy() + rot)
        out[name] = _unsigned(h - goal_dir)
    out["ball_from_behind"] = _unsigned(out["pass_angle_received"]) <= 100
    out["shape"] = pd.cut(out["body_to_goal"], SHAPE_BINS, labels=SHAPE_LABELS, right=False)
    out["position_group"] = out["player_position"].map(POSITION_GROUP).fillna("Other")
    out = out.join(ctx.reindex(rec.index))
    return out


def outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Add the outcome columns used in the analysis."""
    out = df.copy()
    is_pass = out["end_type"].eq("pass")
    out["played_forward"] = (is_pass & out["pass_direction"].eq("forward")) | out["end_type"].eq("shot")
    bypass = out["n_opponents_bypassed"].fillna(0).clip(lower=0) + out["n_opponents_overtaken"].fillna(0).clip(lower=0)
    out["beat_opponent"] = bypass > 0
    out["lost_ball"] = out["end_type"].eq("possession_loss") | (is_pass & out["pass_outcome"].eq("unsuccessful"))
    out["epv_added"] = out["possession_epv_total"]
    out["time_on_ball"] = out["duration"]
    return out
