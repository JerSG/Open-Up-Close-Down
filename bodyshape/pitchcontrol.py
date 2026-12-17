"""Body-aware pitch control: does measured torso heading improve a pass model?

Every pitch-control model has to decide how long a player needs to turn before
running somewhere. Without body pose, models assume a player faces the way they
are moving (or the ball when standing still). With SkillCorner's body pose we can
use the direction the chest actually faces. This module builds a transparent
arrival-time pass model, fits it on tracking from all 20 open-data matches, and
then compares three facing assumptions on the two matches that have pose:

* ``none``   - no turning cost at all
* ``motion`` - facing = direction of movement (or towards the ball when slow)
* ``pose``   - facing = measured torso heading (``motion`` when pose is missing)

The model, for one pass released at frame ``f`` towards the targeted teammate:

1. **Target.** The receiver's position projected along their velocity for the
   ball's flight time (two fixed-point iterations), so completed and failed
   passes are treated identically.
2. **Arrival time** of player *i* at point *q*: keep moving for the reaction
   time, turn towards *q* at ``turn_rate`` degrees per second, then accelerate
   at ``ACCEL`` up to their own top speed (SkillCorner's season ``psv99``).
3. **Margins.** Ball time to each of 10 checkpoints on the path. The defending
   margin is the earliest any defender beats the ball to a checkpoint
   (negative = interception possible); the receiving margin is how much earlier
   the receiver reaches the target than the ball.
4. **Probability.** A logistic regression of completion on the two margins and
   pass distance.

Everything is plain numpy; the fit is a small grid search plus logistic
regression, so it is fast and easy to audit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, extract
from .orientation import torso_heading

ACCEL = 6.0              # m/s^2
DEFAULT_VMAX = 7.5       # m/s, used when a player has no season psv99
CHECKPOINTS = 10
MARGIN_CAP = 3.0         # seconds; margins beyond this carry no extra information
SLOW_SPEED = 1.0         # m/s; below this, "motion" facing points at the ball

_FRAME_RE = re.compile(rb'"frame":\s*(\d+)')


# --------------------------------------------------------------------------- data

def read_tracking_frames(path: Path | str, wanted: set[int]) -> dict[int, dict]:
    """Decode only the wanted frames from a 10 fps tracking ``.jsonl``."""
    out, last = {}, max(wanted)
    with open(path, "rb") as fh:
        for line in fh:
            m = _FRAME_RE.search(line, 0, 40)
            if not m:
                continue
            f = int(m.group(1))
            if f in wanted:
                out[f] = json.loads(line)
            elif f > last:
                break
    return out


def top_speeds(data_dir: Path | str = data.DEFAULT_DATA_DIR) -> dict[int, float]:
    """Each player's season peak speed (psv99, km/h) in m/s."""
    path = data.download_aggregates(data_dir)
    agg = pd.read_csv(path)
    return dict(zip(agg["player_id"], agg["psv99"] / 3.6))


def build_passes(match_id: int, data_dir: Path | str = data.DEFAULT_DATA_DIR,
                 vmax: dict[int, float] | None = None, lag: int = 3) -> pd.DataFrame:
    """One row per pass with every player's position, velocity and team.

    Returns a long table (pass x player) plus pass-level columns. Velocity is
    the displacement over the previous ``lag`` tracking frames.
    """
    paths = data.download_events(match_id, data_dir)
    tracking = data.download_tracking(match_id, data_dir)
    ev = pd.read_csv(paths["events"], low_memory=False)
    meta = json.loads(Path(paths["match"]).read_text(encoding="utf-8"))
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    goalkeepers = {p["id"] for p in meta["players"] if (p.get("player_role") or {}).get("name") == "Goalkeeper"}
    vmax = vmax or {}

    passes = ev[(ev["event_type"] == "player_possession") & ev["end_type"].eq("pass")
                & ev["pass_outcome"].isin(["successful", "unsuccessful"])
                & ev["player_targeted_id"].notna()].copy()
    after = {f + k for f in passes["frame_end"] for k in (1, 2, 3)}
    frames = read_tracking_frames(tracking, set(passes["frame_end"]) | set(passes["frame_end"] - lag) | after)

    rows = []
    for _, p in passes.iterrows():
        f = int(p["frame_end"])
        now, before = frames.get(f), frames.get(f - lag)
        if not now or not before:
            continue
        ball = now.get("ball_data") or {}
        prev = {q["player_id"]: q for q in before.get("player_data") or []}
        passer = next((q for q in now["player_data"] if q["player_id"] == p["player_id"]), None)
        bx, by = (ball.get("x"), ball.get("y")) if ball.get("x") is not None else \
                 ((passer or {}).get("x"), (passer or {}).get("y"))
        if bx is None:
            continue
        # how high the ball rises in the first 0.3 s: decided by the kick itself
        zs = [((frames.get(f + k) or {}).get("ball_data") or {}).get("z") for k in (1, 2, 3)]
        zs = [z for z in zs if z is not None]
        loft_z = max(zs) if zs else np.nan
        sign = 1.0 if p["attacking_side"] == "left_to_right" else -1.0
        for q in now.get("player_data") or []:
            if q.get("x") is None or q["player_id"] not in prev:
                continue
            q0 = prev[q["player_id"]]
            rows.append({
                "match_id": match_id, "event_id": p["event_id"], "frame": f,
                "completed": int(p["pass_outcome"] == "successful"),
                "xpass_sc": p["player_targeted_xpass_completion"],
                "passer_id": p["player_id"], "receiver_id": int(p["player_targeted_id"]),
                "attacking_team": p["team_id"], "ball_x": bx, "ball_y": by, "loft_z": loft_z, "sign": sign,
                "player_id": q["player_id"], "team_id": team_of.get(q["player_id"]),
                "x": q["x"], "y": q["y"],
                "vx": (q["x"] - q0["x"]) * 10 / lag, "vy": (q["y"] - q0["y"]) * 10 / lag,
                "vmax": vmax.get(q["player_id"], DEFAULT_VMAX), "is_gk": q["player_id"] in goalkeepers,
            })
    return pd.DataFrame(rows)


def add_pose_headings(long: pd.DataFrame, match_id: int,
                      data_dir: Path | str = data.DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Attach the measured torso heading of every player at each pass release."""
    archive = data.download_pose(match_id, data_dir, verify=False)
    want = {extract.to_pose_frame(f): f for f in long["frame"].unique()}
    heading = {}
    for fr in extract.iter_pose_frames(archive, set(want)):
        f = want[fr["frame"]]
        for q in fr.get("player_data") or []:
            h = torso_heading(q.get("joints"))
            if h.heading is not None:
                heading[(f, q["player_id"])] = h.heading
    out = long.copy()
    out["pose_heading"] = [heading.get((f, p), np.nan) for f, p in zip(out["frame"], out["player_id"])]
    return out


# -------------------------------------------------------------------------- model

def _facing(g: pd.DataFrame, mode: str) -> np.ndarray:
    """Facing direction (degrees) per player row under a facing assumption."""
    speed = np.hypot(g["vx"], g["vy"]).to_numpy()
    move = np.degrees(np.arctan2(g["vy"], g["vx"])).to_numpy()
    to_ball = np.degrees(np.arctan2(g["ball_y"] - g["y"], g["ball_x"] - g["x"])).to_numpy()
    motion = np.where(speed >= SLOW_SPEED, move, to_ball)
    if mode == "motion":
        return motion
    if mode == "pose":
        pose = g["pose_heading"].to_numpy() if "pose_heading" in g else np.full(len(g), np.nan)
        return np.where(np.isnan(pose), motion, pose)
    raise ValueError(mode)


def arrival_time(px, py, vx, vy, vmax, facing_deg, qx, qy, react, turn_rate):
    """Time for players (arrays) to reach points q (arrays broadcastable)."""
    sx, sy = px + vx * react, py + vy * react
    dx, dy = qx - sx, qy - sy
    dist = np.hypot(dx, dy)
    if turn_rate is None or not np.isfinite(turn_rate):
        turn = 0.0
    else:
        need = np.abs((np.degrees(np.arctan2(dy, dx)) - facing_deg + 180) % 360 - 180)
        turn = need / turn_rate
    d_acc = vmax ** 2 / (2 * ACCEL)
    run = np.where(dist < d_acc, np.sqrt(2 * dist / ACCEL), vmax / ACCEL + (dist - d_acc) / vmax)
    return react + turn + run


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point to the passing line between a and b."""
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return np.linalg.norm(points - (a[None, :] + t[:, None] * ab[None, :]), axis=1)


LOFT_Z = 1.5             # m; a ball above this within 0.3 s of the kick is a lofted pass
LANDING = 0.75           # a lofted ball can only be contested over the last 25% of its flight


def pass_features(long: pd.DataFrame, react: float, turn_rate: float | None,
                  ball_speed: float, facing: str = "motion") -> pd.DataFrame:
    """Model inputs for every pass, under one parameter set and facing assumption.

    Besides the margins, it records how the key defender (the one with the
    smallest margin) and the receiver are oriented, for the orientation tests.
    """
    long = long.assign(facing=_facing(long, facing))
    feats = []
    for (m, eid), g in long.groupby(["match_id", "event_id"], sort=False):
        first = g.iloc[0]
        rec = g[g["player_id"] == first["receiver_id"]]
        d = g[(g["team_id"] != first["attacking_team"]) & g["team_id"].notna()]
        if rec.empty or d.empty:
            continue
        r = rec.iloc[0]
        bx, by, tx, ty = first["ball_x"], first["ball_y"], r["x"], r["y"]
        for _ in range(2):  # project the receiver along their run for the ball's flight
            tau = np.hypot(tx - bx, ty - by) / ball_speed
            tx, ty = r["x"] + r["vx"] * tau, r["y"] + r["vy"] * tau
        dist = np.hypot(tx - bx, ty - by)
        lofted = float(first.get("loft_z", np.nan) > LOFT_Z) if "loft_z" in first else 0.0
        s = np.linspace(1 / CHECKPOINTS, 1, CHECKPOINTS)
        if lofted:
            s = s[s >= LANDING]
        qx, qy, t_ball = bx + s * (tx - bx), by + s * (ty - by), s * dist / ball_speed
        td = arrival_time(d["x"].to_numpy()[:, None], d["y"].to_numpy()[:, None], d["vx"].to_numpy()[:, None],
                          d["vy"].to_numpy()[:, None], d["vmax"].to_numpy()[:, None], d["facing"].to_numpy()[:, None],
                          qx[None, :], qy[None, :], react, turn_rate)
        margin = td - t_ball[None, :]
        i, k = np.unravel_index(np.argmin(margin), margin.shape)
        key = d.iloc[i]
        tr = arrival_time(r["x"], r["y"], r["vx"], r["vy"], r["vmax"], r["facing"], tx, ty, react, turn_rate)
        d_target = np.hypot(d["x"] - tx, d["y"] - ty)
        per_def = np.sort(margin.min(axis=1))
        lane = _segment_distance(d[["x", "y"]].to_numpy(float), np.array([bx, by]), np.array([tx, ty]))
        near_target = np.sort(d_target.to_numpy())
        sign = float(first.get("sign", 1.0)) if "sign" in first else 1.0
        feats.append({
            "match_id": m, "event_id": eid, "completed": first["completed"], "xpass_sc": first["xpass_sc"],
            "def_margin": float(np.clip(margin.min(), -MARGIN_CAP, MARGIN_CAP)),
            "rec_margin": float(np.clip(t_ball[-1] - tr, -MARGIN_CAP, MARGIN_CAP)),
            "log_dist": float(np.log1p(dist)), "lofted": lofted, "lofted_dist": lofted * float(np.log1p(dist)),
            "passer_press": float(np.log(np.hypot(d["x"] - bx, d["y"] - by).min() + 0.5)),
            "target_press": float(np.log(d_target.min() + 0.5)), "target_crowd": float((d_target < 5).sum()),
            "def_margin2": float(np.clip(per_def[1] if len(per_def) > 1 else MARGIN_CAP, -MARGIN_CAP, MARGIN_CAP)),
            "soft_threats": float((1 / (1 + np.exp(per_def / 0.3))).sum()),
            "target_x": sign * tx, "target_absy": abs(ty), "forward": sign * (tx - bx) / max(dist, 1.0),
            "rec_speed": float(np.hypot(r["vx"], r["vy"])),
            "lane_min": float(lane.min()), "lane_n3": float((lane < 3).sum()), "lane_n5": float((lane < 5).sum()),
            "target_d1": float(np.log1p(near_target[0])),
            "target_d2": float(np.log1p(near_target[1] if len(near_target) > 1 else 30.0)),
            "target_x_raw": float(tx), "target_y_raw": float(ty),
            "def_cos": float(np.cos(np.radians(np.degrees(np.arctan2(qy[k] - key["y"], qx[k] - key["x"])) - key["facing"]))),
            "rec_cos": float(np.cos(np.radians(np.degrees(np.arctan2(by - r["y"], bx - r["x"])) - r["facing"]))),
        })
    return pd.DataFrame(feats)


def _logit_fit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> np.ndarray:
    """Plain Newton-Raphson logistic regression with a tiny ridge for stability."""
    X1 = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(w))
        w -= np.linalg.solve(H, X1.T @ (p - y))
    return w


def _predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X)), X]) @ w)))


#: The pass model's inputs. All are known when the ball is struck.
FEATURES = ["def_margin", "rec_margin", "log_dist", "lofted", "lofted_dist",
            "passer_press", "target_press", "target_crowd"]
BASIC_FEATURES = ["def_margin", "rec_margin", "log_dist"]
#: Extra inputs the trees can use (they add nothing to the logistic model).
TREE_FEATURES = FEATURES + ["def_margin2", "soft_threats", "target_x", "target_absy", "forward", "rec_speed",
                             "lane_min", "lane_n3", "lane_n5", "target_d1", "target_d2", "control_p"]


def fit_logit(f: pd.DataFrame, cols: list[str]) -> dict:
    """Standardise, fit, and keep what is needed to predict."""
    mu, sd = f[cols].mean(), f[cols].std() + 1e-9
    w = _logit_fit(((f[cols] - mu) / sd).to_numpy(float), f["completed"].to_numpy())
    return {"cols": cols, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}


def predict_logit(model: dict, f: pd.DataFrame) -> np.ndarray:
    X = (f[model["cols"]].to_numpy(float) - np.array(model["mu"])) / np.array(model["sd"])
    return _predict(np.array(model["w"]), X)


#: Settings for the boosted-tree pass model (scikit-learn's histogram gradient boosting).
BOOSTED = dict(max_iter=800, learning_rate=0.02, max_leaf_nodes=11, min_samples_leaf=40,
               l2_regularization=3.0, random_state=0)


# ----------------------------------------------------- full pitch-control probability

def _pack(long: pd.DataFrame, feats: pd.DataFrame, n: int = 24) -> dict:
    """Arrays for every pass in ``feats`` (players padded to ``n``)."""
    groups = dict(tuple(long.groupby(["match_id", "event_id"], sort=False)))
    P = len(feats)
    arr = {k: np.zeros((P, n, 2)) for k in ("pos", "vel")}
    vmax, att, gk, present = np.ones((P, n)), np.zeros((P, n), bool), np.zeros((P, n), bool), np.zeros((P, n), bool)
    ball, target = np.zeros((P, 2)), np.zeros((P, 2))
    for i, (m, eid, tx, ty) in enumerate(zip(feats["match_id"], feats["event_id"], feats["target_x_raw"], feats["target_y_raw"])):
        g = groups[(m, eid)]
        g = g[g["team_id"].notna()].head(n)
        k = len(g)
        arr["pos"][i, :k] = g[["x", "y"]].to_numpy(float); arr["vel"][i, :k] = g[["vx", "vy"]].to_numpy(float)
        vmax[i, :k] = g["vmax"].to_numpy(float); att[i, :k] = (g["team_id"] == g["attacking_team"]).to_numpy()
        gk[i, :k] = g["is_gk"].to_numpy(bool) if "is_gk" in g else False
        present[i, :k] = True
        ball[i] = g[["ball_x", "ball_y"]].iloc[0].to_numpy(float); target[i] = (tx, ty)
    return dict(**arr, vmax=vmax, att=att, gk=gk, present=present, ball=ball, target=target)


def control_probability(packed: dict, t_react: float, sigma: float, ball_speed: float,
                        lam: float = 40.0, gk_mult: float = 3.0, dt: float = 0.04, t_max: float = 10.0) -> np.ndarray:
    """Spearman-style pitch control: the passing team's chance of controlling a ball
    sent to the target. Arrival is logistic around each player's arrival time (spread
    ``sigma``); control accrues at rate ``lam`` (goalkeepers x ``gk_mult``) once the
    ball can arrive."""
    reach = packed["pos"] + packed["vel"] * t_react
    tau = t_react + np.linalg.norm(packed["target"][:, None, :] - reach, axis=-1) / packed["vmax"]
    t_ball = np.linalg.norm(packed["target"] - packed["ball"], axis=-1) / ball_speed
    rate_max = np.where(packed["gk"], lam * gk_mult, lam) * packed["present"]
    alpha = np.pi / (np.sqrt(3) * sigma)
    control = np.zeros(tau.shape); remaining = np.ones((tau.shape[0], 1))
    for step in range(int(t_max / dt)):
        arrived = 1 / (1 + np.exp(np.clip(-alpha * (t_ball[:, None] + step * dt - tau), -50, 50)))
        w = arrived * rate_max
        rate = w.sum(1, keepdims=True)
        gain = remaining * (1 - np.exp(-rate * dt))
        control += gain * w / np.maximum(rate, 1e-12)
        remaining -= gain
        if step % 5 == 0 and remaining.max() < 1e-3:
            break
    return np.clip((control * packed["att"]).sum(1), 1e-4, 1 - 1e-4)


def fit_control(packed: dict, y: np.ndarray, max_passes: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Fit (reaction time, arrival spread, ball speed) by log loss on training passes."""
    from scipy.optimize import minimize
    idx = np.random.default_rng(seed).permutation(len(y))[:max_passes]
    sub = {k: v[idx] for k, v in packed.items()}
    yy = np.asarray(y)[idx]
    lo, hi = np.array([0.0, 0.05, 5.0]), np.array([1.5, 1.5, 35.0])
    unz = lambda z: lo + (hi - lo) / (1 + np.exp(-z))
    def loss(z):
        p = control_probability(sub, *unz(z)); return -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    x0 = np.array([0.4, 0.35, 16.0])
    res = minimize(loss, np.log((x0 - lo) / (hi - x0)), method="Nelder-Mead",
                   options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-5})
    return tuple(float(v) for v in unz(res.x))


def add_control(train_f: pd.DataFrame, train_long: pd.DataFrame, others: list[tuple[pd.DataFrame, pd.DataFrame]]):
    """Fit the pitch-control settings on the training passes only, then add ``control_p``
    to the training features and to every other (features, long) pair."""
    packed = _pack(train_long, train_f)
    params = fit_control(packed, train_f["completed"].to_numpy())
    train_f = train_f.assign(control_p=control_probability(packed, *params))
    rest = [f.assign(control_p=control_probability(_pack(l, f), *params)) for f, l in others]
    return train_f, rest, params


def fit_boosted(f: pd.DataFrame, cols: list[str]):
    """Gradient-boosted trees on the same physics inputs as the logistic model.

    The trees can learn interactions the logistic model cannot (for example,
    that a defender's margin matters more on long passes) while every input is
    still a transparent, physically meaningful quantity.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(**BOOSTED).fit(f[cols].to_numpy(float), f["completed"].to_numpy())
    model.cols_ = cols
    return model


def predict_boosted(model, f: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(f[model.cols_].to_numpy(float))[:, 1]


FITTERS = {"logistic": (fit_logit, predict_logit), "boosted": (fit_boosted, predict_boosted)}


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def fit_params(long: pd.DataFrame, reacts=(0.1, 0.2, 0.3), balls=(12.0, 15.0, 18.0),
               cols: list[str] = FEATURES) -> dict:
    """Grid-search reaction time and ball speed by training log loss (no turning cost)."""
    best = None
    for react in reacts:
        for ball in balls:
            f = pass_features(long, react, None, ball)
            model = fit_logit(f, cols)
            ll = log_loss(f["completed"].to_numpy(), predict_logit(model, f))
            if best is None or ll < best["train_log_loss"]:
                best = {"react": react, "ball_speed": ball, "model": model, "train_log_loss": ll}
    return best


def evaluate(f: pd.DataFrame, p: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUC, log loss and Brier, plus SkillCorner's own model on the same passes and a
    95% bootstrap interval (resampling passes) for the AUC gap between the two."""
    y = f["completed"].to_numpy()
    p = np.asarray(p, float)
    sc = f["xpass_sc"].notna().to_numpy()
    ys, ps, ss = y[sc], p[sc], f.loc[sc, "xpass_sc"].to_numpy(float)
    rng, gaps = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(ys), len(ys))
        if ys[i].min() != ys[i].max():
            gaps.append(auc(ys[i], ps[i]) - auc(ys[i], ss[i]))
    lo, hi = np.percentile(gaps, [2.5, 97.5]) if gaps else (np.nan, np.nan)
    return {"n": len(f), "auc": auc(y, p), "log_loss": log_loss(y, p), "brier": float(np.mean((p - y) ** 2)),
            "auc_same_passes_as_skillcorner": auc(ys, ps), "skillcorner_auc": auc(ys, ss),
            "gap_vs_skillcorner_lo": float(lo), "gap_vs_skillcorner_hi": float(hi)}


# -------------------------------------------------------------------- the study

def _cross_fit(feats: pd.DataFrame, cols: list[str], matches: tuple[int, int], kind: str = "logistic") -> dict:
    """Train on one pose match, test on the other, both ways; average."""
    fit, predict = FITTERS[kind]
    lls, aucs = [], []
    for tr, te in (matches, matches[::-1]):
        a, b = feats[feats["match_id"] == tr], feats[feats["match_id"] == te]
        p = predict(fit(a, cols), b)
        lls.append(log_loss(b["completed"].to_numpy(), p))
        aucs.append(auc(b["completed"].to_numpy(), p))
    return {"test_log_loss": float(np.mean(lls)), "test_auc": float(np.mean(aucs))}


def cross_validate(f: pd.DataFrame, cols: list[str], folds: int = 5, seed: int = 0,
                   kind: str = "logistic", long: pd.DataFrame | None = None) -> np.ndarray:
    """Out-of-fold predictions, holding out whole matches.

    When ``cols`` includes ``control_p`` the pitch-control settings are refit on each
    fold's training matches (``long`` supplies the player positions), so nothing from a
    held-out match is used to build its own inputs.
    """
    fit, predict = FITTERS[kind]
    matches = np.array(sorted(f["match_id"].unique()))
    np.random.default_rng(seed).shuffle(matches)
    pred = pd.Series(np.nan, index=f.index)
    for held in np.array_split(matches, folds):
        tr, te = f[~f["match_id"].isin(held)], f[f["match_id"].isin(held)]
        if "control_p" in cols:
            ltr, lte = long[~long["match_id"].isin(held)], long[long["match_id"].isin(held)]
            tr, (te,), _ = add_control(tr.drop(columns="control_p", errors="ignore"), ltr,
                                       [(te.drop(columns="control_p", errors="ignore"), lte)])
        pred[te.index] = predict(fit(tr, cols), te)
    return pred.to_numpy()


def run_study(data_dir: Path | str = data.DEFAULT_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Fit on the 18 matches without pose, then test facing assumptions on the 2 with pose."""
    vmax = top_speeds(data_dir)
    print("     building passes for all 20 matches ...", flush=True)
    long = {m: build_passes(m, data_dir, vmax) for m in data.ALL_MATCHES}
    for m in data.POSE_MATCHES:
        long[m] = add_pose_headings(long[m], m, data_dir)
    train = pd.concat([long[m] for m in data.ALL_MATCHES if m not in data.POSE_MATCHES])
    test = pd.concat([long[m] for m in data.POSE_MATCHES])

    print("     fitting the pass model on 18 matches ...", flush=True)
    best = fit_params(train)
    react, ball = best["react"], best["ball_speed"]
    f_train = pass_features(train, react, None, ball)
    f_test = pass_features(test, react, None, ball)
    print("     fitting pitch-control settings on the training matches ...", flush=True)
    f_train, (f_test,), control_params = add_control(f_train, train, [(f_test, test)])
    variants = (("logistic, 3 margins", BASIC_FEATURES, "logistic"), ("logistic, full", FEATURES, "logistic"),
                ("boosted trees", TREE_FEATURES, "boosted"))
    rows = []
    for name, cols, kind in variants:
        fit, predict = FITTERS[kind]
        rows.append({"model": name, "evaluation": "trained on 18 matches, tested on the 2 pose matches",
                     **evaluate(f_test, predict(fit(f_train, cols), f_test))})
    f_all = pd.concat([f_train, f_test], ignore_index=True)
    for name, cols, kind in variants:
        rows.append({"model": name, "evaluation": "5-fold cross-validation over all 20 matches (whole matches held out)",
                     **evaluate(f_all, cross_validate(f_all, cols, kind=kind, long=pd.concat([train, test])))})
    model = pd.DataFrame(rows).assign(react_s=react, ball_speed=ball, train_passes=len(f_all) - len(f_test),
                                      control_settings_18_matches=str(tuple(round(v, 3) for v in control_params)))

    print("     comparing facing assumptions on the 2 pose matches ...", flush=True)
    # Orientation tests train on one pose match (~900 passes) and test on the other: too little
    # data for trees, so they use the logistic model, which is also easier to read.
    rows = []
    for turn in (180.0, 360.0, 720.0, None):
        for facing in ("motion", "pose"):
            f = pass_features(test, react, turn, ball, facing)
            rows.append({"test": "turning cost for every player", "facing": facing,
                         "turn_rate_deg_s": turn if turn else "none", **_cross_fit(f, FEATURES, data.POSE_MATCHES)})
    for facing in ("motion", "pose"):
        f = pass_features(test, react, None, ball, facing)
        for name, cols in (("model only", FEATURES), ("+ key defender's facing", FEATURES + ["def_cos"]),
                           ("+ receiver's facing", FEATURES + ["rec_cos"])):
            rows.append({"test": name, "facing": facing, "turn_rate_deg_s": "none",
                         **_cross_fit(f, cols, data.POSE_MATCHES)})
    return {"model": model, "facing": pd.DataFrame(rows)}
