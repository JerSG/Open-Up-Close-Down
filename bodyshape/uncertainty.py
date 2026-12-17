"""Propagate body-pose measurement error into every result.

SkillCorner publishes, for every joint, ``p90_mae_cm``: the radius that 90% of
estimates fall within. For an isotropic 3D Gaussian error the distance from the
truth follows a Maxwell (chi, 3 degrees of freedom) distribution, whose 90th
percentile is 2.500 sigma, so the per-axis error is ``p90 / 2.5``.

Three steps:

1. **Heading draws.** For each reception, jitter the four torso joints with
   their own published error (500 draws) and recompute the chest heading, the
   body-to-goal angle and the body shape. That gives each reception a heading
   spread and a probability of each shape.
2. **A reality check.** Independent joint errors can overstate or understate
   real noise. The frame-to-frame jitter of the heading for near-stationary
   receivers gives an empirical noise level; the draws are scaled up if the
   data are noisier than the published errors imply (never scaled down).
3. **Propagation.** Each bootstrap replicate resamples players *and* draws one
   plausible heading per reception, so every interval reflects both sampling
   and measurement error.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .extract import TORSO_JOINTS
from .features import SHAPE_LABELS
from .orientation import wrap_deg

MAXWELL_P90 = 2.500  # 90th percentile of a chi distribution with 3 degrees of freedom
SEARCH = (0, -1, 1, -2, 2)


def _heading_from_xy(lsx, lsy, rsx, rsy, lhx, lhy, rhx, rhy):
    """Vectorised chest heading: mean of shoulder and hip perpendiculars (degrees)."""
    sh = np.arctan2(rsx - lsx, -(rsy - lsy))
    hp = np.arctan2(rhx - lhx, -(rhy - lhy))
    return np.degrees(np.arctan2(np.sin(sh) + np.sin(hp), np.cos(sh) + np.cos(hp)))


def reception_joints(rec: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Torso joints at the frame each reception's heading came from."""
    w = windows[windows["heading"].notna() & windows["offset"].isin(SEARCH)]
    cols = [f"{j}_{k}" for j in TORSO_JOINTS for k in ("x", "y", "err")]
    picked = pd.DataFrame(index=rec.index, columns=cols, dtype=float)
    for off in SEARCH:
        at = w[w["offset"] == off].set_index("rec_idx")[cols].reindex(rec.index)
        picked = picked.fillna(at)
    return picked


def heading_draws(joints: pd.DataFrame, n_draws: int = 500, scale: float = 1.0,
                  seed: int = 0) -> np.ndarray:
    """(receptions, draws) chest headings in raw pitch coordinates."""
    rng = np.random.default_rng(seed)
    out = {}
    for j in TORSO_JOINTS:
        sd = scale * joints[f"{j}_err"].to_numpy()[:, None] / 100.0 / MAXWELL_P90
        for k in ("x", "y"):
            out[f"{j}_{k}"] = joints[f"{j}_{k}"].to_numpy()[:, None] + rng.normal(size=(len(joints), n_draws)) * sd
    return _heading_from_xy(out["lShoulder_x"], out["lShoulder_y"], out["rShoulder_x"], out["rShoulder_y"],
                            out["lHip_x"], out["lHip_y"], out["rHip_x"], out["rHip_y"])


def circular_sd(deg: np.ndarray, axis: int = -1) -> np.ndarray:
    r = np.hypot(np.cos(np.radians(deg)).mean(axis), np.sin(np.radians(deg)).mean(axis))
    return np.degrees(np.sqrt(-2 * np.log(np.clip(r, 1e-12, 1))))


def empirical_jitter(windows: pd.DataFrame, max_speed: float = 1.0) -> float:
    """Per-frame heading noise (degrees) from near-stationary receivers.

    Uses second differences over consecutive 10 fps frames: for white noise of
    SD s on a smooth path, a second difference has SD s * sqrt(6). A robust
    (median absolute deviation) estimate keeps real turns from inflating it.
    """
    w = windows.sort_values(["rec_idx", "offset"])
    w = w.assign(speed=np.hypot(w.groupby("rec_idx")["px"].diff(), w.groupby("rec_idx")["py"].diff()) * 10)
    unwrapped = w.groupby("rec_idx")["heading"].transform(
        lambda h: pd.Series(np.degrees(np.unwrap(np.radians(h.to_numpy()))) if h.notna().all() else np.nan, index=h.index))
    d2 = unwrapped.groupby(w["rec_idx"]).diff().groupby(w["rec_idx"]).diff()
    slow = w["speed"] < max_speed
    d2 = d2[slow].dropna()
    if d2.empty:
        return np.nan
    return float(1.4826 * np.median(np.abs(d2 - d2.median())) / np.sqrt(6))


def shape_probabilities(s: pd.DataFrame, draws_raw: np.ndarray, pitch_length: float = 105.0) -> pd.DataFrame:
    """Body-to-goal angle spread and shape probabilities for each reception."""
    rot = np.where(s["attacking_side"].eq("right_to_left"), 180.0, 0.0)[:, None]
    goal = np.degrees(np.arctan2(-s["y_start"], pitch_length / 2 - s["x_start"])).to_numpy()[:, None]
    angle = np.abs(wrap_deg(draws_raw + rot - goal))
    cuts = np.digitize(angle, [60, 120])
    probs = {f"p_{lab}": (cuts == k).mean(axis=1) for k, lab in enumerate(SHAPE_LABELS)}
    return pd.DataFrame({"angle_sd": angle.std(axis=1), "heading_sd": circular_sd(draws_raw), **probs},
                        index=s.index), angle


def propagate(s: pd.DataFrame, angle_draws: np.ndarray, outcomes=("played_forward", "beat_opponent", "lost_ball"),
              n_boot: int = 300, seed: int = 11) -> pd.DataFrame:
    """Adjusted rates with intervals that include measurement error.

    Every replicate resamples players and gives each reception one random
    heading draw, re-binning its shape before refitting.
    """
    from . import analysis
    rng = np.random.default_rng(seed)
    players = s["player_id"].unique()
    rows_of = {p: np.where(s["player_id"].to_numpy() == p)[0] for p in players}
    labels = np.array(SHAPE_LABELS)
    res = {o: [] for o in outcomes}
    marking = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[p] for p in rng.choice(players, len(players))])
        pick = rng.integers(0, angle_draws.shape[1], len(idx))
        ang = angle_draws[idx, pick]
        boot = s.iloc[idx].assign(shape=labels[np.digitize(ang, [60, 120])])
        for o in outcomes:
            try:
                res[o].append(analysis.adjusted_rates(boot, o)["rate"].to_numpy())
            except Exception:
                pass
        try:
            boot = boot.assign(back=(boot["shape"] == "Back to goal").astype(int))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.logit("back ~ tight_goalside + log_nearest + C(position_group) + C(third_start) + "
                              "C(pass_range_received) + C(press) + C(match_id)", boot).fit(disp=0, maxiter=200)
            marking.append(float(np.exp(m.params["tight_goalside"])))
        except Exception:
            pass
    rows = []
    for o in outcomes:
        a = np.array(res[o])
        for k, lab in enumerate(SHAPE_LABELS):
            rows.append({"outcome": o, "shape": lab, "lo": np.percentile(a[:, k], 2.5), "hi": np.percentile(a[:, k], 97.5),
                         "n_boot": len(a)})
    out = pd.DataFrame(rows)
    gap = np.array(res["played_forward"])[:, 2] - np.array(res["played_forward"])[:, 1]
    summary = pd.DataFrame([{"forward_gap_back_minus_half_lo": np.percentile(gap, 2.5),
                             "forward_gap_back_minus_half_hi": np.percentile(gap, 97.5),
                             "share_of_replicates_gap_below_zero": float((gap < 0).mean()),
                             "marking_odds_ratio_lo": np.percentile(marking, 2.5),
                             "marking_odds_ratio_hi": np.percentile(marking, 97.5)}])
    return out, summary


def run(df: pd.DataFrame, data_dir, matches, n_draws: int = 500, n_boot: int = 300) -> dict[str, pd.DataFrame]:
    """The full uncertainty analysis for the pipeline.

    Returns per-reception spreads and shape probabilities, the noise bounds,
    and the headline estimates re-run with measurement error included, under
    both the published-error (upper) and empirical-jitter (lower) noise levels.
    """
    from . import analysis, data
    parts, jitter = [], []
    for m in matches:
        w = pd.read_csv(data.match_dir(m, data_dir) / "reception_windows_v4.csv.gz")
        sub = df[df["match_id"] == m]
        j = reception_joints(sub.reset_index(drop=True), w)
        j.index = sub.index
        parts.append(j)
        jitter.append(empirical_jitter(w))
    joints = pd.concat(parts).reindex(df.index)
    s = analysis.analysis_sample(pd.concat([df.drop(columns=list(joints.columns), errors="ignore"), joints], axis=1))
    js = s[joints.columns]
    draws = heading_draws(js, n_draws, 1.0)
    model_sd = float(np.median(circular_sd(draws)))
    empirical = float(np.nanmean(jitter))
    scale = max(1.0, empirical / model_sd)        # never shrink the published error
    if scale > 1.0:
        draws = heading_draws(js, n_draws, scale)
    probs, angles = shape_probabilities(s, draws)
    upper, upper_summary = propagate(s, angles, n_boot=n_boot)
    lower_draws = heading_draws(js, n_draws, empirical / model_sd)
    _, lower_angles = shape_probabilities(s, lower_draws)
    _, lower_summary = propagate(s, lower_angles, n_boot=n_boot)
    pmax = probs[[c for c in probs if c.startswith("p_")]].max(axis=1)
    noise = pd.DataFrame([{"model_heading_sd_median_deg": model_sd,
                           "model_heading_sd_p90_deg": float(np.percentile(circular_sd(draws), 90)),
                           "empirical_frame_jitter_deg": empirical, "scale_applied": scale,
                           "share_shape_confidence_below_0_8": float((pmax < 0.8).mean()),
                           "share_shape_confidence_below_0_95": float((pmax < 0.95).mean())}])
    summary = pd.concat([upper_summary.assign(noise="published joint error (upper bound)"),
                         lower_summary.assign(noise="empirical jitter (lower bound)")], ignore_index=True)
    per_reception = s[["match_id", "event_id", "player_name"]].join(probs)
    return {"noise": noise, "rates_with_pose_error": upper, "summary": summary, "per_reception": per_reception}
