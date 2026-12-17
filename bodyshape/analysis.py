"""Build the reception dataset and estimate how body shape relates to outcomes."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import data, extract
from .features import SHAPE_LABELS, outcomes, reception_features

#: Situation controls: SkillCorner's reception difficulty, pitch third, position,
#: pass length and match, plus where the defenders are (from the pose file's x/y):
#: distance to the nearest opponent, to the nearest goal-side opponent, a tight
#: goal-side marker (< 3 m) and the number of opponents within 5 m.
BASE_CONTROLS = "C(diff) + C(third_start) + C(position_group) + C(pass_range_received) + C(match_id)"
DEFENDER_CONTROLS = "log_nearest + log_goalside + tight_goalside + C(opp_5m)"
CONTROLS = f"{BASE_CONTROLS} + {DEFENDER_CONTROLS}"
SHAPE_TERM = "C(shape, Treatment('Half-turned'))"
REFERENCE = "Half-turned"


def build_dataset(data_dir: Path | str = data.DEFAULT_DATA_DIR,
                  matches: tuple[int, ...] = data.POSE_MATCHES,
                  cache: bool = True) -> pd.DataFrame:
    """One row per pass reception with body-shape features and outcomes."""
    frames = []
    for m in matches:
        paths = data.download_events(m, data_dir)
        archive = data.download_pose(m, data_dir)
        events = pd.read_csv(paths["events"], low_memory=False)
        pitch_length = json.loads(Path(paths["match"]).read_text(encoding="utf-8")).get("pitch_length", 105)
        rec = extract.receptions(events)

        meta = json.loads(Path(paths["match"]).read_text(encoding="utf-8"))
        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        cached = data.match_dir(m, data_dir) / "reception_windows_v4.csv.gz"
        if cache and cached.exists():
            windows = pd.read_csv(cached)
        else:
            print(f"  reading pose for {m} ...", flush=True)
            windows = extract.extract_windows(rec, archive, team_of=team_of, pitch_length=pitch_length)
            windows.to_csv(cached, index=False)
        frames.append(outcomes(reception_features(rec, windows, pitch_length)))
    return pd.concat(frames, ignore_index=True)


def analysis_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Outfield receptions with a reliable heading, ball arriving from behind/side.

    That is the situation the coaching cue is about: the ball comes from your
    own half of the compass and the question is whether you can play forward.
    """
    s = df[df["heading_n"].notna() & df["position_group"].ne("GK") & df["ball_from_behind"]].copy()
    s["press"] = s["overall_pressure_start_id"].fillna(1).astype(int)
    s["pressured"] = np.where(s["press"] >= 3, "Pressured", "Free")
    s["diff"] = s["reception_difficulty_start_id"].fillna(1).astype(int)
    s["shape"] = s["shape"].astype(str)
    for c in ("played_forward", "beat_opponent", "lost_ball"):
        s[c] = s[c].astype(int)
    s["log_nearest"] = np.log(s["opp_nearest_m"].fillna(30) + 0.5)
    s["log_goalside"] = np.log(s["opp_goalside_m"].fillna(30) + 0.5)
    s["tight_goalside"] = (s["opp_goalside_m"].fillna(30) < 3).astype(int)
    s["opp_5m"] = s["opp_within_5m"].fillna(0).clip(upper=3).astype(int)
    return s.reset_index(drop=True)


def _fit(outcome: str, s: pd.DataFrame, by_pressure: bool, controls: str = CONTROLS):
    shape = SHAPE_TERM
    rhs = f"{shape} * C(pressured) + {controls}" if by_pressure else f"{shape} + C(press) + {controls}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.logit(f"{outcome} ~ {rhs}", s).fit(disp=0, maxiter=200)


def adjusted_rates(s: pd.DataFrame, outcome: str, by_pressure: bool = False,
                   controls: str = CONTROLS) -> pd.DataFrame:
    """Covariate-adjusted probability of ``outcome`` for each body shape.

    Fits a logistic model with the controls, then averages predictions over
    the whole sample with every reception set to each shape in turn
    (standardisation / g-computation). With ``by_pressure`` the shape effect
    is allowed to differ between free and pressured receptions.
    """
    model = _fit(outcome, s, by_pressure, controls)
    groups = ("Free", "Pressured") if by_pressure else (None,)
    rows = []
    for g in groups:
        base = s if g is None else s.assign(pressured=g)
        for shape in SHAPE_LABELS:
            rows.append({"pressured": g or "All", "shape": shape,
                         "rate": float(model.predict(base.assign(shape=shape)).mean())})
    return pd.DataFrame(rows)


def bootstrap(s: pd.DataFrame, outcome: str, by_pressure: bool = False,
              n_boot: int = 300, seed: int = 7) -> pd.DataFrame:
    """Adjusted rates with 95% intervals from a bootstrap that resamples players.

    Resampling players (not receptions) respects that one player's receptions
    are not independent of each other.
    """
    point = adjusted_rates(s, outcome, by_pressure)
    rng = np.random.default_rng(seed)
    players = s["player_id"].unique()
    groups = {p: g for p, g in s.groupby("player_id")}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(players, size=len(players), replace=True)
        sample = pd.concat([groups[p] for p in pick], ignore_index=True)
        try:
            draws.append(adjusted_rates(sample, outcome, by_pressure)["rate"].to_numpy())
        except Exception:  # a resample can lack a category; skip it
            continue
    draws = np.array(draws)
    point["lo"] = np.percentile(draws, 2.5, axis=0)
    point["hi"] = np.percentile(draws, 97.5, axis=0)
    point["outcome"] = outcome
    point["n_boot"] = len(draws)
    return point


def angle_curve(s: pd.DataFrame, step: int = 30) -> pd.DataFrame:
    """Raw outcome rates by body-to-goal angle, with Wilson 95% intervals."""
    s = s.assign(bin=pd.cut(s["body_to_goal"], np.arange(0, 180 + step, step), include_lowest=True))
    rows = []
    for b, g in s.groupby("bin", observed=True):
        for outcome in ("played_forward", "beat_opponent"):
            k, n = g[outcome].sum(), len(g)
            p, z = k / n, 1.96
            centre = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            rows.append({"angle_mid": b.mid, "outcome": outcome, "rate": p,
                         "lo": centre - half, "hi": centre + half, "n": n})
    return pd.DataFrame(rows)


def player_profiles(s: pd.DataFrame, min_receptions: int = 10) -> pd.DataFrame:
    """Per-player body-shape profile: how often each shape, and what followed."""
    g = s.groupby(["player_id", "player_name", "team_shortname", "position_group"])
    prof = g.agg(receptions=("shape", "size"),
                 facing_forward=("shape", lambda x: (x == "Facing forward").mean()),
                 half_turned=("shape", lambda x: (x == "Half-turned").mean()),
                 back_to_goal=("shape", lambda x: (x == "Back to goal").mean()),
                 median_body_to_goal=("body_to_goal", "median"),
                 played_forward=("played_forward", "mean"),
                 beat_opponent=("beat_opponent", "mean"))
    return (prof[prof["receptions"] >= min_receptions].reset_index()
            .sort_values("median_body_to_goal").round(3))


def validate_headings(data_dir: Path | str = data.DEFAULT_DATA_DIR,
                      matches: tuple[int, ...] = data.POSE_MATCHES,
                      min_speed: float = 4.0) -> dict:
    """Two sanity checks that the torso heading points the right way.

    1. When a player is running faster than ``min_speed`` m/s, people run
       chest-first, so heading and running direction should agree.
    2. The head (ears -> nose) is computed from different joints and should
       agree with the torso almost always.
    """
    from .orientation import wrap_deg
    w = pd.concat([pd.read_csv(data.match_dir(m, data_dir) / "reception_windows_v4.csv.gz").assign(m=m)
                   for m in matches]).sort_values(["m", "rec_idx", "offset"]).reset_index(drop=True)
    g = w.groupby(["m", "rec_idx"])
    vx, vy = g["px"].diff() * 10, g["py"].diff() * 10
    fast = w[(np.hypot(vx, vy) > min_speed) & w["heading"].notna()]
    run = np.degrees(np.arctan2(vy[fast.index], vx[fast.index]))
    d_run = np.abs(wrap_deg(run.to_numpy() - fast["heading"].to_numpy()))
    both = w[w["heading"].notna() & w["head_dir"].notna()]
    d_head = np.abs(wrap_deg(both["head_dir"].to_numpy() - both["heading"].to_numpy()))
    return {
        "fast_frames": int(len(fast)),
        "run_vs_torso_median_deg": float(np.median(d_run)),
        "run_vs_torso_within_90": float((d_run < 90).mean()),
        "head_vs_torso_median_deg": float(np.median(d_head)),
        "head_vs_torso_within_90": float((d_head < 90).mean()),
        "gate_counts_at_reception": w[w["offset"] == 0]["reason"].value_counts().to_dict(),
    }


def coverage(df: pd.DataFrame) -> dict:
    """How many receptions survive each step, for the README."""
    has_pose = df["heading_n"].notna()
    outfield = df["position_group"].ne("GK")
    return {
        "receptions": int(len(df)),
        "with_reliable_pose": int(has_pose.sum()),
        "outfield_with_pose": int((has_pose & outfield).sum()),
        "analysis_sample": int((has_pose & outfield & df["ball_from_behind"]).sum()),
    }


def within_player(s: pd.DataFrame) -> pd.DataFrame:
    """Compare each player only with themselves (player fixed effects).

    A linear probability model with one intercept per player, so the shape
    effect is estimated from players who received in more than one shape.
    Answers "is it just that better players open up?". Errors clustered by player.
    """
    rows = []
    rhs = f"{SHAPE_TERM} + C(press) + C(diff) + C(third_start) + C(pass_range_received) + {DEFENDER_CONTROLS} + C(player_id)"
    for outcome in ("played_forward", "beat_opponent", "lost_ball"):
        r = smf.ols(f"{outcome} ~ {rhs}", s).fit(cov_type="cluster", cov_kwds={"groups": s["player_id"]})
        for shape in ("Facing forward", "Back to goal"):
            term = f"{SHAPE_TERM}[T.{shape}]"
            lo, hi = r.conf_int().loc[term]
            rows.append({"outcome": outcome, "shape_vs_half_turned": shape, "difference": r.params[term],
                         "lo": lo, "hi": hi, "p": r.pvalues[term]})
    return pd.DataFrame(rows)


def opening_up(s: pd.DataFrame, threshold_deg: float = 30.0) -> pd.DataFrame:
    """Adjusted effect of rotating > ``threshold_deg`` towards goal in the last second."""
    s2 = s.dropna(subset=["open_up_1s"]).assign(opened=lambda d: (d["open_up_1s"] > threshold_deg).astype(int))
    rows = []
    for outcome in ("played_forward", "beat_opponent", "lost_ball"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.logit(f"{outcome} ~ opened + {SHAPE_TERM} + C(press) + {CONTROLS}", s2).fit(disp=0, maxiter=200)
        diff = r.predict(s2.assign(opened=1)).mean() - r.predict(s2.assign(opened=0)).mean()
        rows.append({"outcome": outcome, "difference": diff, "p": r.pvalues["opened"],
                     "n_opened": int(s2["opened"].sum()), "n": len(s2)})
    return pd.DataFrame(rows)


def _reshape(s: pd.DataFrame, angle_col: str = "body_to_goal", cuts=(60, 120)) -> pd.DataFrame:
    a = s[angle_col]
    shape = np.where(a < cuts[0], "Facing forward", np.where(a < cuts[1], "Half-turned", "Back to goal"))
    return s.assign(shape=shape).loc[a.notna()]


def robustness(df: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate the headline gap (back to goal minus half-turned) under alternatives."""
    s = analysis_sample(df)
    everything = analysis_sample(df.assign(ball_from_behind=True))
    variants = {
        "Main analysis": (s, CONTROLS),
        "Cut-offs 50° / 110°": (_reshape(s, cuts=(50, 110)), CONTROLS),
        "Cut-offs 70° / 130°": (_reshape(s, cuts=(70, 130)), CONTROLS),
        "Stricter joint error (≤ 15 cm)": (s[s["err_cm_rec"].fillna(0) <= 15], CONTROLS),
        "Stricter shoulder-hip agreement (≤ 30°)": (s[s["twist_rec"].fillna(0) <= 30], CONTROLS),
        "Heading 0.2 s before reception": (_reshape(s, "body_to_goal_m02s"), CONTROLS),
        "Heading 0.2 s after reception": (_reshape(s, "body_to_goal_p02s"), CONTROLS),
        "Without defender controls": (s, BASE_CONTROLS),
        "Passes from any direction": (everything, CONTROLS),
        "Excluding headers": (s[~s["is_header"].astype(str).eq("True")], CONTROLS),
    }
    rows = []
    for name, (d, controls) in variants.items():
        row = {"variant": name, "n": len(d)}
        for outcome in ("played_forward", "beat_opponent", "lost_ball"):
            r = adjusted_rates(d, outcome, controls=controls).set_index("shape")["rate"]
            row[f"{outcome}_half_turned"] = r["Half-turned"]
            row[f"{outcome}_back_to_goal"] = r["Back to goal"]
            row[f"{outcome}_gap"] = r["Back to goal"] - r["Half-turned"]
        rows.append(row)
    return pd.DataFrame(rows)


SWEEP_CUTS = ((50, 110), (55, 115), (60, 120), (65, 125), (70, 130))
SWEEP_ERROR_CM = (15.0, 17.5, 20.0)
SWEEP_TWIST_DEG = (30.0, 45.0, 60.0, 75.0)
SWEEP_TIGHT_M = (2.0, 2.5, 3.0, 3.5, 4.0)


def sensitivity_grid(s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Re-run both headline results over every combination of the analyst's choices.

    Choices varied together (not one at a time): the body-shape cut-offs, the
    largest accepted joint error and shoulder-hip disagreement at reception, and,
    for the marking result, the distance that counts as a tight goal-side marker.

    * ``shape``: adjusted forward-play gap, back to goal minus half-turned
      (60 combinations);
    * ``marking``: odds ratio of a back-to-goal reception with a tight marker,
      with the same controls as :func:`marking_effect` (300 combinations);
    * ``summary``: how often each result keeps its sign, and its range.
    """
    ctrl = "C(position_group) + C(third_start) + C(pass_range_received) + C(press) + C(match_id)"
    shape_rows, mark_rows = [], []
    for cuts in SWEEP_CUTS:
        for err in SWEEP_ERROR_CM:
            for twist in SWEEP_TWIST_DEG:
                d = _reshape(s[(s["err_cm_rec"].fillna(0) <= err) & (s["twist_rec"].fillna(0) <= twist)], cuts=cuts)
                r = adjusted_rates(d, "played_forward").set_index("shape")["rate"]
                shape_rows.append({"cut_low": cuts[0], "cut_high": cuts[1], "max_error_cm": err, "max_twist_deg": twist,
                                   "n": len(d), "forward_gap": float(r["Back to goal"] - r["Half-turned"])})
                d = d.assign(back=(d["shape"] == "Back to goal").astype(int))
                for tight in SWEEP_TIGHT_M:
                    dd = d.assign(tight_goalside=(d["opp_goalside_m"].fillna(30) < tight).astype(int))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = smf.logit(f"back ~ tight_goalside + log_nearest + {ctrl}", dd).fit(disp=0, maxiter=200)
                    mark_rows.append({"cut_low": cuts[0], "cut_high": cuts[1], "max_error_cm": err, "max_twist_deg": twist,
                                      "tight_m": tight, "n": len(dd), "odds_ratio": float(np.exp(m.params["tight_goalside"])),
                                      "p": float(m.pvalues["tight_goalside"])})
    shape, marking = pd.DataFrame(shape_rows), pd.DataFrame(mark_rows)
    summary = pd.DataFrame([
        {"result": "back-to-goal forward-play gap", "combinations": len(shape),
         "share_same_direction": float((shape["forward_gap"] < 0).mean()),
         "median": float(shape["forward_gap"].median()), "min": float(shape["forward_gap"].min()),
         "max": float(shape["forward_gap"].max()), "share_p_below_0_05": np.nan},
        {"result": "tight-marking odds ratio", "combinations": len(marking),
         "share_same_direction": float((marking["odds_ratio"] > 1).mean()),
         "median": float(marking["odds_ratio"].median()), "min": float(marking["odds_ratio"].min()),
         "max": float(marking["odds_ratio"].max()), "share_p_below_0_05": float((marking["p"] < 0.05).mean())}])
    return {"shape": shape, "marking": marking, "summary": summary}


def tracking_only_baseline(df: pd.DataFrame, data_dir: Path | str = data.DEFAULT_DATA_DIR,
                           matches: tuple[int, ...] = data.POSE_MATCHES) -> pd.DataFrame:
    """Can body shape be guessed from tracking alone (no joints)?

    Trains a multinomial logit on one pose match and predicts the other, using
    only what 2D tracking and events offer: the receiver's movement direction
    and speed relative to goal over the last second, where the pass came from,
    location, position and nearby opponents. If this worked, pose would add
    little. It does not, which is the point.
    """
    from .orientation import wrap_deg
    feats = []
    for m in matches:
        w = pd.read_csv(data.match_dir(m, data_dir) / "reception_windows_v4.csv.gz")
        piv = w.pivot_table(index="rec_idx", columns="offset", values=["px", "py"])
        sub = df[df["match_id"] == m].reset_index(drop=True).copy()
        sub = sub.assign(rec_idx=sub.index)
        sub = sub[sub["heading_n"].notna() & sub["position_group"].ne("GK")]
        for _, r in sub.iterrows():
            if r["rec_idx"] not in piv.index:
                continue
            p = piv.loc[r["rec_idx"]]
            sgn = -1.0 if r["attacking_side"] == "right_to_left" else 1.0
            goal = np.degrees(np.arctan2(-r["y_start"], 52.5 - r["x_start"]))
            f = {"match_id": m, "shape": str(r["shape"])}
            for a, b, name in ((-5, 0, "last"), (-10, -5, "prev")):
                vx = sgn * (p[("px", b)] - p[("px", a)]) / 0.5
                vy = sgn * (p[("py", b)] - p[("py", a)]) / 0.5
                rel = np.radians(np.degrees(np.arctan2(vy, vx)) - goal)
                f[f"{name}_speed"] = np.hypot(vx, vy)
                f[f"{name}_cos"] = np.cos(rel) * min(np.hypot(vx, vy), 4)
            bf = np.radians(wrap_deg(r["pass_angle_received"] + 180 - goal))
            f.update(ball_cos=np.cos(bf), ball_sin=abs(np.sin(bf)), x=r["x_start"], y_abs=abs(r["y_start"]),
                     log_near=np.log(r["opp_nearest_m"] + 0.5), pos=r["position_group"])
            feats.append(f)
    X = pd.DataFrame(feats).dropna()
    X["y"] = X["shape"].map({"Facing forward": 0, "Half-turned": 1, "Back to goal": 2})
    formula = "y ~ last_speed + last_cos + prev_speed + prev_cos + ball_cos + ball_sin + x + y_abs + log_near + C(pos)"
    rows = []
    for test in matches:
        tr, te = X[X["match_id"] != test], X[X["match_id"] == test]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mnlogit(formula, tr).fit(disp=0, maxiter=300)
        pred = np.asarray(model.predict(te)).argmax(axis=1)
        truth = te["y"].to_numpy()
        recall = [float((pred[truth == k] == k).mean()) for k in range(3)]
        rows.append({"test_match": test, "n": len(te), "accuracy": float((pred == truth).mean()),
                     "balanced_accuracy": float(np.mean(recall)),
                     "majority_class_accuracy": float(np.bincount(truth).max() / len(truth)),
                     "half_turned_recall": recall[1]})
    return pd.DataFrame(rows)


def marking_effect(s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The defensive side: does tight goal-side marking force a closed body shape?

    * ``by_distance``: share of receptions back to goal, and share played forward,
      by the distance of the nearest goal-side opponent.
    * ``adjusted``: chance of receiving back to goal with and without a tight
      (< 3 m) goal-side marker, adjusted for position, pitch third, pass length,
      SkillCorner's pressure rating, the nearest opponent's distance and match.
    * ``pathway``: how much of the marker's effect on forward play disappears once
      body shape is accounted for (a simple mediation check, not a causal estimate).
    """
    s = s.assign(back=(s["shape"] == "Back to goal").astype(int),
                 marker=pd.cut(s["opp_goalside_m"].fillna(30), [0, 3, 5, 8, 30.001],
                               labels=["< 3 m", "3-5 m", "5-8 m", "> 8 m"], include_lowest=True))
    by_distance = (s.groupby("marker", observed=True)
                   .agg(back_to_goal=("back", "mean"), played_forward=("played_forward", "mean"), n=("back", "size"))
                   .reset_index().rename(columns={"marker": "nearest_goal_side_opponent"}))
    ctrl = "C(position_group) + C(third_start) + C(pass_range_received) + C(press) + C(match_id)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = smf.logit(f"back ~ tight_goalside + log_nearest + {ctrl}", s).fit(disp=0, maxiter=200)
        fwd = smf.logit(f"played_forward ~ tight_goalside + {ctrl}", s).fit(disp=0, maxiter=200)
        fwd_shape = smf.logit(f"played_forward ~ tight_goalside + C(shape) + {ctrl}", s).fit(disp=0, maxiter=200)
    adjusted = pd.DataFrame([{
        "back_to_goal_with_tight_marker": float(back.predict(s.assign(tight_goalside=1)).mean()),
        "back_to_goal_without": float(back.predict(s.assign(tight_goalside=0)).mean()),
        "odds_ratio": float(np.exp(back.params["tight_goalside"])), "p": float(back.pvalues["tight_goalside"]),
        "played_forward_with_tight_marker": float(s.loc[s["tight_goalside"] == 1, "played_forward"].mean()),
        "played_forward_without": float(s.loc[s["tight_goalside"] == 0, "played_forward"].mean()),
        "n_tight": int(s["tight_goalside"].sum()), "n": len(s)}])
    b0, b1 = fwd.params["tight_goalside"], fwd_shape.params["tight_goalside"]
    pathway = pd.DataFrame([{"marker_effect_on_forward_logit": b0, "after_adjusting_for_shape": b1,
                             "share_through_body_shape": float((b0 - b1) / b0) if b0 else np.nan,
                             "p_before": float(fwd.pvalues["tight_goalside"]), "p_after": float(fwd_shape.pvalues["tight_goalside"])}])
    return {"by_distance": by_distance, "adjusted": adjusted, "pathway": pathway}


def defensive_evaluation(s: pd.DataFrame, data_dir: Path | str = data.DEFAULT_DATA_DIR,
                         min_receptions: int = 15, n_boot: int = 1000, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Evaluate defenders and teams on the body shape they force, against expectation.

    For every reception, the expected chance of a back-to-goal reception and of a
    forward play comes from the situation alone (receiver position, pitch third,
    pass length and direction, match). Credit goes to the goal-side marker and
    their team: ``closed_above_expected`` is how much more often their receivers
    were back to goal than expected, ``forward_denied`` how much less often they
    played forward. Pressure is left out of the expectation on purpose, because
    applying it is the defender's job.

    ``reliability`` reports a split-half correlation of the defender scores: with
    only two pose matches it is near zero, so treat the rankings as a tool to run
    on more data, not as a verdict.
    """
    names = {}
    for m in s["match_id"].unique():
        meta = json.loads((data.match_dir(int(m), data_dir) / f"{int(m)}_match.json").read_text(encoding="utf-8"))
        teams = {meta["home_team"]["id"]: meta["home_team"]["short_name"],
                 meta["away_team"]["id"]: meta["away_team"]["short_name"]}
        names.update({p["id"]: (p["short_name"], teams[p["team_id"]]) for p in meta["players"]})
    s = s.dropna(subset=["goalside_marker_id"]).copy()
    s["back"] = (s["shape"] == "Back to goal").astype(int)
    s["pass_dir"] = s["pass_direction_received"].fillna("none")
    s["marker"] = s["goalside_marker_id"].map(lambda i: names.get(int(i), ("?", "?"))[0])
    s["defending_team"] = s["goalside_marker_id"].map(lambda i: names.get(int(i), ("?", "?"))[1])
    situation = "C(position_group) + C(third_start) + C(pass_range_received) + C(pass_dir) + C(match_id)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s["expected_back"] = smf.logit(f"back ~ {situation}", s).fit(disp=0, maxiter=200).predict(s)
        s["expected_forward"] = smf.logit(f"played_forward ~ {situation}", s).fit(disp=0, maxiter=200).predict(s)
    s["closed_above_expected"] = s["back"] - s["expected_back"]
    s["forward_denied"] = s["expected_forward"] - s["played_forward"]
    rng = np.random.default_rng(seed)

    def summarise(g):
        out = {"receptions": len(g), "tight_marking": g["tight_goalside"].mean(), "back_to_goal": g["back"].mean(),
               "played_forward": g["played_forward"].mean()}
        for col in ("closed_above_expected", "forward_denied"):
            v = g[col].to_numpy()
            boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
            out[col], out[col + "_lo"], out[col + "_hi"] = v.mean(), *np.percentile(boots, [2.5, 97.5])
        return pd.Series(out)

    teams = s.groupby("defending_team").apply(summarise).reset_index()
    defenders = (s.groupby(["marker", "defending_team"]).apply(summarise).reset_index()
                 .query("receptions >= @min_receptions").sort_values("closed_above_expected", ascending=False))
    s = s.sort_values(["match_id", "index"])
    s["half"] = s.groupby("goalside_marker_id").cumcount() % 2
    halves = s.groupby(["goalside_marker_id", "half"])["closed_above_expected"].mean().unstack().dropna()
    keep = s.groupby("goalside_marker_id").size().reindex(halves.index) >= min_receptions
    halves = halves[keep]
    reliability = pd.DataFrame([{"defenders": len(halves), "split_half_correlation": float(halves[0].corr(halves[1]))}])
    return {"teams": teams, "defenders": defenders, "reliability": reliability}
