"""What-if simulation: move the goal-side marker or turn the receiver, and re-predict.

Two fitted models are chained, both with the same situation controls
(receiver position, pitch third, pass length and match):

* **shape model** (multinomial logit): body shape at reception given the
  distance to the nearest goal-side defender (log distance and a tight < 3 m
  indicator);
* **outcome model** (logit): played forward given the body shape and the same
  marking terms.

So a change in marking works through two routes: it changes the likely body
shape, and it acts directly. ``P(forward | d) = sum_k P(shape k | d) * P(forward | k, d)``.

``simulate_marking`` replays every real reception with the marker moved to a
chosen distance; ``simulate_shape`` replays it with the receiver in a chosen
shape. Team totals compare those counterfactuals with the actual situation.
These are model-based what-ifs: they show what the fitted associations imply,
not guaranteed causal effects.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .features import SHAPE_LABELS

SITUATION = "C(position_group) + C(third_start) + C(pass_range_received) + C(match_id)"
SHAPE_CODE = {lab: k for k, lab in enumerate(SHAPE_LABELS)}


def marking_terms(distance_m) -> pd.DataFrame:
    d = np.clip(np.asarray(distance_m, float), 0.2, 30.0)
    return pd.DataFrame({"log_goalside": np.log(d + 0.5), "tight_goalside": (d < 3).astype(int)})


def fit(s: pd.DataFrame) -> dict:
    """Fit the shape and outcome models on the analysis sample."""
    s = s.assign(shape_code=s["shape"].map(SHAPE_CODE))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shape_model = smf.mnlogit(f"shape_code ~ log_goalside + tight_goalside + {SITUATION}", s).fit(disp=0, maxiter=300)
        outcome_model = smf.logit(f"played_forward ~ C(shape, Treatment('Half-turned')) + log_goalside + tight_goalside"
                                  f" + {SITUATION}", s).fit(disp=0, maxiter=300)
    return {"shape": shape_model, "outcome": outcome_model}


def _with_marker(s: pd.DataFrame, distance_m) -> pd.DataFrame:
    terms = marking_terms(np.broadcast_to(distance_m, len(s)))
    return s.assign(log_goalside=terms["log_goalside"].to_numpy(), tight_goalside=terms["tight_goalside"].to_numpy())


def predict(models: dict, s: pd.DataFrame, distance_m=None, shape: str | None = None) -> pd.DataFrame:
    """Shape probabilities and chance of playing forward under a what-if.

    ``distance_m``: move the goal-side marker to this distance (scalar or per row).
    ``shape``: force this body shape; otherwise average over the predicted shapes.
    """
    x = s if distance_m is None else _with_marker(s, distance_m)
    p_shape = np.asarray(models["shape"].predict(x))
    if shape is not None:
        fwd = np.asarray(models["outcome"].predict(x.assign(shape=shape)))
    else:
        fwd = sum(p_shape[:, k] * np.asarray(models["outcome"].predict(x.assign(shape=lab)))
                  for k, lab in enumerate(SHAPE_LABELS))
    out = pd.DataFrame({f"p_{lab}": p_shape[:, k] for k, lab in enumerate(SHAPE_LABELS)}, index=s.index)
    out["p_forward"] = fwd
    return out


def team_simulation(models: dict, s: pd.DataFrame, data_dir, tight_m: float = 2.0) -> pd.DataFrame:
    """For each defending team: forward plays per 100 receptions, actual vs simulated.

    * ``as_played``: the model at each reception's real marker distance;
    * ``all_tight``: every goal-side marker moved to ``tight_m`` metres;
    * ``none_tight``: every marker at least 5 m away (tight markers moved out).
    """
    import json
    from . import data
    names = {}
    for m in s["match_id"].unique():
        meta = json.loads((data.match_dir(int(m), data_dir) / f"{int(m)}_match.json").read_text(encoding="utf-8"))
        teams = {meta["home_team"]["id"]: meta["home_team"]["short_name"], meta["away_team"]["id"]: meta["away_team"]["short_name"]}
        names.update({p["id"]: teams[p["team_id"]] for p in meta["players"]})
    s = s.dropna(subset=["goalside_marker_id"]).copy()
    s["defending_team"] = s["goalside_marker_id"].map(lambda i: names.get(int(i), "?"))
    actual = predict(models, s)
    tight = predict(models, s, distance_m=tight_m)
    loose = predict(models, s, distance_m=np.maximum(s["opp_goalside_m"].fillna(30).to_numpy(), 5.0))
    frame = pd.DataFrame({"defending_team": s["defending_team"], "observed": s["played_forward"],
                          "as_played": actual["p_forward"], "all_tight": tight["p_forward"],
                          "none_tight": loose["p_forward"], "closed_as_played": actual["p_Back to goal"],
                          "closed_all_tight": tight["p_Back to goal"]})
    g = frame.groupby("defending_team")
    out = (g[["observed", "as_played", "all_tight", "none_tight", "closed_as_played", "closed_all_tight"]].mean() * 100).round(1)
    out["receptions"] = g.size()
    out["forward_denied_per_100_by_tight_marking"] = (out["as_played"] - out["all_tight"]).round(1)
    total = (frame[["observed", "as_played", "all_tight", "none_tight", "closed_as_played", "closed_all_tight"]].mean() * 100).round(1)
    out.loc["All teams"] = list(total) + [len(frame), round(total["as_played"] - total["all_tight"], 1)]
    return out.reset_index()


def attack_simulation(models: dict, s: pd.DataFrame) -> pd.DataFrame:
    """For receptions made back to goal: chance of playing forward as received,
    and if the receiver had been half-turned or facing forward instead (same
    marker, same situation)."""
    back = s[s["shape"] == "Back to goal"]
    rows = [{"as_received": float(predict(models, back, shape="Back to goal")["p_forward"].mean()),
             "if_half_turned": float(predict(models, back, shape="Half-turned")["p_forward"].mean()),
             "if_facing_forward": float(predict(models, back, shape="Facing forward")["p_forward"].mean()),
             "receptions": len(back)}]
    return (pd.DataFrame(rows) * [100, 100, 100, 1]).round(1)


def curve(models: dict, s: pd.DataFrame, distances=(0.5, 1, 2, 3, 4, 6, 8, 12, 20)) -> pd.DataFrame:
    """Average predicted shape mix and forward play as the marker distance changes."""
    rows = []
    for d in distances:
        p = predict(models, s, distance_m=d).mean()
        rows.append({"marker_distance_m": d, **{k: float(v) for k, v in p.items()}})
    return pd.DataFrame(rows)


def export_for_viewer(models: dict, s: pd.DataFrame) -> dict:
    """What the viewer needs to recompute any what-if in the browser.

    Each reception's linear predictors are recovered exactly from the models'
    own predictions with the marking terms set to zero (shape model: log-odds of
    Half-turned and Back to goal against Facing forward; outcome model: log-odds
    of playing forward when Half-turned). The browser then adds the marking and
    shape coefficients.
    """
    sm, om = models["shape"], models["outcome"]
    base = s.assign(log_goalside=0.0, tight_goalside=0)
    p = np.clip(np.asarray(sm.predict(base)), 1e-12, 1)
    eta_shape = np.log(p[:, 1:] / p[:, [0]])
    q = np.clip(np.asarray(om.predict(base.assign(shape="Half-turned"))), 1e-12, 1 - 1e-12)
    eta_out = np.log(q / (1 - q))
    sp, op = sm.params, om.params
    key = "C(shape, Treatment('Half-turned'))[T.{}]"
    return {
        "shape_eta": np.round(eta_shape, 5).tolist(), "outcome_eta": np.round(eta_out, 5).tolist(),
        "shape_coef": {"log_goalside": sp.loc["log_goalside"].round(5).tolist(),
                       "tight_goalside": sp.loc["tight_goalside"].round(5).tolist()},
        "outcome_coef": {"log_goalside": round(float(op["log_goalside"]), 5),
                         "tight_goalside": round(float(op["tight_goalside"]), 5),
                         "Facing forward": round(float(op[key.format("Facing forward")]), 5), "Half-turned": 0.0,
                         "Back to goal": round(float(op[key.format("Back to goal")]), 5)},
    }
