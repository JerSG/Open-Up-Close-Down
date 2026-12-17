"""Turn the findings into training: one attacking and one defending drill card per team.

Every number on a card comes from the team's own receptions in the two pose
matches, and the expected gain comes from the fitted what-if models
(:mod:`bodyshape.simulate`). Each card links to real example receptions that
the Reception Lab can play.

* **Attacking card: "Receive half-turned".** For the position group that
  most often receives back to goal, a rondo-to-goal drill that rewards
  receiving half-turned, with the team's current numbers and the forward play
  the model expects if those receptions were half-turned.
* **Defending card: "Goal-side squeeze".** How often the team's goal-side
  marker is within 3 m at reception, a pressing drill that makes the marker
  close to touching distance while the ball travels, and the forward play the
  model expects to deny.

With two matches, the targets are starting points to check in the next
fixtures (each card's KPI), not settled standards.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, simulate

POSITION_NAMES = {"CB": "centre-backs", "FB": "full-backs", "CM": "central midfielders",
                  "AM": "attacking midfielders", "W": "wingers", "CF": "strikers"}
THIRD_NAMES = {"defensive_third": "own third", "middle_third": "middle third", "attacking_third": "final third"}


def _team_names(s: pd.DataFrame, data_dir) -> dict:
    names = {}
    for m in s["match_id"].unique():
        meta = json.loads((data.match_dir(int(m), data_dir) / f"{int(m)}_match.json").read_text(encoding="utf-8"))
        teams = {meta["home_team"]["id"]: meta["home_team"]["short_name"],
                 meta["away_team"]["id"]: meta["away_team"]["short_name"]}
        names.update({p["id"]: teams[p["team_id"]] for p in meta["players"]})
    return names


def _clip_id(r) -> str:
    return f"{int(r['match_id'])}-{r['event_id']}"


def build(s: pd.DataFrame, data_dir=data.DEFAULT_DATA_DIR, min_group: int = 15) -> list[dict]:
    """Drill cards for every team, as plain dictionaries."""
    models = simulate.fit(s)
    names = _team_names(s, data_dir)
    s = s.assign(back=(s["shape"] == "Back to goal").astype(int),
                 defending_team=s["goalside_marker_id"].map(lambda i: names.get(int(i), "?") if pd.notna(i) else "?"))
    league_back = s.groupby("position_group")["back"].mean()
    cards = []
    for team in sorted(s["team_shortname"].unique()):
        own = s[s["team_shortname"] == team]
        groups = own.groupby("position_group").agg(n=("back", "size"), back=("back", "mean"), fwd=("played_forward", "mean"))
        # players who regularly receive with their back to goal; defenders rarely do
        groups = groups[(groups["n"] >= min_group) & groups.index.isin(["CM", "AM", "W", "CF"])]
        # rank by back-to-goal receptions in excess of the league norm, then by how many there were
        groups = groups.assign(excess=groups["n"] * (groups["back"] - league_back.reindex(groups.index)),
                               count=groups["n"] * groups["back"])
        groups = groups.sort_values(["excess", "count"], ascending=False)
        if not groups.empty:
            pos = groups.index[0]
            g = own[own["position_group"] == pos]
            third = g[g["back"] == 1]["third_start"].mode()
            third = THIRD_NAMES.get(third.iloc[0], "middle third") if not third.empty else "middle third"
            closed = g[g["back"] == 1]
            gain = 0.0
            if len(closed):
                as_is = simulate.predict(models, closed, shape="Back to goal")["p_forward"].mean()
                half = simulate.predict(models, closed, shape="Half-turned")["p_forward"].mean()
                gain = float((half - as_is) * len(closed) / len(g) * 100)
            examples = closed.sort_values("body_to_goal", ascending=False).head(3)
            current = float(g["back"].mean())
            target = max(0.05, min(current - 0.10, max(float(league_back.get(pos, current)), current - 0.15)))
            cards.append({
                "team": team, "side": "Attacking", "title": "Receive half-turned",
                "focus": f"{POSITION_NAMES.get(pos, pos)}, {third}",
                "evidence": (f"{team}'s {POSITION_NAMES.get(pos, pos)} received back to goal {g['back'].mean():.0%} of the time "
                             f"({len(g)} receptions; all teams' {POSITION_NAMES.get(pos, pos)}: {league_back.get(pos, np.nan):.0%}) "
                             f"and played forward {g['played_forward'].mean():.0%}. The model expects about "
                             f"{gain:.0f} more forward plays per 100 receptions if those had been half-turned."),
                "setup": ("4v2 rondo in a 20 x 15 m box with a mini-goal on the far side. The receiver starts with a "
                          "defender on their back; the pass comes from behind. A forward pass or carry to the goal scores "
                          "2, a safe pass back scores 0."),
                "coaching_points": ["Check the shoulder before the pass is played, not after.",
                                    "Open the hips to a half-turn (60-120 degrees to goal) as the ball travels.",
                                    "Receive on the back foot; the first touch goes forward or across, never back into the marker.",
                                    "Under a tight marker, stay half-turned rather than square: it loses the ball less."],
                "kpi": (f"Back-to-goal receptions for {POSITION_NAMES.get(pos, pos)} at or below {target:.0%} "
                        f"in the next two matches (now {current:.0%})."),
                "examples": [_clip_id(r) for _, r in examples.iterrows()],
            })
        opp = s[s["defending_team"] == team]
        if len(opp):
            tight_rate = float(opp["tight_goalside"].mean())
            as_is = simulate.predict(models, opp)["p_forward"].mean()
            tight = simulate.predict(models, opp, distance_m=2.0)["p_forward"].mean()
            third = opp[opp["played_forward"] == 1]["third_start"].mode()
            third = THIRD_NAMES.get(third.iloc[0], "middle third") if not third.empty else "middle third"
            examples = opp[(opp["tight_goalside"] == 1) & (opp["back"] == 1) & (opp["played_forward"] == 0)].head(3)
            cards.append({
                "team": team, "side": "Defending", "title": "Goal-side squeeze",
                "focus": f"goal-side markers, {third}",
                "evidence": (f"When opponents received against {team}, the goal-side marker was within 3 m "
                             f"{tight_rate:.0%} of the time ({len(opp)} receptions). Opponents played forward "
                             f"{opp['played_forward'].mean():.0%} of the time. With every marker at 2 m, the model "
                             f"expects {(as_is - tight) * 100:.0f} fewer forward plays per 100 receptions "
                             f"({as_is:.0%} to {tight:.0%})."),
                "setup": ("3v3 plus a server in a 25 x 20 m area with two end-zones. Each defender starts 6 m goal-side of "
                          "an attacker. On the server's pass, the marker must close to within an arm's length before the "
                          "ball arrives. Defenders score when the receiver has to play backwards or sideways."),
                "coaching_points": ["Move while the ball travels: the gap closed before the touch is what forces the turn.",
                                    "Arrive goal-side and slightly inside, so the receiver can only open towards the touchline.",
                                    "Stop at touching distance; don't dive in. A closed receiver plays back on their own.",
                                    "If the receiver is already half-turned, delay and screen the forward pass instead."],
                "kpi": (f"Goal-side marker within 3 m at {min(tight_rate + 0.10, 0.9):.0%}+ of opponent receptions "
                        f"(now {tight_rate:.0%})."),
                "examples": [_clip_id(r) for _, r in examples.iterrows()],
            })
    return cards


def to_markdown(cards: list[dict]) -> str:
    lines = ["# Training plan from body shape at reception", "",
             "Generated by `bodyshape.drills` from the two SkillCorner body-pose matches. Targets are starting points "
             "to verify in the next fixtures, not settled standards. Example clip ids open in the Reception Lab.", ""]
    for team in sorted({c["team"] for c in cards}):
        lines += [f"## {team}", ""]
        for c in [c for c in cards if c["team"] == team]:
            lines += [f"### {c['side']}: {c['title']} ({c['focus']})", "", f"**Why.** {c['evidence']}", "",
                      f"**Drill.** {c['setup']}", "", "**Coaching points**"]
            lines += [f"- {p}" for p in c["coaching_points"]]
            lines += ["", f"**KPI.** {c['kpi']}", "", f"**Examples.** {', '.join(c['examples']) or 'none'}", ""]
    return "\n".join(lines)


def write(cards: list[dict], out: Path | str) -> Path:
    out = Path(out)
    out.write_text(to_markdown(cards), encoding="utf-8")
    return out
