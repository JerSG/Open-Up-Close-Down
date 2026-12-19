# Open Up, Close Down: body shape at the moment of reception

*Analytics Cup 2.0 · Football · Defensive Positioning* · **[Video (3 min)](https://youtu.be/x-NLVd2mYHo)** · **[Live demo](https://jersg.github.io/Open-Up-Close-Down/)**

**Get goal-side within 3 m and 65% of receivers must turn their back on goal; that is how marking stops forward play.**

## The question

Defenders are told to "get tight"; attackers to "open up" before receiving. Without body data neither cue has been measured. SkillCorner's body pose changes that:

**When the ball arrives, how much does the receiver's body shape decide what happens next, and how well does defensive marking force a closed one?**

## What I built

`bodyshape`, a tested Python package, attaches a **torso heading** to every pass reception.

1. **Heading.** Shoulder and hip lines, each rotated 90°, are averaged into "where the chest points". Frames are rejected if a joint's error (`p90_mae_cm`) exceeds 20 cm or shoulders and hips disagree by over 75°.
2. **Reception moment.** At each `pass_reception` I read the receiver's heading, and one second earlier, plus every opponent's position.
3. **Body-to-goal angle** between chest and goal centre, binned into *Facing forward* (<60°), *Half-turned* (60–120°) and *Back to goal* (>120°) (Figure 1).

![Figure 1](docs/figures/fig1_method.png)
*Figure 1. A: a real reception, attacking left to right. B: the shoulder and hip lines that define the chest direction. C: the three bins.*

**Validation.** Above 4 m/s the heading is within 90° of running direction 96.6% of the time.

**Pose error, propagated.** Each joint is redrawn 500 times from its published error, giving every reception a heading spread (median ±7°) and shape probabilities: 72% are at least 95% certain. Headline intervals were re-run with these draws.

**Sample.** 1,427 of 1,455 receptions (98%) have a reliable heading; I analyse the **885 outfield receptions of forward or sideways passes**.

**Model.** Logistic regressions control for pressure, difficulty, pitch third, position, pass length, match and **defender positions** (nearest and nearest *goal-side* opponent, opponents within 5 m). 95% intervals resample **players**.

## What I found

![Figure 2](docs/figures/fig2_results.png)
*Figure 2. A: outcomes by body-to-goal angle. B: body shape and forward play by goal-side defender distance (95% intervals). C: the back-to-goal gap across ten alternative analyses and within players.*

**1. Back to goal brakes progression.** Adjusted, back-to-goal receivers play forward **10%** of the time [6–15], against **23%** [18–29] half-turned and **29%** [23–36] facing forward; they beat an opponent 28% of the time, against 45% and 56%.

**2. It is not who the player is, or pose noise.** Comparing each player only with themselves, back to goal still costs **13 points** [5–21]; ten alternative analyses give 11–14 (Figure 2C), and it stays negative across all 60 combinations of cut-offs and pose-quality limits, and in every pose-error replicate.

**3. It costs progression, not possession.** Back-to-goal receivers lose the ball no more often (19% each).

**4. Under pressure, half-turned is the sweet spot.** It progresses almost as often as facing forward (21% vs 24%) but **loses the ball less** (23% vs 30%); intervals overlap.

**5. Defending: tight goal-side marking closes the receiver.** With the nearest goal-side defender within 3 m, **65%** of receptions are back to goal, falling to 19% beyond 8 m (Figure 2B), and 11% go forward (24% otherwise). Adjusted, a tight marker doubles the odds of a back-to-goal reception (odds ratio 2.3, p = 0.005; 1.2–4.8 with pose error; above 1 in all 300 threshold combinations); about 40% of its effect on forward play runs through shape.

**6. Simulated defence.** Chained models move every goal-side marker to 2 m: closed receptions rise from 28% to 52%, forward plays fall from 22 to 13 per 100. Half-turning back-to-goal receivers lifts forward play from 10% to 24%.

**7. A marking evaluation, honestly bounded.** `defensive_evaluation` credits each goal-side marker and team with closed shapes and forward play denied **beyond what the situation predicts**. Split-half reliability is near zero, so two matches cannot rank defenders; the tool awaits more pose matches.

**8. Body shape matters after the ball arrives, not before.** My pass model (arrival-time race, lane crowding, pitch control, boosted trees; balls above 1.5 m in their first 0.3 s count as lofted) uses nothing from the outcome. Holding out whole matches across all 20 (15,958 passes), it is **on par with SkillCorner's own model**: AUC 0.904 vs 0.904, gap −0.004 to +0.005. Adding players' facing does **not** improve it: orientation decides what the receiver does next, not whether the ball arrives.

**9. Tracking alone cannot see it.** A tracking-only model misses six in ten half-turned receptions.

## Explore it

The **Reception Lab** ([live demo](https://jersg.github.io/Open-Up-Close-Down/), or offline `outputs/reception_lab.html`) opens with three guided stories, then replays any reception top-down or in **3D** with both players' skeletons, the shape's certainty and the marker's gap. A **what-if** panel re-predicts it with the marker moved or the receiver turned. A defensive overview and each team's **training plan** complete it.

## Why it matters

- **Defending coaches**: a measurable target. Within 3 m goal-side, most receivers must turn their back; that is how marking stops forward play.
- **Attacking coaches**: evidence for "open up"; under pressure, half-turned, not square.

## Limitations

Two pose matches keep defender scores noisy and the pressure and pathway results suggestive. Late opening-up helps (+4 points), not significantly. Results are associations, not causes.

## Reproduce it

Python 3.9+ (tested to 3.15 on Linux, Windows, macOS); data from SkillCorner's official sources.

```bash
git clone https://github.com/JerSG/Open-Up-Close-Down bodyshape && cd bodyshape
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -q
```

**Quick run (seconds):**

```bash
pip install -e ".[notebook]"
jupyter notebook notebooks/quickstart.ipynb
```

**Full run (~3 GB download, ~20 minutes, ~4 GB disk):**

```bash
python -m bodyshape           # --skip-pitch-control skips finding 8 (saves 1.8 GB)
```

Then open `outputs/reception_lab.html`.

## Disclosure

Uses numpy, pandas, scipy, matplotlib, statsmodels, scikit-learn, Jupyter (BSD) and pytest (MIT); the viewer loads Google Fonts (SIL OFL). The shoulder-heading idea extends SkillCorner's body pose tutorial ([SkillCorner/opendata](https://github.com/SkillCorner/opendata)); the pitch-control input follows Spearman's published model (2018). Everything else is new.
