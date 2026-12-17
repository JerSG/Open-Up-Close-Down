"""Reproduce every number and figure: ``python -m bodyshape``."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import analysis, data, plots


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bodyshape", description=__doc__)
    ap.add_argument("--data-dir", default="data", help="where to download data (default: ./data)")
    ap.add_argument("--out-dir", default="outputs", help="where to write results (default: ./outputs)")
    ap.add_argument("--n-boot", type=int, default=300, help="bootstrap resamples (default: 300)")
    ap.add_argument("--skip-pitch-control", action="store_true",
                    help="skip the 20-match pitch-control study (saves a 1.8 GB download)")
    args = ap.parse_args(argv)
    data_dir, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("1/5  Downloading data (skipped if already present) ...", flush=True)
    data.download_all(data_dir, tracking=not args.skip_pitch_control)

    print("2/5  Measuring body shape at every reception ...", flush=True)
    df = analysis.build_dataset(data_dir)
    df.to_csv(out / "receptions.csv.gz", index=False)
    s = analysis.analysis_sample(df)

    print("3/5  Checking the heading measure ...", flush=True)
    checks = analysis.validate_headings(data_dir)

    print(f"4/5  Estimating effects ({args.n_boot} player bootstraps per model) ...", flush=True)
    overall = pd.concat([analysis.bootstrap(s, o, n_boot=args.n_boot)
                         for o in ("played_forward", "beat_opponent", "lost_ball")])
    by_press = {o: analysis.bootstrap(s, o, by_pressure=True, n_boot=args.n_boot)
                for o in ("played_forward", "lost_ball")}
    curve = analysis.angle_curve(s)
    profiles = analysis.player_profiles(s)
    raw = (s.groupby("shape")[["played_forward", "beat_opponent", "lost_ball", "time_on_ball", "one_touch"]]
           .agg(lambda x: x.astype(float).mean()).assign(n=s.groupby("shape").size()))
    positions = (s.groupby("position_group")["shape"].value_counts(normalize=True)
                 .unstack().round(3).assign(n=s.groupby("position_group").size()))
    print("     ... within-player comparison, opening up, robustness", flush=True)
    within = analysis.within_player(s)
    opened = analysis.opening_up(s)
    robust = analysis.robustness(df)
    sweep = analysis.sensitivity_grid(s)
    baseline = analysis.tracking_only_baseline(df, data_dir)
    marking = analysis.marking_effect(s)
    defence = analysis.defensive_evaluation(s, data_dir)
    from . import simulate
    sim_models = simulate.fit(s)
    sim = {"marker_curve": simulate.curve(sim_models, s), "teams": simulate.team_simulation(sim_models, s, data_dir),
           "attack": simulate.attack_simulation(sim_models, s)}
    from . import drills
    cards = drills.build(s, data_dir)
    drills.write(cards, out / "training_plan.md")
    print("     ... propagating body-pose measurement error (Monte Carlo)", flush=True)
    from . import uncertainty
    unc = uncertainty.run(df, data_dir, data.POSE_MATCHES, n_boot=args.n_boot)
    overall.to_csv(out / "adjusted_rates.csv", index=False)
    pd.concat(by_press.values()).to_csv(out / "adjusted_rates_by_pressure.csv", index=False)
    curve.to_csv(out / "angle_curve.csv", index=False)
    profiles.to_csv(out / "player_profiles.csv", index=False)
    raw.round(4).to_csv(out / "raw_rates_by_shape.csv")
    opened.round(4).to_csv(out / "opening_up.csv", index=False)
    within.round(4).to_csv(out / "within_player.csv", index=False)
    robust.round(4).to_csv(out / "robustness.csv", index=False)
    for name, table in sweep.items():
        table.round(4).to_csv(out / f"sensitivity_{name}.csv", index=False)
    baseline.round(4).to_csv(out / "tracking_only_baseline.csv", index=False)
    for name, table in marking.items():
        table.round(4).to_csv(out / f"marking_{name}.csv", index=False)
    for name, table in defence.items():
        table.round(4).to_csv(out / f"defence_{name}.csv", index=False)
    for name, table in sim.items():
        table.round(4).to_csv(out / f"simulation_{name}.csv", index=False)
    for name, table in unc.items():
        table.round(4).to_csv(out / f"uncertainty_{name}.csv", index=False)
    positions.to_csv(out / "shape_by_position.csv")

    if not args.skip_pitch_control:
        from . import pitchcontrol
        print("     ... pitch-control study on all 20 matches", flush=True)
        study = pitchcontrol.run_study(data_dir)
        study["model"].round(4).to_csv(out / "pitch_control_model.csv", index=False)
        study["facing"].round(4).to_csv(out / "pitch_control_facing.csv", index=False)

    print("5/5  Drawing figures ...", flush=True)
    plots.figure_method(s, data_dir, out / "fig1_method.png")
    from . import viewer
    print("     ... building the Reception Lab viewer", flush=True)
    extras, page = viewer.lab_extras(s, data_dir, unc["per_reception"])
    viewer.write_viewer(viewer.build_clips(s, data_dir, extras), out / "reception_lab.html", page=page)
    plots.figure_results(curve, marking["by_distance"], s, robust, within, out / "fig2_results.png")

    summary = {"coverage": analysis.coverage(df), "validation": checks,
               "runtime_s": round(time.time() - t0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print("\nAdjusted rates (95% player-bootstrap CI):")
    print(overall.round(3).to_string(index=False))
    print("\nWithin-player differences vs half-turned (player fixed effects):")
    print(within.round(3).to_string(index=False))
    print("\nRobustness: back-to-goal minus half-turned")
    print(robust[["variant", "n", "played_forward_gap", "beat_opponent_gap", "lost_ball_gap"]].round(3).to_string(index=False))
    print("\nDefending: does tight goal-side marking force a closed body shape?")
    for table in marking.values():
        print(table.round(3).to_string(index=False))
    print("\nDefensive evaluation: body shape forced, against expectation (teams; defenders in outputs/)")
    print(defence["teams"].round(3).to_string(index=False))
    print("Split-half reliability of defender scores:", defence["reliability"].round(3).to_dict("records"))
    print("\nSimulated defence: forward plays per 100 receptions, as played vs every marker at 2 m")
    print(sim["teams"].to_string(index=False))
    print("Simulated attack: back-to-goal receptions, % played forward as received vs if half-turned / facing forward")
    print(sim["attack"].to_string(index=False))
    print("\nBody-pose measurement error, propagated into the results:")
    print(unc["noise"].round(3).to_string(index=False))
    print(unc["summary"].round(3).to_string(index=False))
    print("\nCan tracking alone (no joints) tell body shape? Leave-one-match-out:")
    print(baseline.round(3).to_string(index=False))
    if not args.skip_pitch_control:
        print("\nPitch-control pass model (fitted on 18 matches, tested on the 2 pose matches):")
        print(study["model"].round(3).to_string(index=False))
        print("\nDoes knowing which way players face improve it? (cross-fitted on the pose matches)")
        print(study["facing"].round(4).to_string(index=False))
    print(f"\nDone. Everything is in {out.resolve()}")
    print(f"Open {(out / 'reception_lab.html').resolve()} in a browser to explore every reception.")


if __name__ == "__main__":
    main()
