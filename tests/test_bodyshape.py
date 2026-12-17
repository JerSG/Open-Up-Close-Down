import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from bodyshape import extract, features, orientation


def joints_facing(deg, width=0.4, err=8.0):
    """Synthetic torso facing ``deg`` degrees, centred at the origin."""
    r = np.radians(deg)
    fwd = np.array([np.cos(r), np.sin(r)])
    left = np.array([-fwd[1], fwd[0]])  # left of the facing direction
    j = {}
    for name, w, off in (("Shoulder", width, 0.0), ("Hip", width * 0.7, 0.0)):
        for side, sign in (("l", 1), ("r", -1)):
            x, y = sign * left * w / 2
            j[f"{side}{name}"] = {"xyz": [x, y, 1.0], "p90_mae_cm": err}
    for side, sign in (("l", 1), ("r", -1)):
        x, y = sign * left * 0.08
        j[f"{side}Ear"] = {"xyz": [x, y, 1.6], "p90_mae_cm": err}
    nx, ny = fwd * 0.1
    j["nose"] = {"xyz": [nx, ny, 1.6], "p90_mae_cm": err}
    return j


@pytest.mark.parametrize("deg", [0, 45, 90, 135, -170, -90])
def test_torso_heading_recovers_direction(deg):
    h = orientation.torso_heading(joints_facing(deg))
    assert h.reason == "ok"
    assert orientation.angle_between(h.heading, deg) < 1e-6
    assert orientation.angle_between(h.head, deg) < 1e-6


def test_gates():
    assert orientation.torso_heading(None).reason == "no_pose"
    j = joints_facing(0)
    del j["lHip"]
    assert orientation.torso_heading(j).reason == "missing_joint"
    assert orientation.torso_heading(joints_facing(0, width=0.05)).reason == "shoulder_width"
    assert orientation.torso_heading(joints_facing(0, err=40)).reason == "accuracy"
    twisted = joints_facing(0)
    twisted.update({k: v for k, v in joints_facing(120).items() if "Hip" in k})
    assert orientation.torso_heading(twisted).reason == "twist"


def test_wrap_and_angle_between():
    assert orientation.wrap_deg(190) == pytest.approx(-170)
    assert orientation.angle_between(170, -170) == pytest.approx(20)


def test_frame_conversion():
    assert extract.to_pose_frame(100) == 250
    assert extract.to_pose_frame(101) == 252  # 252.5 rounds to even


def test_iter_pose_frames(tmp_path):
    lines = [json.dumps({"frame": f, "player_data": []}) for f in range(20)]
    arc = tmp_path / "1.jsonl.zip"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("1.jsonl", "\n".join(lines) + "\n")
    got = [f["frame"] for f in extract.iter_pose_frames(arc, {3, 7, 11})]
    assert got == [3, 7, 11]


def test_features_attacking_frame():
    # one reception at the centre spot, team attacking right-to-left in raw coords
    rec = pd.DataFrame({
        "attacking_side": ["right_to_left"], "x_start": [0.0], "y_start": [0.0],
        "pass_angle_received": [0.0], "player_position": ["LDM"],
    })
    # raw heading 180 = facing -x = the goal this team attacks
    windows = pd.DataFrame({"rec_idx": [0, 0], "offset": [0, -10], "heading": [180.0, 0.0]})
    out = features.reception_features(rec, windows)
    assert out.loc[0, "body_to_goal"] == pytest.approx(0)
    assert out.loc[0, "shape"] == "Facing forward"
    assert out.loc[0, "open_up_1s"] == pytest.approx(180)
    assert out.loc[0, "body_to_ball"] == pytest.approx(180)  # pass came from behind
    assert bool(out.loc[0, "ball_from_behind"])


def test_opponent_context_goal_side():
    receiver = {"player_id": 1, "x": 0.0, "y": 0.0}
    players = [receiver,
               {"player_id": 2, "x": 2.0, "y": 0.0},    # opponent, goal-side (team attacks +x)
               {"player_id": 3, "x": -4.0, "y": 0.0},   # opponent, behind
               {"player_id": 4, "x": 1.0, "y": 0.0}]    # teammate, ignored
    ctx = extract.opponent_context(players, receiver, {2, 3}, attacking_sign=1.0, pitch_length=105)
    assert ctx["opp_nearest_m"] == pytest.approx(2.0)
    assert ctx["opp_goalside_m"] == pytest.approx(2.0)
    assert ctx["opp_within_5m"] == 2
    # same picture, team attacking -x: the opponent at x=-4 is now the goal-side one
    flipped = extract.opponent_context(players, receiver, {2, 3}, attacking_sign=-1.0, pitch_length=105)
    assert flipped["opp_goalside_m"] == pytest.approx(4.0)


def test_iter_pose_frames_gz(tmp_path):
    import gzip
    arc = tmp_path / "s.jsonl.gz"
    with gzip.open(arc, "wt") as fh:
        for f in range(5):
            fh.write(json.dumps({"frame": f, "player_data": []}) + "\n")
    assert [f["frame"] for f in extract.iter_pose_frames(arc)] == [0, 1, 2, 3, 4]


def test_arrival_time_and_turning():
    from bodyshape import pitchcontrol as pc
    # standing still, 10 m away, no turning cost: reaction + accelerate/run
    t0 = pc.arrival_time(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 10.0, 0.0, 0.2, None)
    d_acc = 8.0 ** 2 / (2 * pc.ACCEL)
    assert t0 == pytest.approx(0.2 + np.sqrt(2 * 10 / pc.ACCEL) if 10 < d_acc else 0.2 + 8 / pc.ACCEL + (10 - d_acc) / 8)
    # facing away costs 180 / turn_rate extra
    t1 = pc.arrival_time(0.0, 0.0, 0.0, 0.0, 8.0, 180.0, 10.0, 0.0, 0.2, 360.0)
    assert t1 - t0 == pytest.approx(0.5)


def test_auc_and_logit():
    from bodyshape import pitchcontrol as pc
    y = np.array([0, 0, 1, 1])
    assert pc.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert pc.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 1))
    yy = (rng.random(2000) < 1 / (1 + np.exp(-(0.5 + 2 * x[:, 0])))).astype(float)
    w = pc._logit_fit(x, yy)
    assert w[1] == pytest.approx(2.0, abs=0.3)


def test_lofted_ball_cannot_be_cut_out_midway():
    from bodyshape import pitchcontrol as pc
    # passer at 0, receiver standing 30 m away, one defender standing right on the line at 12 m
    rows = []
    for pid, team, x in ((1, "A", 0.0), (2, "A", 30.0), (3, "B", 12.0)):
        rows.append({"match_id": 1, "event_id": "e", "frame": 0, "completed": 1, "xpass_sc": np.nan,
                     "receiver_id": 2, "attacking_team": "A", "ball_x": 0.0, "ball_y": 0.0,
                     "player_id": pid, "team_id": team, "x": x, "y": 0.0, "vx": 0.0, "vy": 0.0, "vmax": 8.0})
    ground = pd.DataFrame(rows).assign(loft_z=0.2)
    lofted = pd.DataFrame(rows).assign(loft_z=3.0)
    g = pc.pass_features(ground, 0.2, None, 15.0).iloc[0]
    l = pc.pass_features(lofted, 0.2, None, 15.0).iloc[0]
    assert g["def_margin"] < 0          # on the ground, the defender is already in the lane
    assert l["def_margin"] > g["def_margin"]  # in the air, they must get to where it lands
    assert l["lofted"] == 1 and g["lofted"] == 0


def test_boosted_pass_model_learns_margin():
    from bodyshape import pitchcontrol as pc
    rng = np.random.default_rng(1)
    f = pd.DataFrame({c: rng.normal(size=600) for c in pc.TREE_FEATURES})
    f["completed"] = (rng.random(600) < 1 / (1 + np.exp(-3 * f["def_margin"]))).astype(int)
    model = pc.fit_boosted(f, pc.TREE_FEATURES)
    p = pc.predict_boosted(model, f)
    assert pc.auc(f["completed"], p) > 0.8


def test_marking_effect_detects_forced_back_to_goal():
    from bodyshape import analysis
    rng = np.random.default_rng(3)
    n = 900
    gs = rng.uniform(0.5, 20, n)
    tight = (gs < 3).astype(int)
    back = rng.random(n) < np.where(tight == 1, 0.65, 0.2)
    s = pd.DataFrame({
        "shape": np.where(back, "Back to goal", np.where(rng.random(n) < 0.5, "Half-turned", "Facing forward")),
        "opp_goalside_m": gs, "tight_goalside": tight, "log_nearest": np.log(gs + 0.5),
        "played_forward": (rng.random(n) < np.where(back, 0.1, 0.25)).astype(int),
        "position_group": rng.choice(["CM", "FB", "W"], n), "third_start": rng.choice(["a", "b"], n),
        "pass_range_received": rng.choice(["short", "medium"], n), "press": rng.integers(1, 4, n),
        "match_id": rng.choice([1, 2], n)})
    out = analysis.marking_effect(s)
    adj = out["adjusted"].iloc[0]
    assert adj["back_to_goal_with_tight_marker"] > adj["back_to_goal_without"]
    assert adj["odds_ratio"] > 2
    assert list(out["by_distance"]["nearest_goal_side_opponent"])[0] == "< 3 m"


def test_defensive_evaluation_credits_markers(tmp_path):
    import json as _json
    from bodyshape import analysis
    rng = np.random.default_rng(5)
    players = [{"id": 100 + i, "team_id": 1 if i < 5 else 2, "short_name": f"P{i}"} for i in range(10)]
    meta = {"home_team": {"id": 1, "short_name": "Home"}, "away_team": {"id": 2, "short_name": "Away"}, "players": players}
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "7_match.json").write_text(_json.dumps(meta), encoding="utf-8")
    n = 600
    marker = rng.choice([100, 101, 102, 105, 106, 107], n)
    good = np.isin(marker, [100, 101])          # these two defenders close receivers far more often
    back = rng.random(n) < np.where(good, 0.6, 0.2)
    s = pd.DataFrame({
        "match_id": 7, "index": np.arange(n), "goalside_marker_id": marker,
        "shape": np.where(back, "Back to goal", "Half-turned"), "played_forward": (rng.random(n) < np.where(back, 0.1, 0.3)).astype(int),
        "tight_goalside": rng.integers(0, 2, n), "position_group": rng.choice(["CM", "W"], n), "third_start": rng.choice(["a", "b"], n),
        "pass_range_received": rng.choice(["short", "long"], n), "pass_direction_received": rng.choice(["forward", "sideway_left"], n)})
    out = analysis.defensive_evaluation(s, tmp_path, min_receptions=30, n_boot=50)
    top = out["defenders"].iloc[0]
    assert top["marker"] in ("P0", "P1")
    assert top["closed_above_expected"] > 0.15
    assert set(out["teams"]["defending_team"]) == {"Home", "Away"}


def test_maxwell_scale_and_heading_draws():
    from scipy.stats import chi
    from bodyshape import uncertainty as U
    assert chi(3).ppf(0.9) == pytest.approx(U.MAXWELL_P90, abs=0.001)
    # a torso facing +y (90 deg); zero error gives exactly that heading
    j = pd.DataFrame([{"lShoulder_x": -0.2, "lShoulder_y": 0.0, "rShoulder_x": 0.2, "rShoulder_y": 0.0,
                       "lHip_x": -0.15, "lHip_y": 0.0, "rHip_x": 0.15, "rHip_y": 0.0,
                       "lShoulder_err": 0.0, "rShoulder_err": 0.0, "lHip_err": 0.0, "rHip_err": 0.0}])
    d0 = U.heading_draws(j, 50)
    assert np.allclose(d0, -90.0) or np.allclose(d0, 90.0)
    assert orientation.angle_between(float(d0[0, 0]), float(orientation.torso_heading({
        k: {"xyz": [j[f"{k}_x"][0], j[f"{k}_y"][0], 1.0], "p90_mae_cm": 1.0} for k in ("lShoulder", "rShoulder", "lHip", "rHip")}).heading)) < 1e-6
    # more joint error, more heading spread
    noisy = j.assign(**{f"{k}_err": 10.0 for k in ("lShoulder", "rShoulder", "lHip", "rHip")})
    sd = U.circular_sd(U.heading_draws(noisy, 2000))[0]
    assert 3 < sd < 30


def test_simulator_marking_closes_shape_and_browser_formula_matches():
    from bodyshape import simulate as S
    rng = np.random.default_rng(9)
    n = 1500
    d = rng.uniform(0.5, 20, n)
    back = rng.random(n) < 1 / (1 + np.exp(-(1.0 - 0.8 * np.log(d + 0.5))))
    shape = np.where(back, "Back to goal", rng.choice(["Half-turned", "Facing forward"], n))
    fwd = (rng.random(n) < np.where(back, 0.1, 0.3)).astype(int)
    s = pd.DataFrame({"shape": shape, "played_forward": fwd, "log_goalside": np.log(d + 0.5), "tight_goalside": (d < 3).astype(int),
                      "position_group": rng.choice(["CM", "W"], n), "third_start": rng.choice(["a", "b"], n),
                      "pass_range_received": rng.choice(["short", "long"], n), "match_id": rng.choice([1, 2], n)})
    m = S.fit(s)
    near, far = S.predict(m, s, distance_m=1.0).mean(), S.predict(m, s, distance_m=15.0).mean()
    assert near["p_Back to goal"] > far["p_Back to goal"] + 0.1
    assert near["p_forward"] < far["p_forward"]
    ex = S.export_for_viewer(m, s)
    lg, tt = np.log(d + 0.5), (d < 3).astype(int)
    eta = np.array(ex["shape_eta"]) + np.outer(lg, ex["shape_coef"]["log_goalside"]) + np.outer(tt, ex["shape_coef"]["tight_goalside"])
    ps = np.column_stack([np.ones(n), np.exp(eta)]); ps /= ps.sum(1, keepdims=True)
    ref = S.predict(m, s, distance_m=d)
    assert np.allclose(ps, ref[[f"p_{k}" for k in ("Facing forward", "Half-turned", "Back to goal")]].to_numpy(), atol=1e-4)


def test_drill_markdown_has_every_section():
    from bodyshape import drills
    cards = [{"team": "Home", "side": "Attacking", "title": "Receive half-turned", "focus": "central midfielders, middle third",
              "evidence": "e", "setup": "s", "coaching_points": ["a", "b"], "kpi": "k", "examples": ["1-8_1"]},
             {"team": "Home", "side": "Defending", "title": "Goal-side squeeze", "focus": "goal-side markers, middle third",
              "evidence": "e", "setup": "s", "coaching_points": ["c"], "kpi": "k", "examples": []}]
    md = drills.to_markdown(cards)
    for part in ("## Home", "### Attacking: Receive half-turned", "### Defending: Goal-side squeeze",
                 "**Why.**", "**Drill.**", "**Coaching points**", "**KPI.**", "1-8_1", "none"):
        assert part in md


def test_pitch_control_favours_the_closer_team():
    from bodyshape import pitchcontrol as pc
    # one attacker and one defender; the target is 2 m from the attacker and 12 m from the defender
    def packed(att_x, def_x):
        return {"pos": np.array([[[att_x, 0.0], [def_x, 0.0]]]), "vel": np.zeros((1, 2, 2)), "vmax": np.full((1, 2), 7.0),
                "att": np.array([[True, False]]), "gk": np.zeros((1, 2), bool), "present": np.ones((1, 2), bool),
                "ball": np.array([[-20.0, 0.0]]), "target": np.array([[0.0, 0.0]])}
    near = pc.control_probability(packed(2.0, 12.0), 0.4, 0.35, 15.0)[0]
    far = pc.control_probability(packed(12.0, 2.0), 0.4, 0.35, 15.0)[0]
    assert near > 0.9 and far < 0.1
    assert pc._segment_distance(np.array([[5.0, 3.0], [-4.0, 0.0]]), np.zeros(2), np.array([10.0, 0.0])).tolist() == [3.0, 4.0]


def test_viewer_joints_are_flat_and_mirrored():
    from bodyshape import viewer
    J = {n: {"xyz": [10.0 + 0.1 * k, 5.0, 1.0]} for k, n in enumerate(viewer.JOINTS)}
    J["lHip"]["xyz"], J["rHip"]["xyz"] = [10.0, 5.2, 0.9], [10.0, 4.8, 0.9]
    out = viewer._joints3d(J, 1.0)
    assert len(out) == 3 * len(viewer.JOINTS)
    nose = out[:3]
    assert nose == [0, 0, 100]                       # hip centre is (10, 5); height kept in cm
    mirrored = viewer._joints3d(J, -1.0)
    assert mirrored[3 * 1] == -out[3 * 1] and mirrored[3 * 1 + 2] == out[3 * 1 + 2]
    assert viewer._joints3d({"nose": {"xyz": [0, 0, 0]}}, 1.0) is None


def test_evaluate_reports_gap_interval_against_skillcorner():
    from bodyshape import pitchcontrol as pc
    rng = np.random.default_rng(3)
    y = (rng.random(400) < 0.7).astype(int)
    p = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, 400), 0.01, 0.99)
    f = pd.DataFrame({"completed": y, "xpass_sc": p})
    r = pc.evaluate(f, p, n_boot=200)
    assert r["auc"] == r["skillcorner_auc"]
    assert r["gap_vs_skillcorner_lo"] == 0 and r["gap_vs_skillcorner_hi"] == 0


def test_sensitivity_grid_keeps_a_built_in_effect(monkeypatch):
    from bodyshape import analysis
    monkeypatch.setattr(analysis, "SWEEP_CUTS", ((55, 115), (65, 125)))
    monkeypatch.setattr(analysis, "SWEEP_ERROR_CM", (15.0, 20.0))
    monkeypatch.setattr(analysis, "SWEEP_TWIST_DEG", (75.0,))
    monkeypatch.setattr(analysis, "SWEEP_TIGHT_M", (2.5, 3.5))
    rng = np.random.default_rng(5)
    n = 1200
    gs = rng.uniform(0.5, 20, n)
    # a tight marker turns the receiver; a turned receiver rarely plays forward
    angle = np.clip(rng.normal(np.where(gs < 3, 140, 80), 40), 0, 180)
    s = pd.DataFrame({
        "body_to_goal": angle, "opp_goalside_m": gs, "err_cm_rec": rng.uniform(5, 20, n), "twist_rec": rng.uniform(0, 70, n),
        "played_forward": (rng.random(n) < np.where(angle > 120, 0.08, 0.3)).astype(int),
        "log_nearest": np.log(np.minimum(gs, rng.uniform(0.5, 20, n)) + 0.5), "log_goalside": np.log(gs + 0.5),
        "tight_goalside": (gs < 3).astype(int),
        "opp_5m": rng.integers(0, 3, n), "diff": rng.integers(1, 3, n), "press": rng.integers(1, 4, n),
        "position_group": rng.choice(["CM", "FB", "W"], n), "third_start": rng.choice(["a", "b"], n),
        "pass_range_received": rng.choice(["short", "medium"], n), "match_id": rng.choice([1, 2], n),
        "player_id": rng.integers(1, 60, n)})
    g = analysis.sensitivity_grid(s)
    assert len(g["shape"]) == 4 and len(g["marking"]) == 8
    summary = g["summary"].set_index("result")["share_same_direction"]
    assert summary["back-to-goal forward-play gap"] == 1.0
    assert summary["tight-marking odds ratio"] == 1.0


def test_damaged_pose_download_is_fetched_again(tmp_path, monkeypatch):
    import hashlib
    from bodyshape import data
    good = b"pose-bytes" * 100
    monkeypatch.setitem(data.POSE_FILES, 1, (len(good), hashlib.sha256(good).hexdigest()))
    calls = []

    def fake_fetch(url, dest):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # first download arrives damaged (right size, wrong bytes), the second is good
        dest.write_bytes(good if len(calls) > 1 else b"x" * len(good))
        return dest

    monkeypatch.setattr(data, "_fetch", fake_fetch)
    out = data.download_pose(1, tmp_path)
    assert out.read_bytes() == good and len(calls) == 2
