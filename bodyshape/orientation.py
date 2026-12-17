"""Ground-plane body orientation from SkillCorner body pose joints.

Conventions
-----------
* Pitch coordinates in metres, origin at the centre spot, x along the long side.
* Angles in degrees, 0 = +x, counter-clockwise positive, range (-180, 180].
* ``z`` is ignored: SkillCorner documents it as accurate relative to the
  player's centroid only, so a heading uses ``x``/``y`` alone.

A torso heading is the average of two independent estimates, the
perpendicular to the shoulder line and the perpendicular to the hip line.
Using both halves the noise of either and lets us reject frames where the two
disagree badly, which is almost always a broken pose rather than a real twist.
The forward/backward sign of the perpendicular is checked against the nose,
which sits in front of the ears on every real head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

#: Plausible widths in metres. A pose outside these is collapsed or stretched.
SHOULDER_WIDTH_M = (0.15, 0.60)
HIP_WIDTH_M = (0.10, 0.50)

#: Default accuracy gate on the worse joint used (``p90_mae_cm``).
MAX_ERR_CM = 20.0

#: Shoulder and hip headings further apart than this are treated as unreliable.
MAX_TWIST_DEG = 75.0


def wrap_deg(a: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle (or array) to [-180, 180)."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def angle_between(a_deg: float, b_deg: float) -> float:
    """Unsigned angle between two headings, in [0, 180]."""
    return abs(float(wrap_deg(a_deg - b_deg)))


def heading_deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, dx))


def _perp_heading(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    """Heading perpendicular to a left->right joint axis, and the axis width.

    Facing +x, a player's left side is +y, so forward is the left->right axis
    rotated by +90 degrees.
    """
    dx, dy = right[0] - left[0], right[1] - left[1]
    return heading_deg(-dy, dx), math.hypot(dx, dy)


@dataclass(frozen=True)
class BodyHeading:
    """Result of :func:`torso_heading`. ``heading`` is None when unreliable."""

    heading: float | None
    shoulder: float | None
    hip: float | None
    head: float | None
    twist: float | None
    max_err_cm: float | None
    reason: str = "ok"


def _xy(joint: Mapping[str, Any]) -> tuple[float, float]:
    x, y, _ = joint["xyz"]
    return float(x), float(y)


def torso_heading(joints: Mapping[str, Any] | None, max_err_cm: float = MAX_ERR_CM,
                  max_twist_deg: float = MAX_TWIST_DEG) -> BodyHeading:
    """Estimate the direction a player's torso faces from one frame of joints.

    Args:
        joints: The ``joints`` dict of one player in one SkillCorner pose frame.
        max_err_cm: Reject if any of the four torso joints is less accurate.
        max_twist_deg: Reject if shoulder and hip headings differ by more.

    Returns:
        A :class:`BodyHeading`; ``heading`` is None with a ``reason`` when the
        frame fails a gate, so callers can count what was dropped.
    """
    if not joints:
        return BodyHeading(None, None, None, None, None, None, "no_pose")
    need = ("lShoulder", "rShoulder", "lHip", "rHip")
    if any(not joints.get(j) for j in need):
        return BodyHeading(None, None, None, None, None, None, "missing_joint")

    errs = [joints[j].get("p90_mae_cm") for j in need]
    err = max(e if e is not None else math.inf for e in errs)

    sh, sw = _perp_heading(_xy(joints["lShoulder"]), _xy(joints["rShoulder"]))
    hp, hw = _perp_heading(_xy(joints["lHip"]), _xy(joints["rHip"]))
    head = head_heading(joints)

    if not (SHOULDER_WIDTH_M[0] <= sw <= SHOULDER_WIDTH_M[1]):
        return BodyHeading(None, sh, hp, head, None, err, "shoulder_width")
    if not (HIP_WIDTH_M[0] <= hw <= HIP_WIDTH_M[1]):
        return BodyHeading(None, sh, hp, head, None, err, "hip_width")
    if err > max_err_cm:
        return BodyHeading(None, sh, hp, head, None, err, "accuracy")

    twist = angle_between(sh, hp)
    if twist > max_twist_deg:
        return BodyHeading(None, sh, hp, head, twist, err, "twist")

    # circular mean of the two estimates
    r = math.radians
    mean = heading_deg(math.cos(r(sh)) + math.cos(r(hp)), math.sin(r(sh)) + math.sin(r(hp)))
    return BodyHeading(mean, sh, hp, head, twist, err, "ok")


def head_heading(joints: Mapping[str, Any]) -> float | None:
    """Direction from the midpoint of the ears to the nose, or None."""
    try:
        lx, ly = _xy(joints["lEar"])
        rx, ry = _xy(joints["rEar"])
        nx, ny = _xy(joints["nose"])
    except (KeyError, TypeError):
        return None
    dx, dy = nx - (lx + rx) / 2, ny - (ly + ry) / 2
    if math.hypot(dx, dy) < 0.02:
        return None
    return heading_deg(dx, dy)
