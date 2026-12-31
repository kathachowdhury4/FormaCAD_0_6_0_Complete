"""Cutting values: hand calculations, a time simulation of chatter, and the choice with its selector."""

import math

import numpy as np
import pytest

from workbench import model_pipeline
from workbench.cam_studio_flows import example_choice, example_values
from workbench.core import InputError
from workbench.cutting_choice import cutting_choice, cutting_values
from workbench.cutting_data import MATERIALS
from workbench.milling_stability import Spring, damped_limit, direction_factors, limit_depth, tool_spring


def test_values_agree_with_hand_calculation():
    q = {**example_values(), "volume_mm3": 40_000.0}
    r = cutting_values(**q)
    rpm = 1000 * 150 / (math.pi * 12)
    assert r["rpm"] == pytest.approx(rpm) and r["feed_mm_min"] == pytest.approx(rpm * 4 * 0.07)
    # mean chip of a climb cut: fz * (ae / r) / engaged angle
    angle = math.acos(1 - 2 * 5 / 12)
    chip = 0.07 * (5 / 6) / angle
    kc = 1700 * chip**-0.25
    assert r["specific_force_n_mm2"] == pytest.approx(kc)
    # the mean power of a chip force law is kc times the removal rate
    assert r["power_kw"] == pytest.approx(kc * r["removal_mm3_min"] / 60e6, rel=0.02)
    assert r["cutting_time_min"] == pytest.approx(40_000 / (0.4 * 5 * r["feed_mm_min"]))
    m = MATERIALS["steel"]
    life = m.life_min * ((0.072 / 0.07) ** 0.3 * (6 / 0.4) ** 0.12) ** 4
    assert r["tool_life_min"] == pytest.approx(life)
    edges = r["cutting_time_min"] / life
    assert r["cost"] == pytest.approx(r["cutting_time_min"] + edges * 2 + edges * 45)


def test_double_speed_costs_sixteen_times_the_life_in_steel():
    q = example_values()
    slow, fast = cutting_values(**q), cutting_values(**{**q, "vc_m_min": 300.0})
    assert slow["tool_life_min"] / fast["tool_life_min"] == pytest.approx(16)


def _grows(spring, teeth, kt, kr, engagement, rpm, depth):
    """Simulation of the regenerating cut in time with real teeth; true when the vibration grows."""
    mass = spring.stiffness_n_mm / (2 * math.pi * spring.frequency_hz) ** 2
    damp = 2 * spring.damping * math.sqrt(spring.stiffness_n_mm * mass)
    steps = 200
    period = 60 / (rpm * teeth)
    dt = period / steps
    turns = 80
    x = np.zeros((turns + 1) * steps + 1)
    y = np.zeros_like(x)
    vx = vy = 0.0
    x[steps], y[steps] = 1e-3, 1e-3
    for n in range(steps, (turns + 1) * steps):
        fx = fy = 0.0
        for j in range(teeth):
            phi = (2 * math.pi * rpm / 60 * n * dt + 2 * math.pi * j / teeth) % (2 * math.pi)
            if not engagement[0] <= phi <= engagement[1]:
                continue
            # only the dynamic chip counts for stability
            chip = (x[n] - x[n - steps]) * math.sin(phi) + (y[n] - y[n - steps]) * math.cos(phi)
            ft, fr = kt * depth * chip, kr * kt * depth * chip
            fx += -ft * math.cos(phi) - fr * math.sin(phi)
            fy += ft * math.sin(phi) - fr * math.cos(phi)
        vx += dt * (fx - damp * vx - spring.stiffness_n_mm * x[n]) / mass
        vy += dt * (fy - damp * vy - spring.stiffness_n_mm * y[n]) / mass
        x[n + 1], y[n + 1] = x[n] + dt * vx, y[n] + dt * vy
    size = np.hypot(x, y).reshape(-1)[1:].reshape(turns + 1, steps).max(1)
    return size[-10:].mean() > size[10:20].mean()


@pytest.mark.parametrize("rpm", [6000, 9100])
def test_stability_limit_agrees_with_a_simulation_in_time(rpm):
    spring, slot = Spring(900.0, 8000.0, 0.03), (0.0, math.pi)
    limit = limit_depth(spring, 4, 800.0, 0.3, slot, rpm)
    assert 0.05 < limit < 5
    assert not _grows(spring, 4, 800.0, 0.3, slot, rpm, 0.75 * limit)
    assert _grows(spring, 4, 800.0, 0.3, slot, rpm, 1.3 * limit)


def test_direction_factors_are_the_integrals_of_the_tooth_forces():
    kr, start, end = 0.35, 0.4, 2.5
    p = np.linspace(start, end, 200_001)
    mean = lambda f: float(np.trapezoid(f, p))
    want = (
        mean(-np.sin(2 * p) - kr * (1 - np.cos(2 * p))),
        mean(-(1 + np.cos(2 * p)) - kr * np.sin(2 * p)),
        mean((1 - np.cos(2 * p)) - kr * np.sin(2 * p)),
        mean(np.sin(2 * p) - kr * (1 + np.cos(2 * p))),
    )
    assert direction_factors(start, end, kr) == pytest.approx(want, abs=1e-6)


def test_rubbing_helps_slow_cuts_only():
    spring = Spring.read(tool_spring(12, 40))
    plain = limit_depth(spring, 4, 2500, 0.35, (1.5, math.pi), 1500)
    slow = damped_limit(spring, 4, 2500, 0.35, (1.5, math.pi), 1500, 56)
    fast = damped_limit(spring, 4, 2500, 0.35, (1.5, math.pi), 1500, 5000)
    assert slow > 1.2 * plain and fast == pytest.approx(plain, rel=0.1)


def test_core_stays_without_permission_and_keeps_all_limits():
    r = cutting_choice(**example_choice())
    assert r["selected"] == "core" and r["values"]["allowed"] and "permission" in r["reason"]


def test_learned_values_win_only_with_a_real_gain_and_inside_the_limits():
    q = {**example_choice(), "runs": 24, "try_upgrade": True}
    r = cutting_choice(**q)
    assert r["selected"] == "learned" and r["values"]["allowed"]
    assert r["values"]["cost"] <= 0.95 * r["core"]["cost"] and r["active_limits"]
    # the winning values are a result of the core model, not a forecast
    v, t = r["values"], r["tool"]
    again = cutting_values(
        "steel", t["diameter_mm"], 4, 32.0, 38.0, v["vc_m_min"], v["fz_mm"], v["ap_mm"], v["ae_mm"], q["volume_mm3"]
    )
    assert again["cost"] == pytest.approx(v["cost"]) and again["highest_use"] <= 1
    stubborn = cutting_choice(**{**q, "min_improvement": 0.9})
    assert stubborn["selected"] == "core" and stubborn["values"] == stubborn["core"]


def test_pipeline_shows_the_choice():
    flow = model_pipeline.run("cam", "cam.cutting_choice", {**example_choice(), "runs": 16}, try_upgrade=True)
    assert [s["step"] for s in flow["steps"]] == ["input", "core", "rule", "upgrade", "evidence", "selector", "release"]
    assert flow["selected"] in ("core", "learned") and len(flow["comparison"]) == 2
    assert model_pipeline.run("cam", "cam.cutting_choice", example_choice())["selected"] == "core"


def test_a_hopeless_tool_is_refused_with_a_reason():
    with pytest.raises(InputError, match="shorter tool"):
        cutting_choice(
            "titanium", [{"diameter_mm": 2.0, "flutes": 4, "flute_mm": 10.0, "length_mm": 150.0}], 1.0, 2.0, 1000.0
        )
