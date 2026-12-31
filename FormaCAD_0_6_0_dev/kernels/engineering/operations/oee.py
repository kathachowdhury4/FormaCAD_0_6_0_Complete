"""Overall equipment effectiveness (OEE) with the six-big-losses tree, from shift data or from a simulated line.

OEE = Availability x Performance x Quality
    Availability = run time / planned production time
    Performance  = (ideal cycle time x total count) / run time
    Quality      = good count / total count

Losses: breakdowns, setup and adjustment (availability); small stops, reduced speed (performance);
start-up rejects, production rejects (quality). Losses are returned in seconds and as shares of planned time.

Traditional:  nameplate OEE from planned availability and design yield, without stop records.
Upgraded:     OEE from the event log, or from the per-station state shares of operations.des.Line.simulate.
"""

from __future__ import annotations


class OEEError(ValueError):
    pass


def oee(
    planned_s: float,
    breakdown_s: float,
    setup_s: float,
    ideal_cycle_s: float,
    total_count: int,
    good_count: int,
    small_stop_s: float = 0.0,
    startup_rejects: int = 0,
) -> dict:
    if planned_s <= 0 or ideal_cycle_s <= 0:
        raise OEEError("planned time and ideal cycle time must be positive")
    if not 0 <= good_count <= total_count:
        raise OEEError("good count must be between 0 and total count")
    run = planned_s - breakdown_s - setup_s
    if run <= 0:
        raise OEEError("no run time left after breakdowns and setups")
    net = ideal_cycle_s * total_count
    if net > run * (1 + 1e-9):
        raise OEEError("ideal cycle time x count exceeds run time: check the ideal cycle time")
    A = run / planned_s
    P = net / run
    Q = good_count / total_count if total_count else 0.0
    speed_loss = run - net - small_stop_s
    reject_time = ideal_cycle_s * (total_count - good_count)
    losses = {
        "breakdowns": breakdown_s,
        "setup_adjustment": setup_s,
        "small_stops": small_stop_s,
        "reduced_speed": max(0.0, speed_loss),
        "startup_rejects": ideal_cycle_s * startup_rejects,
        "production_rejects": reject_time - ideal_cycle_s * startup_rejects,
    }
    return {
        "availability": A,
        "performance": P,
        "quality": Q,
        "oee": A * P * Q,
        "fully_productive_s": ideal_cycle_s * good_count,
        "losses_s": losses,
        "losses_share": {k: v / planned_s for k, v in losses.items()},
    }


def nameplate_oee(planned_availability: float, design_yield: float, speed_factor: float = 1.0) -> float:
    """Traditional planning figure: availability x speed factor x yield, no stop records."""
    return planned_availability * speed_factor * design_yield


def oee_from_simulation(sim: dict, station: str, ideal_cycle_s: float, servers: int = 1) -> dict:
    """OEE of one station from a operations.des simulation result (planned time = simulated horizon after warm-up)."""
    st = sim["stations"][station]
    T = (sim["horizon_s"] - sim["warmup_s"]) * servers
    breakdown = st["down"] * T
    setup = st["setup"] * T
    run = T - breakdown - setup
    total = round(st["utilisation"] * T / ideal_cycle_s)
    total = min(total, int(run / ideal_cycle_s))
    good = total if station != list(sim["stations"])[-1] else min(total, sim["good_parts"])
    idle = (st["blocked"] + st["starved"]) * T
    return oee(T, breakdown, setup, ideal_cycle_s, total, good, small_stop_s=idle)


def verify() -> dict:
    # Textbook example: 8 h shift, 30 min breaks excluded -> planned 27,000 s; 47 min down; ideal 1.0 s; 19,271 made; 18,848 good
    r = oee(27000, 47 * 60, 0, 1.0, 19271, 18848)
    ok = (
        abs(r["availability"] - 0.8956) < 1e-3
        and abs(r["performance"] - 0.7970) < 1e-3
        and abs(r["quality"] - 0.9780) < 1e-3
    )
    return {
        "availability": r["availability"],
        "performance": r["performance"],
        "quality": r["quality"],
        "oee": r["oee"],
        "pass": ok,
    }
