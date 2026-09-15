#!/usr/bin/env python3
"""R1 shrinking-budget ratchet state (08_SELFPLAY.md).

The per-move CAP (SIMS_MAX) is headroom, score-gated by R2. This file tracks
the per-generation EFFICIENCY BUDGET, which shrinks xGAMMA on every passed
tournament and never relaxes:

  avg_sims_budget: x0.9 per pass, floor 10
  wall_hours:      x0.9 per pass, floor 4
  rescore_quota:   fixed 8% OF the budget -> shrinks in absolute forwards

G0 is anchored at 3c sign-off as min(SIMS_MAX, dry-run mean avg-sims).

Usage:
  budget.py init   OUT.json --sims-max 50 --baseline-avg 47.5 [--wall-hours 24 --games 20000]
  budget.py advance STATE.json --passed/--held [--note ...]   # shrink or HOLD
  budget.py check  STATE.json --avg 42.8                      # budget compliance gate
  budget.py show   STATE.json
"""
import json
import sys

GAMMA = 0.9
AVG_FLOOR = 10.0
WALL_FLOOR = 4.0
RESCORE_QUOTA = 0.08


def init_state(sims_max, baseline_avg, wall_hours=24.0, games=20000):
    budget = min(float(sims_max), float(baseline_avg))
    return {
        "gen": 0,
        "sims_max": sims_max,
        "avg_sims_budget": round(budget, 2),
        "wall_hours": wall_hours,
        "games_target": games,
        "rescore_quota": RESCORE_QUOTA,
        "gamma": GAMMA,
        "history": [f"G0 anchor: min({sims_max}, {baseline_avg}) = {round(budget, 2)}"],
    }


def advance(state, passed, note=""):
    st = {**state, "history": list(state["history"])}
    if passed:
        st["gen"] += 1
        st["avg_sims_budget"] = round(max(AVG_FLOOR, st["avg_sims_budget"] * GAMMA), 2)
        st["wall_hours"] = round(max(WALL_FLOOR, st["wall_hours"] * GAMMA), 2)
        st["history"].append(f"G{st['gen']}: PASSED -> shrink x{GAMMA} {note}".strip())
    else:
        st["history"].append(f"G{st['gen']}: HELD (no bailouts) {note}".strip())
    return st


def compliant(state, measured_avg):
    return float(measured_avg) <= state["avg_sims_budget"]


def main():
    cmd = sys.argv[1]
    if cmd == "init":
        out = sys.argv[2]
        kw = {"sims_max": 50, "baseline_avg": 50.0, "wall_hours": 24.0, "games": 20000}
        for t in sys.argv[3:]:
            k, v = t[2:].split("=")
            kw[k.replace("-", "_")] = float(v) if "." in v else int(v)
        st = init_state(kw["sims_max"], kw["baseline_avg"], kw["wall_hours"], kw["games"])
        json.dump(st, open(out, "w"), indent=1)
        print(f"init {out}: {st}")
    elif cmd == "advance":
        path = sys.argv[2]
        passed = "--passed" in sys.argv[3:]
        note = ""
        for t in sys.argv[3:]:
            if t.startswith("--note="):
                note = t.split("=", 1)[1]
        st = json.load(open(path))
        st = advance(st, passed, note)
        json.dump(st, open(path, "w"), indent=1)
        print(f"advance {path}: gen={st['gen']} avg_budget={st['avg_sims_budget']} wall={st['wall_hours']}h")
    elif cmd == "check":
        path = sys.argv[2]
        avg = float([t for t in sys.argv[3:] if t.startswith("--avg=")][0].split("=")[1])
        st = json.load(open(path))
        ok = compliant(st, avg)
        print(f"check G{st['gen']}: avg {avg} vs budget {st['avg_sims_budget']} -> {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    elif cmd == "show":
        print(json.dumps(json.load(open(sys.argv[2])), indent=1))
    else:
        sys.exit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
