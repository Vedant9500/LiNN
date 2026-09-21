#!/usr/bin/env python3
"""P4a SPSA pilot: tune EvalParams on GAME RESULTS (sidesteps P3 label ceiling).

Loop: antithetic Bernoulli perturbation of all 48 params -> play PLUS vs
MINUS at fixed depth d3 (spsa_match bin, gate_tuned/sparring pattern: strict
color alternation, 2M node rail, seeded book) -> SPSA ascent update.

  g_i = (S_plus - S_minus) / (2 * c_ik * delta_i),  theta += a_k * g * c_base
  a_k = a / (k+1+A)^0.602,  c_ik = c_base[i] / (k+1)^0.101   (Spall; report 02)

Coordinates: gradient is textbook in raw units, but the update is scaled by
c_base[i] (i.e. the step is computed in normalized phi = theta/c_base units).
This is a documented pilot deviation: without it, queen-scale params (c~49)
move 1/50th of pawn-scale params per iter and integer rounding freezes them
forever. With it, every param moves ~a_k*y/2 of its own perturbation unit.

  spsa.py pilot [--iters 10 --games 20 --seed 7]
  spsa.py verify <params.txt> [--games 100 --seed 97531]   # final vs DEFAULT via gate_tuned

Artifacts under p4/pilot/: spsa.jsonl (iter,a,c,scores,params,step norms),
theta_{k}.txt / plus_{k}.txt / minus_{k}.txt, spsa_best.json (p3-tuned schema).
"""
import json
import math
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # experiments/lightweight-eval
REPO = os.path.dirname(os.path.dirname(ROOT))  # /mnt/data/LiNN
P4 = HERE
PROTO = os.path.join(ROOT, "proto")

PARAM_NAMES = [
    "pawn_mg", "pawn_eg", "knight_mg", "knight_eg", "bishop_mg",
    "bishop_eg", "rook_mg", "rook_eg", "queen_mg", "queen_eg", "tempo_mg",
    "bishop_pair_mg", "rook_open_mg", "rook_half_mg", "passer_add_mg",
    "passer_add_eg", "mob_n_mg", "mob_b_mg", "mob_r_mg", "mob_q_mg",
    "king_shield_mg", "king_center_eg", "pst_pawn_mg", "pst_knight_mg",
    "pst_bishop_mg", "pst_rook_mg", "pst_queen_mg", "pst_king_eg",
    "isolated_mg", "doubled_mg", "tempo_eg", "bishop_pair_eg",
    "rook_open_eg", "rook_half_eg", "mob_n_eg", "mob_b_eg", "mob_r_eg",
    "mob_q_eg", "isolated_eg", "doubled_eg", "king_safety_mg",
    "king_safety_eg", "king_storm_mg", "king_storm_eg", "passer_file_mg",
    "passer_file_eg", "passer_ownking_eg", "passer_foeking_eg",
]
DEFAULT = [100, 100, 325, 325, 325, 325, 500, 500, 975, 975, 12, 50,
           0, 0, 0, 0, 6, 5, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, -20, -15,
           0, 0, 0, 0, 6, 5, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
BOUNDS = [(80, 130), (80, 130), (280, 360), (280, 360), (280, 360),
          (280, 360), (450, 550), (450, 550), (900, 1050), (900, 1050),
          (0, 30), (0, 100), (0, 60), (0, 60), (-30, 60),
          (-30, 60), (0, 12), (0, 12), (0, 12), (0, 12), (0, 30),
          (0, 6), (-5, 5), (-5, 5), (-5, 5),
          (-5, 5), (-5, 5), (-5, 5), (-50, 0),
          (-40, 0), (0, 30), (0, 100), (0, 60),
          (0, 60), (0, 12), (0, 12), (0, 12),
          (0, 12), (-50, 0), (-40, 0), (0, 8),
          (0, 8), (0, 16), (0, 16), (0, 20),
          (0, 20), (0, 16), (0, 16)]
assert len(PARAM_NAMES) == len(DEFAULT) == len(BOUNDS) == 48

# Per-param base perturbation: ~5% of magnitude; zero-default params fall back
# to half the bound width; global floor 20 keeps small knobs at c=1, which is
# the perturbation-visibility floor (knob tests: every knob moves evaluate()
# at +/-1; PST audit proved sub-1 steps are dead in integer math).
C_BASE = [max(1, round(0.05 * max(abs(d), (hi - lo) / 2, 20)))
          for d, (lo, hi) in zip(DEFAULT, BOUNDS)]

# Spall gains (report 02 exponents). a is in normalized (c_base-unit) space;
# A=10 (~pilot iters) damps early steps; c decays with gamma=0.101.
A_GAIN, A_SHIFT, ALPHA, GAMMA = 0.5, 10.0, 0.602, 0.101
SEED_FAMILY = 24680  # same seed family as P3 gates; per-iter: FAMILY + 1000*(k+1)


def write_params(path, vec):
    with open(path, "w") as f:
        f.write(" ".join(str(int(round(x))) for x in vec) + "\n")


def run_match(binpath, plus_txt, minus_txt, games, depth, seed):
    out = subprocess.run(
        [binpath, plus_txt, minus_txt, "--games", str(games),
         "--depth", str(depth), "--seed", str(seed)],
        capture_output=True, text=True, cwd=REPO)
    if out.returncode != 0:
        print(out.stdout[-3000:], flush=True)
        print(out.stderr[-3000:], flush=True)
        raise RuntimeError(f"spsa_match exit {out.returncode}")
    for line in out.stdout.splitlines():
        if line.startswith("SPSA_SCORE plus="):
            frac = line.split("plus=")[1]
            s, n = frac.split("/")
            return float(s), int(n), out.stdout
    raise RuntimeError("no SPSA_SCORE line in spsa_match output")


def pilot(iters, games, seed, depth=3):
    os.makedirs(os.path.join(P4, "pilot"), exist_ok=True)
    spsa_bin = os.path.join(
        PROTO, "target", "release", "spsa_match")
    if not os.path.exists(spsa_bin):  # fallback: workspace root target
        spsa_bin = os.path.join(REPO, "target", "release", "spsa_match")
    rng = random.Random(seed)
    theta = [float(x) for x in DEFAULT]
    t0 = time.time()
    jsonl = os.path.join(P4, "pilot", "spsa.jsonl")
    if os.path.exists(jsonl):
        os.remove(jsonl)
    print(f"c_base={C_BASE}", flush=True)
    for k in range(iters):
        a_k = A_GAIN / ((k + 1 + A_SHIFT) ** ALPHA)
        c_decay = 1.0 / ((k + 1) ** GAMMA)
        delta = [1 if rng.random() < 0.5 else -1 for _ in range(48)]
        c_ik = [c * c_decay for c in C_BASE]
        plus = [min(hi, max(lo, int(round(t + c * d))))
                for t, c, d, (lo, hi) in zip(theta, c_ik, delta, BOUNDS)]
        minus = [min(hi, max(lo, int(round(t - c * d))))
                 for t, c, d, (lo, hi) in zip(theta, c_ik, delta, BOUNDS)]
        pt = os.path.join(P4, "pilot", f"theta_{k}.txt")
        pp = os.path.join(P4, "pilot", f"plus_{k}.txt")
        pm = os.path.join(P4, "pilot", f"minus_{k}.txt")
        write_params(pt, theta)
        write_params(pp, plus)
        write_params(pm, minus)
        gseed = SEED_FAMILY + 1000 * (k + 1)
        s_plus, n, raw = run_match(spsa_bin, pp, pm, games, depth, gseed)
        s_minus = n - s_plus
        y = s_plus - s_minus  # plus-perspective two-sided measurement
        # Ascent in normalized units: dphi_i = a_k * y / (2 * delta_i * decay)
        step_phi = [a_k * y / (2.0 * d * c_decay) for d in delta]
        step = [s * c for s, c in zip(step_phi, C_BASE)]
        theta = [min(hi, max(lo, t + s))
                 for t, s, (lo, hi) in zip(theta, step, BOUNDS)]
        step_norm = math.sqrt(sum(s * s for s in step_phi))
        drift = math.sqrt(sum(((t - d0) / c) ** 2
                              for t, d0, c in zip(theta, DEFAULT, C_BASE)))
        rec = {"iter": k, "a_k": a_k, "c_decay": c_decay, "seed": gseed,
               "games": n, "score_plus": s_plus, "score_minus": s_minus,
               "y": y, "delta": delta,
               "theta": [round(t, 3) for t in theta],
               "theta_int": [int(round(t)) for t in theta],
               "step_norm_cunits": round(step_norm, 4),
               "drift_cunits": round(drift, 4),
               "wall_s": round(time.time() - t0, 1)}
        with open(jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"iter {k}: plus {s_plus}/{n} y={y:+.1f} a={a_k:.4f} "
              f"|step|={step_norm:.3} drift={drift:.3} "
              f"wall={time.time()-t0:.0f}s", flush=True)
    write_params(os.path.join(P4, "pilot", "theta_final.txt"), theta)
    print(f"pilot done: {iters} iters x {games} games = {iters*games} games, "
          f"wall {time.time()-t0:.0f}s", flush=True)
    return jsonl


# P4b full run: 100 iters x 60 games, fresh seeds, DEFAULT start.
# Documented deviations from pilot: (1) theta0 = DEFAULT (pilot drift was
# noise, per P4b spec); (2) delta RNG seed 99 (not 7) and game-seed base
# FULL_SEED_BASE=54680 (not 24680) so no iter reuses a pilot matchup stream
# (pilot used 25680..34680); (3) per-iter theta/plus/minus .txt NOT kept
# (jsonl already carries full theta; 100x3 files add nothing) — jsonl schema
# is identical to pilot; (4) best-so-far = max single-iter plus-share,
# checkpointed to p4/spsa_best.json EVERY iter (with latest theta too, so a
# kill loses nothing).
FULL_ITERS, FULL_GAMES = 100, 60
FULL_DELTA_SEED = 99
FULL_SEED_BASE = 54680
FULL_DIR = "full"
BEST_JSON = os.path.join(P4, "spsa_best.json")


def write_best(run_tag, best, latest, iters_done, wall_s):
    doc = {"run": run_tag, "branch": "p4b-spsa-full",
           "date": time.strftime("%Y-%m-%d"),
           "teacher": "game results (self-play SPSA PLUS vs MINUS, d3 "
                      "p1_parity no-TT, 2M rail)",
           "gains": {"a": A_GAIN, "A": A_SHIFT, "alpha": ALPHA,
                     "gamma": GAMMA},
           "c_base": C_BASE, "param_names": PARAM_NAMES,
           "theta0": "DEFAULT (pilot drift was noise)",
           "best": best, "latest": latest,
           "iters_done": iters_done, "wall_s": round(wall_s, 1)}
    tmp = BEST_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, BEST_JSON)


def full(iters=FULL_ITERS, games=FULL_GAMES, seed=FULL_DELTA_SEED, depth=3):
    outdir = os.path.join(P4, FULL_DIR)
    os.makedirs(outdir, exist_ok=True)
    spsa_bin = os.path.join(PROTO, "target", "release", "spsa_match")
    if not os.path.exists(spsa_bin):
        spsa_bin = os.path.join(REPO, "target", "release", "spsa_match")
    rng = random.Random(seed)
    theta = [float(x) for x in DEFAULT]  # DEFAULT start (pilot drift=noise)
    t0 = time.time()
    jsonl = os.path.join(outdir, "spsa_full.jsonl")
    if os.path.exists(jsonl):
        os.remove(jsonl)
    best = {"plus_share": -1.0, "iter": -1, "theta_int": list(DEFAULT)}
    print(f"c_base={C_BASE}", flush=True)
    for k in range(iters):
        a_k = A_GAIN / ((k + 1 + A_SHIFT) ** ALPHA)
        c_decay = 1.0 / ((k + 1) ** GAMMA)
        delta = [1 if rng.random() < 0.5 else -1 for _ in range(48)]
        c_ik = [c * c_decay for c in C_BASE]
        plus = [min(hi, max(lo, int(round(t + c * d))))
                for t, c, d, (lo, hi) in zip(theta, c_ik, delta, BOUNDS)]
        minus = [min(hi, max(lo, int(round(t - c * d))))
                 for t, c, d, (lo, hi) in zip(theta, c_ik, delta, BOUNDS)]
        pp = os.path.join(outdir, "_plus.txt")
        pm = os.path.join(outdir, "_minus.txt")
        write_params(pp, plus)
        write_params(pm, minus)
        gseed = FULL_SEED_BASE + 1000 * (k + 1)
        s_plus, n, raw = run_match(spsa_bin, pp, pm, games, depth, gseed)
        s_minus = n - s_plus
        y = s_plus - s_minus
        step_phi = [a_k * y / (2.0 * d * c_decay) for d in delta]
        step = [s * c for s, c in zip(step_phi, C_BASE)]
        theta = [min(hi, max(lo, t + s))
                 for t, s, (lo, hi) in zip(theta, step, BOUNDS)]
        step_norm = math.sqrt(sum(s * s for s in step_phi))
        drift = math.sqrt(sum(((t - d0) / c) ** 2
                              for t, d0, c in zip(theta, DEFAULT, C_BASE)))
        share = s_plus / n
        if share > best["plus_share"]:
            best = {"plus_share": round(share, 4), "iter": k,
                    "theta_int": [int(round(t)) for t in theta]}
        rec = {"iter": k, "a_k": a_k, "c_decay": c_decay, "seed": gseed,
               "games": n, "score_plus": s_plus, "score_minus": s_minus,
               "y": y, "delta": delta,
               "theta": [round(t, 3) for t in theta],
               "theta_int": [int(round(t)) for t in theta],
               "step_norm_cunits": round(step_norm, 4),
               "drift_cunits": round(drift, 4),
               "wall_s": round(time.time() - t0, 1)}
        with open(jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        write_best("P4b-full",
                   best,
                   {"iter": k,
                    "theta_int": [int(round(t)) for t in theta]},
                   k + 1, time.time() - t0)
        print(f"iter {k}: plus {s_plus}/{n} y={y:+.1f} a={a_k:.4f} "
              f"|step|={step_norm:.3} drift={drift:.3} "
              f"best={best['plus_share']}@k{best['iter']} "
              f"wall={time.time()-t0:.0f}s", flush=True)
    write_params(os.path.join(outdir, "theta_final.txt"), theta)
    write_params(os.path.join(outdir, "theta_best.txt"), best["theta_int"])
    print(f"full done: {iters} iters x {games} games = {iters*games} games, "
          f"wall {time.time()-t0:.0f}s", flush=True)
    return jsonl


def verify(params_txt, games, seed, depth=3):
    gate_bin = os.path.join(PROTO, "target", "release", "gate_tuned")
    if not os.path.exists(gate_bin):
        gate_bin = os.path.join(REPO, "target", "release", "gate_tuned")
    out = subprocess.run(
        [gate_bin, params_txt, "--games", str(games),
         "--depth", str(depth), "--seed", str(seed)],
        capture_output=True, text=True, cwd=REPO)
    print(out.stdout, flush=True)
    if out.returncode not in (0, 1):
        print(out.stderr[-2000:], flush=True)
        raise RuntimeError(f"gate_tuned exit {out.returncode}")
    return out.stdout


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if mode == "pilot":
        it = int(sys.argv[sys.argv.index("--iters") + 1]) \
            if "--iters" in sys.argv else 10
        gm = int(sys.argv[sys.argv.index("--games") + 1]) \
            if "--games" in sys.argv else 20
        sd = int(sys.argv[sys.argv.index("--seed") + 1]) \
            if "--seed" in sys.argv else 7
        pilot(it, gm, sd)
    elif mode == "full":
        it = int(sys.argv[sys.argv.index("--iters") + 1]) \
            if "--iters" in sys.argv else FULL_ITERS
        gm = int(sys.argv[sys.argv.index("--games") + 1]) \
            if "--games" in sys.argv else FULL_GAMES
        sd = int(sys.argv[sys.argv.index("--seed") + 1]) \
            if "--seed" in sys.argv else FULL_DELTA_SEED
        full(it, gm, sd)
    elif mode == "verify":
        pt = sys.argv[2]
        gm = int(sys.argv[sys.argv.index("--games") + 1]) \
            if "--games" in sys.argv else 100
        sd = int(sys.argv[sys.argv.index("--seed") + 1]) \
            if "--seed" in sys.argv else 97531
        verify(pt, gm, sd)
    else:
        sys.exit("want pilot|full|verify")
