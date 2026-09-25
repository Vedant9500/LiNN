#!/usr/bin/env python3
"""GRPO loop driver — rl_bestmove_reward (experiment-local).

METHODS.md: group of K=8 rollouts per opening line, advantage =
(R_i - mean)/std within group, no critic. Pipeline per iteration:
  rollout  self-play from the CURRENT learner (merged .bin + eval server),
           15-line book x 8 = 120 games; pairs share a line and colors
           alternate (selfplay.rs:741), so each (BookLine, side) group
           holds exactly K=8 episodes (4W/4B). Exploration on
           (temp/Dirichlet, datagen-style) — greedy would give K identical
           games and zero advantage variance.
  score    pgn_to_rows (hard rows; RL_EVERY/RL_MIN_PLY pinned) + sf_spar.py
           (Formula-A R + adv per (group, side)).
  weigh    rows -> per-row advantage weights. Join is EXACT, not fuzzy:
           pgn_to_rows emits contiguous per-game chunks with a deterministic
           count (plies p>=min_ply, p%every==0), so chunk boundaries are
           recomputed from the PGN; row mover-side comes from the FEN turn;
           episode key = (file, game-ordinal, side) as emitted by sf_spar.
  update   nightly.py --adv-weights (REINFORCE: -(adv * logpi).mean() over
           played moves + supervised value heads + KL + EWC), merge, canary.
Update rule v2 (dense shaping): weight = adv_episode + shaping, where
shaping = (r_move - mean_ep(r))/std_ep(r) from sf_spar's per-move tiers
(mate/brilliant included). Episode term carries outcome credit (R4);
move term carries best-move taste; both standardized (equal partners).
Row<->move alignment is CONTENT-verified ((fen,uci) vs PGN walk), not
just count-checked.
No balance/split/aug in the RL path (order must survive to the weights
file); counts asserted at every stage.

Usage:
  grpo.py rollout --bin L.bin --pt L.pt --book BOOK --out DIR --seed S
                  [--games 120 --sims 50]
  grpo.py weigh ROWS.txt GAMES.pgn EPISODES.jsonl WEIGHTS.txt [--every 2 --min-ply 8]
  grpo.py step --bin L.bin --pt L.pt --book BOOK --out DIR --seed S [rl flags...]
  grpo.py --self-test
"""
import glob
import json
import math
import os
import random
import statistics
import subprocess
import sys

import chess
import chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))  # read-only
from dataset import split_row  # noqa: E402

K_DEFAULT, N_LINES = 8, 15
# RL row sampling (single source of truth — the weigh join recomputes
# per-game counts from these; a drift here fails LOUDLY by count).
# Bilateral (every-ply) so white-side advantages survive; book zone
# skipped (policy didn't choose book moves).
RL_EVERY, RL_MIN_PLY = 1, 8


def run(cmd, log=None):
    print("+ " + " ".join(cmd), flush=True)
    if log:
        with open(log, "a") as f:
            subprocess.run(cmd, check=True, stdout=f,
                           stderr=subprocess.STDOUT)
    else:
        subprocess.run(cmd, check=True)


def start_server(pt, port):
    log = f"/tmp/grpo-srv-{port}.log"
    p = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "training", "eval_server.py"),
         pt, f"--port={port}", "--arch=micro", "--log-every=200000"],
        stdout=open(log, "w"), stderr=subprocess.STDOUT)
    import time
    for _ in range(60):
        try:
            with open(log) as f:
                if "serving" in f.read():
                    return p
        except FileNotFoundError:
            pass
        time.sleep(1)
    p.terminate()
    raise RuntimeError(f"eval server {port} never served (see {log})")


def cmd_rollout(a):
    o = {"games": 120, "sims": 50, "seed": 7, "port": 9883}
    for t in a:
        for k in ("bin", "pt", "book", "out", "seed", "games", "sims",
                  "port"):
            if t.startswith(f"--{k}="):
                o[k] = t.split("=", 1)[1]
    for k in ("seed", "games", "sims", "port"):
        o[k] = int(o[k])
    os.makedirs(o["out"], exist_ok=True)
    srv = start_server(o["pt"], o["port"])
    try:
        binp = o["bin"]
        pgn = os.path.join(o["out"], "rollout.pgn")
        run([os.path.join(ROOT, "target", "release", "selfplay"), binp,
             str(o["games"]), pgn, f"--sims={o['sims']}",
             f"--server=127.0.0.1:{o['port']}", "--workers=6",
             "--greedy-after=20", "--book-frac=1.0",
             f"--book-file={o['book']}", "--top-k=16", "--n-min=20",
             "--c-puct=1.5", "--temp=1.0", "--dir-alpha=0.3",
             "--dir-eps=0.25", "--prelude=0", "--contempt=0.2",
             "--qdepth=3", "--qweight=0.7", "--resign-streak=4",
             "--resign-min-ply=16", f"--seed={o['seed']}", "--gen=GRPO",
             f"--log={os.path.join(o['out'], 'rollout.jsonl')}"])
    finally:
        srv.terminate()
        srv.wait(timeout=15)
    return pgn


def game_row_counts(pgn_path, every=2, min_ply=8):
    """Per-game sampled-row counts in PGN order (mirrors pgn_to_rows)."""
    counts, total = [], 0
    with open(pgn_path, errors="ignore") as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            n = g
            ply = 0
            c = 0
            while n.variations:
                n = n.variation(0)
                ply += 1
                if ply >= min_ply and ply % every == 0:
                    c += 1
            counts.append(c)
            total += c
    return counts


def cmd_weigh(a):
    rowsp, pgnp, epp, outp = a[0], a[1], a[2], a[3]
    every, min_ply = RL_EVERY, RL_MIN_PLY
    for t in a[4:]:
        if t.startswith("--every="):
            every = int(t.split("=", 1)[1])
        elif t.startswith("--min-ply="):
            min_ply = int(t.split("=", 1)[1])
    rows = [l for l in open(rowsp) if l.strip()]
    counts = game_row_counts(pgnp, every, min_ply)
    assert sum(counts) == len(rows), \
        f"rows {len(rows)} != recomputed {sum(counts)} (every/min-ply drift?)"
    eps = {}
    for l in open(epp):
        if not l.strip():
            continue
        e = json.loads(l)
        eps[(e["file"], e["game"], e["side"])] = e
    base = os.path.basename(pgnp)
    # Per-episode move shaping from sf_spar tiers.
    ep_shape = {}
    for (f, gm, sd), e in eps.items():
        if f != base:
            continue
        rs = [m["r"] for m in e.get("moves", []) if m["side"] == sd]
        mu = statistics.mean(rs) if rs else 0.0
        sdv = statistics.pstdev(rs) if len(rs) > 1 else 1.0
        if sdv == 0:
            sdv = 1.0
        ep_shape[(gm, sd)] = ({m["ply"]: (m["r"] - mu) / sdv
                               for m in e.get("moves", [])
                               if m["side"] == sd}, mu, sdv)
    # Centering holds over EPISODES (sf_spar centers per (group, side));
    # rows inherit episode advs, so row-weighted means skew toward long
    # games. Assert on episodes, expand to rows after.
    ep_seen, groups = {}, {}
    weights, off = [], 0
    gi = 0
    with open(pgnp, errors="ignore") as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            gi += 1
            chunk = rows[off:off + counts[gi - 1]]
            assert len(chunk) == counts[gi - 1]
            off += counts[gi - 1]
            # content-verified walk: each row must equal the PGN at its ply.
            node, bd, ply = g, chess.Board(), 0
            exp = []
            while node.variations:
                node = node.variation(0)
                fb, u = bd.fen(), node.move.uci()
                bd.push(node.move)
                ply += 1
                if ply >= min_ply and (ply - min_ply) % every == 0:
                    exp.append((fb, u, ply,
                                "w" if chess.Board(fb).turn == chess.WHITE
                                else "b"))
            assert len(exp) == len(chunk), f"game {gi}: walk desync"
            for j, ln in enumerate(chunk):
                r = split_row(ln)
                assert r is not None, f"unparseable row: {ln[:80]}"
                fb, u, ply, side = exp[j]
                assert r[0] == fb and r[1] == u, \
                    f"game {gi} row {j}: join drift ({r[1]} vs {u})"
                key = (base, gi, side)
                assert key in eps, f"no episode for {key}"
                e = eps[key]
                shaping = ep_shape[(gi, side)][0].get(ply, 0.0)
                weights.append(round(e["adv"] + shaping, 6))
                if key not in ep_seen:
                    ep_seen[key] = e["adv"]
                    groups.setdefault((e["group"], e["side"]), []).append(
                        e["adv"])
    assert off == len(rows)
    with open(outp, "w") as f:
        for w in weights:
            f.write(f"{w:.6f}\n")
    sides = {}
    for w, ln in zip(weights, rows):
        r = split_row(ln)
        sd = "w" if chess.Board(r[0]).turn == chess.WHITE else "b"
        sides[sd] = sides.get(sd, 0) + 1
    diag = {"rows": len(rows), "games": gi, "groups": len(groups),
            "side_rows": sides}
    advs = [w for w in weights]
    diag["adv_mean"] = round(statistics.mean(advs), 6) if advs else 0.0
    diag["adv_std"] = round(statistics.pstdev(advs), 6) if advs else 0.0
    diag["zero_adv_frac"] = round(
        sum(1 for w in advs if w == 0.0) / max(1, len(advs)), 4)
    # Tolerance 1e-3: sf_spar rounds adv to 3 decimals, so exact
    # centering survives only up to rounding granularity (~5e-4 worst
    # case). A genuinely uncentered group would miss by ~0.1+.
    bad = [g for g, v in groups.items()
           if abs(statistics.mean(v)) > 1e-3 and len(v) > 1]
    assert not bad, f"groups with nonzero adv mean: {bad[:3]}"
    sizes = sorted(len(v) for v in groups.values())
    diag["group_episodes"] = {"min": sizes[0], "max": sizes[-1]} \
        if sizes else {}
    with open(outp + ".diag.json", "w") as f:
        json.dump(diag, f, indent=1)
    print(f"weigh: rows={len(rows)} games={gi} groups={len(groups)} "
          f"episodes/group {diag['group_episodes']} adv_mean="
          f"{diag['adv_mean']} std={diag['adv_std']} zero_frac="
          f"{diag['zero_adv_frac']}")


def cmd_step(a):
    o = {"games": 120, "sims": 50, "seed": 7, "port": 9883, "lr": 1e-4,
         "lam": 1000.0, "kl_beta": 0.02, "amp": "bf16", "epochs": 1,
         "batch": 1024}
    o["champ"] = os.path.expanduser("~/lily-data/linn/league-g1/nets/m1.pt")
    for t in a:
        for k in ("bin", "pt", "book", "out", "seed", "games", "sims",
                  "port", "lr", "lam", "kl_beta", "amp", "epochs",
                  "batch", "champ"):
            if t.startswith(f"--{k}="):
                o[k] = t.split("=", 1)[1]
    for k in ("seed", "games", "sims", "port", "epochs", "batch"):
        o[k] = int(o[k])
    for k in ("lr", "lam", "kl_beta"):
        o[k] = float(o[k])
    os.makedirs(o["out"], exist_ok=True)
    log = os.path.join(o["out"], "grpo.log")
    open(log, "w").write(f"grpo step seed={o['seed']}\n")
    pgn = cmd_rollout([f"--bin={o['bin']}", f"--pt={o['pt']}",
                       f"--book={o['book']}", f"--out={o['out']}",
                       f"--seed={o['seed']}", f"--games={o['games']}",
                       f"--sims={o['sims']}", f"--port={o['port']}"])
    rows = os.path.join(o["out"], "rows.txt")
    # Bilateral sampling (every-ply): default every=2/min-ply=8 emits
    # BLACK-movers only (even plies), which silently drops every
    # white-side advantage (caught on grpo-1). Book zone still skipped.
    run([sys.executable, os.path.join(ROOT, "training", "pgn_to_rows.py"),
         pgn, rows, f"--every={RL_EVERY}", f"--min-ply={RL_MIN_PLY}"],
        log=log)
    epf = os.path.join(o["out"], "episodes.jsonl")
    run([sys.executable, os.path.join(ROOT, "training", "sf_spar.py"),
         pgn, epf], log=log)
    wts = os.path.join(o["out"], "weights.txt")
    cmd_weigh([rows, pgn, epf, wts, f"--every={RL_EVERY}",
                 f"--min-ply={RL_MIN_PLY}"])
    enc = os.path.join(o["out"], "enc")
    run([sys.executable, os.path.join(ROOT, "training", "dataset.py"),
         rows, enc, "--workers=2"], log=log)
    run([sys.executable, os.path.join(HERE, "nightly.py"),
         f"--data={enc}", f"--anchor={o['pt']}",
         f"--init={o['pt']}", "--arch=micro", f"--epochs={o['epochs']}",
         f"--batch={o['batch']}", f"--lr={o['lr']}", f"--lam={o['lam']}",
         f"--kl-beta={o['kl_beta']}", f"--amp={o['amp']}",
         f"--adv-weights={wts}", f"--anchor-champ={o['champ']}",
         f"--out={o['out']}/update",
         f"--seed={o['seed']}"], log=log)
    # Auto-export so the next iteration can roll out directly (iter3
    # lesson: selfplay needs .bin and the step died on a missing export).
    run([sys.executable, os.path.join(ROOT, "training", "export_nano.py"),
         os.path.join(o["out"], "update", "merged.pt"),
         os.path.join(o["out"], "update", "merged.bin")])
    print(f"grpo step done -> {o['out']} (see grpo.log)")


def self_test():
    import tempfile
    d = tempfile.mkdtemp()
    # synthetic 2-game PGN: game1 decisive (white wins), game2 draw.
    g1 = ("[Event \"T\"]\n[Result \"1-0\"]\n[BookLine \"L1\"]\n\n"
          "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 "
          "7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 1-0\n\n")
    g2 = ("[Event \"T\"]\n[Result \"1/2-1/2\"]\n[BookLine \"L1\"]\n\n"
          "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 "
          "7. Bh4 b6 8. cxd5 Nxd5 9. Bxe7 Qxe7 10. Nxd5 exd5 1/2-1/2\n\n")
    pgn = os.path.join(d, "t.pgn")
    open(pgn, "w").write(g1 + g2)
    # rows for EVERY ply (every=1/min-ply=1 exercises both sides).
    rows = []
    for gno in range(2):
        fh = open(pgn)
        n = chess.pgn.read_game(fh)
        for _ in range(gno):
            n = chess.pgn.read_game(fh)
        fh.close()
        b = chess.Board()
        node = n
        while node.variations:
            node = node.variation(0)
            fb = b.fen()
            u = node.move.uci()
            b.push(node.move)
            res = "1.0" if gno == 0 else "0.5"
            rows.append(f"{fb} | {u} | {res} | G=T-1\n")
    rp = os.path.join(d, "rows.txt")
    open(rp, "w").writelines(rows)
    assert len(rows) == 40, len(rows)
    # fake episodes, CENTERED per (group, side) like real sf_spar advs.
    # game1 gets move tiers with variance (tests shaping); game2 flat.
    mw1 = [{"ply": p, "uci": "e2e4", "side": "w",
            "r": 1.0 if p < 19 else -2.0} for p in range(1, 21, 2)]
    mb1 = [{"ply": p, "uci": "e7e5", "side": "b", "r": -0.5}
           for p in range(2, 21, 2)]
    mflat = lambda sd: [{"ply": p, "uci": "e2e4", "side": sd, "r": 0.3}
                        for p in range(1 if sd == "w" else 2, 21, 2)]
    eps = [
        {"file": "t.pgn", "game": 1, "side": "w", "group": "L1",
         "R": 5.0, "adv": 0.5, "moves": mw1},
        {"file": "t.pgn", "game": 1, "side": "b", "group": "L1",
         "R": -4.0, "adv": -0.5, "moves": mb1},
        {"file": "t.pgn", "game": 2, "side": "w", "group": "L1",
         "R": 0.2, "adv": -0.5, "moves": mflat("w")},
        {"file": "t.pgn", "game": 2, "side": "b", "group": "L1",
         "R": 0.2, "adv": 0.5, "moves": mflat("b")},
    ]
    ep = os.path.join(d, "ep.jsonl")
    with open(ep, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    wt = os.path.join(d, "w.txt")
    cmd_weigh([rp, pgn, ep, wt, "--every=1", "--min-ply=1"])
    got = [float(x) for x in open(wt)]
    assert len(got) == 40
    # game1 alternates white/black from ply1: +0.5, -0.5, ...
    # shaping: game1w r=[1.0]*9+[-2.0] -> mu=0.7, sd=0.9;
    # ply1: 0.5+0.3/0.9=0.833333; ply19: 0.5-2.7/0.9=-2.5.
    assert got[0] == 0.833333 and got[1] == -0.5, got[:2]
    assert got[18] == -2.5 and got[19] == -0.5, got[18:20]
    assert got[20] == -0.5 and got[21] == 0.5, got[20:22]
    dg = json.load(open(wt + ".diag.json"))
    assert dg["games"] == 2 and dg["rows"] == 40
    print("SELF-TEST PASS: exact (fen,game,side) join, adv signs correct")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--self-test"]:
        self_test()
    elif a[0] == "rollout":
        cmd_rollout(a[1:])
    elif a[0] == "weigh":
        cmd_weigh(a[1:])
    elif a[0] == "step":
        cmd_step(a[1:])
    else:
        sys.exit("usage: grpo.py {rollout|weigh|step} ... | --self-test")
