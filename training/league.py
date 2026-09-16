#!/usr/bin/env python3
"""League driver: PBT-lite outer loop (08_SELFPLAY.md Stages B/C select side).

Gradients inside (retrain), evolution outside (this file): exploit (copy
top weights) + explore (mutate hyperparams/R3 knobs only — NEVER weight
noise), Pareto cull, archive/PFSP, Elo tournaments, R9 promotion gates,
R1 budget-ratchet wiring. Game results are the only strength signal;
loss/MAE never promotes (no loss gate exists anywhere in this file).

State: DIR/league.json (pop, archive-15, results matrix, tournaments,
tactics, champ, budget). Bulk (PGNs, rows, encodes, checkpoints) under DIR/.

  league.py init DIR --pt A.pt --names m1 --arch micro --baseline-avg 48.59
                   [--roles main,main,exploiter] [--c-pucts 1.5,2.0,2.0]
  league.py datagen DIR --games 2000 --sims 50 --ports 9876
  league.py tournament DIR --games-per-pair 50 --sims 50 --handicap-games 10 --ports 9876
  league.py tactics DIR --member NAME --sims 50
  league.py promote DIR --candidate NAME
  league.py select DIR --seed 7
  league.py retrain DIR --member NAME --epochs 10 --puzzles PUZ.txt --ports 9876 [--replay-gens 3] [--blunders BLUNDERS.txt]
"""
import copy
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

ROOT = "/mnt/data/LiNN"
SELFPLAY = f"{ROOT}/target/release/selfplay"
TACTICS = f"{ROOT}/target/release/tactics"
LAM, MU = 50.0, 2.0  # fitness = Elo - LAM*ln(params) - MU*ms/move (03_EVOLUTION)
EVAL_PORTS = {}
SUITES = {"wac": "/mnt/data/lily/tactics/wac.epd",
          "mini": "/mnt/data/lily/tactics/lily-mini.epd",
          "blind": "/mnt/data/lily/tactics/blindspots.epd"}


def run(cmd, **kw):
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def load(d):
    with open(os.path.join(d, "league.json")) as f:
        return json.load(f)


def save(d, st):
    with open(os.path.join(d, "league.json"), "w") as f:
        json.dump(st, f, indent=1)


# ---------- servers (one eval_server per distinct .pt, shared GPU) ----------

def start_servers(pts, base_port):
    import hashlib

    def digest(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    # One server per identical weight file (gen-0 clones share one):
    # bigger batches, less Python overhead per forward. Keyed by content
    # hash, so diverged nets always get their own server. EVAL_PORTS maps
    # every pt path (callers are unchanged).
    groups = {}
    for pt in dict.fromkeys(pts):
        groups.setdefault(digest(pt), []).append(pt)
    procs = {}
    for i, (h, members) in enumerate(groups.items()):
        pt = members[0]
        port = base_port + i
        log = f"/tmp/league-srv-{port}.log"
        p = subprocess.Popen(
            [sys.executable, f"{ROOT}/training/eval_server.py", pt,
             f"--port={port}", "--arch=micro", "--log-every=200000"],
            stdout=open(log, "w"), stderr=subprocess.STDOUT)
        procs[pt] = (port, p)
        for q in members:
            EVAL_PORTS[q] = port
    for pt, (port, _) in procs.items():
        for _ in range(60):
            try:
                with open(f"/tmp/league-srv-{port}.log") as f:
                    if "serving" in f.read():
                        break
            except FileNotFoundError:
                pass
            time.sleep(1)
    return procs


def stop_servers(procs):
    for _, (_, p) in procs.items():
        p.terminate()
    for _, (_, p) in procs.items():
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()


# ---------- PGN + Elo ----------

def base_name(tagged):
    """PGN names carry budget tags (`m1+s50`) — Elo identity is the stem."""
    return re.sub(r"\+s\d+$", "", tagged)


def parse_pgn(path):
    """Our PGNs -> [(white, black, result, gen, book)] (result 1.0/0.5/0.0 white-rel)."""
    games, cur = [], {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            m = re.match(r'\[(\w+) "(.*)"\]', line)
            if m:
                if m.group(1) == "Event" and cur.get("white"):
                    games.append(cur)
                    cur = {}
                cur[m.group(1).lower()] = m.group(2)
            elif line and not line.startswith("[") and cur.get("white"):
                games.append(cur)
                cur = {}
    if cur.get("white"):
        games.append(cur)
    out = []
    for g in games:
        r = g.get("result", "*")
        out.append((g.get("white", "?"), g.get("black", "?"),
                    {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(r),
                    g.get("gen", ""), g.get("bookline", "")))
    return [g for g in out if g[2] is not None]


def elo_table(names, pairs):
    """Iterative logistic ratings (EloStat-style) from {(a,b): [w,d,l]} a-perspective."""
    r = {n: 0.0 for n in names}
    for _ in range(3000):
        for (a, b), (w, d, l) in pairs.items():
            n = w + d + l
            if n == 0:
                continue
            ea = 1.0 / (1.0 + 10 ** ((r[b] - r[a]) / 400.0))
            sa = (w + 0.5 * d) / n
            step = (sa - ea) * min(n, 20)
            r[a] += step
            r[b] -= step
    m = sum(r.values()) / max(1, len(r))
    return {k: round(v - m, 1) for k, v in r.items()}


def h2h_ci(pairs, a, b):
    """Candidate-a vs champ-b: (dElo, lo95, games). None when no games/edge."""
    w, d, l = 0, 0, 0
    for (x, y), (ww, dd, ll) in pairs.items():
        if x == a and y == b:
            w, d, l = w + ww, d + dd, l + ll
        elif x == b and y == a:
            w, d, l = w + ll, d + dd, l + ww
    n = w + d + l
    if n == 0:
        return None
    s = (w + 0.5 * d) / n
    if s <= 0.0 or s >= 1.0:
        return None
    se = math.sqrt(s * (1 - s) / n)
    f = lambda q: -400 * math.log10(1.0 / q - 1.0)
    return (round(f(s), 1), round(f(max(1e-6, s - 1.96 * se)), 1), n)


# ---------- archive / PFSP ----------

def pfsp_pick(st, main_name, rng):
    """PFSP-hard: sample archive opp proportional to ITS win-rate vs main."""
    arch = st["archive"]
    if not arch:
        return None
    scored = []
    for m in arch:
        w = d = l = 0
        for (x, y), (ww, dd, ll) in st["results"].items():
            if x == m["name"] and y == main_name:
                w, d, l = w + ww, d + dd, l + ll
            elif x == main_name and y == m["name"]:
                w, d, l = w + ll, d + dd, l + ww
        n = w + d + l
        scored.append((m, (w + 0.5 * d) / n if n else 0.5, n))
    tot = sum(s for _, s, _ in scored)
    r = rng.random() * tot
    for m, s, _ in scored:
        r -= s
        if r <= 0:
            return m
    return scored[-1][0]


# ---------- commands ----------

def cmd_init(d, pts, names, arch, baseline_avg, roles=None, cpus=None):
    os.makedirs(os.path.join(d, "nets"), exist_ok=True)
    roles = roles or ["main"] * len(names)
    cpus = cpus or [1.5] * len(names)
    assert len(roles) == len(names) == len(cpus), "pt/names/roles/c-pucts must align"
    assert all(r in ("main", "exploiter") for r in roles), roles
    pop = []
    for pt, name, role, cp in zip(pts, names, roles, cpus):
        pt = os.path.expanduser(pt)
        dst_pt = os.path.join(d, "nets", f"{name}.pt")
        dst_bin = os.path.join(d, "nets", f"{name}.bin")
        shutil.copy(pt, dst_pt)
        run([sys.executable, f"{ROOT}/training/export_nano.py", dst_pt, dst_bin],
            capture_output=True)
        h = subprocess.run(["sha256sum", dst_bin], capture_output=True, text=True).stdout.split()[0]
        open(dst_bin + ".sha256", "w").write(h + "\n")
        open(os.path.join(d, "nets", f"{name}.provenance.txt"), "w").write(
            f"net={name}\nparent=supervised-base\nsha256={h}\ngen=0\n")
        pop.append({"name": name, "pt": dst_pt, "bin": dst_bin, "arch": arch,
                    "hyper": {"c_puct": cp, "temp": 1.0, "lr": 3e-3,
                              "top_k": 16, "n_min": 20},
                    "role": role, "elo": 0.0, "ms_move": 0.0,
                    "avg_sims": 0.0, "games": 0})
    st = {"gen": 0, "sims_max": 50, "pop": pop, "archive": [], "results": {},
          "tournaments": [], "tactics": {},
          # Baselines measured on micro-g2 @50 sims WITH quiescence q3/w0.7
          # (WAC 239; q0 baseline was 233). Gates compare AT SAME settings.
          "tactics_baseline": {"wac": 239, "mini": 3, "blind": 8, "sims": 50},
          "champ": names[0]}
    save(d, st)
    run([sys.executable, f"{ROOT}/training/budget.py", "init",
         os.path.join(d, "budget.json"), "--sims-max=50",
         f"--baseline-avg={baseline_avg}", "--wall-hours=24", "--games=20000"])
    print(f"init {d}: pop={names} champ={names[0]}")


def selfplay_cmd(bin_path, games, outp, sims, server, hyper, book_frac, seed, gen,
                 opp=None, w_sims=None, b_sims=None, book_only=None, workers=8,
                 prelude=0, contempt=0.2, book_file="", qdepth=3, qweight=0.7,
                 dir_alpha=0.3, dir_eps=0.25, greedy_after=20,
                 resign_v=-0.9, resign_streak=0, resign_min_ply=16):
    cmd = [SELFPLAY, bin_path, str(games), outp, f"--sims={sims}",
           f"--server={server}", f"--workers={workers}",
           f"--greedy-after={greedy_after}", f"--book-frac={book_frac}",
           f"--c-puct={hyper['c_puct']}", f"--temp={hyper['temp']}",
           f"--top-k={hyper['top_k']}", f"--n-min={hyper['n_min']}",
           f"--dir-alpha={dir_alpha}", f"--dir-eps={dir_eps}",
           f"--resign-v={resign_v}", f"--resign-streak={resign_streak}",
           f"--resign-min-ply={resign_min_ply}",
           f"--prelude={prelude}", f"--contempt={contempt}",
           f"--qdepth={qdepth}", f"--qweight={qweight}",
           f"--seed={seed}", f"--gen={gen}", f"--log={outp.replace('.pgn', '.jsonl')}"]
    if book_file:
        cmd += [f"--book-file={book_file}"]
    if opp:
        cmd += [f"--opp-net={opp[0]}", f"--opp-server={opp[1]}"]
    if w_sims is not None:
        cmd += [f"--w-sims={w_sims}", f"--b-sims={b_sims}"]
    if book_only:
        cmd += [f"--book-only={book_only}"]
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def record_results(st, games):
    for w, b, s, _gen, _book in games:
        w, b = base_name(w), base_name(b)
        for key, val in (((w, b), s), ((b, w), 1 - s)):
            k = f"{key[0]}|{key[1]}"
            rec = st["results"].get(k, [0, 0, 0])
            if val == 1.0:
                rec[0] += 1
            elif val == 0.0:
                rec[2] += 1
            else:
                rec[1] += 1
            st["results"][k] = rec


def eff_from_dir(pgn_path, jsonl_path, members):
    """Attribute tournament JSONL rows to members via PGN side names.

    Returns {member: [sims_total, moves, ms_total]}. JSONL game numbers are
    per-file (spec.no), so the join is (file, game, side) -> PGN names.
    """
    import json as J
    games = parse_pgn(pgn_path)
    white_of = {}
    for i, (w, b, _s, _g, _bk) in enumerate(games):
        white_of[i + 1] = (base_name(w), base_name(b))
    acc = {m: [0, 0, 0.0] for m in members}
    try:
        fh = open(jsonl_path)
    except FileNotFoundError:
        return acc
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = J.loads(line)
            side = white_of.get(r.get("game", 0))
            if not side:
                continue
            who = side[0] if r.get("side") == "w" else side[1]
            if who in acc:
                acc[who][0] += r.get("sims_used", 0)
                acc[who][1] += 1
                acc[who][2] += r.get("ms", 0.0)
    return acc


def report_variety(pgn_path, label):
    """R6a guard: unique opening prefixes vs game count.

    A peaked policy collapses all games onto one line (G1 lesson:
    872/872 identical startpos games). Prelude must keep this near 1.0
    per non-book opening; book games are identical per line by design.
    """
    games = parse_pgn(pgn_path)
    txt = open(pgn_path).read().split("[Event ")
    seen, n = set(), 0
    for chunk in txt:
        if "1. " not in chunk:
            continue
        body = chunk.split("\n\n", 1)[-1].replace("\n", " ")
        toks = re.findall(r"\d+\.\s*(\S+)\s*(\S+)?", body)
        mv = tuple(t for pair in toks[:8] for t in pair if t)
        seen.add(mv)
        n += 1
    u = len(seen)
    print(f"variety {label}: {u} unique 8-ply prefixes / {n} games", flush=True)
    return u, n


def cmd_datagen(d, games, sims, book_frac, base_port, seed0=5000,
                prelude=0, contempt=0.2, book_file="", exploiter_book="",
                qdepth=3, qweight=0.7,
                dir_alpha=0.3, dir_eps=0.25, greedy_after=20,
                resign_v=-0.9, resign_streak=4, resign_min_ply=16):
    st = load(d)
    gdir = os.path.join(d, f"g{st['gen']}")
    os.makedirs(gdir, exist_ok=True)
    pts = [m["pt"] for m in st["pop"]] + [a["pt"] for a in st["archive"]]
    procs = start_servers(pts, base_port)
    rng = random.Random(1000 + st["gen"])
    try:
        for m in st["pop"]:
            srv = f"127.0.0.1:{EVAL_PORTS[m['pt']]}"
            if m["role"] == "exploiter":
                # Trains ONLY vs current main on E-suite lines (dragon 3, scotch 12).
                main = next(x for x in st["pop"] if x["name"] == st["champ"])
                osrv = f"127.0.0.1:{EVAL_PORTS[main['pt']]}"
                outp = os.path.join(gdir, f"{m['name']}-vs-main.pgn")
                # Exploiter focus: subset book file when given, else legacy
                # builtin dragon(3)/Scotch(12) pair (R7 E-suite lines).
                eb = exploiter_book or book_file
                selfplay_cmd(m["bin"], games, outp, sims, srv, m["hyper"], 1.0,
                             seed0, f"G{st['gen']}", opp=(main["bin"], osrv),
                             book_only=None if eb else "3,12",
                             prelude=prelude, contempt=contempt,
                             qdepth=qdepth, qweight=qweight,
                             dir_alpha=dir_alpha, dir_eps=dir_eps,
                             greedy_after=greedy_after,
                             resign_v=resign_v, resign_streak=resign_streak,
                             resign_min_ply=resign_min_ply,
                             book_file=eb)
                record_results(st, parse_pgn(outp))
                report_variety(outp, f"{m['name']}-vs-main")
            else:
                nself = int(games * 0.8) if st["archive"] else games
                outp = os.path.join(gdir, f"{m['name']}-self.pgn")
                selfplay_cmd(m["bin"], nself, outp, sims, srv, m["hyper"],
                             book_frac, seed0, f"G{st['gen']}",
                             prelude=prelude, contempt=contempt,
                             qdepth=qdepth, qweight=qweight,
                             dir_alpha=dir_alpha, dir_eps=dir_eps,
                             greedy_after=greedy_after,
                             resign_v=resign_v, resign_streak=resign_streak,
                             resign_min_ply=resign_min_ply,
                             book_file=book_file)
                report_variety(outp, f"{m['name']}-self")
                if st["archive"]:
                    no = pfsp_pick(st, m["name"], rng)
                    a = next(x for x in st["archive"] if x["name"] == no["name"])
                    asrv = f"127.0.0.1:{EVAL_PORTS[a['pt']]}"
                    outp2 = os.path.join(gdir, f"{m['name']}-vs-{a['name']}.pgn")
                    selfplay_cmd(m["bin"], games - nself, outp2, sims, srv,
                                 m["hyper"], book_frac, seed0 + 999, f"G{st['gen']}",
                                 opp=(a["bin"], asrv),
                                 prelude=prelude, contempt=contempt,
                                 qdepth=qdepth, qweight=qweight,
                                 dir_alpha=dir_alpha, dir_eps=dir_eps,
                                 greedy_after=greedy_after,
                                 resign_v=resign_v, resign_streak=resign_streak,
                                 resign_min_ply=resign_min_ply,
                                 book_file=book_file)
                    record_results(st, parse_pgn(outp2))
            seed0 += 100
    finally:
        stop_servers(procs)
    save(d, st)
    print(f"datagen G{st['gen']} done: {games} games/member")


def cmd_tournament(d, per_pair, sims, handicap_games, base_port, seed0=9000,
                   prelude=0, contempt=0.2, book_file="", qdepth=3, qweight=0.7,
                   dir_alpha=0.0, dir_eps=0.0, greedy_after=0,
                   resign_v=-0.9, resign_streak=4, resign_min_ply=16):
    # AZ eval hygiene: tournaments measure strength at tau->0 with NO root
    # noise (greedy_after=0 = argmax visits from move 1, dir 0/0 = priors
    # untouched). Datagen keeps noise+temp for diversity; gates must not.
    # Resignation stays ON (AZ enables it in matches too) — hopeless tails
    # carry no Elo information.
    st = load(d)
    gdir = os.path.join(d, f"g{st['gen']}")
    os.makedirs(gdir, exist_ok=True)
    tdir = os.path.join(gdir, "tournament")
    os.makedirs(tdir, exist_ok=True)
    pts = [m["pt"] for m in st["pop"]]
    procs = start_servers(pts, base_port)
    names = [m["name"] for m in st["pop"]]
    pairs = {}
    try:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = next(x for x in st["pop"] if x["name"] == names[i])
                b = next(x for x in st["pop"] if x["name"] == names[j])
                outp = os.path.join(tdir, f"{a['name']}-vs-{b['name']}.pgn")
                selfplay_cmd(a["bin"], per_pair, outp, sims,
                             f"127.0.0.1:{EVAL_PORTS[a['pt']]}", a["hyper"],
                             1.0, seed0, f"G{st['gen']}T",
                             opp=(b["bin"], f"127.0.0.1:{EVAL_PORTS[b['pt']]}"),
                             workers=6, prelude=prelude, contempt=contempt,
                             qdepth=qdepth, qweight=qweight,
                             dir_alpha=dir_alpha, dir_eps=dir_eps,
                             greedy_after=greedy_after,
                             resign_v=resign_v, resign_streak=resign_streak,
                             resign_min_ply=resign_min_ply,
                             book_file=book_file)
                seed0 += 100
                record_results(st, parse_pgn(outp))
                report_variety(outp, f"{a['name']}-vs-{b['name']}")
        # R9.3 handicap: each non-champ @sims vs champ @200.
        handicap = {}
        for m in st["pop"]:
            if m["name"] == st["champ"]:
                continue
            c = next(x for x in st["pop"] if x["name"] == st["champ"])
            outp = os.path.join(tdir, f"{m['name']}-hc-vs-{c['name']}.pgn")
            selfplay_cmd(m["bin"], handicap_games, outp, sims,
                         f"127.0.0.1:{EVAL_PORTS[m['pt']]}", m["hyper"],
                         1.0, seed0, f"G{st['gen']}H",
                         opp=(c["bin"], f"127.0.0.1:{EVAL_PORTS[c['pt']]}"),
                         w_sims=sims, b_sims=200, workers=6,
                         prelude=prelude, contempt=contempt,
                         qdepth=qdepth, qweight=qweight,
                         dir_alpha=dir_alpha, dir_eps=dir_eps,
                         greedy_after=greedy_after,
                         resign_v=resign_v, resign_streak=resign_streak,
                         resign_min_ply=resign_min_ply,
                         book_file=book_file)
            seed0 += 100
            gs = parse_pgn(outp)
            wins = sum(1.0 if (base_name(g[0]) == m["name"] and g[2] == 1.0) or
                       (base_name(g[1]) == m["name"] and g[2] == 0.0) else
                       0.5 if g[2] == 0.5 else 0.0 for g in gs) / max(1, len(gs))
            handicap[m["name"]] = round(wins, 3)
            record_results(st, gs)
        # Efficiency audit from tournament JSONL (standard conditions @sims).
        # Handicap games are EXCLUDED: champ moves burn 200 sims by design,
        # and the (file, game, side) join misattributes moves across members
        # under parallel-worker completion reordering (G2 proof: e1-hc showed
        # e1 avg 101.2 max 200, but the candidate NEVER searches >50 — sims
        # travel with the player per selfplay.rs:671,699, so the games are
        # valid and only the audit attribution is wrong). Including hc moves
        # inflated m1 to 60.53 avg_sims in G2.
        eff = {m["name"]: [0, 0, 0.0] for m in st["pop"]}
        for f in glob.glob(os.path.join(tdir, "*.pgn")):
            if "-hc-" in os.path.basename(f):
                continue
            jl = f.replace(".pgn", ".jsonl")
            for who, (s, n, ms) in eff_from_dir(f, jl, list(eff)).items():
                eff[who][0] += s
                eff[who][1] += n
                eff[who][2] += ms
        for m in st["pop"]:
            s, n, ms = eff[m["name"]]
            if n > 0:
                m["avg_sims"] = round(s / n, 2)
                m["ms_move"] = round(ms / n, 2)
                m["games"] = n
        table = elo_table(names, {(tuple(k.split("|"))): v for k, v in st["results"].items()
                                  if k.split("|")[0] in names and k.split("|")[1] in names})
        for m in st["pop"]:
            if m["name"] in table:
                m["elo"] = table[m["name"]]
        st["tournaments"].append({"gen": st["gen"], "elo": table, "handicap": handicap})
    finally:
        stop_servers(procs)
    save(d, st)
    print(f"tournament G{st['gen']}: elo={table} handicap={handicap}")


def cmd_tactics(d, member, sims, qdepth=3, qweight=0.7):
    st = load(d)
    m = next(x for x in st["pop"] if x["name"] == member)
    procs = start_servers([m["pt"]], 9890)
    scores = {}
    try:
        for suite, epd in SUITES.items():
            out = subprocess.run(
                [TACTICS, m["bin"], epd, f"--sims={sims}",
                 "--server=127.0.0.1:9890", f"--top-k={m['hyper']['top_k']}",
                 f"--n-min={m['hyper']['n_min']}", f"--c-puct={m['hyper']['c_puct']}",
                 f"--qdepth={qdepth}", f"--qweight={qweight}"],
                capture_output=True, text=True, check=True).stdout.strip()
            mm = re.search(r"solved=(\d+)/(\d+)", out)
            scores[suite] = [int(mm.group(1)), int(mm.group(2))]
            print(out)
    finally:
        stop_servers(procs)
    st["tactics"][member] = {"sims": sims, "scores": scores}
    save(d, st)


def pareto_dominated(table):
    """table: name -> (elo, params, ms, avg_sims). Returns dominated set."""
    dom = set()
    items = list(table.items())
    for a, (ea, pa, ma, sa) in items:
        for b, (eb, pb, mb, sb) in items:
            if a == b:
                continue
            if eb >= ea and pb <= pa and mb <= ma and sb <= sa and \
               (eb > ea or pb < pa or mb < ma or sb < sa):
                dom.add(a)
                break
    return dom


def cmd_promote(d, candidate):
    st = load(d)
    champ = st["champ"]
    base = st["tactics_baseline"]
    gates = {}
    ci = h2h_ci({tuple(k.split("|")): v for k, v in st["results"].items()},
                candidate, champ)
    gates["strength(+100,CI>0)"] = ci is not None and ci[0] >= 100 and ci[1] > 0
    t = st["tactics"].get(candidate, {})
    gates["tactics-no-regress"] = (
        t.get("sims") == base["sims"] and
        all(t.get("scores", {}).get(k, [0, 0])[0] >= base[k] for k in ("wac", "mini", "blind")))
    hc = st["tournaments"][-1]["handicap"].get(candidate, 0) if st["tournaments"] else 0
    gates["handicap(>=40%)"] = hc >= 0.40
    table = {m["name"]: (m["elo"], 0, m["ms_move"], m["avg_sims"]) for m in st["pop"]}
    gates["pareto"] = candidate not in pareto_dominated(table)
    import json as J
    bj = J.load(open(os.path.join(d, "budget.json")))
    cand = next(x for x in st["pop"] if x["name"] == candidate)
    gates["budget"] = cand["avg_sims"] <= bj["avg_sims_budget"]
    ok = all(gates.values())
    print(f"promote {candidate} vs {champ}: H2H={ci} handicap={hc} -> {gates} => {'PASS' if ok else 'FAIL'}")
    if ok:
        st["champ"] = candidate
        arch = os.path.join(d, "archive")
        os.makedirs(arch, exist_ok=True)
        shutil.copy(cand["pt"], os.path.join(arch, f"{candidate}-g{st['gen']}.pt"))
        shutil.copy(cand["bin"], os.path.join(arch, f"{candidate}-g{st['gen']}.bin"))
        st["archive"].append({"name": candidate, "gen": st["gen"],
                              "bin": os.path.join(arch, f"{candidate}-g{st['gen']}.bin"),
                              "pt": os.path.join(arch, f"{candidate}-g{st['gen']}.pt")})
        st["archive"] = st["archive"][-15:]
        save(d, st)
        run([sys.executable, f"{ROOT}/training/budget.py", "advance",
             os.path.join(d, "budget.json"), "--passed", f"--note=promote-{candidate}"])
    return ok


def fitness(m, params):
    per1k = m["elo"] / max(1.0, m["avg_sims"]) * 1000.0
    return m["elo"] - LAM * math.log(params) - MU * m["ms_move"], round(per1k, 1)


def cmd_select(d, seed):
    st = load(d)
    rng = random.Random(seed)
    import torch
    table, fit = {}, {}
    for m in st["pop"]:
        sd = torch.load(m["pt"], map_location="cpu", weights_only=True)
        n = sum(p.numel() for p in sd.values())
        table[m["name"]] = (m["elo"], n, m["ms_move"], m["avg_sims"])
        fit[m["name"]], per1k = fitness(m, n)
        print(f"  {m['name']}: elo={m['elo']} params={n} ms={m['ms_move']} avg={m['avg_sims']} fit={fit[m['name']]:.1f} elo/1k={per1k}")
    dom = pareto_dominated(table)
    cands = [m for m in st["pop"] if m["name"] != st["champ"]]
    bottom = min(cands, key=lambda m: fit[m["name"]])
    top = next(m for m in st["pop"] if m["name"] == st["champ"])
    h = dict(top["hyper"])
    mut, why = {}, rng.choice(["lr", "c_puct", "temp", "top_k", "n_min"])
    if why == "lr":
        h["lr"] = round(h["lr"] * rng.choice([0.8, 1.2]), 6)
    elif why == "c_puct":
        h["c_puct"] = round(min(3.5, max(1.5, h["c_puct"] + rng.choice([-0.5, 0.5]))), 2)
    elif why == "temp":
        h["temp"] = round(max(0.1, h["temp"] + rng.choice([-0.1, 0.1])), 2)
    elif why == "top_k":
        h["top_k"] = min(24, max(8, h["top_k"] + rng.choice([-4, 4])))
    else:
        h["n_min"] = max(5, h["n_min"] + rng.choice([-5, 5]))
    mut = {why: h[why]}
    for ext in (".pt", ".bin"):
        shutil.copy(top["pt" if ext == ".pt" else "bin"],
                    bottom["pt" if ext == ".pt" else "bin"])
    hb = subprocess.run(["sha256sum", bottom["bin"]], capture_output=True, text=True).stdout.split()[0]
    open(bottom["bin"] + ".sha256", "w").write(hb + "\n")
    open(os.path.join(os.path.dirname(bottom["bin"]), f"{bottom['name']}.provenance.txt"), "w").write(
        f"net={bottom['name']}\nparent={top['name']}-g{st['gen']}\nsha256={hb}\n"
        f"gen={st['gen']}\nmutate={mut} (hyperparams only, no weight noise)\n")
    bottom["hyper"] = h
    bottom["elo"], bottom["games"] = 0.0, 0
    st["gen"] += 1
    save(d, st)
    print(f"select: bottom={bottom['name']} (dominated={bottom['name'] in dom}) "
          f"copies champ {top['name']} + {mut}; gen -> {st['gen']}")


def assemble_replay(d, member, gen, bal_path, keep):
    """FIFO cross-gen replay (AZ continuous-training window, laptop-sized).

    Snapshots this gen's game rows (pre-puzzle bal.txt) to DIR/replay/MEMBER/
    and returns the uniform-training input: current + last `keep`-1 gens
    concatenated (DataLoader shuffles every epoch, i.e. uniform sampling
    over the window). keep=1 reproduces the old single-gen behavior.
    Prunes snapshots older than the window. Puzzle rows are topped up
    per-retrain onto the mix (never snapshotted, never accumulated).
    """
    rdir = os.path.join(d, "replay", member)
    os.makedirs(rdir, exist_ok=True)
    snap = os.path.join(rdir, f"g{gen}.txt")
    shutil.copy(bal_path, snap)
    tags = []
    for s in glob.glob(os.path.join(rdir, "g*.txt")):
        m = re.search(r"g(\d+)\.txt$", s)
        if m and int(m.group(1)) <= gen:
            tags.append((int(m.group(1)), s))
    tags.sort()
    window = [s for _, s in tags[-max(1, keep):]]
    for _, s in tags:
        if s not in window:
            os.remove(s)
    if len(window) == 1:
        print(f"replay {member}: gen {gen} only (no history yet)", flush=True)
        return window[0]
    mix = os.path.join(os.path.dirname(bal_path), "replay-mix.txt")
    with open(mix, "w") as f:
        for s in window:
            f.write(open(s).read())
    n = sum(1 for _ in open(mix))
    print(f"replay {member}: {len(window)} gens "
          f"g{[os.path.basename(s) for s in window]} -> {n} rows", flush=True)
    return mix


def sample_cross(fellow_txts, own_n, frac, seed):
    """Capped deterministic sample of fellow members' rows (Fix 5).

    Value must see more than the current policy's lines (AlphaGo value
    lesson); policy targets stay MCTS-backed (R5b PI survives the join).
    G ids ride along untouched, so game-disjoint splits (R10) still hold —
    and val now probes generalization to fellow policies' lines."""
    pool = []
    for t in fellow_txts:
        with open(t) as fh:
            pool.extend(l for l in fh if l.strip())
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:int(frac * own_n)]


def load_puzzle_rows(path):
    """Read puzzle ROWS for the R2 top-up, failing fast on raw EPD.

    The file must hold `puzzle_mix.py` output lines
    (`FEN|MOVE|RESULT|puzzle`), NOT raw EPD (`... bm g3g6; id ...`).
    Raw EPD passed here silently contributed ZERO puzzles for two
    gens (G1 + G2-m1: aug dropped every line as bad_in). Every
    non-comment line must parse via dataset.split_row or we abort
    before burning GPU.
    """
    sys.path.insert(0, os.path.join(ROOT, "training"))
    from dataset import split_row
    rows = []
    with open(path) as fh:
        for i, l in enumerate(fh, 1):
            s = l.strip()
            if not s or s.startswith("#"):
                continue
            if split_row(s) is None:
                raise SystemExit(
                    f"puzzle file {path} line {i} is not a training row: {s[:120]!r} — "
                    f"raw EPD? Generate rows first: "
                    f"python3 {ROOT}/training/puzzle_mix.py IN.epd OUT.txt")
            rows.append(l if l.endswith("\n") else l + "\n")
    if not rows:
        raise SystemExit(f"puzzle file {path}: no usable rows (all blank/comment)")
    return rows


def cmd_retrain(d, member, epochs, puzzles, base_port, replay_gens=3,
                cross_frac=0.2, blunders=""):
    st = load(d)
    m = next(x for x in st["pop"] if x["name"] == member)
    gdir = os.path.join(d, f"g{st['gen']}")
    wdir = os.path.join(gdir, f"retrain-{member}")
    os.makedirs(wdir, exist_ok=True)
    pgns = sorted(glob.glob(os.path.join(gdir, f"{member}-*.pgn")))
    rows = os.path.join(wdir, "rows.txt")
    own_jsonls = []
    for i, p in enumerate(pgns):
        out = f"{rows}.{i}" if len(pgns) > 1 else rows
        cmd = [sys.executable, f"{ROOT}/training/pgn_to_rows.py", p, out]
        # R5b: attach the visit distribution when the sidecar has it (old
        # binaries predate `visits` — those rows train hard, see train_nano).
        jl = p.replace(".pgn", ".jsonl")
        if os.path.exists(jl):
            cmd.append(f"--jsonl={jl}")
            own_jsonls.append(jl)
        run(cmd)
    if len(pgns) > 1:
        with open(rows, "w") as f:
            for i in range(len(pgns)):
                f.write(open(f"{rows}.{i}").read())
    own_n = sum(1 for _ in open(rows))
    # Fix 5: fellow mains' rows (capped fraction) join BEFORE rescore so
    # they get identical teacher/PI treatment. Exploiters keep focus
    # (their book-only lines would swamp mains' distribution).
    fellow_jsonls = []
    if m.get("role", "main") == "main" and cross_frac > 0:
        fellows = sorted(x["name"] for x in st["pop"]
                         if x["name"] != member and x.get("role", "main") == "main")
        ftxts = []
        for fb in fellows:
            for p in sorted(glob.glob(os.path.join(gdir, f"{fb}-*.pgn"))):
                out = os.path.join(wdir, f"x-{fb}-{len(ftxts)}.txt")
                cmd = [sys.executable, f"{ROOT}/training/pgn_to_rows.py", p, out]
                jl = p.replace(".pgn", ".jsonl")
                if os.path.exists(jl):
                    cmd.append(f"--jsonl={jl}")
                    fellow_jsonls.append(jl)
                run(cmd)
                ftxts.append(out)
        got = sample_cross(ftxts, own_n, cross_frac, 1000 + st["gen"])
        with open(rows, "a") as f:
            f.writelines(got)
        print(f"cross-mix {member}: own={own_n} +fellow={len(got)} "
              f"(frac={cross_frac} from {fellows})", flush=True)
    jsonls = sorted(set(own_jsonls + fellow_jsonls
                        + glob.glob(os.path.join(gdir, f"{member}-*.jsonl"))))
    resc = os.path.join(wdir, "rescored.txt")
    rc = [sys.executable, f"{ROOT}/training/rescore.py", rows] + jsonls + [resc]
    if os.path.exists("/tmp/wac_miss.txt"):
        rc.append("--misses=/tmp/wac_miss.txt")
    run(rc)
    run([sys.executable, f"{ROOT}/training/filter_policy.py", resc,
         f"{wdir}/quiet.txt", "--allow-no-cp", "--workers=2"])
    run([sys.executable, f"{ROOT}/training/balance_policy.py", f"{wdir}/quiet.txt",
         f"{wdir}/bal.txt"])
    # Cross-gen window (Fix 2): train on current + past gens uniformly, not
    # one gen from scratch. Puzzles top up the MIX (never snapshotted).
    mix = assemble_replay(d, member, st["gen"], f"{wdir}/bal.txt", replay_gens)
    pre = os.path.join(wdir, "pre-aug.txt")
    shutil.copy(mix, pre)
    if puzzles:  # top up to 10% puzzle mix (R2 G0 easy)
        pz = load_puzzle_rows(puzzles)  # fail-fast: raw EPD aborts here, not in aug
        nq = sum(1 for _ in open(pre))
        need = min(len(pz), int(nq * 0.10 / 0.90))
        with open(pre, "a") as f:
            f.writelines(pz[:need])
        print(f"puzzle top-up: +{need} rows")
    if blunders:  # R5c blundermine rows: delta-ranked SF teacher rows from
        # tournament games (FEN|BEST|CP|RESULT|sf12blunder|G|PI=best:1 —
        # same shape as rescore sf12 output, RESULT untouched per R4).
        # Capped at 5% of the pre-mix so blunders sharpen without swamping
        # real play; G ids ride along so R10 disjointness still holds.
        bz = load_puzzle_rows(blunders)  # same row-shape validation
        nq = sum(1 for _ in open(pre))
        keep = min(len(bz), int(nq * 0.07 / 0.93))
        with open(pre, "a") as f:
            f.writelines(bz[:keep])
        print(f"blunder top-up: +{keep} rows (cap 7%)")
    run([sys.executable, f"{ROOT}/training/aug_policy.py", pre, f"{wdir}/aug.txt"])
    run([sys.executable, f"{ROOT}/training/split_games.py", f"{wdir}/aug.txt",
         f"{wdir}/train.txt", f"{wdir}/val.txt", "--val-frac=0.1", "--seed=7"])
    run([sys.executable, f"{ROOT}/training/dataset.py", f"{wdir}/train.txt",
         f"{wdir}/tr", "--workers=2"])
    run([sys.executable, f"{ROOT}/training/dataset.py", f"{wdir}/val.txt",
         f"{wdir}/va", "--workers=2"])
    run([sys.executable, f"{ROOT}/training/train_nano.py", f"{wdir}/tr",
         f"--epochs={epochs}", "--batch=1024", f"--lr={m['hyper']['lr']}",
         f"--out={wdir}/new", "--workers=0", f"--arch={m.get('arch', 'micro')}",
         "--ent-coef=0.01", f"--init-from={m['pt']}",
         f"--val-prefix={wdir}/va"])
    run([sys.executable, f"{ROOT}/training/export_nano.py", f"{wdir}/new.pt", m["bin"]])
    shutil.copy(f"{wdir}/new.pt", m["pt"])
    h = subprocess.run(["sha256sum", m["bin"]], capture_output=True, text=True).stdout.split()[0]
    open(m["bin"] + ".sha256", "w").write(h + "\n")
    open(os.path.join(os.path.dirname(m["bin"]), f"{m['name']}.provenance.txt"), "w").write(
        f"net={m['name']}\nparent=self-g{st['gen']}-expert-iteration\nsha256={h}\n"
        f"gen={st['gen']}\nepochs={epochs}\n")
    save(d, st)
    print(f"retrain {member} done ({epochs}ep, lr={m['hyper']['lr']})")


CMDS = {"init": cmd_init, "datagen": cmd_datagen, "tournament": cmd_tournament,
        "tactics": cmd_tactics, "promote": cmd_promote, "select": cmd_select,
        "retrain": cmd_retrain}


def main():
    cmd, d = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    opt = lambda k, v=None: next((t.split("=", 1)[1] for t in rest if t.startswith(k + "=")), v)
    if cmd == "init":
        pts = opt("--pt").split(",")
        names = opt("--names").split(",")
        assert len(pts) == len(names) and len(pts) >= 2, "need >=2 nets"
        roles = opt("--roles", ",".join(["main"] * len(names))).split(",")
        cpus = [float(x) for x in opt("--c-pucts", ",".join(["1.5"] * len(names))).split(",")]
        cmd_init(d, pts, names, opt("--arch", "micro"), float(opt("--baseline-avg", "48.59")),
                 roles, cpus)
    elif cmd == "datagen":
        cmd_datagen(d, int(opt("--games", "2000")), int(opt("--sims", "50")),
                    float(opt("--book-frac", "0.3")), int(opt("--ports", "9876")),
                    prelude=int(opt("--prelude", "0")),
                    contempt=float(opt("--contempt", "0.2")),
                    book_file=opt("--book-file", ""),
                    exploiter_book=opt("--exploiter-book", ""),
                    qdepth=int(opt("--qdepth", "3")),
                    qweight=float(opt("--qweight", "0.7")),
                    dir_alpha=float(opt("--dir-alpha", "0.3")),
                    dir_eps=float(opt("--dir-eps", "0.25")),
                    greedy_after=int(opt("--greedy-after", "20")),
                    resign_v=float(opt("--resign-v", "-0.9")),
                    resign_streak=int(opt("--resign-streak", "4")),
                    resign_min_ply=int(opt("--resign-min-ply", "16")))
    elif cmd == "tournament":
        cmd_tournament(d, int(opt("--games-per-pair", "50")), int(opt("--sims", "50")),
                       int(opt("--handicap-games", "10")), int(opt("--ports", "9876")),
                       prelude=int(opt("--prelude", "0")),
                       contempt=float(opt("--contempt", "0.2")),
                       book_file=opt("--book-file", ""),
                       qdepth=int(opt("--qdepth", "3")),
                       qweight=float(opt("--qweight", "0.7")),
                       dir_alpha=float(opt("--dir-alpha", "0.0")),
                       dir_eps=float(opt("--dir-eps", "0.0")),
                       greedy_after=int(opt("--greedy-after", "0")),
                       resign_v=float(opt("--resign-v", "-0.9")),
                       resign_streak=int(opt("--resign-streak", "4")),
                       resign_min_ply=int(opt("--resign-min-ply", "16")))
    elif cmd == "tactics":
        cmd_tactics(d, opt("--member"), int(opt("--sims", "50")),
                    int(opt("--qdepth", "3")), float(opt("--qweight", "0.7")))
    elif cmd == "promote":
        ok = cmd_promote(d, opt("--candidate"))
        sys.exit(0 if ok else 1)
    elif cmd == "select":
        cmd_select(d, int(opt("--seed", "7")))
    elif cmd == "retrain":
        cmd_retrain(d, opt("--member"), int(opt("--epochs", "10")),
                    opt("--puzzles", ""), int(opt("--ports", "9876")),
                    replay_gens=int(opt("--replay-gens", "3")),
                    cross_frac=float(opt("--cross-frac", "0.2")),
                    blunders=opt("--blunders", ""))
    else:
        sys.exit(f"unknown cmd {cmd}: {sorted(CMDS)}")


if __name__ == "__main__":
    main()
