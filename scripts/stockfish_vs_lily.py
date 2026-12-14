#!/usr/bin/env python3
"""Stockfish vs Lily (LiNN UCI) — one rapid game, watched live in a web UI.

Usage:
    python3 scripts/stockfish_vs_lily.py                # 10+0, Lily White, UI :8765
    python3 scripts/stockfish_vs_lily.py --help         # all knobs

Design notes:
  * Pure stdlib + python-chess. Engines are driven as raw UCI subprocesses
    so every `info` line (depth, score, nodes, nps, PV) can be streamed to
    the browser over SSE while the engine thinks.
  * No fixed depth / fixed movetime caps: each move is `go wtime/btime
    winc/binc` with the real remaining clocks. Stockfish manages its own
    clock. Stockfish manages its own clock; Lily uses reuse-aware
    Smooth TM + smart pruning by default (see src/bin/uci.rs).
  * Games start from a preplayed state, like real engine matches:
    `--opening-plies` plies sampled from Stockfish MultiPV top moves
    (seeded via `--opening-seed`, recorded in the PGN header), or an
    arbitrary `--start-fen`. Plain startpos repeats identically every
    game because both engines are deterministic.
  * Lily threads: the Settings panel's Lily threads selector (CLI
    --lily-threads, default 4) sets the UCI `Threads` option (shared-tree
    threaded Mode C, T x B=1 leaves); the model selector picks any
    existing nets/*.bin by bare filename.
  * Lily (Mode C) extras parsed from its info lines: lily_sims (root
    visits this move), lily_tree (persistent-tree arena nodes), lily_hits
    (NN-cache hits), lily_q (root-edge win probability; `score cp` is
    400*logit(Q)). Its stderr root-candidate dump (LINN_C_DEBUG_ROOT=1)
    is attached to each move record.
  * On finish/abort the game is saved as PGN + JSON under games/.
  * The page itself lives in scripts/webui/ (index.html + style.css +
    app.js) and is served as static files (re-read per request,
    Cache-Control: no-store) — edit the page there, no restart needed.
    Override the directory with --webui-dir.
"""

import argparse
import copy
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.pgn

REPO = Path(__file__).resolve().parent.parent
WEBUI_DIR = Path(__file__).resolve().parent / "webui"
MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
INFO_KEYS = {
    "depth", "seldepth", "multipv", "nodes", "currmove", "currline",
    "hashfull", "nps", "tbhits", "time", "score", "pv", "refutation",
    "currmovenumber", "bound", "wdl", "cp", "mate", "upperbound", "lowerbound",
}


def parse_info(line: str) -> dict | None:
    """Parse a UCI `info depth ...` line into a JSON-friendly dict."""
    toks = line.split()
    if len(toks) < 2 or toks[0] != "info" or toks[1] != "depth":
        return None
    if "currmove" in toks:  # sparse progress line; keep last rich info line
        return None
    out: dict = {"pv_uci": [], "extras": {}}
    i = 1  # toks[1] is the literal "depth" key of the first pair
    while i < len(toks):
        t = toks[i]
        if t in ("depth", "seldepth", "multipv", "nodes", "nps", "time", "hashfull", "tbhits"):
            if i + 1 < len(toks) and toks[i + 1].lstrip("-").isdigit():
                out["time_ms" if t == "time" else t] = int(toks[i + 1]); i += 2; continue
        elif t == "score" and i + 2 < len(toks):
            out["score_type"] = toks[i + 1]
            try: out["score_val"] = int(toks[i + 2])
            except ValueError: pass
            i += 3; continue
        elif t == "pv":
            i += 1
            while i < len(toks) and MOVE_RE.match(toks[i]):
                out["pv_uci"].append(toks[i]); i += 1
            continue
        elif t.startswith("lily_") and i + 1 < len(toks):
            v = toks[i + 1]
            out["extras"][t] = float(v) if ("." in v) else int(v) if v.lstrip("-").isdigit() else v
            i += 2; continue
        i += 1
    return out


def pv_to_san(board: chess.Board, pv_uci: list[str]) -> str:
    b = board.copy()
    sans = []
    for u in pv_uci:
        try:
            sans.append(b.san(b.parse_uci(u)))
            b.push_uci(u)
        except Exception:
            break
    return " ".join(sans)


class Engine:
    """Raw UCI subprocess with stdout/stderr reader threads."""

    def __init__(self, name, cmd, cwd=None, env_extra=None, stderr_hook=None):
        self.name = name
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, cwd=cwd,
            env={**os.environ, **(env_extra or {})},
        )
        self.out_q: queue.Queue[str] = queue.Queue()
        self.err_q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc.stdout, self.out_q), daemon=True).start()
        threading.Thread(target=self._pump, args=(self.proc.stderr, self.err_q), daemon=True).start()
        self.stderr_hook = stderr_hook  # callable(line) for stderr lines

    @staticmethod
    def _pump(stream, q):
        try:
            for line in stream:
                q.put(line.rstrip("\n"))
        except Exception:
            pass
        q.put(None)  # EOF sentinel

    def pump_stderr(self):
        """Non-blocking drain of stderr into the hook (no-op if no hook)."""
        if not self.stderr_hook:
            return
        while True:
            try:
                line = self.err_q.get_nowait()
            except queue.Empty:
                return
            if line is None:
                return
            self.stderr_hook(line)

    def send(self, cmd):
        if self.proc.poll() is not None:
            raise RuntimeError(f"{self.name} died (rc={self.proc.returncode})")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_line(self, pred, timeout):
        """Read stdout until pred(line); return (line, [skipped lines])."""
        skipped, deadline = [], time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"{self.name}: timeout waiting for line")
            line = self.out_q.get(timeout=left)
            if line is None:
                raise RuntimeError(f"{self.name} closed stdout")
            self.pump_stderr()
            if pred(line):
                return line, skipped
            skipped.append(line)

    def handshake(self, options: dict[str, str]):
        self.send("uci")
        _, lines = self.wait_line(lambda l: l == "uciok", timeout=15)
        self.id_name = next((l[7:].strip() for l in lines if l.startswith("id name")), self.name)
        for k, v in options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.wait_line(lambda l: l == "readyok", timeout=30)

    def go(self, board: chess.Board, wtime_ms, btime_ms, winc_ms, binc_ms,
           on_info, timeout_s, go_override=None):
        """Play one move; on_info(parsed_info) fires per info line.
        go_override replaces the clock `go` command (fixed-limit modes:
        `go nodes/depth/movetime ...`)."""
        # Reconstruct the root position so startpos AND --start-fen games
        # both send the correct `position` command.
        root = board.copy()
        while root.move_stack:
            root.pop()
        moves = " ".join(m.uci() for m in board.move_stack)
        if root.fen() == chess.STARTING_FEN:
            self.send(f"position startpos moves {moves}" if moves else "position startpos")
        else:
            self.send(f"position fen {root.fen()} moves {moves}" if moves else f"position fen {root.fen()}")
        self.send(go_override or f"go wtime {wtime_ms} btime {btime_ms} winc {winc_ms} binc {binc_ms}")
        last_info, infos, deadline = None, 0, time.monotonic() + timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.send("stop")
                raise TimeoutError(f"{self.name}: no bestmove within {timeout_s:.0f}s")
            try:
                line = self.out_q.get(timeout=min(left, 0.5))
            except queue.Empty:
                self.pump_stderr()
                continue
            if line is None:
                raise RuntimeError(f"{self.name} closed stdout during search")
            self.pump_stderr()
            if line.startswith("info "):
                parsed = parse_info(line)
                if parsed is not None:
                    parsed["pv_san"] = pv_to_san(board, parsed.get("pv_uci", []))
                    parsed["elapsed_ms"] = parsed.get("time_ms", 0)
                    last_info, infos = parsed, infos + 1
                    on_info(parsed)
            elif line.startswith("bestmove"):
                parts = line.split()
                return (parts[1] if len(parts) > 1 else "(none)"), last_info, infos

    def kill(self):
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try: self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired: self.proc.kill()
        except Exception:
            pass


class RootCandidates:
    """Accumulates Lily's LINN_C_DEBUG_ROOT stderr blocks, one per search."""

    ROW = re.compile(r"^\s+(\S+) visits=\s*(\d+) Q=([0-9.]+) prior=([0-9.]+).*?(<== chosen)?\s*$")

    def __init__(self, board_getter):
        self.board_getter = board_getter  # () -> chess.Board at search root
        self.pending: list[dict] = []
        self.ready: queue.Queue[list[dict]] = queue.Queue()

    def reset(self):
        self.pending = []
        while not self.ready.empty():
            try: self.ready.get_nowait()
            except queue.Empty: break

    def feed(self, line):
        if line.startswith("debugroot"):
            self._flush()
            return
        m = self.ROW.match(line)
        if m:
            uci, visits, q, prior, chosen = m.groups()
            self.pending.append({"uci": uci, "visits": int(visits), "q": float(q),
                                 "prior": float(prior), "chosen": bool(chosen)})
            return
        if line.startswith("stats ") and self.pending:
            self._flush()

    def _flush(self):
        if not self.pending:
            return
        board = self.board_getter()
        if board is not None:
            for c in self.pending:
                try: c["san"] = board.san(board.parse_uci(c["uci"]))
                except Exception: c["san"] = c["uci"]
        self.ready.put(self.pending)
        self.pending = []

    def take(self, grace_s=0.4):
        self._flush()
        try:
            return self.ready.get(timeout=grace_s)
        except queue.Empty:
            return []


def _limit_prefix(eng_key):
    """Config key prefix for an engine's limit settings. The cfg/settings
    keys use `sf_*`, but the engine key is `stockfish` — looking up
    f"{_limit_prefix(eng_key)}_limit_mode" silently fell back to clock mode for SF."""
    return "lily" if eng_key == "lily" else "sf"


def _limit_cmd(mode, val):
    """Fixed-limit `go` command for an engine (None = play the clock)."""
    val = int(val)
    if mode == "nodes":
        return f"go nodes {max(1, val)}"
    if mode == "depth":
        return f"go depth {max(1, min(40, val))}"
    if mode == "movetime":
        return f"go movetime {max(1, val)}"
    return None


class Game:
    """Owns engines, clocks, state; publishes snapshots to SSE subscribers."""

    # Settings keys the web UI may change (validated in set_settings).
    SETTING_KEYS = (
        "clock_min", "inc_sec", "lily_color", "lily_net", "lily_threads", "search_mode",
        "recursive_mode", "clock_tm", "d_nodes",
        "lily_limit_mode", "lily_limit_value", "sf_limit_mode", "sf_limit_value",
        "sf_threads", "sf_hash", "opening_plies", "opening_seed",
        "opening_window_cp", "max_plies",
    )

    def __init__(self, cfg):
        self.cfg = cfg
        self.settings = {
            "clock_min": cfg["clock_sec"] / 60.0, "inc_sec": cfg["inc_sec"],
            "lily_color": cfg["lily_color"], "lily_net": Path(cfg["lily_net"]).name,
            "lily_threads": cfg.get("lily_threads", 4),
            "search_mode": cfg.get("search_mode", "c"),
            "recursive_mode": cfg.get("recursive_mode", "b0"),
            "clock_tm": cfg.get("clock_tm", "smooth16"),
            "d_nodes": cfg.get("d_nodes", 300_000),
            "lily_limit_mode": cfg.get("lily_limit_mode", "clock"),
            "lily_limit_value": cfg.get("lily_limit_value", 400),
            "sf_limit_mode": cfg.get("sf_limit_mode", "clock"),
            "sf_limit_value": cfg.get("sf_limit_value", 12),
            "sf_threads": cfg["sf_threads"], "sf_hash": cfg["sf_hash"],
            "opening_plies": cfg["opening_plies"], "opening_seed": cfg["opening_seed"],
            "opening_window_cp": cfg["opening_window_cp"], "max_plies": cfg["max_plies"],
        }
        self.lock = threading.Lock()
        self.subscribers: list[queue.Queue] = []
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.engines: dict[str, Engine] = {}
        self.state = self._fresh_state()

    # -- state plumbing ---------------------------------------------------
    def _fresh_state(self):
        return {
            "status": "idle", "result": None, "termination": None,
            "fen": chess.STARTING_FEN, "turn": "w",
            "clocks": {"w": self.cfg["clock_sec"], "b": self.cfg["clock_sec"]},
            "thinking": None, "live": {"lily": None, "stockfish": None},
            "moves": [], "last_score_white_cp": 0, "last_score_mate": None,
            "pgn_path": None, "json_path": None, "started_at": None,
            "config": {k: self.cfg[k] for k in
                       ("lily_color", "lily_net", "lily_threads", "clock_sec", "inc_sec", "sf_threads", "max_plies",
                        "opening_plies", "opening_seed", "start_fen")},
            "opening_seed": None,
            "lily_name": "Lily (LiNN)", "sf_name": "Stockfish 19",
            "settings": dict(self.settings),
            "version": 0,
        }

    def set_settings(self, raw):
        """Validate/coerce UI settings; store for the NEXT game start.
        Returns (ok, error). Unknown keys ignored; bad values rejected
        per-key (previous value kept) rather than failing the batch."""
        def num(v, lo, hi, cast):
            if isinstance(v, bool):
                raise ValueError("bool not allowed")
            x = cast(v)
            return max(lo, min(hi, x))
        spec = {
            "clock_min": lambda v: num(v, 0.25, 120.0, float),
            "inc_sec": lambda v: num(v, 0, 120, int),
            "lily_color": lambda v: v if v in ("w", "b") else (_ for _ in ()).throw(ValueError("color")),
            "lily_net": lambda v: v if isinstance(v, str) and Path(v).name == v and v.endswith(".bin")
                and (REPO / "nets" / v).exists() else (_ for _ in ()).throw(ValueError("net")),
            "lily_threads": lambda v: num(v, 1, 16, int),
            "search_mode": lambda v: v if v in ("c", "d", "ab") else (_ for _ in ()).throw(ValueError("search")),
            "recursive_mode": lambda v: v if v in ("b0", "b6", "off") else (_ for _ in ()).throw(ValueError("recursive")),
            "clock_tm": lambda v: v if v in ("smooth16", "smooth13", "smooth10", "off") else (_ for _ in ()).throw(ValueError("clock_tm")),
            "d_nodes": lambda v: num(v, 1_000, 20_000_000, int),
            "lily_limit_mode": lambda v: v if v in ("clock", "nodes", "depth", "movetime") else (_ for _ in ()).throw(ValueError("limit mode")),
            "lily_limit_value": lambda v: num(v, 1, 4_000_000, int),
            "sf_limit_mode": lambda v: v if v in ("clock", "nodes", "depth", "movetime") else (_ for _ in ()).throw(ValueError("limit mode")),
            "sf_limit_value": lambda v: num(v, 1, 4_000_000, int),
            "sf_threads": lambda v: num(v, 1, 16, int),
            "sf_hash": lambda v: num(v, 1, 1024, int),
            "opening_plies": lambda v: num(v, 0, 30, int),
            "opening_seed": lambda v: None if v in (None, "") else num(v, -2**31, 2**31 - 1, int),
            "opening_window_cp": lambda v: num(v, 0, 500, int),
            "max_plies": lambda v: num(v, 0, 400, int),
        }
        errs = []
        cleaned = {}
        for k, fn in spec.items():
            if k not in raw:
                continue
            try:
                cleaned[k] = fn(raw[k])
            except Exception:
                errs.append(k)
        with self.lock:
            self.settings.update(cleaned)
            self.state["settings"] = dict(self.settings)
        self.publish()
        return (not errs), ("invalid: " + ",".join(errs) if errs else None)

    def _apply_settings(self):
        """Merge UI settings into the per-game cfg (called at Start)."""
        s = self.settings
        cfg = dict(self.cfg)
        cfg["clock_sec"] = int(round(s["clock_min"] * 60))
        cfg["inc_sec"] = s["inc_sec"]
        cfg["lily_color"] = s["lily_color"]
        cand = REPO / "nets" / s["lily_net"]
        if cand.exists():
            cfg["lily_net"] = str(cand)
        for k in ("lily_threads", "search_mode", "recursive_mode", "clock_tm", "d_nodes", "lily_limit_mode",
                  "lily_limit_value", "sf_limit_mode", "sf_limit_value", "sf_threads",
                  "sf_hash", "opening_plies", "opening_seed", "opening_window_cp", "max_plies"):
            cfg[k] = s[k]
        self.cfg = cfg
        return cfg

    def publish(self):
        with self.lock:
            self.state["version"] += 1
            snap = copy.deepcopy(self.state)
        for q in list(self.subscribers):
            q.put(snap)

    def update(self, **kw):
        with self.lock:
            self.state.update(kw)
        self.publish()

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.state)

    def subscribe(self):
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    # -- lifecycle ----------------------------------------------------------
    def start(self):
        if self.running():
            return False
        self.stop_event.clear()
        self._apply_settings()
        self.state = self._fresh_state()
        self.thread = threading.Thread(target=self._play, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.stop_event.set()
        for e in self.engines.values():
            e.kill()

    def _play_opening(self, board, sf):
        """Play `--opening-plies` preplayed plies sampled from Stockfish's
        MultiPV top moves (uniform among moves within --opening-window cp
        of its best), so repeated games diverge like real engine matches
        instead of replaying the identical deterministic startpos game.
        Returns the effective seed used. No-op for --start-fen games or
        when opening_plies == 0; any sampling failure just stops early."""
        cfg = self.cfg
        seed = cfg["opening_seed"] if cfg["opening_seed"] is not None else \
            (time.time_ns() ^ (os.getpid() << 16)) % (2 ** 31)
        n = cfg["opening_plies"]
        if not n or cfg.get("start_fen"):
            return None
        rng = random.Random(seed)
        def cp_of(c):
            typ, val = c[0], c[1]
            if typ == "mate":
                return (1 if val > 0 else -1) * (100_000 - abs(val) * 100)
            return val
        try:
            sf.send("setoption name MultiPV value 5")
            for _ in range(n):
                if board.is_game_over():
                    break
                moves = " ".join(m.uci() for m in board.move_stack)
                sf.send(f"position startpos moves {moves}" if moves else "position startpos")
                sf.send(f"go depth {cfg['opening_depth']}")
                cands = {}
                deadline = time.monotonic() + 15
                while True:
                    line = sf.out_q.get(timeout=max(0.1, deadline - time.monotonic()))
                    sf.pump_stderr()
                    if line is None:
                        raise RuntimeError("stockfish closed stdout during opening")
                    if line.startswith("bestmove"):
                        break
                    if line.startswith("info "):
                        p = parse_info(line)
                        if p and p.get("pv_uci") and "multipv" in p and "score_val" in p:
                            cands[p["multipv"]] = (p.get("score_type"), p["score_val"], p["pv_uci"][0])
                if not cands:
                    break
                vals = {k: cp_of(v) for k, v in cands.items()}
                best = max(vals.values())
                pool = [cands[k][2] for k in cands if vals[k] >= best - cfg["opening_window_cp"]]
                board.push_uci(rng.choice(pool))
        except Exception as e:
            print(f"[opening] sampling stopped early: {e}", flush=True)
        finally:
            try:
                sf.send("setoption name MultiPV value 1")
            except Exception:
                pass
        return seed

    def _play(self):
        cfg = self.cfg
        board = chess.Board(cfg["start_fen"]) if cfg.get("start_fen") else chess.Board()
        root_cands = RootCandidates(lambda: self.root_board)
        self.root_board = board.copy()
        try:
            lily_env = {"LINN_C_DEBUG_ROOT": "1", "LINN_UCI_STATS": "1"}
            if cfg.get("recursive_mode") == "off":
                lily_env["LINN_C_RECURSIVE_BACKUP"] = "0"
            elif cfg.get("recursive_mode") == "b6":
                lily_env["LINN_C_BACKUP_BETA"] = "6"
            clock_tm = cfg.get("clock_tm", "smooth16")
            if clock_tm == "off":
                lily_env["LINN_C_SMOOTH_TM"] = "0"
            else:
                lily_env["LINN_C_SMOOTH_TM"] = "1"
                lily_env["LINN_C_SMART_PRUNE_FACTOR"] = {
                    "smooth16": "1.6",
                    "smooth13": "1.3",
                    "smooth10": "1.0",
                }.get(clock_tm, "1.6")
            if cfg.get("search_mode") == "d":
                lily_env["LINN_D_NODES"] = str(cfg.get("d_nodes", 300_000))
            lily = Engine("lily", [str(cfg["lily_bin"])], env_extra=lily_env,
                          stderr_hook=root_cands.feed)
            lily.handshake({"Net": str(cfg["lily_net"]), "Hash": "64", "Threads": str(cfg.get("lily_threads", 4)),
                            "Search": cfg.get("search_mode", "c")})
            sf = Engine("stockfish", [str(cfg["sf_bin"])], cwd=str(cfg["sf_cwd"]))
            sf.handshake({"Threads": str(cfg["sf_threads"]), "Hash": str(cfg["sf_hash"])})
            self.engines = {"lily": lily, "stockfish": sf}
            with self.lock:
                self.state["lily_name"] = f"Lily · {lily.id_name} ({Path(cfg['lily_net']).name})"
                self.state["sf_name"] = f"{sf.id_name}"
            lily.send("ucinewgame"); sf.send("ucinewgame")
            opening_seed = self._play_opening(board, sf)
        except Exception as e:
            self._finish(board, None, f"engine setup failed: {e}", status="error")
            return

        engines = {cfg["lily_color"]: ("lily", self.engines["lily"]),
                   ("b" if cfg["lily_color"] == "w" else "w"): ("stockfish", self.engines["stockfish"])}
        self.update(status="playing", started_at=datetime.now().isoformat(timespec="seconds"),
                    opening_seed=opening_seed, fen=board.fen())
        result, termination = None, None
        try:
            while not self.stop_event.is_set():
                if cfg["max_plies"] and len(board.move_stack) >= cfg["max_plies"]:
                    termination = "max plies reached (smoke/stop)"
                    self._finish(board, None, termination)
                    return
                over = board.is_game_over(claim_draw=True)
                if over:
                    result = board.result(claim_draw=True)
                    termination = board.outcome(claim_draw=True).termination.name if board.outcome(claim_draw=True) else "game over"
                    self._finish(board, result, termination)
                    return

                color = "w" if board.turn == chess.WHITE else "b"
                eng_key, eng = engines[color]
                with self.lock:
                    rem = dict(self.state["clocks"])
                if rem[color] <= 0 and cfg.get(f"{_limit_prefix(eng_key)}_limit_mode", "clock") == "clock":
                    result = "0-1" if color == "w" else "1-0"
                    termination = f"{'White' if color=='w' else 'Black'} flagged"
                    self._finish(board, result, termination)
                    return

                self.root_board = board.copy()
                root_cands.reset()
                live_key = eng_key
                t0 = time.monotonic()

                def on_info(parsed, _k=live_key):
                    with self.lock:
                        self.state["live"][_k] = parsed
                        if "score_val" in parsed:
                            sgn_white = 1 if color == "w" else -1
                            if parsed.get("score_type") == "cp":
                                self.state["last_score_white_cp"] = sgn_white * parsed["score_val"]
                                self.state["last_score_mate"] = None
                            elif parsed.get("score_type") == "mate":
                                self.state["last_score_white_cp"] = sgn_white * parsed["score_val"]
                                self.state["last_score_mate"] = sgn_white * parsed["score_val"]
                    self.publish()

                self.update(thinking=eng_key, fen=board.fen(), turn=color,
                            live={**self.state["live"], eng_key: None})
                root_cands.reset()
                limit_mode = cfg.get(f"{_limit_prefix(eng_key)}_limit_mode", "clock")
                limit_val = cfg.get(f"{_limit_prefix(eng_key)}_limit_value", 0)
                go_override = _limit_cmd(limit_mode, limit_val)
                if limit_mode == "movetime":
                    timeout_s = limit_val / 1000.0 + 30
                elif limit_mode == "clock":
                    timeout_s = rem[color] + 20
                else:  # nodes/depth: generous bound, stop flag still works
                    timeout_s = rem[color] + 300
                try:
                    best, last_info, n_infos = eng.go(
                        board,
                        int(rem["w"] * 1000), int(rem["b"] * 1000),
                        int(cfg["inc_sec"] * 1000), int(cfg["inc_sec"] * 1000),
                        on_info, timeout_s=timeout_s, go_override=go_override)
                except Exception as e:
                    if self.stop_event.is_set():
                        self._finish(board, None, "stopped by user", status="aborted")
                        return
                    result = "0-1" if color == "w" else "1-0"
                    self._finish(board, result, f"{eng_key} failed: {e}", status="error")
                    return
                think = time.monotonic() - t0

                with self.lock:
                    rem_after = rem[color] - think
                    # Fixed-limit moves don't flag on the nominal clock
                    # (the clock is display-only in that mode).
                    flagged = rem_after < 0 and limit_mode == "clock"
                    if not flagged:
                        self.state["clocks"][color] = max(0.0, rem_after + cfg["inc_sec"])
                    clocks_now = dict(self.state["clocks"])
                if flagged:
                    result = "0-1" if color == "w" else "1-0"
                    self._finish(board, result, f"{'White' if color=='w' else 'Black'} flagged", clocks=clocks_now)
                    return
                if self.stop_event.is_set():
                    break

                try:
                    move = board.parse_uci(best)
                except Exception:
                    result = "0-1" if color == "w" else "1-0"
                    self._finish(board, result, f"{eng_key} illegal move {best!r}", clocks=clocks_now)
                    return
                san = board.san(move)
                board.push(move)
                rec = {
                    "ply": len(board.move_stack), "san": san, "uci": best,
                    "engine": eng_key, "color": color,
                    "think_ms": round(think * 1000), "clock_after": round(clocks_now[color], 2),
                    "fen_after": board.fen(), "info_lines": n_infos,
                    "info": last_info, "root_candidates": [],
                }
                if eng_key == "lily":
                    rec["root_candidates"] = root_cands.take()
                with self.lock:
                    self.state["moves"].append(rec)
                    self.state["fen"] = board.fen()
                    self.state["turn"] = "w" if board.turn == chess.WHITE else "b"
                    self.state["clocks"] = clocks_now
                    if last_info and "score_val" in last_info:
                        sgn = 1 if color == "w" else -1
                        self.state["last_score_white_cp"] = sgn * last_info["score_val"]
                        self.state["last_score_mate"] = (sgn * last_info["score_val"]
                                                         if last_info.get("score_type") == "mate" else None)
                self.publish()
        except Exception as e:  # last-resort: never die silently
            self._finish(board, None, f"runner error: {e}", status="error")
            return
        finally:
            for e in self.engines.values():
                e.kill()
            self.engines = {}
        if self.stop_event.is_set():
            self._finish(board, None, "stopped by user", status="aborted")

    def _finish(self, board, result, termination, status="finished", clocks=None):
        pgn_path, json_path = self._save(board, result, termination, status)
        with self.lock:
            self.state.update(status=status, result=result, termination=termination,
                              thinking=None, fen=board.fen(),
                              turn="w" if board.turn == chess.WHITE else "b",
                              pgn_path=pgn_path, json_path=json_path)
            if clocks:
                self.state["clocks"] = clocks
            self.state["live"] = {"lily": None, "stockfish": None}
        self.publish()
        print(f"[game] {result or '-'} ({termination}) -> {pgn_path}", flush=True)

    def _save(self, board, result, termination=None, status="finished"):
        outdir = Path(self.cfg["outdir"]); outdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = outdir / f"stockfish_vs_lily_{stamp}"
        game = chess.pgn.Game.from_board(board)
        lily_tag = f"Lily ({Path(self.cfg['lily_net']).stem})"
        wc, bc = (lily_tag, "Stockfish 19") if self.cfg["lily_color"] == "w" \
            else ("Stockfish 19", lily_tag)
        game.headers.update({
            "Event": "LiNN exhibition", "Site": "localhost",
            "Date": datetime.now().strftime("%Y.%m.%d"),
            "White": wc, "Black": bc,
            "TimeControl": f"{int(self.cfg['clock_sec'])}+{self.cfg['inc_sec']}",
            "Result": result or "*",
        })
        if self.state.get("opening_seed") is not None:
            game.headers["OpeningSeed"] = str(self.state["opening_seed"])
        pgn_path = str(base) + ".pgn"
        Path(pgn_path).write_text(str(game) + "\n")
        snap = self.snapshot()
        snap["pgn"] = str(game)
        json_path = str(base) + ".json"
        snap.update(result=result, termination=termination, status=status,
                    pgn_path=pgn_path, json_path=json_path)
        Path(json_path).write_text(json.dumps(snap, indent=1, default=str))
        return pgn_path, json_path


# --------------------------------------------------------------------------
# Web UI — static page in scripts/webui/ (index.html / style.css / app.js),
# served by Handler below. Edit those files directly; they are re-read
# per request with Cache-Control: no-store, so page edits need no restart.
# --------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    game: Game  # injected on server instance

    def log_message(self, fmt, *args):  # keep console quiet-ish
        sys.stderr.write("[ui] " + (fmt % args) + "\n")

    def _json(self, obj, code=200):
        body = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    _STATIC_TYPES = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    }

    def _serve_static(self, name, content_type):
        """Serve one file from the webui dir (re-read per request so page
        edits apply on a plain browser refresh). Only the fixed names in
        _STATIC_TYPES reach here, so no path traversal is possible."""
        root = Path(getattr(self.server, "webui_dir", WEBUI_DIR)).resolve()
        f = (root / name).resolve()
        if f.parent != root or not f.is_file():
            return self._json({"error": f"webui file not found: {name}"}, 404)
        body = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in self._STATIC_TYPES:
            name, ctype = self._STATIC_TYPES[path]
            self._serve_static(name, ctype)
        elif path == "/state":
            self._json(self.server.game.snapshot())
        elif path == "/events":
            self._events()
        else:
            self._json({"error": "not found"}, 404)

    def _events(self):
        q = self.server.game.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            self.wfile.write(f"data: {json.dumps(self.server.game.snapshot(), default=str)}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    snap = q.get(timeout=15)
                    self.wfile.write(f"data: {json.dumps(snap, default=str)}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.server.game.unsubscribe(q)

    def do_POST(self):
        if self.path != "/control":
            return self._json({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        action = body.get("action")
        g = self.server.game
        if action == "start":
            ok = g.start()
            self._json({"ok": ok, "started": ok})
        elif action == "stop":
            g.stop()
            self._json({"ok": True})
        elif action == "settings":
            ok, err = g.set_settings(body.get("settings") or {})
            self._json({"ok": ok, "error": err, "settings": g.snapshot().get("settings")},
                       code=200 if ok else 400)
        else:
            self._json({"error": f"unknown action {action!r}"}, 400)


def main():
    ap = argparse.ArgumentParser(description="Stockfish vs Lily rapid game with live web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--minutes", type=float, default=10.0, help="clock minutes per side (default 10)")
    ap.add_argument("--inc-sec", type=int, default=0, help="increment seconds (default 0)")
    ap.add_argument("--lily-color", choices=("white", "black"), default="white")
    ap.add_argument("--lily-bin", type=Path, default=REPO / "target/release/uci")
    ap.add_argument("--lily-net", type=Path, default=REPO / "nets/lily_v3.bin")
    ap.add_argument("--lily-threads", type=int, default=4,
                    help="Lily search threads via UCI Threads (Mode C shared-tree SMP, T x B=1 leaves; default 4, 1 = classic single-thread)")
    ap.add_argument("--sf-bin", type=Path, default=Path("/home/vedant/sf-src/src/stockfish"))
    ap.add_argument("--sf-cwd", type=Path, default=Path("/home/vedant/sf-src/src"),
                    help="cwd for Stockfish so it finds its .nnue nets")
    ap.add_argument("--sf-threads", type=int, default=1)
    ap.add_argument("--sf-hash", type=int, default=16)
    ap.add_argument("--max-plies", type=int, default=0, help="0 = unlimited (smoke tests)")
    ap.add_argument("--opening-plies", type=int, default=8,
                    help="preplayed opening plies sampled from Stockfish MultiPV before engines start (default 8; 0 = plain startpos)")
    ap.add_argument("--opening-seed", type=int, default=None,
                    help="seed for opening sampling (default: random per game; same seed = same opening)")
    ap.add_argument("--opening-depth", type=int, default=8, help="Stockfish depth for opening sampling")
    ap.add_argument("--opening-window-cp", type=int, default=60,
                    help="sample uniformly among MultiPV moves within this many cp of SF's best")
    ap.add_argument("--start-fen", default=None,
                    help="start from this FEN (a preplayed state) instead of startpos; disables opening sampling")
    ap.add_argument("--webui-dir", type=Path, default=WEBUI_DIR,
                    help="directory holding the page (index.html/style.css/app.js); default scripts/webui/")
    ap.add_argument("--outdir", type=Path, default=REPO / "games")
    ap.add_argument("--no-autostart", action="store_true", help="wait for the Start button")
    args = ap.parse_args()

    for p in (args.lily_bin, args.lily_net, args.sf_bin, args.webui_dir / "index.html"):
        if not Path(p).exists():
            ap.exit(f"error: not found: {p}")

    cfg = {
        "lily_bin": args.lily_bin, "lily_net": args.lily_net, "lily_threads": args.lily_threads,
        "sf_bin": args.sf_bin, "sf_cwd": args.sf_cwd,
        "sf_threads": args.sf_threads, "sf_hash": args.sf_hash,
        "lily_color": "w" if args.lily_color == "white" else "b",
        "clock_sec": int(args.minutes * 60), "inc_sec": args.inc_sec,
        "max_plies": args.max_plies, "outdir": args.outdir,
        "opening_plies": args.opening_plies, "opening_seed": args.opening_seed,
        "opening_depth": args.opening_depth, "opening_window_cp": args.opening_window_cp,
        "start_fen": args.start_fen,
        "search_mode": "c", "recursive_mode": "b0", "clock_tm": "smooth16", "d_nodes": 300_000,
        "lily_limit_mode": "clock", "lily_limit_value": 400,
        "sf_limit_mode": "clock", "sf_limit_value": 12,
    }
    game = Game(cfg)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.game = game
    server.webui_dir = args.webui_dir
    url = f"http://{args.host}:{args.port}"
    print(f"Stockfish 19 vs Lily ({Path(args.lily_net).name}, {args.lily_threads} thread(s)) · "
          f"{args.minutes:g}+{args.inc_sec} · Lily {args.lily_color} · UI: {url}", flush=True)
    if not args.no_autostart:
        game.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        game.stop()
        print("\nstopped", flush=True)


if __name__ == "__main__":
    main()
