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
    clock; Lily converts the clock to an NN-eval budget with a hard
    deadline (see src/bin/uci.rs `budget_for`).
  * Games start from a preplayed state, like real engine matches:
    `--opening-plies` plies sampled from Stockfish MultiPV top moves
    (seeded via `--opening-seed`, recorded in the PGN header), or an
    arbitrary `--start-fen`. Plain startpos repeats identically every
    game because both engines are deterministic.
  * Lily (Mode C) extras parsed from its info lines: lily_sims (root
    visits this move), lily_tree (persistent-tree arena nodes), lily_hits
    (NN-cache hits), lily_q (root-edge win probability; `score cp` is
    400*logit(Q)). Its stderr root-candidate dump (LINN_C_DEBUG_ROOT=1)
    is attached to each move record.
  * On finish/abort the game is saved as PGN + JSON under games/.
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
        "clock_min", "inc_sec", "lily_color", "lily_net", "search_mode",
        "recursive_mode", "d_nodes",
        "lily_limit_mode", "lily_limit_value", "sf_limit_mode", "sf_limit_value",
        "sf_threads", "sf_hash", "opening_plies", "opening_seed",
        "opening_window_cp", "max_plies",
    )

    def __init__(self, cfg):
        self.cfg = cfg
        self.settings = {
            "clock_min": cfg["clock_sec"] / 60.0, "inc_sec": cfg["inc_sec"],
            "lily_color": cfg["lily_color"], "lily_net": Path(cfg["lily_net"]).name,
            "search_mode": cfg.get("search_mode", "c"),
            "recursive_mode": cfg.get("recursive_mode", "b0"),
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
                       ("lily_color", "clock_sec", "inc_sec", "sf_threads", "max_plies",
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
            "lily_net": lambda v: v if v in ("lily_v2.bin", "lily_v3.bin")
                and (REPO / "nets" / v).exists() else (_ for _ in ()).throw(ValueError("net")),
            "search_mode": lambda v: v if v in ("c", "d", "ab") else (_ for _ in ()).throw(ValueError("search")),
            "recursive_mode": lambda v: v if v in ("b0", "b6", "off") else (_ for _ in ()).throw(ValueError("recursive")),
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
        for k in ("search_mode", "recursive_mode", "d_nodes", "lily_limit_mode",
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
            if cfg.get("search_mode") == "d":
                lily_env["LINN_D_NODES"] = str(cfg.get("d_nodes", 300_000))
            lily = Engine("lily", [str(cfg["lily_bin"])], env_extra=lily_env,
                          stderr_hook=root_cands.feed)
            lily.handshake({"Net": str(cfg["lily_net"]), "Hash": "64",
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
                if rem[color] <= 0 and cfg.get(f"{eng_key}_limit_mode", "clock") == "clock":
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
                limit_mode = cfg.get(f"{eng_key}_limit_mode", "clock")
                limit_val = cfg.get(f"{eng_key}_limit_value", 0)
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
        wc, bc = ("Lily (lily_v3)", "Stockfish 19") if self.cfg["lily_color"] == "w" \
            else ("Stockfish 19", "Lily (lily_v3)")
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
# Web UI (single page, SSE)
# --------------------------------------------------------------------------
HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>Stockfish 19 vs Lily v3 — live</title>
<style>
  :root{--bg:#171a1e;--card:#21262c;--ink:#e8e6df;--dim:#9aa3ab;--acc:#7fb069;--red:#e06c60;--line:#333a41}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
  header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:12px 18px;border-bottom:1px solid var(--line)}
  header h1{font-size:18px;margin:0;font-weight:650}
  .pill{padding:2px 10px;border:1px solid var(--line);border-radius:99px;font-size:13px;color:var(--dim)}
  .pill.on{color:#0d100e;background:var(--acc);border-color:var(--acc);font-weight:650}
  button{background:#2c333b;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:7px 14px;cursor:pointer;font-size:14px}
  button:disabled{opacity:.4;cursor:default}
  button.primary{background:var(--acc);color:#0d100e;font-weight:650;border-color:var(--acc)}
  main{display:grid;grid-template-columns:auto 1fr;gap:18px;padding:18px;max-width:1280px;margin:0 auto;align-items:start}
  @media(max-width:900px){main{grid-template-columns:1fr}}
  .boardwrap{display:flex;gap:8px;align-items:stretch}
  .evalbar{width:16px;background:#3a3f45;border-radius:4px;position:relative;overflow:hidden;border:1px solid var(--line)}
  .evalbar .w{position:absolute;left:0;right:0;bottom:0;background:#e8e6df;transition:height .3s}
  .evalbar .mid{position:absolute;left:0;right:0;top:50%;height:1px;background:var(--red)}
  .board{display:grid;grid-template-columns:repeat(8,min(9vw,64px));grid-template-rows:repeat(8,min(9vw,64px));border:1px solid var(--line);border-radius:6px;overflow:hidden}
  .sq{display:flex;align-items:center;justify-content:center;font-size:min(7vw,44px);line-height:1;user-select:none;position:relative}
  .sq.l{background:#b58863}.sq.d{background:#8a5f43}
  .sq.last{box-shadow:inset 0 0 0 3px #d8b24a}
  .sq.check{box-shadow:inset 0 0 0 4px var(--red)}
  .sq .coord{position:absolute;font-size:10px;color:#0009;font-weight:700}
  .P-w{color:#fff;text-shadow:0 1px 2px #000,0 0 3px #000}
  .P-b{color:#111;text-shadow:0 1px 1px #fff6}
  .clocks{display:flex;gap:10px;margin-top:10px}
  .clock{flex:1;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px}
  .clock .who{font-size:12px;color:var(--dim);text-transform:uppercase;letter-spacing:.06em}
  .clock .t{font:600 26px ui-monospace,monospace}
  .clock.active{border-color:var(--acc)}
  .clock.low .t{color:var(--red)}
  .panels{display:grid;grid-template-columns:1fr 1fr;gap:14px}
  @media(max-width:640px){.panels{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;min-height:150px}
  .card h2{margin:0 0 2px;font-size:15px}
  .card .sub{font-size:12px;color:var(--dim)}
  .stats{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;font:13px ui-monospace,monospace;margin-top:8px}
  .stats dt{color:var(--dim)} .stats dd{margin:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .pv{margin-top:8px;font:12.5px ui-monospace,monospace;color:#cfd6bd;white-space:normal;word-break:break-word}
  .thinking{color:var(--acc);font-weight:650}
  .movescard{margin-top:14px}
  table.moves{border-collapse:collapse;font:13.5px ui-monospace,monospace;width:100%}
  table.moves td{padding:2px 8px;border-bottom:1px solid #ffffff10}
  table.moves .n{color:var(--dim);width:34px}
  table.moves td.mv{cursor:pointer;border-radius:4px}
  table.moves td.mv:hover{background:#ffffff14}
  table.moves td.sel{background:#d8b24a33}
  .cands{font:12px ui-monospace,monospace;margin-top:6px}
  .cands .row{display:grid;grid-template-columns:52px 1fr 118px;gap:8px;align-items:center;margin:2px 0}
  .cands .bar{height:8px;background:#ffffff18;border-radius:3px;overflow:hidden}
  .cands .bar i{display:block;height:100%;background:var(--acc)}
  .cands .row.chosen{color:var(--acc);font-weight:650}
  #resultbar{display:none;margin:0 18px;padding:10px 14px;border-radius:10px;background:#2c4a2f;border:1px solid var(--acc);font-weight:650}
  .foot{padding:0 18px 18px;color:var(--dim);font-size:12.5px;max-width:1280px;margin:0 auto}
  svg.graph{width:100%;height:90px;background:#ffffff08;border:1px solid var(--line);border-radius:10px;margin-top:14px}
  details.settings{margin:0 18px 14px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
  details.settings summary{cursor:pointer;font-weight:650}
  .sgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:10px}
  .sgrid label{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--dim)}
  .sgrid input,.sgrid select{background:#171a1e;color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:14px}
  .snote{font-size:12px;color:var(--dim)}
  .mvsub{font-size:10.5px;color:var(--dim)}
  #matline{font-size:12.5px;color:var(--dim);margin-top:6px}
</style>
<header>
  <h1 id="title">Stockfish 19 vs Lily v3</h1>
  <span class="pill" id="statuspill">idle</span>
  <span class="pill" id="clockpill">10+0</span>
  <span class="pill" id="elapsedpill">⏱ 0:00.0</span>
  <span style="flex:1"></span>
  <button id="livebtn" disabled>● live</button>
  <button id="stopbtn" disabled>Stop</button>
  <button id="startbtn" class="primary">Start game</button>
</header>
<div id="resultbar"></div>
<details class="settings" id="settingspanel">
  <summary>⚙ Settings — game clock, search mode, per-move limits, opening (stored server-side, applied on next Start)</summary>
  <div class="sgrid">
    <label>Clock minutes<input id="set_clock_min" type="number" step="0.5" min="0.25" max="120"></label>
    <label>Increment sec<input id="set_inc_sec" type="number" step="1" min="0" max="120"></label>
    <label>Lily color<select id="set_lily_color"><option value="w">White</option><option value="b">Black</option></select></label>
    <label>Lily net<select id="set_lily_net"><option value="lily_v3.bin">lily_v3.bin</option><option value="lily_v2.bin">lily_v2.bin</option></select></label>
    <label>Lily search<select id="set_search_mode"><option value="c">Mode C (PUCT)</option><option value="d">Mode D (student AB)</option><option value="ab">AB</option></select></label>
    <label>Mode C backup<select id="set_recursive_mode"><option value="b0">recursive β0 (default)</option><option value="b6">recursive β6</option><option value="off">classic mean</option></select></label>
    <label>Mode D node cap<input id="set_d_nodes" type="number" step="50000" min="1000"></label>
    <label>Lily per-move limit<select id="set_lily_limit_mode"><option value="clock">clock</option><option value="nodes">nodes</option><option value="depth">depth</option><option value="movetime">movetime ms</option></select></label>
    <label>Lily limit value<input id="set_lily_limit_value" type="number" min="1"></label>
    <label>SF per-move limit<select id="set_sf_limit_mode"><option value="clock">clock</option><option value="nodes">nodes</option><option value="depth">depth</option><option value="movetime">movetime ms</option></select></label>
    <label>SF limit value<input id="set_sf_limit_value" type="number" min="1"></label>
    <label>SF threads<input id="set_sf_threads" type="number" min="1" max="16"></label>
    <label>SF hash MB<input id="set_sf_hash" type="number" min="1" max="1024"></label>
    <label>Opening plies<input id="set_opening_plies" type="number" min="0" max="30"></label>
    <label>Opening seed (blank = random)<input id="set_opening_seed" type="number"></label>
    <label>Opening window cp<input id="set_opening_window_cp" type="number" min="0" max="500"></label>
    <label>Max plies (0 = unlimited)<input id="set_max_plies" type="number" min="0" max="400"></label>
  </div>
  <div style="margin-top:10px;display:flex;gap:12px;align-items:center;flex-wrap:wrap">
    <button id="applysettings" class="primary">Apply settings</button>
    <span class="snote" id="settingsnote">Engines respawn with these options on the next Start; a running game is unaffected.</span>
  </div>
</details>
<main>
  <section>
    <div class="boardwrap">
      <div class="evalbar" title="Evaluation (White perspective)"><div class="w" id="evalfill" style="height:50%"></div><div class="mid"></div></div>
      <div class="board" id="board"></div>
    </div>
    <div class="clocks">
      <div class="clock" id="clockw"><div class="who" id="whowho">White</div><div class="t" id="tw">10:00.0</div></div>
      <div class="clock" id="clockb"><div class="who" id="bhwho">Black</div><div class="t" id="tb">10:00.0</div></div>
    </div>
    <div id="matline"></div>
    <svg class="graph" id="graph" viewBox="0 0 600 90" preserveAspectRatio="none"></svg>
  </section>
  <section>
    <div class="panels">
      <div class="card" id="card-lily"></div>
      <div class="card" id="card-stockfish"></div>
    </div>
    <div class="card movescard">
      <h2 style="font-size:15px;margin:0 0 6px">Moves <span class="sub" id="movesub">(click a move to inspect that position)</span></h2>
      <table class="moves"><tbody id="movebody"></tbody></table>
      <div id="movedetail"></div>
    </div>
  </section>
</main>
<p class="foot">
  Clocks are real (10+0 by default, `go wtime/btime` — no fixed depth/time per move).
  Games start from a preplayed opening sampled from Stockfish MultiPV (`--opening-plies`, seed in the PGN header)
  or an arbitrary `--start-fen`, so repeated games differ like real engine matches.
  Lily: Mode C persistent PUCT; <b>depth</b> = PV depth, <b>nodes</b> = NN evals this move,
  <b>score</b> = 400·logit(root-edge win prob Q) (shown as centipawns for comparability),
  sims = root visits, tree = persistent-tree arena size. Stockfish: standard UCI info.
  Eval bar/graph use the side-to-move score converted to White's perspective, clamped ±1000cp.
</p>
<script>
const $=id=>document.getElementById(id);
const GLYPH={w:{k:'♔',q:'♕',r:'♖',b:'♗',n:'♘',p:'♙'},b:{k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟'}};
let S=null, viewPly=null, anchor=null;
const fmtClock=s=>{s=Math.max(0,s);const m=Math.floor(s/60),ss=s-m*60;return m+':'+ss.toFixed(1).padStart(4,'0')};
const fmtInt=n=>n==null?'—':Number(n).toLocaleString('en-US');
function materialOf(fen){const V={p:1,n:3,b:3,r:5,q:9};let s=0;for(const ch of (fen.split(' ')[0]||'')){const l=ch.toLowerCase();if(l in V)s+=(ch===l?-V[l]:V[l]);}return s;}
function scoreStr(i){if(!i||i.score_val==null)return'—';return i.score_type==='mate'?('mate '+i.score_val):(i.score_val>0?'+':'')+i.score_val+' cp';}
function engineCard(key,name,info,moves){
  const last=[...moves].reverse().find(m=>m.engine===key);
  const d=info||(last?last.info:null);
  const ex=d&&d.extras?d.extras:{};
  const think=S.thinking===key;
  const rows=[];
  const row=(k,v)=>{if(v!=null&&v!=='')rows.push(`<dt>${k}</dt><dd>${v}</dd>`)};
  row('score',d?scoreStr(d):null);
  row('depth',d?(d.depth??'—')+' / sel '+(d.seldepth??'—'):null);
  row('nodes',d?fmtInt(d.nodes):null);
  row('nps',d?fmtInt(d.nps):null);
  row('time / move',d&&d.time_ms!=null?(d.time_ms/1000).toFixed(1)+' s':(last?last.think_ms/1000+' s':null));
  if(key==='lily'){row('sims (root visits)',fmtInt(ex.lily_sims));row('tree arena',fmtInt(ex.lily_tree));row('cache hits',fmtInt(ex.lily_hits));row('Q (win prob)',ex.lily_q!=null?ex.lily_q.toFixed(3):null);}
  row('hashfull',d&&d.hashfull!=null?(d.hashfull>100?(d.hashfull/10)+'%':d.hashfull+'%'):null);
  const em=moves.filter(m=>m.engine===key);
  if(em.length){row('avg think',(em.reduce((a,m)=>a+m.think_ms,0)/em.length/1000).toFixed(1)+' s/move');
    row('total nodes',fmtInt(em.reduce((a,m)=>a+(m.info?m.info.nodes||0:0),0)));}
  let cands='';
  if(key==='lily'&&last&&last.root_candidates&&last.root_candidates.length){
    const top=last.root_candidates.slice(0,6),mx=top[0].visits||1;
    cands='<div class="cands"><div style="color:var(--dim)">root candidates (last move):</div>'+
      top.map(c=>`<div class="row ${c.chosen?'chosen':''}"><span>${c.san}</span><span class="bar"><i style="width:${100*c.visits/mx}%"></i></span><span>${fmtInt(c.visits)}v Q=${c.q.toFixed(2)} π=${c.prior.toFixed(2)}</span></div>`).join('')+'</div>';
  }
  return `<h2>${name} ${think?'<span class="thinking">● thinking…</span>':''}</h2>
    <div class="sub">${key==='lily'?'LiNN Mode C · nets/lily_v3.bin':'Stockfish NNUE · 1 thread'}</div>
    <dl class="stats">${rows.join('')||'<dt>—</dt><dd>no info yet</dd>'}</dl>
    ${d&&d.pv_san?`<div class="pv"><span style="color:var(--dim)">PV:</span> ${d.pv_san}</div>`:''}${cands}`;
}
function renderBoard(fen,lastUci){
  const b=$('board'); b.innerHTML='';
  const rows=fen.split(' ')[0].split('/');
  const pos={};let rank=7;
  for(const r of rows){let f=0;for(const ch of r){if(/\d/.test(ch))f+=+ch;else{pos[f+','+rank]=ch;f++;}}rank--;}
  const [a,b2]=lastUci? [lastUci.slice(0,2),lastUci.slice(2,4)]:[null,null];
  const orient=S.config.lily_color; // Lily at bottom
  const ranks=orient==='w'?[7,6,5,4,3,2,1,0]:[0,1,2,3,4,5,6,7];
  const files=orient==='w'?[0,1,2,3,4,5,6,7]:[7,6,5,4,3,2,1,0];
  for(const r of ranks)for(const f of files){
    const d=document.createElement('div');
    d.className='sq '+(((f+r)%2===0)?'l':'d');
    const sq='abcdefgh'[f]+(r+1); if(sq===a||sq===b2)d.classList.add('last');
    const p=pos[f+','+r];
    const turn=S.turn||'w';
    if(p){const col=p===p.toUpperCase()?'w':'b';const g=document.createElement('span');g.className='P-'+col;g.textContent=GLYPH[col][p.toLowerCase()];d.appendChild(g);
      if(p.toLowerCase()==='k'&&col===turn&&S.status==='playing')d.classList.add('check');}
    if(f===files[0]){const c=document.createElement('span');c.className='coord';c.style.left='2px';c.style.top='1px';c.textContent=r+1;d.appendChild(c);}
    if(r===ranks[7]){const c=document.createElement('span');c.className='coord';c.style.right='2px';c.style.bottom='1px';c.textContent='abcdefgh'[f];d.appendChild(c);}
    b.appendChild(d);
  }
}
function renderGraph(){
  const pts=S.moves.map((m,i)=>{let v=0;const inf=m.info;if(inf&&inf.score_val!=null){const s=inf.score_type==='mate'?Math.sign(inf.score_val)*1500:inf.score_val;v=(m.color==='w'?s:-s);}return[i+1,Math.max(-1000,Math.min(1000,v))];});
  const g=$('graph'); if(pts.length<2){g.innerHTML='<line x1="0" y1="45" x2="600" y2="45" stroke="#e06c6066"/>';return;}
  const mx=pts.length, path=pts.map((p,i)=>`${(i/(mx-1)*596+2).toFixed(1)},${(45-p[1]/1000*42).toFixed(1)}`).join(' ');
  const zero='<line x1="0" y1="45" x2="600" y2="45" stroke="#ffffff33"/>';
  g.innerHTML=zero+`<polyline fill="none" stroke="#7fb069" stroke-width="1.8" points="${path}"/>`;
}
function render(){
  if(!S)return;
  $('statuspill').textContent=S.status+(S.thinking?` — ${S.thinking} to move`:'');
  $('statuspill').className='pill'+(S.status==='playing'?' on':'');
  $('clockpill').textContent=`${S.config.clock_sec/60}+${S.config.inc_sec} · Lily ${S.config.lily_color==='w'?'White':'Black'}`;
  $('startbtn').disabled=S.status==='playing';
  $('stopbtn').disabled=S.status!=='playing';
  $('livebtn').disabled=viewPly==null;
  const rb=$('resultbar');
  if(S.result||S.status==='finished'||S.status==='aborted'||S.status==='error'){
    rb.style.display='block';
    rb.textContent=`${S.result||''} ${S.termination||''}`.trim()+(S.pgn_path?` · PGN: ${S.pgn_path}`:'');
  }else rb.style.display='none';
  const whiteIsLily=S.config.lily_color==='w';
  $('whowho').textContent=(whiteIsLily?'White · Lily':'White · Stockfish');
  $('bhwho').textContent=(whiteIsLily?'Black · Stockfish':'Black · Lily');
  let lastUci=null,fen=S.fen;
  if(viewPly!=null){const m=S.moves[viewPly];if(m){fen=m.fen_after;lastUci=m.uci;}}
  else if(S.moves.length)lastUci=S.moves[S.moves.length-1].uci;
  renderBoard(fen,lastUci);
  const cp=S.last_score_mate!=null?Math.sign(S.last_score_mate)*1000:S.last_score_white_cp||0;
  const frac=50+50*Math.tanh(cp/600)/Math.tanh(1000/600)*0.92;
  $('evalfill').style.height=Math.max(2,Math.min(98,frac))+'%';
  $('evalfill').parentElement.title='Eval (White): '+(S.last_score_mate!=null?('mate '+S.last_score_mate):cp+' cp');
  renderSettings();
  const mat=materialOf(fen);
  $('matline').textContent='Material: '+(mat===0?'level':(mat>0?'+':'')+mat+' pawn units (White)')+' · halfmove clock '+((fen.split(' ')[4])??'—');
  $('card-lily').innerHTML=engineCard('lily',S.lily_name,S.live.lily,S.moves);
  $('card-stockfish').innerHTML=engineCard('stockfish',S.sf_name,S.live.stockfish,S.moves);
  const tb=$('movebody');tb.innerHTML='';
  for(let i=0;i<S.moves.length;i+=2){
    const tr=document.createElement('tr');
    const w=S.moves[i],bl=S.moves[i+1];
    tr.innerHTML=`<td class="n">${i/2+1}.</td>`;
    const sel=viewPly;
    const mk=(m,idx)=>{const td=document.createElement('td');td.className='mv'+(sel===idx?' sel':'');td.innerHTML=m.san+`<br><span class="mvsub">${(m.think_ms/1000).toFixed(1)}s · ⏱${m.clock_after}s</span>`;td.title=`${m.engine} · ${m.uci} · ${(m.think_ms/1000).toFixed(1)}s`;td.onclick=()=>{viewPly=idx;render();};return td;};
    tr.appendChild(mk(w,i)); tr.appendChild(bl?mk(bl,i+1):document.createElement('td'));
    tb.appendChild(tr);
  }
  if(viewPly!=null&&S.moves[viewPly]){
    const m=S.moves[viewPly],inf=m.info||{};
    $('movedetail').innerHTML=`<div class="pv">ply ${m.ply} · <b>${m.san}</b> (${m.uci}) by ${m.engine} · ${(m.think_ms/1000).toFixed(1)}s · clock left ${m.clock_after}s`+
      (inf.score_val!=null?` · score ${scoreStr(inf)} (stm) · depth ${inf.depth??'—'} · nodes ${fmtInt(inf.nodes)}`:'')+
      (inf.pv_san?`<br>PV: ${inf.pv_san}`:'')+'</div>';
  }else $('movedetail').innerHTML='';
  renderGraph();
}
// Clock extrapolation anchor: set when the server clocks or the thinking
// side actually change, NOT on every snapshot. (Snapshots arrive per info
// line; resetting on each one froze the displayed clock during thinking
// and made it jump at move end, since the server deducts think time only
// when a move completes.)
function anchorState(){
  const tc=(S.status==='playing'&&S.thinking)
    ? (S.thinking==='lily'?S.config.lily_color:(S.config.lily_color==='w'?'b':'w'))
    : null;
  if(!anchor||anchor.w!==S.clocks.w||anchor.b!==S.clocks.b||anchor.tc!==tc){
    anchor={at:performance.now(),w:S.clocks.w,b:S.clocks.b,tc};
  }
}
function tickClocks(){
  if(!S||!anchor)return;
  const el=(performance.now()-anchor.at)/1000;
  let w=anchor.w,b=anchor.b;
  if(anchor.tc==='w')w=Math.max(0,w-el);
  else if(anchor.tc==='b')b=Math.max(0,b-el);
  $('tw').textContent=fmtClock(w); $('tb').textContent=fmtClock(b);
  $('clockw').classList.toggle('active',S.status==='playing'&&S.turn==='w');
  $('clockb').classList.toggle('active',S.status==='playing'&&S.turn==='b');
  $('clockw').classList.toggle('low',w<30); $('clockb').classList.toggle('low',b<30);
  const ep=$('elapsedpill');
  if(ep&&S.started_at&&S.status==='playing')ep.textContent='⏱ '+fmtClock(Math.max(0,(Date.now()-Date.parse(S.started_at))/1000));
}
setInterval(tickClocks,100);
// ---- settings panel (applies on next Start) ----
let settingsDirty=false;
const SETNUM=['clock_min','inc_sec','d_nodes','lily_limit_value','sf_limit_value','sf_threads','sf_hash','opening_plies','opening_window_cp','max_plies'];
const SETSEL=['lily_color','lily_net','search_mode','recursive_mode','lily_limit_mode','sf_limit_mode'];
function renderSettings(){
  if(!S||!S.settings||settingsDirty)return;
  const st=S.settings;
  for(const k of SETNUM){const el=$('set_'+k);if(el)el.value=st[k]??'';}
  for(const k of SETSEL){const el=$('set_'+k);if(el)el.value=st[k]??'';}
  const sd=$('set_opening_seed');if(sd)sd.value=st.opening_seed??'';
}
const spanEl=document.getElementById('settingspanel');
if(spanEl){spanEl.addEventListener('input',()=>{settingsDirty=true;});spanEl.addEventListener('change',()=>{settingsDirty=true;});}
$('applysettings').onclick=async()=>{
  const st={};
  for(const k of SETNUM){const v=$('set_'+k).value;if(v!=='')st[k]=parseFloat(v);}
  for(const k of SETSEL)st[k]=$('set_'+k).value;
  const sv=$('set_opening_seed').value; st.opening_seed=sv===''?null:parseInt(sv,10);
  const r=await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'settings',settings:st})});
  const j=await r.json().catch(()=>({}));
  settingsDirty=false;
  $('settingsnote').textContent=j.ok?'Saved ✓ (applies on next Start).':'Rejected: '+(j.error||r.status)+' — previous settings kept.';
  if(S&&j.settings){S.settings=j.settings;renderSettings();}
};
$('startbtn').onclick=async()=>{viewPly=null;await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'start'})});};
$('stopbtn').onclick=async()=>{await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'stop'})});};
$('livebtn').onclick=()=>{viewPly=null;render();};
fetch('/state').then(r=>r.json()).then(s=>{S=s;anchorState();render();});
const es=new EventSource('/events');
es.onmessage=e=>{S=JSON.parse(e.data);anchorState();if(viewPly!=null&&viewPly>=S.moves.length)viewPly=null;render();};
</script>
"""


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

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/state":
            self._json(self.server.game.snapshot())
        elif self.path == "/events":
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
    ap.add_argument("--outdir", type=Path, default=REPO / "games")
    ap.add_argument("--no-autostart", action="store_true", help="wait for the Start button")
    args = ap.parse_args()

    for p in (args.lily_bin, args.lily_net, args.sf_bin):
        if not Path(p).exists():
            ap.exit(f"error: not found: {p}")

    cfg = {
        "lily_bin": args.lily_bin, "lily_net": args.lily_net,
        "sf_bin": args.sf_bin, "sf_cwd": args.sf_cwd,
        "sf_threads": args.sf_threads, "sf_hash": args.sf_hash,
        "lily_color": "w" if args.lily_color == "white" else "b",
        "clock_sec": int(args.minutes * 60), "inc_sec": args.inc_sec,
        "max_plies": args.max_plies, "outdir": args.outdir,
        "opening_plies": args.opening_plies, "opening_seed": args.opening_seed,
        "opening_depth": args.opening_depth, "opening_window_cp": args.opening_window_cp,
        "start_fen": args.start_fen,
        "search_mode": "c", "recursive_mode": "b0", "d_nodes": 300_000,
        "lily_limit_mode": "clock", "lily_limit_value": 400,
        "sf_limit_mode": "clock", "sf_limit_value": 12,
    }
    game = Game(cfg)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.game = game
    url = f"http://{args.host}:{args.port}"
    print(f"Stockfish 19 vs Lily ({Path(args.lily_net).name}) · "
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
