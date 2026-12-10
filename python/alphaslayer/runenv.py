"""Vectorised WHOLE-RUN env: N game processes, one policy, batched inference.

Same shape as VecSpireEnv, and for the same reason: every decision is a TCP round trip plus a
GPU forward, both of which only amortise across environments. The differences are the protocol
(``--probe=runserve``) and that a decision now carries a ``kind``, so the caller can route
combat decisions to the combat policy and everything else to the run policy.

    def policy(kinds, obs_list, legal_list, env_idxs) -> list[int]: ...
    with VecRunEnv(n_envs=8, characters=["IRONCLAD"], runs_per_env=4) as venv:
        venv.run(policy, on_fight=..., on_terminal=...)
"""

from __future__ import annotations

import collections
import itertools
import json
import random
import os
import selectors
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass

from .env import DEFAULT_GAME
from .vecenv import _Conn, accept_per_env, game_preexec, listen_per_env

# The engine a RunPool plays runs in: "sim" (sim/simserve, the default training engine: the probe's runserve
# protocol over the C# sim, >=20x faster) or "game" (the headless game with the probe: reference runs and evals).
DEFAULT_ENGINE = os.environ.get("ALPHASLAYER_ENGINE", "sim")
SIM_SERVE = os.environ.get("ALPHASLAYER_SIMSERVE") or os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "sim", "simserve", "bin", "Release", "net9.0", "SimServe.dll"))
# game flags SimServe takes: --probe-encode (the model inputs encoded in C#, the probe's Encoder.cs), fight search
# (--probe-search*, turn mode), run search (--probe-run-search, rollout jobs, restarts) and the game's restore and
# frame flags, which the sim does not need (--probe-fight-restore, --probe-search-yield-every/-frame-suspend)
SIM_ARGS = {"--probe-encode", "--probe-fight-restore", "--probe-enc-only-rollouts", "--probe-light-legal",
            "--probe-slim-live", "--probe-boss-saves", "--probe-fight-saves"}
SIM_ARG_PREFIXES = ("--probe-search=", "--probe-search-", "--probe-run-search=")


def sim_takes(arg: str) -> bool:
    return arg in SIM_ARGS or arg.startswith(SIM_ARG_PREFIXES)


@dataclass
class RunResult:
    run: int
    outcome: str
    won: bool
    floors: int
    act: int
    acts: int
    hp: int
    max_hp: int
    gold: int
    deck: int
    relics: int
    fights: int
    fight_wins: int


@dataclass
class FightResult:
    """One combat inside a run. The combat policy is credited from THIS, not the run outcome."""
    won: bool
    outcome: str
    room: str
    encounter: str
    turns: int
    hp_start: int
    hp_end: int
    max_hp: int
    # 0-based act the fight happened in; -1 from a probe DLL that predates the field.
    act: int = -1


class VecRunEnv:
    # Global silence means every remaining env is stuck.
    STALL_TIMEOUT = 180.0
    # Per-env silence. The protocol is strict request/response: an env that is alive either
    # has a decision outstanding (which we answer within the batch timeout) or is between
    # runs, which takes a couple of hundred milliseconds. Forty seconds of silence from one
    # env while others are talking is a wedged process, not a slow one. It was 90s, and
    # those waits were 30% of all collection wall-clock in a 321-iteration run.
    #
    # Worth doing per-env rather than globally: the global check can only fire once every
    # other env has finished, so it both waits far longer than necessary and cannot say WHICH
    # env died.
    ENV_STALL_TIMEOUT = 40.0

    def __init__(self, n_envs=8, characters=None, character="IRONCLAD", runs_per_env=4,
                 seed="ALPHASLAYER", ascension=0, game_dir=DEFAULT_GAME, fixed_fps=5000,
                 turn_cap=50, floor_cap=200, act_cap=0, quiet=True, batch_timeout=0.004,
                 run_offset=0, out_dir="/tmp/alphaslayer_runserve",
                 stall_dir="/tmp/alphaslayer_stalls", close_on_exit=False, expect_sizes=None,
                 restarts=0, restart_connect_timeout=120.0):
        self.expect_sizes = expect_sizes or {}
        self._sizes_checked = False
        self.n_envs = n_envs
        self.batch_timeout = batch_timeout
        self.results: list[RunResult] = []
        self.fights: list[FightResult] = []
        self.sizes = {}
        self.steps = 0
        self.batches = 0
        self.batch_sizes: list[int] = []
        self.kind_counts: dict[str, int] = {}
        self.stalled = 0
        self.stalled_envs: list[int] = []
        # Envs whose socket closed before they sent "done": a crash or an early exit.
        self.crashed = 0
        self.crashed_envs: list[tuple[int, int | None]] = []
        self._runs_by_env: dict[int, int] = {}
        # Relaunching an env that crashed or wedged. All 776 recorded crashes happened in a
        # process's FIRST run, within a second of the run starting: a race in the game's own
        # worker threads, which we cannot fix. Stalls can also come mid-run from a probe bug
        # (python/stall_hunt.py captures the wedged process's async stacks). Without a relaunch
        # each failure silently costs that env's whole batch of runs. A relaunch plays
        # only the runs still owed (--probe-run-offset continues the env's seed sequence, so no
        # completed run is replayed). Opt-in: the caller must pass run(on_restart=...) to drop
        # the dead process's partial run, or its steps would be glued onto the new one's.
        self.max_restarts = restarts
        self.restart_connect_timeout = restart_connect_timeout
        self.restarted = 0
        self._restarts: dict[int, int] = {}
        self._awaiting: dict[int, float] = {}     # env idx -> reconnect deadline
        self._last_seen: dict[int, float] = {}
        self.runs_per_env = runs_per_env
        self._run_offset = run_offset
        self._spawn_cfg = dict(game_dir=game_dir, fixed_fps=fixed_fps, seed=seed,
                               ascension=ascension, turn_cap=turn_cap, floor_cap=floor_cap,
                               act_cap=act_cap, quiet=quiet)
        self._out_dir = out_dir
        self._stall_dir = stall_dir
        self.close_on_exit = close_on_exit

        self._srvs = listen_per_env(n_envs)

        roster = characters or [character]
        self.characters = [roster[i % len(roster)] for i in range(n_envs)]
        self.procs = [self._spawn(i, runs_per_env, run_offset) for i in range(n_envs)]

        accepted = accept_per_env(self._srvs, 120, "VecRunEnv")
        self.conns = [accepted[i] for i in sorted(accepted)]
        if not self.conns:
            raise RuntimeError("no game processes connected")

        self._sel = selectors.DefaultSelector()
        for c in self.conns:
            self._sel.register(c.sock, selectors.EVENT_READ, c)

    def _spawn(self, i, runs, offset):
        c = self._spawn_cfg
        env = dict(os.environ, SteamAppId="2868840", SteamGameId="2868840")
        args = [
            os.path.join(c["game_dir"], "SlayTheSpire2"), "--headless",
            "--fixed-fps", str(c["fixed_fps"]),
            "--probe=runserve", f"--probe-out={self._out_dir}{i}", "--probe-quit",
            f"--probe-port={self._srvs[i].getsockname()[1]}",
            f"--probe-runs={runs}",
            f"--probe-character={self.characters[i]}",
            f"--probe-seed={c['seed']}{i}",
            f"--probe-ascension={c['ascension']}",
            f"--probe-turn-cap={c['turn_cap']}",
            f"--probe-floor-cap={c['floor_cap']}",
            # Distinct seed sequences per env AND per iteration, so successive rollouts
            # do not replay the same maps.
            f"--probe-run-offset={offset}",
        ]
        if c["act_cap"]:
            args.append(f"--probe-act-cap={c['act_cap']}")
        return subprocess.Popen(
            args, cwd=c["game_dir"], env=env, preexec_fn=game_preexec,
            stdout=subprocess.DEVNULL if c["quiet"] else None,
            stderr=subprocess.DEVNULL if c["quiet"] else None)

    def _maybe_restart(self, conn, on_restart):
        """Relaunches a crashed or wedged env for the runs it still owes. True if relaunched."""
        i = conn.idx
        done = self._runs_by_env.get(i, 0)
        owed = self.runs_per_env - done
        if (owed <= 0 or self._restarts.get(i, 0) >= self.max_restarts
                or on_restart is None or self.timed_out):
            return False
        p = self.procs[i]
        if p.poll() is None:              # wedged, not dead: it must go before its successor
            p.kill()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        on_restart(i)
        self._restarts[i] = self._restarts.get(i, 0) + 1
        self.restarted += 1
        self.procs[i] = self._spawn(i, owed, self._run_offset + done)
        self._awaiting[i] = time.time() + self.restart_connect_timeout
        self._sel.register(self._srvs[i], selectors.EVENT_READ, ("listen", i))
        print(f"VecRunEnv: relaunched env {i} ({self.characters[i]}) for {owed} run(s) "
              f"(restart {self._restarts[i]}/{self.max_restarts})", flush=True)
        return True

    def _accept_restarted(self, i):
        try:
            sock, _ = self._srvs[i].accept()
        except BlockingIOError:
            return
        try:
            self._sel.unregister(self._srvs[i])
        except (KeyError, ValueError):
            pass
        self._awaiting.pop(i, None)
        c = _Conn(sock, i)
        self.conns = [c if old.idx == i else old for old in self.conns]
        self._sel.register(c.sock, selectors.EVENT_READ, c)
        self._last_seen[i] = time.time()

    def _expire_restarts(self):
        now = time.time()
        for i, dl in list(self._awaiting.items()):
            if now > dl:
                print(f"VecRunEnv: relaunched env {i} never connected; giving up on it",
                      flush=True)
                self._give_up_restart(i)

    def _give_up_restart(self, i):
        self._awaiting.pop(i, None)
        try:
            self._sel.unregister(self._srvs[i])
        except (KeyError, ValueError):
            pass
        if self.procs[i].poll() is None:
            self.procs[i].kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def run(self, policy, on_fight=None, on_terminal=None, max_steps=None, deadline_s=None,
            on_restart=None):
        """Drives the envs. ``policy(kinds, obs, legal, env_idxs) -> list[int]``.

        ``on_fight(env_idx, FightResult)`` fires at the end of each combat and
        ``on_terminal(env_idx, RunResult)`` at the end of each run. Two callbacks because the
        two policies are credited from different things: the combat policy from the fight it
        just played, the run policy from how the run ends.

        ``on_restart(env_idx)`` fires just before a crashed or wedged env is relaunched (only
        with ``restarts`` > 0): the caller must discard that env's unfinished run.
        """
        if self.max_restarts and on_restart is None:
            raise ValueError("restarts > 0 needs run(on_restart=...) to drop the dead "
                             "process's unfinished run")
        pending: list[tuple[_Conn, dict]] = []
        t0 = time.time()
        last_activity = time.time()
        self._last_seen = last_seen = {c.idx: time.time() for c in self.conns}

        hard_deadline = (t0 + deadline_s) if deadline_s else None
        self.timed_out = False
        while any(c.alive for c in self.conns) or self._awaiting:
            # Hard wall-clock cap on the whole pass. Nothing inside a rollout should be able
            # to consume hours: whatever the cause (a wedged env, a machine under memory
            # pressure), the trainer takes what it has and moves on rather than disappearing.
            if hard_deadline and time.time() > hard_deadline:
                live_conns = [c for c in self.conns if c.alive]
                print(f"VecRunEnv: collection deadline ({deadline_s:.0f}s) hit; "
                      f"stopping with {len(live_conns)} env(s) still running", flush=True)
                self.timed_out = True
                for c in live_conns:
                    self._unregister(c)
                for i in list(self._awaiting):
                    self._give_up_restart(i)
                break
            deadline = None
            while True:
                live = sum(1 for c in self.conns if c.alive)
                if (live == 0 and not self._awaiting) or (pending and len(pending) >= live):
                    break
                remaining = self.batch_timeout if deadline is None else deadline - time.time()
                if pending and remaining <= 0:
                    break
                events = self._sel.select(timeout=max(0.0005, min(remaining, 0.05)))
                if self._awaiting:
                    self._expire_restarts()
                if events:
                    last_activity = time.time()
                # OFF by default, and measured rather than assumed: closing on process exit
                # was meant to skip the 90s stall timer for envs that had finished cleanly,
                # but it races with data still in flight and cost 2 runs in 32 even with a
                # drain (32/32 with it off). Socket EOF is the only signal that actually means
                # "everything has been delivered", so that is what we close on. The pathology
                # it was guarding against is bounded by the collection deadline instead.
                if not pending and self.close_on_exit:
                    for c in [c for c in self.conns if c.alive]:
                        if self.procs[c.idx].poll() is not None:
                            # DRAIN before closing. A process that has exited has already
                            # handed its last messages to the kernel, and those include the
                            # final run terminals; closing on the exit alone threw them away
                            # and silently cost ~25% of every iteration's runs.
                            for msg in self._drain(c):
                                self._dispatch(c, msg, on_fight, on_terminal)
                            self._unregister(c)
                # Drop individual wedged envs while the rest keep running.
                if not pending:
                    now = time.time()
                    for c in [c for c in self.conns if c.alive]:
                        if now - last_seen.get(c.idx, now) > self.ENV_STALL_TIMEOUT:
                            self._on_stall(c)
                            self._unregister(c)
                            self._maybe_restart(c, on_restart)
                if not events and time.time() - last_activity > self.STALL_TIMEOUT and not pending:
                    live_conns = [c for c in self.conns if c.alive]
                    print(f"VecRunEnv: no traffic from any env for {self.STALL_TIMEOUT:.0f}s; "
                          f"dropping {len(live_conns)} stalled env(s)", flush=True)
                    for c in live_conns:
                        self._on_stall(c)
                        self._unregister(c)
                        self._maybe_restart(c, on_restart)
                    break
                for key, _ in events:
                    if isinstance(key.data, tuple):          # a relaunched env connecting
                        self._accept_restarted(key.data[1])
                        continue
                    conn: _Conn = key.data
                    if not conn.alive:
                        continue
                    last_seen[conn.idx] = time.time()
                    for msg in conn.read_messages():
                        d = self._dispatch(conn, msg, on_fight, on_terminal)
                        if d is not None:
                            pending.append(d)
                    if not conn.alive:
                        self._unregister(conn)
                        if not conn.done:
                            self._on_exit(conn)
                            self._maybe_restart(conn, on_restart)
                if pending and deadline is None:
                    deadline = time.time() + self.batch_timeout
                if (not events and not pending and not any(c.alive for c in self.conns)
                        and not self._awaiting):
                    break

            # A process can send a decision and die before we answer it. Answering is pointless,
            # and recording it would add a step to the run on_restart just discarded.
            pending = [(c, m) for c, m in pending if c.alive]
            if not pending:
                if not any(c.alive for c in self.conns) and not self._awaiting:
                    break
                continue

            kinds = [m["kind"] for _, m in pending]
            for k in kinds:
                self.kind_counts[k] = self.kind_counts.get(k, 0) + 1
            obs = [m["obs"] for _, m in pending]
            legal = [m["legal"] for _, m in pending]
            idxs = [c.idx for c, _ in pending]
            actions = policy(kinds, obs, legal, idxs)
            # The policy callback can legitimately take minutes -- it may run counterfactual
            # fights before answering. That is US being slow, not the envs being wedged, so
            # the stall clocks are reset after it returns. Without this the expert's own
            # evaluation time was counted against the run envs and they were dropped as
            # stalled, producing iterations with no completed runs at all.
            now = time.time()
            last_activity = now
            for c in self.conns:
                if c.alive:
                    last_seen[c.idx] = now
            for (conn, _), a in zip(pending, actions):
                conn.send_action(a)
            self.steps += len(pending)
            self.batches += 1
            self.batch_sizes.append(len(pending))
            pending.clear()
            if max_steps is not None and self.steps >= max_steps:
                break

        self.wall = time.time() - t0
        return self.results

    def _dispatch(self, conn, msg, on_fight, on_terminal):
        """Handles one message; returns a (conn, msg) pair when it is a decision to answer."""
        t = msg.get("t")
        if t == "decision":
            return (conn, msg)
        if t == "fight_end":
            fr = FightResult(msg["won"], msg["outcome"], msg["room"], msg["encounter"],
                             msg["turns"], msg["hp_start"], msg["hp_end"], msg["max_hp"],
                             int(msg.get("act", -1)))
            self.fights.append(fr)
            if on_fight is not None:
                on_fight(conn.idx, fr)
        elif t == "terminal":
            rr = RunResult(msg["run"], msg["outcome"], msg["won"], msg["floors"], msg["act"],
                           msg["acts"], msg["hp"], msg["max_hp"], msg["gold"], msg["deck"],
                           msg["relics"], msg["fights"], msg["fight_wins"])
            self.results.append(rr)
            self._runs_by_env[conn.idx] = self._runs_by_env.get(conn.idx, 0) + 1
            if on_terminal is not None:
                on_terminal(conn.idx, rr)
        elif t == "hello":
            self.sizes = msg
            # The nets are built from the CHECKPOINT's vocab sizes, but the ids come from the
            # LIVE game. If the game's vocab is larger (a patch added cards), every new id is
            # silently clamped by _ix onto the last embedding row -- all of them sharing one
            # vector, with no error anywhere. Compare once, loudly.
            if self.expect_sizes and not self._sizes_checked:
                self._sizes_checked = True
                bad = [(k, msg.get(k), v) for k, v in self.expect_sizes.items()
                       if isinstance(msg.get(k), int) and msg[k] > v]
                if bad:
                    detail = ", ".join(f"{k}: game={g} > model={m}" for k, g, m in bad)
                    print(f"  WARNING: VOCAB MISMATCH -- {detail}. Ids beyond the model's "
                          f"table are clamped onto its last embedding row and become "
                          f"indistinguishable. Retrain or rebuild the vocab.", flush=True)
        elif t == "done":
            conn.done = True
            conn.alive = False
        return None

    def _drain(self, conn):
        """Reads everything left in the socket for an exited process."""
        out = []
        for _ in range(64):
            before = len(conn.buf)
            got = list(conn.read_messages())
            out.extend(got)
            if not got and len(conn.buf) == before:
                break
        return out

    def _on_stall(self, conn):
        """Records a wedged env and PRESERVES its probe log.

        The probe log is opened with append=False, so the next iteration's env with the same
        index overwrites it and the evidence for a stall is gone by the time anyone looks.
        Copying it aside on the spot is the difference between "one env stalled" and being
        able to say which room it stalled in.
        """
        self.stalled += 1
        self.stalled_envs.append(conn.idx)
        dst, tail = self._preserve_log(conn.idx, "stall")
        print(f"VecRunEnv: env {conn.idx} ({self.characters[conn.idx]}) stalled; "
              f"log -> {dst}\n    last line: {tail}", flush=True)

    def _on_exit(self, conn):
        """The socket closed before the env sent "done": the game exited or crashed
        mid-session. Records the exit code and preserves the probe log, since a crash that
        silently costs an env's remaining runs is otherwise invisible in the iteration line
        (it just reads runs=95)."""
        p = self.procs[conn.idx]
        try:
            code = p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            code = None
        self.crashed += 1
        self.crashed_envs.append((conn.idx, code))
        dst, tail = self._preserve_log(conn.idx, "exit")
        print(f"VecRunEnv: env {conn.idx} ({self.characters[conn.idx]}) closed before 'done' "
              f"(exit code {code}) after {self._runs_by_env.get(conn.idx, 0)} run(s); "
              f"log -> {dst}\n    last line: {tail}", flush=True)

    def _preserve_log(self, idx, kind):
        """Copies env ``idx``'s probe log aside (the next iteration overwrites it) and returns
        (destination, last line)."""
        src = os.path.join(f"{self._out_dir}{idx}", "probe.log")
        dst, tail = "(not preserved)", ""
        try:
            os.makedirs(self._stall_dir, exist_ok=True)
            dst = os.path.join(self._stall_dir, f"{kind}-{int(time.time())}-env{idx}.log")
            shutil.copyfile(src, dst)
            with open(src) as fh:
                lines = fh.readlines()
                tail = lines[-1].strip() if lines else ""
        except Exception as e:
            dst = f"(could not preserve log: {e})"
        return dst, tail

    def _unregister(self, conn):
        try:
            self._sel.unregister(conn.sock)
        except (KeyError, ValueError):
            pass
        conn.close()

    def close(self):
        for c in self.conns:
            c.close()
        try:
            self._sel.close()
        except Exception:
            pass
        try:
            for s in self._srvs:
                s.close()
        except OSError:
            pass
        # Hard teardown: a wedged game process ignores a polite close and would otherwise
        # linger holding a GPU-free but very real 300MB of RAM until the trainer exits.
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        deadline = time.time() + 10
        for p in self.procs:
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except Exception:
                p.kill()

    @property
    def mean_batch(self) -> float:
        return sum(self.batch_sizes) / len(self.batch_sizes) if self.batch_sizes else 0.0

    @property
    def win_rate(self) -> float:
        return (sum(r.won for r in self.results) / len(self.results)
                if self.results else 0.0)



_NOLOCK = __import__("contextlib").nullcontext()


class LeafValuer:
    """Values finished run-search rollouts (RunSearcher.leaf_value: with a value model, one network
    pass and its GPU sync per rollout) on a thread with its own CUDA stream. On the server loop
    those passes held ~25% of its time (py-spy, 2026-10-29), and every message waited behind them.
    The loop submits a rollout's report and keeps reading; the values come back through ready()
    (a byte on a socketpair wakes the loop's select)."""

    def __init__(self, rs, sel):
        import queue as _queue
        self.rs = rs
        self.q = _queue.Queue()
        self.done = collections.deque()
        self.lock = threading.Lock()
        self.idle = threading.Condition(self.lock)
        self.pending = 0
        self.error = None
        self.r, self.w = socket.socketpair()
        self.r.setblocking(False)
        sel.register(self.r, selectors.EVENT_READ, "leafwake")
        self.thread = threading.Thread(target=self._loop, daemon=True, name="leafvaluer")
        self.thread.start()

    def submit(self, rid, report, alt: bool):
        if self.error is not None:
            raise RuntimeError("the leaf valuer failed") from self.error
        with self.lock:
            self.pending += 1
        self.q.put((rid, report, alt))

    def ready(self) -> list:
        """Valued rollouts: (rid, report, values, alt values or None)."""
        if self.error is not None:
            raise RuntimeError("the leaf valuer failed") from self.error
        try:
            while self.r.recv(4096):
                pass
        except (BlockingIOError, InterruptedError):
            pass
        out = []
        while self.done:
            out.append(self.done.popleft())
        return out

    def drain(self):
        """Blocks until every submitted rollout is valued, then drops the values: rollout ids
        restart with each RunPool.run, so nothing may carry over into the next."""
        with self.idle:
            while self.pending and self.error is None:
                self.idle.wait(0.5)
        self.ready()

    def _loop(self):
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_stream(torch.cuda.Stream())     # this thread's own stream
        while True:
            item = self.q.get()
            if item is None:
                return
            rid, rep, alt = item
            try:
                lv = self.rs.leaf_value(rep)
                lv_alt = self.rs.leaf_value(rep, **self.rs.alt_leaf) if alt else None
            except BaseException as e:            # surfaced on the server loop (submit / ready)
                self.error = e
                lv = lv_alt = None
            self.done.append((rid, rep, lv, lv_alt))
            with self.idle:
                self.pending -= 1
                self.idle.notify_all()
            try:
                self.w.send(b"x")
            except OSError:
                pass


class RollWorkers:
    """Answers run-search rollout decisions on worker threads, one per action function in
    ``acts`` (each with its own GraphRunner and CUDA stream), so the server loop never waits on
    a rollout pass: it hands a step's rollout decisions over and goes back to reading games.
    A worker takes everything queued when it wakes (one pass for all of it). Two passes in
    flight on two streams overlap on the GPU (1.6x passes/s measured, three or more collapse).

    A rollout game blocks until its answer arrives, so nothing else talks to its connection
    meanwhile; a connection the server drops in the meantime only makes the send fail
    (``_Conn.send_action`` marks it dead)."""

    def __init__(self, acts, stats):
        import queue as _queue
        self._queue_mod = _queue
        self.q = _queue.Queue()
        self.stats = stats
        self.lock = threading.Lock()
        self.error = None
        self.busy = 0
        self.idle = threading.Condition(self.lock)
        # ALPHASLAYER_ROLL_RECORD=path[:rate]: append a sample of the rollout decisions answered
        # here ("kind\tn_legal\tprobe encoding" per line; a rollout-policy distillation set)
        rec = os.environ.get("ALPHASLAYER_ROLL_RECORD")
        self.rec_rate = float(rec.split(":")[1]) if rec and ":" in rec else 1.0
        self.rec = open(rec.split(":")[0], "a") if rec else None
        self.rec_rng = random.Random(0)
        self.recorded = 0
        self.lat = bool(os.environ.get("ALPHASLAYER_POOL_DIAG"))    # per-decision latency (diagnostics)
        self.threads = [threading.Thread(target=self._loop, args=(a,), daemon=True, name=f"rollout{k}")
                        for k, a in enumerate(acts)]
        for t in self.threads:
            t.start()

    def submit(self, items):
        if self.error is not None:
            raise RuntimeError("a rollout worker failed") from self.error
        with self.lock:
            self.busy += 1
        self.q.put(items)

    def drain(self):
        """Blocks until every submitted decision has been answered."""
        with self.idle:
            while self.busy and self.error is None:
                self.idle.wait(0.5)
        if self.error is not None:
            raise RuntimeError("a rollout worker failed") from self.error

    def close(self):
        for _ in self.threads:
            self.q.put(None)
        if self.rec is not None:
            with self.lock:
                self.rec.close()
                self.rec = None

    def _loop(self, act):
        import torch
        if torch.cuda.is_available():
            if getattr(act, "device", None) is not None:
                torch.cuda.set_device(act.device)          # its net's GPU (train_unified --infer-device)
            torch.cuda.set_stream(torch.cuda.Stream())     # this thread's own stream
        while True:
            items = self.q.get()
            if items is None:
                return
            t_pick = time.perf_counter()
            batches = 1
            while True:                                    # and whatever else is waiting
                try:
                    more = self.q.get_nowait()
                except self._queue_mod.Empty:
                    break
                if more is None:
                    self.q.put(None)
                    break
                items = items + more
                batches += 1
            if self.rec is not None:
                lines = [f"{m['kind']}\t{len(m['legal'])}\t{m['obs']['__enc__'].b64}\n" for _, m in items
                         if isinstance(m.get("obs"), dict) and hasattr(m["obs"].get("__enc__"), "b64")
                         and self.rec_rng.random() < self.rec_rate]
                if lines:
                    with self.lock:
                        if self.rec is not None:
                            self.rec.writelines(lines)
                            self.recorded += len(lines)
            try:
                t = time.time()
                # act: one rollout policy, or a list indexed by the arm's "policy" (the
                # rollout-policy comparison)
                groups = {}
                for it in items:
                    groups.setdefault(it[1].get("_pol", 0) if isinstance(act, (list, tuple)) else 0, []).append(it)
                for pol, its in groups.items():
                    f = act[pol] if isinstance(act, (list, tuple)) else act
                    acts_r = f([m["kind"] for _, m in its], [m["obs"] for _, m in its],
                               [m["legal"] for _, m in its])
                    for (c, _), a_ in zip(its, acts_r):
                        c.send_action(int(a_))
                dt = time.time() - t
                if self.lat:                                # read -> picked up, read -> answered
                    tp = time.perf_counter()
                    lq = sum(t_pick - m["_tr"] for _, m in items if "_tr" in m)
                    lt = sum(tp - m["_tr"] for _, m in items if "_tr" in m)
                    with self.lock:
                        self.stats["lat_queue_s"] += lq
                        self.stats["lat_total_s"] += lt
                        self.stats["lat_n"] += sum(1 for _, m in items if "_tr" in m)
                        self.stats["lat_batches"] += 1
            except BaseException as e:                     # surfaced by the server loop
                with self.lock:
                    self.error = e
                    self.busy -= batches
                    self.idle.notify_all()
                return
            with self.lock:
                self.stats["rollout_policy_s"] += dt
                self.stats["rollout_policy_calls"] += 1
                self.busy -= batches
                self.idle.notify_all()


class RunPool:
    """PERSISTENT game processes fed from a run queue (probe ``--probe-run-queue``).

    VecRunEnv launches every process per iteration and gives each a fixed share of runs, so
    each iteration pays a boot per process (~4-5 s, plus the ~2% first-run engine crash) and
    waits for the slowest process to finish its share. Here the processes live across
    iterations and ask for runs one at a time (``next_run``), so fast ones pick up the next
    run and the pool can be any size, e.g. more slots than the 24 x 4 split allowed.

    ``run(jobs, ...)`` plays exactly ``jobs``, each ``{"run", "seed", "character"}``. Every job
    completes once: a slot that crashes or wedges mid-run has its partial run dropped
    (``on_restart(slot)``), its job goes back to the FRONT of the queue (the same seed is
    replayed from the start, so paired comparisons hold), and the slot is relaunched. Between
    iterations, finished slots wait on an unanswered ``next_run``. A process is recycled after
    ``recycle_runs`` runs, so slow leaks inside the game cannot build up.

    Callbacks get the SLOT index as the env index: a slot plays one run at a time, so per-env
    open-run state in the caller stays correct.
    """

    ENV_STALL_TIMEOUT = 40.0
    # A rollout (normally ~2 s) still going after this long is looping, not wedged: it keeps
    # talking, so ENV_STALL_TIMEOUT never fires, and the live run parked on it waits for the
    # collect deadline (M13 it48: 43 min). Stopped as a stall.
    ROLL_MAX_S = float(os.environ.get("ALPHASLAYER_ROLL_MAX_S", "300"))
    # The read loop below runs until a quiet select or a full live batch. With every live run
    # parked on a search and a rollout still talking (its decisions go to the RollWorkers, never
    # to pending), neither comes, so the deadline and stall checks after it never ran (v10 it8,
    # 2026-10-26: a looping rollout held collection 4.1 h). Leave it after this long.
    READ_MAX_S = float(os.environ.get("ALPHASLAYER_READ_MAX_S", "1.0"))
    # Crash evidence on disk (ALPHASLAYER_CRASH_DIR): each game writes a .NET perf map (JIT
    # address -> method), kept for crashed games only, and the first ALPHASLAYER_STALL_DUMPS
    # wedged games are dotnet-dumped (threads, stacks, async chains) before the kill.
    CRASH_DIR = os.environ.get("ALPHASLAYER_CRASH_DIR") or None
    STALL_DUMPS = int(os.environ.get("ALPHASLAYER_STALL_DUMPS", "3"))
    DOTNET_DUMP = os.path.expanduser("~/.dotnet/tools/dotnet-dump")

    def __init__(self, n_envs=32, game_dir=DEFAULT_GAME, fixed_fps=5000, ascension=0,
                 turn_cap=50, floor_cap=200, act_cap=0, quiet=True, batch_timeout=0.004,
                 out_dir="/tmp/alphaslayer_pool_", stall_dir="/tmp/alphaslayer_stalls",
                 recycle_runs=50, connect_timeout=120.0, max_job_retries=3, expect_sizes=None,
                 nice=5, cpus=None, extra_args=(), engine=None):
        self.n = n_envs
        self.engine = engine or DEFAULT_ENGINE
        if self.engine not in ("sim", "game"):
            raise ValueError(f"RunPool: unknown engine {self.engine!r}")
        if self.engine == "sim":
            other = [x for x in extra_args if not sim_takes(x)]
            if other:
                raise ValueError(f"RunPool: the sim engine does not support {other} (recorder and game-only "
                                 "flags need engine='game')")
            if not os.path.exists(SIM_SERVE):
                raise FileNotFoundError(f"SimServe not built: {SIM_SERVE} (cd sim/simserve && dotnet build -c Release)")
        # collect live runs' room-entry saves (self.saves, per run()): at most keep_saves of them
        # (a uniform reservoir sample; each is a whole run save, ~0.1-0.3 MB) from act index >=
        # keep_saves_min_act. 0 = off. Uncapped, search-everything kept thousands (OOM, 10-21).
        self.keep_saves = 0
        self.keep_saves_min_act = 0
        # live runs' boss-fight entries (SimServe --probe-boss-saves: ctx with "boss_entry"), all of
        # them, per run(): grouped boss-entry restarts resume from these (train_unified --boss-restarts)
        self.keep_boss_saves = False
        # live runs' fight entries (SimServe --probe-fight-saves: ctx with "fight_entry"), held until that fight ends and
        # kept only if it was hard: lost, or cost >= keep_fight_saves_min_hp of max HP (train_unified --hard-restarts)
        self.keep_fight_saves = False
        self.keep_fight_saves_min_hp = 0.25
        self._last_fe = {}          # slot -> (run, encounter, won) of its last fight_end
        self.dup_fights = 0
        self.extra_args = list(extra_args)      # more probe flags, e.g. --probe-fight-restore
        # CPUs the games may run on (None = any). Keeping them off the trainer's cores keeps
        # its single policy thread from being descheduled by game threads.
        self.cpus = cpus
        # Games run at lower CPU priority than the trainer: collection is bound by the
        # trainer's single policy thread (75% of wall time), and every game is waiting on it.
        self.nice = nice
        self.batch_timeout = batch_timeout
        self.recycle_runs = recycle_runs
        self.connect_timeout = connect_timeout
        self.max_job_retries = max_job_retries
        self.expect_sizes = expect_sizes or {}
        self._sizes_checked = False
        self.sizes = {}
        self._cfg = dict(game_dir=game_dir, fixed_fps=fixed_fps, ascension=ascension,
                         turn_cap=turn_cap, floor_cap=floor_cap, act_cap=act_cap, quiet=quiet)
        self._out_dir, self._stall_dir = out_dir, stall_dir
        self._srvs = listen_per_env(n_envs)
        self._sel = selectors.DefaultSelector()
        self.procs: list = [None] * n_envs
        self.conns: list = [None] * n_envs
        self.slot_runs = [0] * n_envs          # runs finished by the slot's CURRENT process
        self.waiting = [False] * n_envs        # sent next_run, no job yet
        self._awaiting: dict[int, float] = {}  # slot -> connect deadline of a fresh process
        self._last_seen = [time.time()] * n_envs
        self._job_t0 = [0.0] * n_envs          # when the slot's job in flight was handed out
        self._dumps_left = self.STALL_DUMPS
        self.launches = 0
        self.total = {"crashed": 0, "stalled": 0, "recycled": 0, "relaunched": 0}
        if self.CRASH_DIR:
            os.makedirs(self.CRASH_DIR, exist_ok=True)
        for i in range(n_envs):
            self._launch(i)

    # ---- process lifecycle ----------------------------------------------------------------

    def _launch(self, i):
        c = self._cfg
        if self.engine == "sim":
            args = ["dotnet", SIM_SERVE, f"--probe-port={self._srvs[i].getsockname()[1]}", "--probe-run-queue",
                    f"--probe-ascension={c['ascension']}", f"--probe-turn-cap={c['turn_cap']}",
                    f"--probe-floor-cap={c['floor_cap']}"]
            if c["act_cap"]:
                args.append(f"--probe-act-cap={c['act_cap']}")
            args += self.extra_args
            env = dict(os.environ, DOTNET_ROLL_FORWARD="Major", DOTNET_TieredPGO="1")
            def pre_sim(n=self.nice, cpus=self.cpus):
                game_preexec()
                if n:
                    os.nice(n)
                if cpus:
                    os.sched_setaffinity(0, cpus)
            self.procs[i] = subprocess.Popen(
                args, env=env, preexec_fn=pre_sim,
                stdout=subprocess.DEVNULL if c["quiet"] else None,
                stderr=subprocess.DEVNULL if c["quiet"] else None)
            self.launches += 1
            self.slot_runs[i] = 0
            self.waiting[i] = False
            self._awaiting[i] = time.time() + self.connect_timeout
            self._sel.register(self._srvs[i], selectors.EVENT_READ, ("listen", i))
            return
        args = [os.path.join(c["game_dir"], "SlayTheSpire2"), "--headless",
                "--fixed-fps", str(c["fixed_fps"]),
                "--probe=runserve", f"--probe-out={self._out_dir}{i}", "--probe-quit",
                f"--probe-port={self._srvs[i].getsockname()[1]}", "--probe-run-queue",
                f"--probe-ascension={c['ascension']}", f"--probe-turn-cap={c['turn_cap']}",
                f"--probe-floor-cap={c['floor_cap']}"]
        if c["act_cap"]:
            args.append(f"--probe-act-cap={c['act_cap']}")
        args += self.extra_args
        env = dict(os.environ, SteamAppId="2868840", SteamGameId="2868840")
        if self.CRASH_DIR:
            env["DOTNET_PerfMapEnabled"] = "3"      # /tmp/perf-<pid>.map only (no jitdump)
        def pre(n=self.nice, cpus=self.cpus):
            game_preexec()
            if n:
                os.nice(n)
            if cpus:
                os.sched_setaffinity(0, cpus)
        self.procs[i] = subprocess.Popen(
            args, cwd=c["game_dir"], env=env, preexec_fn=pre,
            stdout=subprocess.DEVNULL if c["quiet"] else None,
            stderr=subprocess.DEVNULL if c["quiet"] else None)
        self.launches += 1
        self.slot_runs[i] = 0
        self.waiting[i] = False
        self._awaiting[i] = time.time() + self.connect_timeout
        self._sel.register(self._srvs[i], selectors.EVENT_READ, ("listen", i))

    def _accept(self, i):
        try:
            sock, _ = self._srvs[i].accept()
        except BlockingIOError:
            return
        try:
            self._sel.unregister(self._srvs[i])
        except (KeyError, ValueError):
            pass
        self._awaiting.pop(i, None)
        c = _Conn(sock, i)
        self.conns[i] = c
        self._sel.register(c.sock, selectors.EVENT_READ, c)
        self._last_seen[i] = time.time()

    def _drop_conn(self, i):
        c = self.conns[i]
        if c is not None:
            try:
                self._sel.unregister(c.sock)
            except (KeyError, ValueError):
                pass
            c.close()
        self.conns[i] = None

    def _kill(self, i):
        p = self.procs[i]
        if p is not None and p.poll() is None:
            p.kill()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if p is not None and self.CRASH_DIR:
            try:                                     # in /tmp (RAM): ~10 MB per process
                os.remove(f"/tmp/perf-{p.pid}.map")
            except OSError:
                pass

    def _save_map(self, i, stem):
        """A failed game's perf map to CRASH_DIR (resolves the kernel's segfault ip)."""
        p = self.procs[i]
        if p is None or not self.CRASH_DIR:
            return
        try:
            shutil.copyfile(f"/tmp/perf-{p.pid}.map", os.path.join(self.CRASH_DIR, f"{stem}-pid{p.pid}.map"))
        except OSError:
            pass

    def _dump_stall(self, i, stem):
        """dotnet-dump a wedged game before the kill (blocks the pool for the collect, ~10-30 s;
        the analysis runs detached and deletes the dump)."""
        p = self.procs[i]
        if (p is None or p.poll() is not None or not self.CRASH_DIR or self._dumps_left <= 0
                or not os.path.exists(self.DOTNET_DUMP)):
            return
        self._dumps_left -= 1
        import shlex
        dmp = os.path.join(self.CRASH_DIR, f"{stem}.dmp")
        txt = os.path.join(self.CRASH_DIR, f"{stem}.txt")
        t0 = time.time()
        try:
            r = subprocess.run([self.DOTNET_DUMP, "collect", "-p", str(p.pid), "--type", "Heap", "-o", dmp],
                               capture_output=True, text=True, timeout=180)
            msg = f"rc {r.returncode}"
        except subprocess.TimeoutExpired:
            msg = "timed out"
        print(f"RunPool: slot {i} dotnet-dump {msg} in {time.time() - t0:.0f}s -> {txt}", flush=True)
        if os.path.exists(dmp):
            q = shlex.quote
            cmd = (f"nice -n 10 {q(self.DOTNET_DUMP)} analyze {q(dmp)} -c clrthreads -c {q('clrstack -all')} "
                   f"-c dumpasync -c exit > {q(txt)} 2>&1; rm -f {q(dmp)}")
            subprocess.Popen(["sh", "-c", cmd], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _send(self, i, obj):
        c = self.conns[i]
        try:
            c.sock.sendall(json.dumps(obj).encode() + b"\n")
        except OSError:
            c.alive = False

    # ---- one batch of jobs ------------------------------------------------------------------

    def run(self, jobs, policy, on_fight=None, on_terminal=None, on_restart=None, deadline_s=None,
            evaluate=None, search=None, run_search=None, fight_rolls_to_workers=False):
        """Plays every job once; returns the RunResults (in completion order). Results carry
        only the job's ``run`` id, so the ids must be unique to map a result back to its job.

        Search (probe --probe-search): a game sends {"t":"eval","leaves":[...]} with every
        simulated choice's resulting position and waits for {"v":[...]}; ``evaluate(leaves)``
        returns one value per leaf (all games' leaves in one call). The decision that follows
        carries ``q`` (one value per legal choice); a policy with ``takes_q = True`` gets them as
        ``qs=`` (None where a decision was not searched).

        Turn search (--probe-search-mode=turn) also asks {"t":"prior"} (answered with the
        policy's probabilities, ``search.prior(obs, legal)``) and {"t":"roll"} (a rollout
        choice, ``search.roll(obs, legal)``; not part of any trajectory). ``search`` may also
        carry ``evaluate``.

        Run search (probe --probe-run-search): a live decision may carry "ctx" (its room-entry
        save + the decisions since). ``run_search`` (alphaslayer.unified.runsearch.RunSearcher)
        names the options to value; each is played out in ``worlds`` sampled worlds by ROLLOUT
        jobs on other slots (they jump the queue; at most ``max_live`` slots play live runs,
        so rollouts always find a game). The live decision waits (parked) until its rollouts
        report, then reaches the policy with ``q``. Rollout decisions are answered by
        ``run_search.policy`` and never reach ``policy``; their fights and terminals never
        reach the callbacks or the results."""
        if search is not None and evaluate is None:
            evaluate = getattr(search, "evaluate", None)
        rs = run_search
        rq: collections.deque = collections.deque()      # rollout jobs, served first
        tasks: dict[int, dict] = {}                      # task id -> parked decision + results
        roll_of: dict[int, tuple] = {}                   # rollout run id -> (task id, arm, option, world, plays)
        parked: dict[int, int] = {}                      # slot -> task id
        max_live = rs.max_live if rs is not None else self.n
        self.rs_stats = collections.Counter()
        # ALPHASLAYER_POOL_DIAG=path: one JSON line per run() call: slot occupancy each second,
        # each search's park time, the probe's per-run timing, the server's counters (where
        # collection time goes)
        diag_path = os.environ.get("ALPHASLAYER_POOL_DIAG")
        diag = {"occ": [], "search": []} if diag_path else None
        diag_t = 0.0
        workers = None
        if rs is not None and getattr(rs, "policy_workers", None) and not rs.verify:
            if getattr(self, "_rw", None) is None or self._rw.acts_id != id(rs.policy_workers):
                if getattr(self, "_rw", None) is not None:
                    self._rw.close()
                self._rw = RollWorkers(rs.policy_workers, self.rs_stats)
                self._rw.acts_id = id(rs.policy_workers)
            workers = self._rw
            workers.stats = self.rs_stats
            import torch
            if torch.cuda.is_available():
                # the workers' streams must see the weights the last update wrote on the main stream
                torch.cuda.synchronize()
            if getattr(rs, "sync_workers", None) is not None:
                rs.sync_workers()                # their own copy on another GPU: refresh it
        # finished rollouts valued off the server loop (LeafValuer) when the leaf is a model pass
        valuer = None
        if (rs is not None and not rs.verify and getattr(rs, "value_net", None) is not None
                and os.environ.get("ALPHASLAYER_LEAF_THREAD") != "0"):
            if getattr(self, "_lv", None) is None or self._lv.rs is not rs:
                self._lv = LeafValuer(rs, self._sel)
            valuer = self._lv
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()          # its stream must see the value model's last refit
        # fight_rolls_to_workers: the fight search's rollout choices ("roll", greedy) go to the RollWorkers
        # too, so the server loop's passes do not hold them (only when the workers play the live network)
        roll_w = fight_rolls_to_workers and workers is not None
        rs_rng = random.Random(sum(j["run"] for j in jobs))     # which decisions are searched
        ids = [j["run"] for j in jobs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"RunPool.run: {len(ids) - len(set(ids))} duplicate run id(s)")
        queue = collections.deque(jobs)
        inflight: dict[int, dict] = {}
        retries = collections.Counter()
        self.results: list[RunResult] = []
        self.fights: list[FightResult] = []
        self.lost: list[dict] = []
        self.timings: list[dict] = []          # live runs' probe "timing" (wall/wait/cpu/frames)
        # live runs' room-entry saves (the run-search ctx on their decisions), one per room:
        # real-run states a later restart job can resume from (train_unified --restarts)
        self.saves: list[dict] = []
        self.boss_saves: list[dict] = []
        self.fight_saves: list[dict] = []
        pending_fs: dict = {}            # slot -> its live run's current fight entry (until fight_end)
        save_keys = set()
        save_seen = 0
        save_rng = random.Random(0)
        self.roll_timings: list[dict] = []     # the same for run-search rollouts
        it_stats = {"crashed": 0, "stalled": 0, "recycled": 0, "relaunched": 0}
        self.policy_s = 0.0
        self.leaf_evals = 0
        self.search_msgs = 0
        self.restart_searched = 0      # live decisions with fight-search q in restart runs (--boss-restart-search)
        self.batches = 0
        self.steps = 0
        # where the server loop's time goes (seconds, message counts, answered batches)
        self.prof = prof = collections.Counter()
        t0 = time.time()
        target = len(jobs)
        hard = (t0 + deadline_s) if deadline_s else None

        def is_roll(job):
            return job is not None and "rollout" in job

        def give(i):
            if not (self.conns[i] is not None and self.conns[i].alive):
                return
            if rq:
                job = rq.popleft()
                inflight[i] = job
                self.waiting[i] = False
                self._last_seen[i] = self._job_t0[i] = time.time()
                self._send(i, {"run": job["run"], "seed": job["seed"], "character": job["character"],
                               "search": False, "rollout": job["rollout"]})
                return
            n_live = sum(1 for j in inflight.values() if not is_roll(j))
            if queue and n_live < max_live:
                job = queue.popleft()
                inflight[i] = job
                self.waiting[i] = False
                self._last_seen[i] = time.time()
                self._send(i, {"run": job["run"], "seed": job["seed"],
                               "character": job["character"],
                               **({"search": bool(job["search"])} if "search" in job else {}),
                               # fight search only (SimServe JobFightSearch): --boss-restart-search
                               **({"fight_search": bool(job["fight_search"])} if "fight_search" in job else {}),
                               # Act 1/2/3 boss search across 100% of runs (Stage D/E/I --search-boss-all + per-char taper)
                               **({"boss_search": bool(job["boss_search"])} if "boss_search" in job else {}),
                               **({"boss_min_act": int(job["boss_min_act"])} if "boss_min_act" in job else {}),
                               # a restart: resumed from a real run's room-entry save (probe)
                               **({"restart": job["restart"]} if job.get("restart") else {})})

        def fail(i, kind):
            """A slot's process died or wedged: drop its partial run, requeue, relaunch."""
            it_stats[kind] += 1
            self.total[kind] += 1
            stem = f"pool-{'stall' if kind == 'stalled' else 'exit'}-{int(time.time())}-slot{i}"
            self._save_map(i, stem)
            if kind == "stalled":
                self._dump_stall(i, stem)
                self._kill(i)
            dst, tail = self._preserve_log(i, stem)
            job = inflight.pop(i, None)
            what = f"run {job['run']} ({job['character']})" if job else "no run in flight"
            code = self.procs[i].poll() if self.procs[i] is not None else None
            print(f"RunPool: slot {i} {kind} (exit {code}), {what}; log -> {dst}\n"
                  f"    last line: {tail}", flush=True)
            if is_roll(job):
                finish_rollout(job["run"], None)
                job = None
            if i in parked:                          # the parked live run died with its slot
                tasks.pop(parked.pop(i), None)
            if job is not None:
                if on_restart is not None:
                    on_restart(i)
                retries[job["run"], job["seed"]] += 1
                if retries[job["run"], job["seed"]] <= self.max_job_retries:
                    queue.appendleft(job)
                else:
                    self.lost.append(job)
                    print(f"RunPool: giving up on run {job['run']} seed {job['seed']} after "
                          f"{self.max_job_retries} retries", flush=True)
            self._drop_conn(i)
            self._kill(i)
            it_stats["relaunched"] += 1
            self.total["relaunched"] += 1
            self._launch(i)

        pending: list[tuple[_Conn, dict]] = []
        ids_ = itertools.count(1)

        def start_task(conn, m, plan=None):
            """Parks a live decision and queues the rollouts that value its options."""
            tid = next(ids_)
            live_job = inflight[conn.idx]
            if plan is None:
                plan = ({"cands": [None], "worlds": 1, "boss_plays": 1, "teleport": False, "acts": 1,
                         "unit": "play"} if rs.verify else rs.plan(m))
            arms = plan.get("arms", [plan])
            tasks[tid] = {"conn": conn, "msg": m, "arms": arms, "left": 0, "rounds": [0] * len(arms),
                          "settled": [False] * len(arms), "ctx": m.pop("ctx"), "job": live_job,
                          "vals": collections.defaultdict(list), "t0": time.time(),
                          "prior": plan.get("prior")}
            for a_ in range(len(arms)):
                queue_round(tid, a_)
            parked[conn.idx] = tid
            self.rs_stats["searched"] += 1

        def queue_round(tid, arm):
            """One round of an arm's rollouts: every option in the same fresh worlds."""
            task = tasks[tid]
            plan, ctx, live_job, m = task["arms"][arm], task["ctx"], task["job"], task["msg"]
            r = task["rounds"][arm]
            for w in range(plan["worlds"]):      # every option sees the same worlds
                wi = r * plan["worlds"] + w
                world = (rs.cell_world(task, wi) if hasattr(rs, "cell_world")     # crn_eval: per cell
                         else (tid * 7919 + wi * 104729) & 0x7FFFFFFF)
                for c in plan["cands"]:
                    rid = 2_000_000_000 - next(ids_)
                    rq.append({"run": rid, "seed": live_job["seed"], "character": live_job["character"],
                               "rollout": {"restore": ctx["save"],
                                           "forced": (list(ctx["log"])[:-1] if getattr(rs, "drop_last", False)
                                                      else list(ctx["log"])) + ([] if c is None else [int(c)]),
                                           "world": world, "boss_plays": plan["boss_plays"],
                                           "teleport": plan["teleport"], "acts": plan.get("acts", 1),
                                           "reseed": bool(plan.get("reseed", False)),
                                           "record_path": bool(plan.get("record_path", False)),
                                           "floors": int(plan.get("floors", 0)),
                                           # planted-improvement benchmark (RunSearcher.plants)
                                           **({"plant": plan["plant"]} if plan.get("plant") else {}),
                                           "expect_kind": m["kind"], "expect_n": len(m["legal"]),
                                           "verify": bool(rs.verify),
                                           # a restart's first room: re-roll as the live run did
                                           **({"rewrite": int(ctx["rewrite"])} if ctx.get("rewrite") is not None
                                              and not os.environ.get("ALPHASLAYER_TEST_NO_REWRITE") else {})}})
                    roll_of[rid] = (tid, arm, c, wi, plan["boss_plays"])
                    task["left"] += 1
            if r > 0:
                self.rs_stats["extra_rounds"] += 1
            for j in range(self.n):
                if self.waiting[j]:
                    give(j)

        def plan_of_arm(task, arm):
            return task["arms"][arm] if arm is not None and arm < len(task["arms"]) else {}

        def finish_rollout(rid, report, lv=None, lv_alt=None):
            tid, arm, c, _w, plays = roll_of.pop(rid, (None,) * 5)
            task = tasks.get(tid)
            if task is None:
                return
            task["left"] -= 1
            if report is None or report.get("replay_error"):
                self.rs_stats["rollouts_failed"] += 1
            elif not rs.verify:
                report.setdefault("boss_plays_asked", plays)
                if lv is None:
                    lv = rs.leaf_value(report)
                task["vals"][(arm, c)].append((_w, lv))
                if getattr(rs, "path_out", None) is not None and report.get("path"):
                    rs.write_path(report, lv, task["job"]["seed"], tid, c, _w)
                if getattr(rs, "vfit", None) is not None and report.get("path"):
                    rs.vfit.add_rollout(report, lv)          # V's online refit (valuefit.py)
                if getattr(rs, "alt_leaf", None) and rs.dump:
                    # the same rollout valued with other leaf settings (dumped: a paired test)
                    task.setdefault("vals0", collections.defaultdict(list))[(arm, c)].append(
                        (_w, lv_alt if lv_alt is not None else rs.leaf_value(report, **rs.alt_leaf)))
                if getattr(rs, "compare_floors", False) and rs.dump:
                    # ground-truth progress of the same rollout (bosses beaten + the horizon boss's
                    # damage share): the verdict test (logs/verdict_an.py), dumped only
                    task.setdefault("prog", collections.defaultdict(list))[(arm, c)].append(
                        (_w, [rs.progress(report)]))
                if report.get("planted") is not None and plan_of_arm(task, arm).get("plant"):
                    task.setdefault("planted", []).append((arm, _w, report.get("planted")))   # delivery check
                task.setdefault("reports", []).append(report)
                task.setdefault("ends", []).append((arm, c, report.get("outcome"), report.get("floors"),
                                                    report.get("end_act"), report.get("bosses_passed"),
                                                    report.get("boss_won")))
                self.rs_stats["rollouts"] += 1
            if task["left"] <= 0 and not rs.verify:
                again = False
                for a_, plan in enumerate(task["arms"]):
                    if task["settled"][a_]:
                        continue
                    task["rounds"][a_] += 1
                    if rs.more({c_: task["vals"].get((a_, c_), []) for c_ in plan["cands"]},
                               plan, task["rounds"][a_]):
                        queue_round(tid, a_)
                        again = True
                    else:
                        task["settled"][a_] = True
                if again:
                    return
            if task["left"] <= 0:
                tasks.pop(tid)
                conn, m = task["conn"], task["msg"]
                parked.pop(conn.idx, None)
                if not rs.verify and task["vals"]:
                    q = [-1e9] * len(m["legal"])
                    unit = task["arms"][0]["unit"]
                    for (a_, c_), vs in task["vals"].items():
                        if a_ == 0 and vs:
                            q[c_] = rs.combine(vs, unit)   # a float that keeps its playouts
                    m["q"] = q
                    rs.record(m, task)
                self.rs_stats["search_s"] += time.time() - task["t0"]
                if diag is not None:
                    diag["search"].append((round(time.time() - task["t0"], 3), m["kind"], sum(task["rounds"])))
                if conn.alive and self.conns[conn.idx] is conn:
                    pending.append((conn, m))

        for i in range(self.n):
            if self.waiting[i]:
                give(i)

        live_deadline = None
        while len(self.results) + len(self.lost) < target:
            if hard and time.time() > hard:
                print(f"RunPool: deadline ({deadline_s:.0f}s) hit with {len(inflight)} run(s) "
                      f"in flight; relaunching those slots", flush=True)
                for i in list(inflight):
                    if not is_roll(inflight[i]):
                        self.lost.append(inflight[i])
                    fail(i, "stalled")
                self.timed_out = True
                break
            t_read = time.time()
            while True:
                # the slots this batch waits on: rollout slots' decisions go to the RollWorkers
                # (never pending), so counting them kept every live step in the full window
                live = sum(1 for i in inflight if self.conns[i] is not None and i not in parked
                           and not (workers is not None and is_roll(inflight[i])))
                has_search = any(m.get("t") in ("eval", "prior", "roll") for _, m in pending)
                if has_search:
                    break
                if pending and len(pending) >= live:
                    break
                remaining = self.batch_timeout if live_deadline is None else live_deadline - time.time()
                if pending and live_deadline is not None and remaining <= 0:
                    break
                ts = time.perf_counter()
                events = self._sel.select(timeout=max(0.0, remaining) if pending else 1.0)
                prof["select_s"] += time.perf_counter() - ts
                ts = time.perf_counter()
                roll_now = []
                for key, _ in events:
                    if key.data == "leafwake":
                        continue                      # valued rollouts: handled after this pass
                    if isinstance(key.data, tuple):
                        self._accept(key.data[1])
                        continue
                    conn: _Conn = key.data
                    i = conn.idx
                    if self.conns[i] is not conn:
                        continue
                    self._last_seen[i] = time.time()
                    for msg in conn.read_messages():
                        t = msg.get("t")
                        if t in ("decision", "eval", "prior", "prior_batch", "roll"):
                            if "enc" in msg:          # the probe encoded it (--probe-encode)
                                # decoded only if read (a rollout batch reads the bytes directly);
                                # .b64 is the wire form the RollWorkers' recorder keeps
                                from alphaslayer.unified.features import LazyEnc
                                if msg.get("obs") is None:
                                    msg["obs"] = {}
                                msg["obs"]["__enc__"] = LazyEnc(msg.pop("enc"))
                            if t == "eval":            # SimServe encodes fight-search leaves too
                                for lf_ in msg.get("leaves") or ():
                                    if "enc" in lf_:
                                        from alphaslayer.unified.features import LazyEnc
                                        if lf_.get("obs") is None:
                                            lf_["obs"] = {}
                                        lf_["obs"]["__enc__"] = LazyEnc(lf_.pop("enc"))
                            elif t == "prior_batch":   # Stage U beam search batched priors
                                for it_ in msg.get("items") or ():
                                    if "enc" in it_:
                                        from alphaslayer.unified.features import LazyEnc
                                        if it_.get("obs") is None:
                                            it_["obs"] = {}
                                        it_["obs"]["__enc__"] = LazyEnc(it_.pop("enc"))
                            if roll_w and t == "roll":
                                msg["kind"] = "combat"
                                roll_now.append((conn, msg))
                                prof["roll_w_n"] += 1
                                continue
                            if workers is not None and t == "decision" and is_roll(inflight.get(i)):
                                # a rollout's decision goes to the RollWorkers as soon as it is
                                # read: held for the live batch window (batch_timeout) it waited
                                # up to 4 ms per step; the workers batch whatever is queued
                                if diag is not None:
                                    msg["_tr"] = time.perf_counter()
                                ro_ = roll_of.get(inflight[i]["run"])
                                if ro_ is not None and ro_[0] in tasks:     # which rollout policy plays it
                                    msg["_pol"] = tasks[ro_[0]]["arms"][ro_[1]].get("policy", 0)
                                roll_now.append((conn, msg))
                                continue
                            pending.append((conn, msg))
                        elif t == "next_run":
                            if i in inflight:          # a run ended without its terminal
                                job_ = inflight.pop(i)
                                if is_roll(job_):
                                    finish_rollout(job_["run"], None)
                            if self.slot_runs[i] >= self.recycle_runs:
                                self._send(i, {"quit": True})
                            else:
                                give(i)
                                if i not in inflight:
                                    self.waiting[i] = True
                        elif is_roll(inflight.get(i)) and t in ("fight_end", "terminal"):
                            if t == "terminal":       # a rollout's leaf: never a result
                                job_ = inflight.pop(i)
                                self.slot_runs[i] += 0.1
                                ro = msg.get("rollout")
                                if msg.get("timing"):
                                    self.roll_timings.append(msg["timing"])
                                if ro is not None:
                                    ro.update(outcome=msg.get("outcome"), floors=msg.get("floors"),
                                              end_act=msg.get("act"))
                                if (valuer is not None and ro is not None and not ro.get("replay_error")
                                        and job_["run"] in roll_of):
                                    valuer.submit(job_["run"], ro, bool(getattr(rs, "alt_leaf", None) and rs.dump))
                                else:
                                    finish_rollout(job_["run"], ro)
                        elif t == "fight_end":
                            fr = FightResult(msg["won"], msg["outcome"], msg["room"],
                                             msg["encounter"], msg["turns"], msg["hp_start"],
                                             msg["hp_end"], msg["max_hp"], int(msg.get("act", -1)))
                            # the probe reports a LOST searched fight (Elite/Boss) twice, the
                            # second time with hp_start 0 (M13 harvest: 5363 of 5368 such records
                            # repeat the loss just before): one fight, one result
                            prev_fe = self._last_fe.get(i)
                            self._last_fe[i] = (inflight.get(i, {}).get("run"), fr.encounter, fr.won)
                            if (not fr.won and fr.hp_start == 0 and prev_fe is not None
                                    and prev_fe == (inflight.get(i, {}).get("run"), fr.encounter, False)):
                                self.dup_fights += 1
                                continue
                            self.fights.append(fr)
                            fs_ = pending_fs.pop(i, None)
                            if fs_ is not None and fs_["run"] == inflight.get(i, {}).get("run"):
                                lost_ = max(0.0, fr.hp_start - fr.hp_end) / max(1.0, float(fr.max_hp))
                                if not fr.won or lost_ >= self.keep_fight_saves_min_hp:
                                    # hardness: a loss counts 1, a won fight the share of max HP it cost
                                    self.fight_saves.append(dict(fs_, hard=1.0 if not fr.won else lost_,
                                                                 won=bool(fr.won), room=fr.room or fs_["room"]))
                            if on_fight is not None:
                                on_fight(i, fr)
                        elif t == "terminal":
                            rr = RunResult(msg["run"], msg["outcome"], msg["won"], msg["floors"],
                                           msg["act"], msg["acts"], msg["hp"], msg["max_hp"],
                                           msg["gold"], msg["deck"], msg["relics"], msg["fights"],
                                           msg["fight_wins"])
                            inflight.pop(i, None)
                            self.slot_runs[i] += 1
                            self.results.append(rr)
                            if msg.get("timing"):
                                self.timings.append(msg["timing"])
                            if on_terminal is not None:
                                on_terminal(i, rr)
                            for j in range(self.n):   # a live seat is free: idle slots may take it
                                if self.waiting[j] and j != i:
                                    give(j)
                        elif t == "hello":
                            self._check_sizes(msg)
                        elif t == "done":
                            conn.done = True
                    if not conn.alive:
                        if conn.done and i not in inflight:   # recycled on request
                            it_stats["recycled"] += 1
                            self.total["recycled"] += 1
                            self._drop_conn(i)
                            self._kill(i)
                            self._launch(i)
                        else:
                            fail(i, "crashed")
                if roll_now:
                    workers.submit(roll_now)
                    with workers.lock:
                        self.rs_stats["rollout_decisions"] += len(roll_now)
                if valuer is not None:
                    for rid_, rep_, lv_, alt_ in valuer.ready():
                        finish_rollout(rid_, rep_, lv=lv_, lv_alt=alt_)
                prof["read_s"] += time.perf_counter() - ts
                if pending and live_deadline is None and any(m.get("t") not in ("eval", "prior", "prior_batch", "roll") for _, m in pending):
                    live_deadline = time.time() + self.batch_timeout
                if not pending and not events:
                    break
                if time.time() - t_read > self.READ_MAX_S:
                    prof["read_cut"] += 1
                    break
                prof["read_max_s"] = max(prof["read_max_s"], time.time() - t_read)
            # wedged slots: a run in flight, nothing owed by us, silent too long; looping
            # rollouts: still talking long past any real rollout
            now = time.time()
            if diag is not None and now - diag_t >= 1.0:
                diag_t = now
                n_roll = sum(1 for j in inflight if is_roll(inflight[j]))
                # t, live playing, live parked, rollouts, empty slots, rollouts queued, open searches
                diag["occ"].append((round(now - t0, 1), len(inflight) - n_roll - len(parked), len(parked),
                                    n_roll, self.n - len(inflight), len(rq), len(tasks)))
            owed = {c.idx for c, _ in pending} | set(parked)
            for i in list(inflight):
                if i not in owed and now - self._last_seen[i] > self.ENV_STALL_TIMEOUT:
                    fail(i, "stalled")
                elif is_roll(inflight[i]) and now - self._job_t0[i] > self.ROLL_MAX_S:
                    print(f"RunPool: slot {i} rollout {inflight[i]['run']} still going after "
                          f"{now - self._job_t0[i]:.0f}s (cap {self.ROLL_MAX_S:.0f}s)", flush=True)
                    fail(i, "stalled")
            for i, dl in list(self._awaiting.items()):
                if now > dl:
                    print(f"RunPool: slot {i} never connected; relaunching", flush=True)
                    self._awaiting.pop(i, None)
                    try:
                        self._sel.unregister(self._srvs[i])
                    except (KeyError, ValueError):
                        pass
                    self._kill(i)
                    self._launch(i)
            pending = [(c, m) for c, m in pending if c.alive and self.conns[c.idx] is c]
            if not pending:
                continue
            rs_rolls = []        # run-search rollout decisions, answered in the live pass if possible
            for c, m in pending:
                ctx_ = m.get("ctx") if m.get("t") == "decision" else None
                if not (ctx_ and (ctx_.get("boss_entry") or ctx_.get("fight_entry"))):
                    continue
                job_ = inflight.get(c.idx)
                if self.keep_fight_saves and ctx_.get("fight_entry") and job_ is not None and not is_roll(job_):
                    from alphaslayer.unified.ppo import act_of
                    pending_fs[c.idx] = {"run": job_["run"], "character": job_["character"],
                                         "act": act_of(m["kind"], m["obs"]), "save": ctx_["save"],
                                         "encounter": (m.get("obs") or {}).get("encounter"),
                                         "room": (m.get("obs") or {}).get("room_type")}
                if self.keep_boss_saves and ctx_.get("boss_entry") and job_ is not None and not is_roll(job_):
                    from alphaslayer.unified.ppo import act_of
                    self.boss_saves.append({"run": job_["run"], "character": job_["character"],
                                            "act": act_of(m["kind"], m["obs"]), "save": ctx_["save"],
                                            "encounter": (m.get("obs") or {}).get("encounter")})
                if rs is None or m["kind"] not in rs.kinds:
                    m.pop("ctx")         # only a boss save: no run search on this decision
            if rs is not None:
                keep, roll_dec = [], []
                for c, m in pending:
                    if m.get("t") == "decision" and is_roll(inflight.get(c.idx)):
                        ro_ = roll_of.get(inflight[c.idx]["run"])
                        if ro_ is not None and ro_[0] in tasks:     # which rollout policy plays it
                            m["_pol"] = tasks[ro_[0]]["arms"][ro_[1]].get("policy", 0)
                        roll_dec.append((c, m))
                    elif m.get("t") == "decision" and "ctx" in m and c.idx in inflight:
                        job_ = inflight[c.idx]
                        sv = m["ctx"].get("save")
                        if self.keep_saves and sv and (job_["run"], hash(sv)) not in save_keys:
                            from alphaslayer.unified.ppo import act_of
                            act_ = act_of(m["kind"], m["obs"])
                            save_keys.add((job_["run"], hash(sv)))
                            if act_ >= self.keep_saves_min_act:
                                save_seen += 1
                                ent = {"run": job_["run"], "character": job_["character"],
                                       "restart_of": job_.get("restart_of"), "kind": m["kind"],
                                       "act": act_, "save": sv}
                                if len(self.saves) < self.keep_saves:
                                    self.saves.append(ent)
                                else:
                                    j_ = save_rng.randrange(save_seen)
                                    if j_ < self.keep_saves:
                                        self.saves[j_] = ent
                        if not getattr(rs, "wants", lambda m_: True)(m):
                            m.pop("ctx")                 # outside the searched acts
                            keep.append((c, m))
                        elif (rs.frac_for(m) if hasattr(rs, "frac_for") else getattr(rs, "frac", 1.0)) >= 1.0 or (
                                rs.cell_sampled(m, job_) if hasattr(rs, "cell_sampled")    # crn_eval: per cell
                                else rs_rng.random() < (rs.frac_for(m) if hasattr(rs, "frac_for") else rs.frac)):
                            plan_ = None if rs.verify else rs.plan(m)
                            # every (arm, cand) pair is played out: crn_eval's plan is 2 arms of 1 cand each
                            if plan_ is not None and sum(len(a_["cands"]) for a_ in plan_.get("arms", [plan_])) < 2:
                                m.pop("ctx")     # one option left to play out (explore cands): nothing to compare
                                self.rs_stats["one_cand"] += 1
                                keep.append((c, m))
                            else:
                                start_task(c, m, plan_)
                        else:                    # not searched this time: an ordinary decision
                            m.pop("ctx")
                            self.rs_stats["skipped"] += 1
                            keep.append((c, m))
                    else:
                        keep.append((c, m))
                pending = keep
                # a rollout's decision rides in the live policy's forward pass when there is
                # one this step (policy.takes_rolls; one network pass instead of two)
                fuse = (os.environ.get("ALPHASLAYER_NO_RS_FUSE") != "1"
                        and any(m.get("t") == "decision" for _, m in pending)
                        and getattr(policy, "takes_rolls", False) and not rs.verify)
                if workers is not None:
                    if roll_dec:
                        workers.submit(roll_dec)
                elif fuse:
                    rs_rolls = roll_dec
                elif roll_dec:
                    tr = time.time()
                    acts_r = rs.policy([m["kind"] for _, m in roll_dec], [m["obs"] for _, m in roll_dec],
                                       [m["legal"] for _, m in roll_dec])
                    for (c, m), a_ in zip(roll_dec, acts_r):
                        if m.get("verify"):
                            rs.verify_decision(m, tasks.get(roll_of.get(inflight[c.idx]["run"], (None,))[0]))
                        c.send_action(int(a_))
                    self.rs_stats["rollout_policy_s"] += time.time() - tr
                    self.rs_stats["rollout_policy_calls"] += 1
                with (workers.lock if workers is not None else _NOLOCK):
                    self.rs_stats["rollout_decisions"] += len(roll_dec)
                if not pending:
                    live_deadline = None
                    continue
            evals = [(c, m) for c, m in pending if m.get("t") == "eval"]
            priors = [(c, m) for c, m in pending if m.get("t") == "prior"]
            prior_batches = [(c, m) for c, m in pending if m.get("t") == "prior_batch"]
            rolls = [(c, m) for c, m in pending if m.get("t") == "roll"]
            pending = [(c, m) for c, m in pending if m.get("t") not in ("eval", "prior", "prior_batch", "roll")]
            if (priors or prior_batches or rolls) and search is None:
                raise RuntimeError("a game asked for a search prior/rollout but run() got no search")
            if evals and evaluate is None:
                raise RuntimeError("a game asked for leaf values (--probe-search) but run() got no evaluate")
            tp = time.time()
            prof["batches"] += 1
            # Every network pass costs about the same whatever its batch (~4 ms, launch bound),
            # so the server answers each step with as few passes as it can: leaf values and
            # priors (including batched beam prior_batch items) in one pass (search.eval_prior),
            # rollout choices inside the live policy's pass (policy.takes_rolls).
            ts = time.perf_counter()
            flat = [leaf for _, m in evals for leaf in m["leaves"]]
            p_obs_all = [m["obs"] for _, m in priors]
            p_leg_all = [m["legal"] for _, m in priors]
            for _, m in prior_batches:
                from alphaslayer.unified.features import LazyEnc
                for it_ in m["items"]:
                    o_ = it_["obs"]
                    if "enc" in it_ and isinstance(o_, dict) and "__enc__" not in o_:
                        o_ = dict(o_, __enc__=LazyEnc(it_["enc"]))
                    p_obs_all.append(o_)
                    p_leg_all.append(it_["legal"])
            fused_ep = (evals or priors or prior_batches) and getattr(search, "eval_prior", None) is not None
            if fused_ep:
                vals, pri = search.eval_prior(flat, p_obs_all, p_leg_all)
            else:
                vals = evaluate(flat) if evals else []
                pri = search.prior(p_obs_all, p_leg_all) if p_obs_all else []
            k = 0
            for conn, m in evals:
                n = len(m["leaves"])
                conn.send_json({"v": [float(v) for v in vals[k:k + n]]})
                k += n
            pk = 0
            for conn, _ in priors:
                conn.send_json({"p": [float(x) for x in pri[pk]]})
                pk += 1
            for conn, m in prior_batches:
                nb = len(m["items"])
                conn.send_json({"ps": [[float(x) for x in pri[pk + j]] for j in range(nb)]})
                pk += nb
            if evals or priors or prior_batches:
                self.leaf_evals += len(flat)
                prof["eval_n"] += len(flat)
                prof["prior_n"] += len(p_obs_all)
                prof["eval_prior_s"] += time.perf_counter() - ts
                prof["eval_prior_batches"] += 1
            # Keep live decisions buffered until live_deadline (or all live slots ready) so
            # frequent fight-search eval/prior/roll messages never fragment live batches into
            # tiny 5-10 row forwards.
            live_now = sum(1 for i in inflight if self.conns[i] is not None and i not in parked
                           and not (workers is not None and is_roll(inflight[i])))
            flush_live = bool(pending) and (
                not (evals or priors or prior_batches or rolls)
                or (live_deadline is not None and time.time() >= live_deadline)
                or len(pending) >= live_now
                or bool(rs_rolls)
            )
            fused_roll = bool(rolls and flush_live and getattr(policy, "takes_rolls", False))
            if rolls and not fused_roll:
                ts = time.perf_counter()
                out = search.roll([m["obs"] for _, m in rolls], [m["legal"] for _, m in rolls])
                for (conn, _), o in zip(rolls, out):
                    conn.send_action(int(o))
                prof["roll_s"] += time.perf_counter() - ts
                prof["roll_batches"] += 1
            prof["roll_n"] += len(rolls)
            self.search_msgs += len(priors) + len(rolls)
            actions = []
            ts = time.perf_counter()
            if flush_live:
                kinds = [m["kind"] for _, m in pending]
                obs = [m["obs"] for _, m in pending]
                legal = [m["legal"] for _, m in pending]
                idxs = [c.idx for c, _ in pending]
                kw = {}
                if getattr(policy, "takes_q", False):
                    kw["qs"] = [m.get("q") for _, m in pending]
                    self.restart_searched += sum(1 for c, m in pending if m.get("q") is not None and m["kind"] == "combat"
                                                 and (inflight.get(c.idx) or {}).get("restart"))
                    if getattr(policy, "takes_q_samples", False):
                        # fight search: each valued choice's leaf values per world (SimServe "q_s")
                        kw["q_samples"] = [m.get("q_s") for _, m in pending]
                if fused_roll or rs_rolls:
                    # fight-search rollout choices ("roll") and run-search rollout decisions
                    # ride in this pass (rs_rolls is only set when there is one)
                    rr = (rolls if fused_roll else []) + rs_rolls
                    kw["rolls"] = ([m["obs"] for _, m in rr], [m["legal"] for _, m in rr],
                                   [m["kind"] if m.get("t") == "decision" else "combat" for _, m in rr])
                    actions, racts = policy(kinds, obs, legal, idxs, **kw)
                    for (conn, _), o in zip(rr, racts):
                        conn.send_action(int(o))
                    prof["fused_roll_n"] += len(rr)
                else:
                    actions = policy(kinds, obs, legal, idxs, **kw)
                prof["live_s"] += time.perf_counter() - ts
                prof["live_n"] += len(pending)
            self.policy_s += time.time() - tp
            now = time.time()
            for i in range(self.n):
                self._last_seen[i] = max(self._last_seen[i], now)
            if flush_live:
                for (conn, _), a in zip(pending, actions):
                    conn.send_action(a)
                self.steps += len(pending)
                self.batches += 1
                pending = []
                live_deadline = None
        if workers is not None:
            workers.drain()
        if valuer is not None:
            valuer.drain()
        if diag is not None:
            wprof = [dict(getattr(f, "prof", {})) for f in getattr(rs, "policy_workers", None) or []]
            with open(diag_path, "a") as f:
                f.write(json.dumps({"wall": time.time() - t0, "prof": dict(prof), "rs": dict(self.rs_stats),
                                    "workers": wprof, "timings": self.timings,
                                    "roll_timings": self.roll_timings, **diag}) + "\n")
        self.wall = time.time() - t0
        self.stats = it_stats
        return self.results

    def _check_sizes(self, msg):
        self.sizes = msg
        if self.expect_sizes and not self._sizes_checked:
            self._sizes_checked = True
            bad = [(k, msg.get(k), v) for k, v in self.expect_sizes.items()
                   if isinstance(msg.get(k), int) and msg[k] > v]
            if bad:
                print("  WARNING: VOCAB MISMATCH -- " + ", ".join(
                    f"{k}: game={g} > model={m}" for k, g, m in bad), flush=True)

    def _preserve_log(self, idx, stem):
        src = os.path.join(f"{self._out_dir}{idx}", "probe.log")
        dst, tail = "(not preserved)", ""
        try:
            os.makedirs(self._stall_dir, exist_ok=True)
            dst = os.path.join(self._stall_dir, f"{stem}.log")
            shutil.copyfile(src, dst)
            with open(src) as fh:
                lines = fh.readlines()
                tail = lines[-1].strip() if lines else ""
        except Exception as e:
            dst = f"(could not preserve log: {e})"
        return dst, tail

    def close(self):
        if getattr(self, "_rw", None) is not None:
            self._rw.close()
            self._rw = None
        for i in range(self.n):
            self._drop_conn(i)
        try:
            self._sel.close()
        except Exception:
            pass
        for s in self._srvs:
            try:
                s.close()
            except OSError:
                pass
        for p in self.procs:
            if p is not None and p.poll() is None:
                p.terminate()
        deadline = time.time() + 10
        for p in self.procs:
            if p is None:
                continue
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except Exception:
                p.kill()
            if self.CRASH_DIR:
                try:
                    os.remove(f"/tmp/perf-{p.pid}.map")
                except OSError:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
