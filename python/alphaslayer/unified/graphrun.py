"""Inference forward passes replayed from CUDA/HIP graphs (fight search, rollouts, collection).

A server step's network pass costs ~4 ms whatever its batch: the forward is ~420 small kernels,
each launched from Python (~15 us of CPU apiece), plus one GPU->CPU sync in UnifiedNet._pack
(the packed length is data-dependent). Search rollouts wait on these passes one step at a
time, so the launch overhead, not the arithmetic, is what they pay for.

GraphRunner records the forward once per shape bucket and replays it with one launch:

- every token group is padded to a fixed cap (CAPS) and the batch to a power of two, so the
  inputs have one shape per bucket;
- the packed length (real tokens of the longest row) is computed on the CPU from the masks
  and rounded up to a bucket (N_BUCKETS), so _pack needs no sync;
- a batch that exceeds a cap (a map decision, a huge deck) falls back to the eager forward.

Padded tokens are masked exactly as UnifiedNet masks its own padding, so the outputs equal the
eager forward's up to floating-point summation order (a different sequence length can pick
different kernels).
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from .net import GRAPH_LOCK, to_torch

# per-row caps on each token group (second dim of each padded input), and the trailing dims
CAPS = {"card": 64, "ent": 8, "epow": 12, "ppow": 24, "orb": 12, "relic": 40, "pot": 6,
        "map": 80, "cand": 32, "clist": 8}
B_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)
N_BUCKETS = (32, 48, 64, 80, 96, 128, 160, 192, 256)

# input key -> (group cap name, padded dims): which dims of each array are padded to a cap
_KEYS = {
    "card_ids": ("card",), "card_f": ("card",), "card_mask": ("card",),
    "ent_ids": ("ent",), "ent_f": ("ent",), "ent_mask": ("ent",),
    "epow_ids": ("ent", "epow"), "epow_amt": ("ent", "epow"), "epow_mask": ("ent", "epow"),
    "ppow_ids": ("ppow",), "ppow_amt": ("ppow",), "ppow_mask": ("ppow",),
    "orb_ids": ("orb",), "orb_f": ("orb",), "orb_mask": ("orb",),
    "relic_ids": ("relic",), "relic_f": ("relic",), "relic_mask": ("relic",),
    "pot_ids": ("pot",), "pot_f": ("pot",), "pot_mask": ("pot",),
    "map_ids": ("map",), "map_f": ("map",), "map_mask": ("map",),
    "cand_ids": ("cand",), "cand_f": ("cand",), "cand_mask": ("cand",), "cand_ref": ("cand",),
    "clist_cards": ("cand", "clist"), "clist_toks": ("cand", "clist"),
    "ctx_ids": (), "ctx_f": (),
}
_GROUP_MASKS = ("card_mask", "ent_mask", "ppow_mask", "orb_mask", "relic_mask", "pot_mask",
                "map_mask", "cand_mask")


# graph captures (and the torch.compile they trigger) one at a time across threads; a capture
# only forbids other threads' unsafe calls under capture_error_mode="thread_local"
_CAPTURE_LOCK = GRAPH_LOCK         # the same lock as eager forwards (net.GRAPH_LOCK)


class _CaptureGate:
    """Replays and captures exclude each other across threads (replays still overlap one another): a replay's
    host->device copy into its static inputs while another thread captured raised "operation not permitted when
    stream is capturing" (2026-10-30, a rollout worker at the start of a sweep arm; the allocation half of that race
    was fixed 10-29 by allocating under the capture lock). A capture waits for running replays to finish; a replay
    waits while a capture runs. Replays take no other lock, so they never wait on eager forwards."""

    def __init__(self):
        self.cond = threading.Condition()
        self.capturing = 0
        self.replays = 0

    def capture(self):
        gate = self

        class _C:
            def __enter__(self):
                with gate.cond:
                    gate.capturing += 1                  # new replays wait from here on
                    gate.cond.wait_for(lambda: gate.replays == 0)

            def __exit__(self, *exc):
                with gate.cond:
                    gate.capturing -= 1
                    gate.cond.notify_all()
        return _C()

    def replay(self):
        gate = self

        class _R:
            def __enter__(self):
                with gate.cond:
                    gate.cond.wait_for(lambda: gate.capturing == 0)
                    gate.replays += 1

            def __exit__(self, *exc):
                with gate.cond:
                    gate.replays -= 1
                    if gate.replays == 0:
                        gate.cond.notify_all()
        return _R()


_GATE = _CaptureGate()


def _bucket(x, buckets):
    for b in buckets:
        if x <= b:
            return b
    return None


class GraphRunner:
    """``run(batch, loop, bf16)``: the forward's outputs ({"logits", "value", "aux": {...}}) for
    a numpy batch from features.encode_batch, from a recorded graph when the batch fits a
    bucket (else the eager forward)."""

    def __init__(self, net, dev, max_graphs: int = 80, compile_mode: str | None = None,
                 share_pool: bool = True):
        self.net, self.dev = net, dev
        self.share_pool = bool(share_pool)
        self._run_lock = threading.Lock()
        # torch.compile the forward that gets captured (kernel fusion): a replay of a batch of 8
        # went 2.84 -> 1.40 ms ("default", ~7 s to compile a bucket) or 1.04 ms
        # ("max-autotune-no-cudagraphs", ~48 s, cached on disk). Compiled only at capture:
        # replays never enter the compiler. None: the eager kernels.
        self.compile_mode = compile_mode
        self._compiled = None
        if compile_mode:
            import torch._dynamo
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
            torch._dynamo.config.accumulated_cache_size_limit = max(
                torch._dynamo.config.accumulated_cache_size_limit, 512)
            self._compiled = torch.compile(net, mode=compile_mode, dynamic=False)
        self.graphs: dict = {}
        self.max_graphs = max_graphs
        self.stats = {"graph": 0, "eager": 0, "captures": 0}
        self._pool = None
        self._cap_stream = None         # this runner's capture stream, on self.dev

    def clear(self):
        """Drop all recorded graphs and release the shared graph memory pool."""
        with _CAPTURE_LOCK, _GATE.capture(), self._run_lock:
            self.graphs.clear()
            self._pool = None

    # ---- shapes ---------------------------------------------------------------------------

    def _fits(self, batch: dict):
        B = batch["ctx_ids"].shape[0]
        Bb = _bucket(B, B_BUCKETS)
        if Bb is None:
            return None
        for k, caps in _KEYS.items():
            if k not in batch:
                return None
            for d, cap in enumerate(caps, start=1):
                if batch[k].shape[d] > CAPS[cap]:
                    return None
        # real tokens per row: prefix + ctx + every group's real entries (UnifiedNet.embed)
        n_pre = 5 if self.net.cfg.get("split_readout") else 2
        n_real = n_pre + sum(batch[m].sum(1) for m in _GROUP_MASKS)
        if self.net.cfg.get("unpool_epow"):
            n_real = n_real + (batch["epow_mask"] & batch["ent_mask"][:, :, None]).sum((1, 2))
        nb = _bucket(int(n_real.max()), N_BUCKETS)
        if nb is None:
            return None
        return Bb, nb

    @staticmethod
    def _pad(batch: dict, Bb: int) -> dict:
        out = {}
        for k, caps in _KEYS.items():
            a = batch[k]
            shape = [Bb] + [CAPS[c] for c in caps] + list(a.shape[1 + len(caps):])
            z = np.zeros(shape, dtype=a.dtype)
            z[tuple(slice(0, s) for s in a.shape)] = a
            out[k] = z
        # padded rows: no candidates, nothing but cls + ctx (always real)
        return out

    # ---- capture / replay -----------------------------------------------------------------

    def _forward(self, b, loop, n):
        # the packed length is fixed per bucket (b["pack_n"]: UnifiedNet._pack skips its sync);
        # passed in the batch, not patched onto the shared net, so other threads' forwards on
        # the same net are unaffected
        b = dict(b, pack_n=n)
        return (self._compiled if self._compiled is not None else self.net)(b, loop=loop)

    def _capture(self, key, b_static, loop, n, bf16, half=False):
        with _CAPTURE_LOCK, _GATE.capture():
            return self._capture_locked(key, b_static, loop, n, bf16, half)

    def _capture_locked(self, key, b_static, loop, n, bf16, half=False):
        dt = torch.float16 if half else torch.bfloat16
        bf16 = bf16 or half
        # everything on this runner's device: torch.cuda.graph's default capture stream is ONE
        # class-wide stream, made on whichever device was current first, so a runner on a second
        # GPU (train_unified --infer-device) captured on the other card's stream ("Cannot register
        # the state during capturing stage", 2026-10-29)
        with torch.cuda.device(self.dev):
            if self._cap_stream is None:
                self._cap_stream = torch.cuda.Stream(self.dev)
            s = torch.cuda.Stream(self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            # autocast's weight-cast cache must be off under capture (the casts are recorded)
            with torch.cuda.stream(s), torch.inference_mode(), \
                    torch.autocast("cuda", dtype=dt, enabled=bf16, cache_enabled=False):
                for _ in range(2):                    # warm up (allocator, kernel selection)
                    self._forward(b_static, loop, n)
            torch.cuda.current_stream(self.dev).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            if self.share_pool and self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            g_kw = {"stream": self._cap_stream, "capture_error_mode": "thread_local"}
            if self._pool is not None:
                g_kw["pool"] = self._pool
            # With share_pool=True, all buckets share one workspace pool (saving ~4-6 GB VRAM);
            # run() serializes replays under self._run_lock and clones the tiny output slices.
            with torch.cuda.graph(g, **g_kw), \
                    torch.inference_mode(), torch.autocast("cuda", dtype=dt, enabled=bf16, cache_enabled=False):
                out = self._forward(b_static, loop, n)
        self.stats["captures"] += 1
        return g, out

    @torch.inference_mode()
    def _eager(self, batch, loop, bf16, half):
        # no weight-cast cache: another thread's bf16 pass must not hand this fp16 pass bf16 weights
        with torch.autocast("cuda", dtype=torch.float16 if half else torch.bfloat16, enabled=bf16 or half,
                            cache_enabled=not half):
            return self.net(to_torch(batch, self.dev), loop=loop)

    def run(self, batch: dict, loop: int = 1, bf16: bool = True, half: bool = False) -> dict:
        """half: fp16 autocast instead of bf16 (10-bit mantissa: keeps sibling search leaves apart
        where bf16 ties them; search.eval_and_prior)."""
        fit = self._fits(batch)
        if fit is None or (len(self.graphs) >= self.max_graphs and (fit, loop, bf16, half) not in self.graphs):
            self.stats["eager"] += 1
            cur = torch.cuda.current_stream(self.dev)
            ds = torch.cuda.default_stream(self.dev)
            if cur == ds:
                return self._eager(batch, loop, bf16, half)
            # An eager forward on a side stream (a RollWorkers or LeafValuer thread) while another
            # thread replays graphs faulted the GPU ("Memory access fault ... Page not present",
            # ROCm, 7900 XT): logs/s1/prof/stress_threads.py faulted within 50-260 s that way and ran
            # 300 s clean with the eager passes on the default stream (2026-10-29). Pools of 100+
            # slots hit it in training (bigger rollout batches: more over 64 rows, so eager).
            ds.wait_stream(cur)
            with torch.cuda.stream(ds):
                out = self._eager(batch, loop, bf16, half)
            cur.wait_stream(ds)
            for t in [out["logits"], out["value"], out["value_logit"], *out["aux"].values()]:
                t.record_stream(cur)             # allocated on ds, read on cur
            return out
        Bb, n = fit
        key = (fit, loop, bf16, half)
        if key not in self.graphs:
            # Pre-allocate pinned host staging buffers + static GPU buffers once per bucket (zero
            # per-call mallocs/concatenates/pageable bounce copies during replay).
            groups: dict = {}
            shapes: dict = {}
            for k, caps in _KEYS.items():
                a = batch[k]
                shapes[k] = tuple([Bb] + [CAPS[c] for c in caps] + list(a.shape[1 + len(caps):]))
                groups.setdefault(a.dtype, []).append(k)
            try:
                with _CAPTURE_LOCK:
                    bufs, host_bufs, host_views, static = {}, {}, {}, {}
                    use_pin = self.dev.type == "cuda"
                    for dt, ks in groups.items():
                        tot = sum(int(np.prod(shapes[k])) for k in ks)
                        tdt = torch.from_numpy(np.empty(0, dtype=dt)).dtype
                        hb = torch.zeros(tot, dtype=tdt, pin_memory=use_pin)
                        hnp = hb.numpy()
                        db = torch.zeros(tot, dtype=tdt, device=self.dev)
                        o = 0
                        for k in ks:
                            sz = int(np.prod(shapes[k]))
                            host_views[k] = hnp[o:o + sz].reshape(shapes[k])
                            static[k] = db[o:o + sz].view(shapes[k])
                            o += sz
                        host_bufs[dt] = hb
                        bufs[dt] = db
                    for k in _KEYS:
                        a = batch[k]
                        host_views[k][tuple(slice(0, s) for s in a.shape)] = a
                    for dt, hb in host_bufs.items():
                        bufs[dt].copy_(hb, non_blocking=use_pin)
                    g, out = self._capture(key, static, loop, n, bf16, half)
                dma_evt = torch.cuda.Event() if use_pin else None
                self.graphs[key] = (g, bufs, host_bufs, host_views, threading.Lock(), dma_evt, out)
            except torch.OutOfMemoryError:
                self.max_graphs = len(self.graphs)
                torch.cuda.empty_cache()
                self.stats["eager"] += 1
                return self._eager(batch, loop, bf16, half)
        g, bufs, host_bufs, host_views, klk, dma_evt, out = self.graphs[key]
        use_pin = self.dev.type == "cuda"
        B = batch["ctx_ids"].shape[0]
        A = batch["cand_mask"].shape[1]
        rlk = self._run_lock if self.share_pool else klk
        with _GATE.replay(), rlk:
            if dma_evt is not None:
                dma_evt.synchronize()
            # Only zero integer/bool slabs (masks + IDs/refs); float slabs were zeroed at bucket
            # creation and padded float slots are masked out by *_mask=False / keep=False.
            for hb in host_bufs.values():
                if not hb.is_floating_point():
                    hb.zero_()
            for k in _KEYS:
                a = batch[k]
                host_views[k][tuple(slice(0, s) for s in a.shape)] = a
            for dt, hb in host_bufs.items():
                bufs[dt].copy_(hb, non_blocking=use_pin)
            if dma_evt is not None:
                dma_evt.record()
            g.replay()
            if self.share_pool:
                res = {"logits": out["logits"][:B, :A].clone(), "value": out["value"][:B].clone(),
                       "value_logit": out["value_logit"][:B].clone(),
                       "aux": {k: v[:B].clone() for k, v in out["aux"].items()}}
            else:
                res = {"logits": out["logits"][:B, :A], "value": out["value"][:B],
                       "value_logit": out["value_logit"][:B],
                       "aux": {k: v[:B] for k, v in out["aux"].items()}}
        self.stats["graph"] += 1
        return res
