"""Packed distillation data: decisions encoded ONCE into flat numpy arrays, batched by slicing.

Encoding costs ~250us per decision, which would dominate every epoch over a million decisions.
So each shard is encoded once (in parallel, cached as .npz next to the shard) into "ragged"
arrays: every entity group's rows concatenated across decisions, with an offsets array saying
where each decision's rows start. A batch is then slices + padding. `make_batch` returns exactly
what `features.encode_batch` returns for the same decisions (tests/test_unified_data.py holds
it to that), plus the training targets.
"""
from __future__ import annotations

import gzip
import json
import os
import zlib

import numpy as np

from . import features as FT

# group -> (fields, row width per field or None for scalar rows). Order of fields is the order
# they are stored and re-padded in.
GROUPS = {
    "card": [("card_ids", 7, np.int64), ("card_f", FT.F_CARD, np.float32)],
    "ent": [("ent_ids", 3, np.int64), ("ent_f", FT.F_ENT, np.float32),
            ("epow_ids", FT.CAPS["epow"], np.int64), ("epow_amt", FT.CAPS["epow"], np.float32),
            ("epow_n", None, np.int64)],
    "ppow": [("ppow_ids", None, np.int64), ("ppow_amt", None, np.float32)],
    "orb": [("orb_ids", None, np.int64), ("orb_f", FT.F_ORB, np.float32)],
    "relic": [("relic_ids", None, np.int64), ("relic_f", FT.F_RELIC, np.float32)],
    "pot": [("pot_ids", None, np.int64), ("pot_f", FT.F_POT, np.float32)],
    "map": [("map_ids", None, np.int64), ("map_f", FT.F_MAP, np.float32)],
    "cand": [("cand_ids", 6, np.int64), ("cand_f", FT.F_CAND, np.float32),
             ("cand_ref", 4, np.int64), ("clist_cards", FT.CAPS["clist"], np.int64),
             ("clist_toks", FT.CAPS["clist"], np.int64), ("tp", None, np.float32)],
}
KIND_IX = {k: i for i, k in enumerate(FT.DKINDS)}


def _rows_of(d: FT._Dec, group: str, rec: dict):
    """The rows one decision contributes to a group, one tuple of field values per row."""
    if group == "card":
        return list(zip(d.card_ids, d.card_f))
    if group == "ent":
        out = []
        for ids, f, pw in zip(d.ent_ids, d.ent_f, d.epow):
            pi = [p[0] for p in pw] + [0] * (FT.CAPS["epow"] - len(pw))
            pa = [p[1] for p in pw] + [0.0] * (FT.CAPS["epow"] - len(pw))
            out.append((ids, f, pi, pa, len(pw)))
        return out
    if group == "ppow":
        return [(q[0], q[1]) for q in d.ppow]
    if group == "orb":
        return list(zip(d.orb_ids, d.orb_f))
    if group == "relic":
        return list(zip(d.relic_ids, d.relic_f))
    if group == "pot":
        return list(zip(d.pot_ids, d.pot_f))
    if group == "map":
        return list(zip(d.map_ids, d.map_f))
    if group == "cand":
        L = FT.CAPS["clist"]
        tp = rec.get("tp") or [0.0] * len(d.cand_ids)
        return [(ids, f, ref, (lc + [0] * L)[:L], (lt + [0] * L)[:L], p)
                for ids, f, ref, lc, lt, p in zip(d.cand_ids, d.cand_f, d.cand_ref,
                                                  d.cand_list_cards, d.cand_list_toks, tp)]
    raise KeyError(group)


def run_key(run_id: str) -> float:
    """A stable [0,1) number per run, for the held-out split (never Python's salted hash)."""
    return (zlib.crc32(str(run_id).encode()) % 10_000) / 10_000.0


def _pack_lazy_chunk(records: list) -> dict:
    """Fast direct-from-bytes packer for LazyEnc records (skips Python _Dec lists; ~10x faster)."""
    import base64
    B = len(records)
    ctx_ids = np.empty((B, 7), np.int64)
    ctx_f = np.empty((B, FT.F_CTX), np.float32)
    n_tok = np.empty(B, np.int64)
    trunc_tot = 0

    # Per-group slice lists (numpy views directly into each record's decoded buffer)
    card_ids_l, card_f_l, card_cnt = [], [], np.empty(B, np.int64)
    ent_ids_l, ent_f_l, ent_cnt = [], [], np.empty(B, np.int64)
    epow_rows_ids, epow_rows_amt, epow_rows_n = [], [], []
    ppow_ids_l, ppow_amt_l, ppow_cnt = [], [], np.empty(B, np.int64)
    orb_ids_l, orb_f_l, orb_cnt = [], [], np.empty(B, np.int64)
    relic_ids_l, relic_f_l, relic_cnt = [], [], np.empty(B, np.int64)
    pot_ids_l, pot_f_l, pot_cnt = [], [], np.empty(B, np.int64)
    map_ids_l, map_f_l, map_cnt = [], [], np.empty(B, np.int64)
    cand_ids_l, cand_f_l, cand_ref_l, cand_cnt = [], [], [], np.empty(B, np.int64)
    clist_c_l, clist_t_l, tp_l = [], [], []

    E_CAP = FT.CAPS["epow"]
    L_CAP = FT.CAPS["clist"]
    F_CARD, F_ENT = FT.F_CARD, FT.F_ENT
    F_ORB, F_RELIC, F_POT, F_MAP, F_CAND = FT.F_ORB, FT.F_RELIC, FT.F_POT, FT.F_MAP, FT.F_CAND

    for idx, rec in enumerate(records):
        buf = base64.b64decode(rec["enc"].b64)
        i32 = np.frombuffer(buf, "<i4")
        f32 = i32.view("<f4")
        if int(i32[0]) != FT.ENC_VERSION:
            raise ValueError("probe encoding version mismatch")
        p = 1
        ctx_ids[idx] = i32[p:p + 7]; p += 7
        ctx_f[idx] = f32[p:p + FT.F_CTX]; p += FT.F_CTX

        nc = int(i32[p]); p += 1
        card_cnt[idx] = nc
        if nc:
            card_ids_l.append(i32[p:p + nc * 7].reshape(nc, 7)); p += nc * 7
            card_f_l.append(f32[p:p + nc * F_CARD].reshape(nc, F_CARD)); p += nc * F_CARD

        ne = int(i32[p]); p += 1
        ent_cnt[idx] = ne
        if ne:
            ent_ids_l.append(i32[p:p + ne * 3].reshape(ne, 3)); p += ne * 3
            ent_f_l.append(f32[p:p + ne * F_ENT].reshape(ne, F_ENT)); p += ne * F_ENT
            e_ids = np.zeros((ne, E_CAP), np.int64)
            e_amt = np.zeros((ne, E_CAP), np.float32)
            e_n = np.empty(ne, np.int64)
            for j in range(ne):
                k = int(i32[p]); p += 1
                k_ = min(k, E_CAP)
                e_n[j] = k_
                if k:
                    e_ids[j, :k_] = i32[p:p + 2 * k_:2]
                    e_amt[j, :k_] = f32[p + 1:p + 2 * k_:2]
                    p += 2 * k
            epow_rows_ids.append(e_ids)
            epow_rows_amt.append(e_amt)
            epow_rows_n.append(e_n)

        npw = int(i32[p]); p += 1
        ppow_cnt[idx] = npw
        if npw:
            ppow_ids_l.append(i32[p:p + 2 * npw:2])
            ppow_amt_l.append(f32[p + 1:p + 2 * npw:2])
            p += 2 * npw

        no = int(i32[p]); p += 1
        orb_cnt[idx] = no
        if no:
            orb_ids_l.append(i32[p:p + no]); p += no
            orb_f_l.append(f32[p:p + no * F_ORB].reshape(no, F_ORB)); p += no * F_ORB

        nr = int(i32[p]); p += 1
        relic_cnt[idx] = nr
        if nr:
            relic_ids_l.append(i32[p:p + nr]); p += nr
            relic_f_l.append(f32[p:p + nr * F_RELIC].reshape(nr, F_RELIC)); p += nr * F_RELIC

        npt = int(i32[p]); p += 1
        pot_cnt[idx] = npt
        if npt:
            pot_ids_l.append(i32[p:p + npt]); p += npt
            pot_f_l.append(f32[p:p + npt * F_POT].reshape(npt, F_POT)); p += npt * F_POT

        nm = int(i32[p]); p += 1
        map_cnt[idx] = nm
        if nm:
            map_ids_l.append(i32[p:p + nm]); p += nm
            map_f_l.append(f32[p:p + nm * F_MAP].reshape(nm, F_MAP)); p += nm * F_MAP

        na = int(i32[p]); p += 1
        cand_cnt[idx] = na
        if na:
            cand_ids_l.append(i32[p:p + na * 6].reshape(na, 6)); p += na * 6
            cand_f_l.append(f32[p:p + na * F_CAND].reshape(na, F_CAND)); p += na * F_CAND
            cand_ref_l.append(i32[p:p + na * 4].reshape(na, 4)); p += na * 4
            cc = np.zeros((na, L_CAP), np.int64)
            ct = np.zeros((na, L_CAP), np.int64)
            for j in range(na):
                kc = int(i32[p]); p += 1
                if kc:
                    kc_ = min(kc, L_CAP)
                    cc[j, :kc_] = i32[p:p + kc_]
                    p += kc
                kt = int(i32[p]); p += 1
                if kt:
                    kt_ = min(kt, L_CAP)
                    ct[j, :kt_] = i32[p:p + kt_]
                    p += kt
            clist_c_l.append(cc)
            clist_t_l.append(ct)
            tp = rec.get("tp")
            tp_l.append(np.asarray(tp, np.float32) if tp else np.zeros(na, np.float32))

        trunc_tot += int(i32[p]) + int(i32[p + 1]) + int(i32[p + 2]) + int(i32[p + 3])
        p += 4
        if p != len(i32):
            raise ValueError(f"probe encoding: {4 * (len(i32) - p)} trailing bytes")
        n_tok[idx] = 2 + nc + ne + npw + no + nr + npt + nm + na

    def cat(lst, width, dt):
        if not lst:
            return np.empty((0, width) if width else (0,), dt)
        return np.concatenate(lst, axis=0).astype(dt, copy=False)

    def offs(cnt):
        o = np.empty(B + 1, np.int64)
        o[0] = 0
        np.cumsum(cnt, out=o[1:])
        return o

    nan = float("nan")
    return {
        "ctx_ids": ctx_ids, "ctx_f": ctx_f,
        "off_card": offs(card_cnt), "card_ids": cat(card_ids_l, 7, np.int64), "card_f": cat(card_f_l, F_CARD, np.float32),
        "off_ent": offs(ent_cnt), "ent_ids": cat(ent_ids_l, 3, np.int64), "ent_f": cat(ent_f_l, F_ENT, np.float32),
        "epow_ids": cat(epow_rows_ids, E_CAP, np.int64), "epow_amt": cat(epow_rows_amt, E_CAP, np.float32),
        "epow_n": cat(epow_rows_n, None, np.int64),
        "off_ppow": offs(ppow_cnt), "ppow_ids": cat(ppow_ids_l, None, np.int64), "ppow_amt": cat(ppow_amt_l, None, np.float32),
        "off_orb": offs(orb_cnt), "orb_ids": cat(orb_ids_l, None, np.int64), "orb_f": cat(orb_f_l, F_ORB, np.float32),
        "off_relic": offs(relic_cnt), "relic_ids": cat(relic_ids_l, None, np.int64), "relic_f": cat(relic_f_l, F_RELIC, np.float32),
        "off_pot": offs(pot_cnt), "pot_ids": cat(pot_ids_l, None, np.int64), "pot_f": cat(pot_f_l, F_POT, np.float32),
        "off_map": offs(map_cnt), "map_ids": cat(map_ids_l, None, np.int64), "map_f": cat(map_f_l, F_MAP, np.float32),
        "off_cand": offs(cand_cnt), "cand_ids": cat(cand_ids_l, 6, np.int64), "cand_f": cat(cand_f_l, F_CAND, np.float32),
        "cand_ref": cat(cand_ref_l, 4, np.int64), "clist_cards": cat(clist_c_l, L_CAP, np.int64),
        "clist_toks": cat(clist_t_l, L_CAP, np.int64), "tp": cat(tp_l, None, np.float32),
        "kind": np.array([KIND_IX.get(r["kind"], -1) for r in records], np.int64),
        "a": np.array([r.get("a", 0) for r in records], np.int64),
        "won": np.array([r.get("won", -1) for r in records], np.float32),
        "act_clear": np.array([r.get("act_clear", -1) for r in records], np.float32),
        "reach_act3": np.array([r.get("reach_act3", -1) for r in records], np.float32),
        "floors_left": np.array([r.get("floors_left", nan) for r in records], np.float32),
        "fight_won": np.array([r.get("fight_won", -1) for r in records], np.float32),
        "fight_hp": np.array([r.get("fight_hp", nan) for r in records], np.float32),
        "boss_fight": np.array([r.get("room") == "Boss" for r in records], bool),
        "run_key": np.array([run_key(r.get("run", "")) for r in records], np.float32),
        "n_tokens": n_tok,
        "truncated": np.array([trunc_tot], np.int64),
    }


def _pack_chunk(records: list, vocab: FT.Vocab) -> dict:
    """Encodes a chunk of decisions into ragged arrays + per-decision targets."""
    if records and all(isinstance(r.get("enc"), FT.LazyEnc) for r in records):
        return _pack_lazy_chunk(records)
    trunc = {k: 0 for k in FT.CAPS}
    # A record may carry its encoding from rollout time (encode_one is a pure function of
    # kind/obs/legal, so it is the same object a fresh encode would build).
    decs = [r["enc"] if r.get("enc") is not None
            else FT.encode_one(r["kind"], r["obs"], r["legal"], vocab, trunc) for r in records]
    out = {"ctx_ids": np.array([d.ctx_ids for d in decs], np.int64).reshape(-1, 7),
           "ctx_f": np.array([d.ctx_f for d in decs], np.float32).reshape(-1, FT.F_CTX)}
    for g, fields in GROUPS.items():
        per = [_rows_of(d, g, r) for d, r in zip(decs, records)]
        out[f"off_{g}"] = np.concatenate([[0], np.cumsum([len(p) for p in per])]).astype(np.int64)
        flat = [row for p in per for row in p]
        for j, (name, width, dt) in enumerate(fields):
            if width is None:
                out[name] = np.array([row[j] for row in flat], dt)
            else:
                out[name] = np.array([row[j] for row in flat], dt).reshape(-1, width)
    nan = float("nan")
    out["kind"] = np.array([KIND_IX.get(r["kind"], -1) for r in records], np.int64)
    out["a"] = np.array([r.get("a", 0) for r in records], np.int64)
    for k in ("won", "act_clear", "reach_act3"):
        out[k] = np.array([r.get(k, -1) for r in records], np.float32)
    out["floors_left"] = np.array([r.get("floors_left", nan) for r in records], np.float32)
    out["fight_won"] = np.array([r.get("fight_won", -1) for r in records], np.float32)
    out["fight_hp"] = np.array([r.get("fight_hp", nan) for r in records], np.float32)
    out["boss_fight"] = np.array([r.get("room") == "Boss" for r in records], bool)
    out["run_key"] = np.array([run_key(r.get("run", "")) for r in records], np.float32)
    out["n_tokens"] = np.array([2 + len(d.card_ids) + len(d.ent_ids) + len(d.ppow)
                                + len(d.orb_ids) + len(d.relic_ids) + len(d.pot_ids)
                                + len(d.map_ids) + len(d.cand_ids) for d in decs], np.int64)
    out["truncated"] = np.array([sum(trunc.values())], np.int64)
    return out


def pack(records: list, vocab: FT.Vocab, chunk_size: int = 16384) -> dict:
    """Encodes decisions into ragged arrays + per-decision targets (chunked to bound peak RAM)."""
    if len(records) <= chunk_size:
        return _pack_chunk(records, vocab)
    chunks = []
    for s0 in range(0, len(records), chunk_size):
        sub = records[s0:s0 + chunk_size]
        chunks.append(_pack_chunk(sub, vocab))
        for r in sub:
            e = r.get("enc")
            if isinstance(e, FT.LazyEnc):
                e._d = None
    out = {}
    for k in chunks[0]:
        if k == "truncated":
            out[k] = np.array([sum(int(c[k][0]) for c in chunks)], np.int64)
        elif k.startswith("off_"):
            parts = [chunks[0][k]]
            base = int(parts[0][-1])
            for c in chunks[1:]:
                parts.append(c[k][1:] + base)
                base = int(parts[-1][-1])
            out[k] = np.concatenate(parts)
        else:
            out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    return out


def pack_shard(path: str, vocab_json: str) -> str:
    """Packs one .jsonl.gz shard into a sibling .npz (skipped if already newer)."""
    npz = path.replace(".jsonl.gz", ".npz")
    if os.path.exists(npz) and os.path.getmtime(npz) >= os.path.getmtime(path):
        return npz
    vocab = FT.Vocab(json.load(open(vocab_json)))
    with gzip.open(path, "rt") as fh:
        records = [json.loads(l) for l in fh]
    np.savez(npz + ".tmp.npz", **pack(records, vocab))
    os.replace(npz + ".tmp.npz", npz)
    return npz


class Packed:
    """A loaded pack plus the batch builder."""

    def __init__(self, arrays: dict):
        self.a = arrays
        self.n = len(arrays["kind"])

    @classmethod
    def load(cls, npz: str):
        with np.load(npz) as z:
            return cls({k: z[k] for k in z.files})


def subset_packed(p: Packed, idxs) -> Packed:
    """Vectorized row subsetting of a Packed dataset (no re-encoding, bit-for-bit identical)."""
    ix = np.asarray(idxs, np.int64)
    pa = p.a
    out = {}
    group_fields = {name for fields in GROUPS.values() for name, _, _ in fields}
    off_keys = {f"off_{g}" for g in GROUPS}
    for g, fields in GROUPS.items():
        off = pa[f"off_{g}"]
        starts = off[ix]
        lens = off[ix + 1] - starts
        new_off = np.empty(len(ix) + 1, np.int64)
        new_off[0] = 0
        np.cumsum(lens, out=new_off[1:])
        out[f"off_{g}"] = new_off
        tot = int(new_off[-1])
        if tot > 0:
            base = new_off[:-1]
            src = np.repeat(starts, lens) + (np.arange(tot, dtype=np.int64) - np.repeat(base, lens))
            for name, _, _ in fields:
                out[name] = pa[name][src].copy()
        else:
            for name, width, dt in fields:
                out[name] = np.empty((0, width) if width else (0,), dt)
    for k, v in pa.items():
        if k in group_fields or k in off_keys:
            continue
        if k == "truncated":
            out[k] = np.array([0], np.int64)
        else:
            out[k] = v[ix].copy()
    return Packed(out)


def concat_packed(packed_list: list[Packed]) -> Packed:
    """Fast concatenation of multiple Packed datasets into one Packed (for vectorized make_batch_packed)."""
    non_empty = [p for p in packed_list if p is not None and p.n > 0]
    if not non_empty:
        raise ValueError("concat_packed requires at least one non-empty Packed")
    if len(non_empty) == 1:
        return non_empty[0]
    out = {}
    keys = non_empty[0].a.keys()
    for k in keys:
        if k == "truncated":
            out[k] = np.array([sum(int(p.a[k][0]) for p in non_empty)], np.int64)
        elif k.startswith("off_"):
            parts = [non_empty[0].a[k]]
            base = int(parts[0][-1])
            for p in non_empty[1:]:
                parts.append(p.a[k][1:] + base)
                base = int(parts[-1][-1])
            out[k] = np.concatenate(parts)
        else:
            out[k] = np.concatenate([p.a[k] for p in non_empty], axis=0)
    return Packed(out)


def _ragged_plan(off: np.ndarray, idxs: np.ndarray):
    starts = off[idxs]
    lens = off[idxs + 1] - starts
    n = max(1, int(lens.max())) if len(lens) else 1
    tot = int(lens.sum())
    if tot == 0:
        return n, None, None, None
    dst_b = np.repeat(np.arange(len(idxs), dtype=np.int64), lens)
    base = np.cumsum(lens) - lens
    dst_j = np.arange(tot, dtype=np.int64) - np.repeat(base, lens)
    src = np.repeat(starts, lens) + dst_j
    return n, src, dst_b, dst_j


def make_batch_packed(p: Packed, idxs, need_tgt: bool = True):
    """Vectorized single-Packed batch builder (bit-for-bit identical to make_batch)."""
    ix = np.asarray(idxs, np.int64)
    B = len(ix)
    pa = p.a
    out = {"ctx_ids": pa["ctx_ids"][ix], "ctx_f": pa["ctx_f"][ix]}

    def group(g, specs):
        n, src, db, dj = _ragged_plan(pa[f"off_{g}"], ix)
        mask = np.zeros((B, n), bool)
        if src is not None:
            mask[db, dj] = True
        res = []
        for name, width, dt, fill in specs:
            shape = (B, n, width) if width else (B, n)
            arr = np.zeros(shape, dt) if fill == 0 else np.full(shape, fill, dt)
            if src is not None:
                arr[db, dj] = pa[name][src]
            res.append(arr)
        return res, mask, (n, src, db, dj)

    (out["card_ids"], out["card_f"]), out["card_mask"], _ = group(
        "card", (("card_ids", 7, np.int64, 0), ("card_f", FT.F_CARD, np.float32, 0)))
    (out["ent_ids"], out["ent_f"]), out["ent_mask"], (ne, esrc, edb, edj) = group(
        "ent", (("ent_ids", 3, np.int64, 0), ("ent_f", FT.F_ENT, np.float32, 0)))
    if esrc is not None:
        en = pa["epow_n"][esrc]
        ep = max(1, int(en.max()))
        ep_ids = np.zeros((B, ne, ep), np.int64)
        ep_amt = np.zeros((B, ne, ep), np.float32)
        ep_mask = np.zeros((B, ne, ep), bool)
        ep_ids[edb, edj] = pa["epow_ids"][esrc, :ep]
        ep_amt[edb, edj] = pa["epow_amt"][esrc, :ep]
        ep_mask[edb, edj] = np.arange(ep)[None, :] < en[:, None]
    else:
        ep_ids = np.zeros((B, ne, 1), np.int64)
        ep_amt = np.zeros((B, ne, 1), np.float32)
        ep_mask = np.zeros((B, ne, 1), bool)
    out["epow_ids"], out["epow_amt"], out["epow_mask"] = ep_ids, ep_amt, ep_mask

    (out["ppow_ids"], out["ppow_amt"]), out["ppow_mask"], _ = group(
        "ppow", (("ppow_ids", 0, np.int64, 0), ("ppow_amt", 0, np.float32, 0)))
    (out["orb_ids"], out["orb_f"]), out["orb_mask"], _ = group(
        "orb", (("orb_ids", 0, np.int64, 0), ("orb_f", FT.F_ORB, np.float32, 0)))
    (out["relic_ids"], out["relic_f"]), out["relic_mask"], _ = group(
        "relic", (("relic_ids", 0, np.int64, 0), ("relic_f", FT.F_RELIC, np.float32, 0)))
    (out["pot_ids"], out["pot_f"]), out["pot_mask"], _ = group(
        "pot", (("pot_ids", 0, np.int64, 0), ("pot_f", FT.F_POT, np.float32, 0)))
    (out["map_ids"], out["map_f"]), out["map_mask"], _ = group(
        "map", (("map_ids", 0, np.int64, 0), ("map_f", FT.F_MAP, np.float32, 0)))
    cand_specs = [("cand_ids", 6, np.int64, 0), ("cand_f", FT.F_CAND, np.float32, 0),
                  ("cand_ref", 4, np.int64, -1),
                  ("clist_cards", FT.CAPS["clist"], np.int64, 0),
                  ("clist_toks", FT.CAPS["clist"], np.int64, 0)]
    if need_tgt:
        cand_specs.append(("tp", 0, np.float32, 0))
    cres, out["cand_mask"], _ = group("cand", cand_specs)
    out["cand_ids"], out["cand_f"], out["cand_ref"], cc, ct = cres[:5]
    L = max(1, int(max((cc > 0).sum(-1).max(), (ct > 0).sum(-1).max())))
    out["clist_cards"], out["clist_toks"] = cc[..., :L], ct[..., :L]

    if not need_tgt:
        return out, None
    tgt = {"tp": cres[5]}
    for k in ("kind", "a", "won", "act_clear", "reach_act3", "floors_left", "fight_won",
              "fight_hp", "boss_fight", "n_tokens"):
        tgt[k] = pa[k][ix]
    return out, tgt


def make_batch(items: list) -> dict:
    """items: list of (Packed, index). Returns encode_batch-identical inputs plus targets."""
    B = len(items)
    if B > 0:
        p0 = items[0][0]
        if all(p is p0 for p, _ in items):
            return make_batch_packed(p0, [i for _, i in items], need_tgt=True)
    out = {"ctx_ids": np.stack([p.a["ctx_ids"][i] for p, i in items]),
           "ctx_f": np.stack([p.a["ctx_f"][i] for p, i in items])}

    def slices(g):
        return [(p, p.a[f"off_{g}"][i], p.a[f"off_{g}"][i + 1]) for p, i in items]

    def padded(g, name, width, dt, fill=0):
        sl = slices(g)
        n = max(1, max(e - s for _, s, e in sl))
        shape = (B, n, width) if width else (B, n)
        arr = np.full(shape, fill, dt)
        mask = np.zeros((B, n), bool)
        for b, (p, s, e) in enumerate(sl):
            if e > s:
                arr[b, :e - s] = p.a[name][s:e]
                mask[b, :e - s] = True
        return arr, mask

    out["card_ids"], out["card_mask"] = padded("card", "card_ids", 7, np.int64)
    out["card_f"], _ = padded("card", "card_f", FT.F_CARD, np.float32)
    out["ent_ids"], out["ent_mask"] = padded("ent", "ent_ids", 3, np.int64)
    out["ent_f"], _ = padded("ent", "ent_f", FT.F_ENT, np.float32)
    # Enemy powers: pad the power axis to the batch max, as encode_batch does.
    sl = slices("ent")
    ne = out["ent_ids"].shape[1]
    ep = max(1, max((int(p.a["epow_n"][s:e].max()) if e > s else 0) for p, s, e in sl))
    out["epow_ids"] = np.zeros((B, ne, ep), np.int64)
    out["epow_amt"] = np.zeros((B, ne, ep), np.float32)
    out["epow_mask"] = np.zeros((B, ne, ep), bool)
    for b, (p, s, e) in enumerate(sl):
        if e > s:
            out["epow_ids"][b, :e - s] = p.a["epow_ids"][s:e, :ep]
            out["epow_amt"][b, :e - s] = p.a["epow_amt"][s:e, :ep]
            out["epow_mask"][b, :e - s] = np.arange(ep)[None, :] < p.a["epow_n"][s:e, None]
    out["ppow_ids"], out["ppow_mask"] = padded("ppow", "ppow_ids", 0, np.int64)
    out["ppow_amt"], _ = padded("ppow", "ppow_amt", 0, np.float32)
    out["orb_ids"], out["orb_mask"] = padded("orb", "orb_ids", 0, np.int64)
    out["orb_f"], _ = padded("orb", "orb_f", FT.F_ORB, np.float32)
    out["relic_ids"], out["relic_mask"] = padded("relic", "relic_ids", 0, np.int64)
    out["relic_f"], _ = padded("relic", "relic_f", FT.F_RELIC, np.float32)
    out["pot_ids"], out["pot_mask"] = padded("pot", "pot_ids", 0, np.int64)
    out["pot_f"], _ = padded("pot", "pot_f", FT.F_POT, np.float32)
    out["map_ids"], out["map_mask"] = padded("map", "map_ids", 0, np.int64)
    out["map_f"], _ = padded("map", "map_f", FT.F_MAP, np.float32)
    out["cand_ids"], out["cand_mask"] = padded("cand", "cand_ids", 6, np.int64)
    out["cand_f"], _ = padded("cand", "cand_f", FT.F_CAND, np.float32)
    out["cand_ref"], _ = padded("cand", "cand_ref", 4, np.int64, fill=-1)
    # The candidate lists pad to the batch's longest list, as encode_batch does.
    cc, _ = padded("cand", "clist_cards", FT.CAPS["clist"], np.int64)
    ct, _ = padded("cand", "clist_toks", FT.CAPS["clist"], np.int64)
    L = max(1, int(max(((cc > 0).sum(-1).max()), ((ct > 0).sum(-1).max()))))
    out["clist_cards"], out["clist_toks"] = cc[..., :L], ct[..., :L]

    tgt = {}
    tgt["tp"], _ = padded("cand", "tp", 0, np.float32)
    for k in ("kind", "a", "won", "act_clear", "reach_act3", "floors_left", "fight_won",
              "fight_hp", "boss_fight", "n_tokens"):
        tgt[k] = np.array([p.a[k][i] for p, i in items])
    return out, tgt
