"""The unified network: one transformer for every decision in a run.

Tokens: [CLS] [CTX] cards ents player-powers orbs relics potions map-points candidates.
No positional encoding: every group is a set (the draw pile is a multiset), and order is
carried only where it matters as a feature (orb position).

Each candidate's embedding is built from its own features PLUS the embeddings of the tokens it
acts on (its card, its target, its map point, its potion). So "play Strike at the Vulnerable
enemy" starts from the same Strike and enemy tokens the state holds, and then attends to
everything else: a card reward option can look at the deck it would join.

Heads, all from the final layer:
  policy      one logit per candidate token (masked at padding)
  value       logit of P(win | state). The objective is win-only (docs/CAPABILITIES.md, sec. 0)
  aux         fight_win, fight_hp_loss, act_clear, reach_act3, floors_left. Predicted, never
              rewarded; dense supervision for the trunk while wins are rare

Shape: WIDE and shallow (d=512, prelude 1 / core 2 / coda 1), with depth from looping the core.
Looped models match same-depth plain stacks on multi-step reasoning (Saunshi et al., ICLR 2025),
so unique parameters go to width. But a loop costs the same compute as the depth it replaces
(measured: d512 1/2/1 looped x3 is 1.5x slower than a plain d384 x8 with equal parameters), so
the default is ONE pass, the fastest configuration measured, and loops are spent only where the
decision warrants it.

``loop`` passed to forward() overrides the configured count, per call. Under PPO the count must
be a fixed function of the state (e.g. by room type), identical at rollout and update, or the
importance ratio compares two different policies. Supervised distillation can sample it
randomly, which trains the net to work at any depth.
"""
from __future__ import annotations

import threading
import weakref

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import features as FT

# Held by graph captures and the torch.compile they trigger (graphrun.py), and by every eager
# forward: while one thread compiles, torch.fx patches nn.Module.__call__ for ALL threads, and
# an eager forward on another thread then fails ("module is not installed as a submodule", M12:
# a fight search on the main thread while a rollout thread compiled)
GRAPH_LOCK = threading.RLock()

AUX_HEADS = ("fight_win", "fight_hp_loss", "act_clear", "reach_act3", "floors_left")
FIGHT_AUX_HEADS = ("fight_win", "fight_hp_loss")
SEGMENTS = ("cls", "ctx", "card", "ent", "ppow", "orb", "relic", "pot", "map", "cand")
_EMBED_KEYS = (
    "ctx_ids", "ctx_f", "card_ids", "card_f", "card_mask",
    "ent_ids", "ent_f", "ent_mask", "epow_ids", "epow_amt", "epow_mask",
    "ppow_ids", "ppow_amt", "ppow_mask", "orb_ids", "orb_f", "orb_mask",
    "relic_ids", "relic_f", "relic_mask", "pot_ids", "pot_f", "pot_mask",
    "map_ids", "map_f", "map_mask",
    "cand_ids", "cand_f", "cand_mask", "cand_ref", "clist_cards", "clist_toks",
)


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class _RMSNorm(nn.Module):
    """RMSNorm casting weight to input dtype so bf16 autocast hits the fused kernel without warnings."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _SwiGLUBlock(nn.Module):
    """Pre-RMSNorm + QK-Norm + SwiGLU transformer block (parameter-matched to 4x GELU),
    with optional bounded AdaRMSNorm/FiLM conditioning and value-residual (v_first) mixing."""

    def __init__(self, d: int, heads: int, ff_mult: int = 4, dropout: float = 0.0,
                 film_cond: bool = False, val_res: bool = False):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.dropout = float(dropout)
        self.n1 = _RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = _RMSNorm(self.hd)
        self.kn = _RMSNorm(self.hd)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = _RMSNorm(d)
        ff = max(64, (int(d * ff_mult * 2 / 3) // 64) * 64)
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)
        if film_cond:
            self.ada_proj = nn.Linear(d, 2 * d, bias=False)
            nn.init.zeros_(self.ada_proj.weight)
        else:
            self.ada_proj = None
        if val_res:
            # Convex blend gate sigmoid(-3.0) ~= 0.047 at init, strictly bounded in (0, 1)
            self.v_res_gate = nn.Parameter(torch.full((heads,), -3.0))
        else:
            self.v_res_gate = None

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor,
                cond: torch.Tensor | None = None,
                v_first: torch.Tensor | None = None,
                return_v: bool = False):
        B, N, D = x.shape
        if cond is not None and self.ada_proj is not None:
            s1, s2 = (0.5 * torch.tanh(self.ada_proj(cond))).unsqueeze(1).chunk(2, dim=-1)
            h1 = self.n1(x) * (1.0 + s1.to(x.dtype))
        else:
            h1, s2 = self.n1(x), None
        q, k, v = self.qkv(h1).view(B, N, 3, self.heads, self.hd).unbind(2)
        q = self.qn(q).transpose(1, 2)
        k = self.kn(k).transpose(1, 2)
        v = v.transpose(1, 2)
        v_raw = v if return_v else None
        if v_first is not None and self.v_res_gate is not None:
            alpha = torch.sigmoid(self.v_res_gate).view(1, -1, 1, 1).to(v.dtype)
            v = (1.0 - alpha) * v + alpha * v_first.to(v.dtype)
        dp = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        h2 = self.n2(x) * (1.0 + s2.to(x.dtype)) if s2 is not None else self.n2(x)
        g, u = self.w12(h2).chunk(2, dim=-1)
        out = x + self.w3(F.silu(g) * u)
        return (out, v_raw) if return_v else out


# Compiled callables stored off-module so copy.deepcopy(net) and state_dict() stay untouched.
_COMPILED_TRUNKS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_COMPILED_EMBEDS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_COMPILED_HEADS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


# --text-emb: the entity tables with game text (UnifiedNet attribute prefix -> text_emb.py table)
TEXT_FILE_KEYS = {"card": "cards", "relic": "relics", "power": "powers", "potion": "potions", "monster": "monsters",
                  "ench": "enchantments", "affl": "afflictions", "orb": "orbs"}
TEXT_TABLES = tuple(TEXT_FILE_KEYS)


class UnifiedNet(nn.Module):
    def __init__(self, sizes: dict, d: int = 512, heads: int = 8, prelude: int = 1,
                 core: int = 2, coda: int = 1, loop: int = 1, ff_mult: int = 4,
                 dropout: float = 0.0, text_dim: int = 0, emb_init_std: float = 0.05,
                 text_init_std: float = 0.0, unpool_epow: bool = False,
                 block_type: str = "legacy", val_bins: int = 1,
                 shared_text_proj: bool = False, ent_slot_emb: bool = False,
                 rel_policy: bool = False, loop_cond: bool = False,
                 split_readout: bool = False, cand_attn: bool = False,
                 cand_xattn: bool = False, film_cond: bool = False,
                 mlp_num: bool = False, val_xattn: bool = False,
                 rel_attn_bias: bool = False, film_boss: bool = False,
                 cand_rel_bias: bool = False, val_res: bool = False,
                 deck_summary: bool = False,
                 combat_summary: bool = False,
                 doom_power_idx: int = 63):
        super().__init__()
        self.cfg = dict(d=d, heads=heads, prelude=prelude, core=core, coda=coda, loop=loop,
                        ff_mult=ff_mult, dropout=dropout)
        if text_dim:
            self.cfg["text_dim"] = text_dim
        if unpool_epow:
            self.cfg["unpool_epow"] = True
        if block_type != "legacy":
            self.cfg["block_type"] = block_type
        if val_bins > 1:
            self.cfg["val_bins"] = int(val_bins)
        if shared_text_proj and text_dim:
            self.cfg["shared_text_proj"] = True
        if ent_slot_emb:
            self.cfg["ent_slot_emb"] = True
        if rel_policy:
            self.cfg["rel_policy"] = True
        if loop_cond:
            self.cfg["loop_cond"] = True
        if split_readout:
            self.cfg["split_readout"] = True
        if cand_attn:
            self.cfg["cand_attn"] = True
        if cand_xattn:
            self.cfg["cand_xattn"] = True
        if film_cond:
            self.cfg["film_cond"] = True
        if mlp_num:
            self.cfg["mlp_num"] = True
        if val_xattn:
            self.cfg["val_xattn"] = True
        if rel_attn_bias:
            self.cfg["rel_attn_bias"] = True
        if film_boss:
            self.cfg["film_boss"] = True
        if cand_rel_bias:
            self.cfg["cand_rel_bias"] = True
        if val_res:
            self.cfg["val_res"] = True
        if deck_summary:
            self.cfg["deck_summary"] = True
        if combat_summary:
            self.cfg["combat_summary"] = True
            self.cfg["doom_power_idx"] = int(doom_power_idx)
        self.unpool_epow = bool(unpool_epow)
        self.block_type = str(block_type)
        self.val_bins = int(val_bins)
        self.shared_text_proj = bool(shared_text_proj and text_dim)
        self.ent_slot_emb = bool(ent_slot_emb)
        self.rel_policy = bool(rel_policy)
        self.loop_cond = bool(loop_cond)
        self.split_readout = bool(split_readout)
        self.cand_attn = bool(cand_attn)
        self.cand_xattn = bool(cand_xattn)
        self.film_cond = bool(film_cond)
        self.mlp_num = bool(mlp_num)
        self.val_xattn = bool(val_xattn)
        self.rel_attn_bias = bool(rel_attn_bias)
        self.film_boss = bool(film_boss)
        self.cand_rel_bias = bool(cand_rel_bias)
        self.val_res = bool(val_res)
        self.deck_summary = bool(deck_summary)
        self.combat_summary = bool(combat_summary)
        self.doom_power_idx = int(doom_power_idx)
        self.heads = int(heads)
        self.hd = d // int(heads)
        if self.block_type not in ("legacy", "swiglu"):
            raise ValueError(f"block_type {block_type!r}")
        self.sizes = dict(sizes)
        self._register_load_state_dict_pre_hook(self._widen_old_inputs)
        self._register_load_state_dict_pre_hook(self._add_text_inputs)
        self.d = d

        def E(n):
            emb = nn.Embedding(max(2, int(n)), d)
            nn.init.normal_(emb.weight, mean=0.0, std=emb_init_std)
            return emb

        # Shared entity tables: the same card/relic/power/potion embedding everywhere.
        self.card_emb = E(sizes["cards"])
        self.ench_emb = E(sizes["enchantments"])
        self.affl_emb = E(sizes.get("afflictions", 2))
        self.ctype_emb = E(sizes["card_types"] + 1)
        self.rarity_emb = E(sizes["card_rarities"] + 1)
        self.target_emb = E(sizes["target_types"] + 1)
        self.loc_emb = E(FT.N_LOC)
        self.monster_emb = E(sizes["monsters"])
        self.side_emb = E(3)
        self.power_emb = E(sizes["powers"])
        self.orb_emb = E(sizes.get("orbs", 2))
        self.relic_emb = E(sizes["relics"])
        self.potion_emb = E(sizes["potions"])
        self.map_emb = E(FT.POINT_TYPES + 2)
        self.tok_emb = E(FT.TOKENS)
        self.dkind_emb = E(len(FT.DKINDS) + 1)
        self.char_emb = E(len(FT.CHARACTERS) + 1)
        self.room_emb = E(sizes.get("room_types", 9) + 1)
        self.boss_emb = E(sizes.get("encounters", 2))
        self.act_emb = E(6)
        self.phase_emb = E(sizes.get("turn_phases", 6) + 1)
        self.akind_emb = E(len(FT.AKINDS) + 1)
        # --text-emb (text_emb.py): each entity's game text, embedded once by a frozen sentence encoder, enters
        # beside its learned ID embedding through a projection that starts at zero (the model computes exactly
        # what it did before until training moves it). The tables are buffers: saved with the model, never trained.
        self.text_tables = TEXT_TABLES if text_dim else ()
        if self.shared_text_proj:
            self.text_proj = nn.Linear(text_dim, d, bias=False)
            if text_init_std > 0:
                nn.init.normal_(self.text_proj.weight, mean=0.0, std=text_init_std)
            else:
                nn.init.zeros_(self.text_proj.weight)
        for t in self.text_tables:
            emb = getattr(self, f"{t}_emb")
            emb.text_name = t
            self.register_buffer(f"{t}_text", torch.zeros(emb.num_embeddings, text_dim))
            if not self.shared_text_proj:
                proj = nn.Linear(text_dim, d, bias=False)
                if text_init_std > 0:
                    nn.init.normal_(proj.weight, mean=0.0, std=text_init_std)
                else:
                    nn.init.zeros_(proj.weight)
                setattr(self, f"{t}_tproj", proj)

        def _num_proj(fin: int, hid: int = 128):
            if not self.mlp_num:
                return nn.Linear(fin, d)
            m = nn.Sequential(nn.Linear(fin, hid), nn.SiLU(), nn.Linear(hid, d))
            nn.init.normal_(m[2].weight, mean=0.0, std=1.0 / (hid ** 0.5))
            nn.init.zeros_(m[2].bias)
            return m

        self.ctx_proj = _num_proj(FT.F_CTX, 128)
        self.deck_proj = _num_proj(16, 64) if self.deck_summary else None
        self.combat_sum_proj = _num_proj(16, 64) if self.combat_summary else None
        self.doom_ent_proj = _num_proj(3, 32) if self.combat_summary else None
        self.card_proj = _num_proj(FT.F_CARD, 256)
        self.ent_proj = _num_proj(FT.F_ENT, 128)
        self.pow_amt = _num_proj(1, 64)
        self.orb_proj = _num_proj(FT.F_ORB, 64)
        self.relic_proj = _num_proj(FT.F_RELIC, 128)
        self.pot_proj = _num_proj(FT.F_POT, 64)
        self.map_proj = _num_proj(FT.F_MAP, 64)
        self.cand_proj = _num_proj(FT.F_CAND, 256)
        # What a candidate borrows from the tokens it refers to passes through its own map, so
        # "this is my card" and "this card is in my hand" are not the same vector.
        self.ref_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])
        self.seg = nn.Parameter(torch.randn(len(SEGMENTS), d) * 0.10)
        if self.split_readout:
            # 4 prefix tokens: [VAL], [FIGHT], [REG0], [REG1]
            self.prefix_toks = nn.Parameter(torch.randn(4, d) * 0.10)
        else:
            self.cls = nn.Parameter(torch.randn(d) * 0.10)
        if self.ent_slot_emb:
            self.ent_slot = E(FT.CAPS["ents"])
        if self.unpool_epow:
            self.epow_seg = nn.Parameter(torch.randn(d) * 0.10)
            self.epow_ent_proj = nn.Linear(d, d)
        self.in_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)

        def layer(use_val_res: bool = False):
            if self.block_type == "swiglu":
                return _SwiGLUBlock(d, heads, ff_mult=ff_mult, dropout=dropout,
                                    film_cond=self.film_cond, val_res=use_val_res)
            return nn.TransformerEncoderLayer(d, heads, d * ff_mult, dropout=dropout,
                                              activation="gelu", batch_first=True,
                                              norm_first=True)
        # prelude[0] produces v_first when val_res=True; all subsequent layers consume it
        self.prelude = nn.ModuleList([layer(use_val_res=(self.val_res and i > 0)) for i in range(prelude)])
        self.core = nn.ModuleList([layer(use_val_res=self.val_res) for _ in range(core)])
        self.coda = nn.ModuleList([layer(use_val_res=self.val_res) for _ in range(coda)])
        if self.rel_attn_bias:
            # 11 segments (prefix, ctx, card, ent, epow, ppow, orb, relic, pot, map, cand) -> (H, 11, 11)
            # Stored as a dense parameter (not nn.Embedding) so backward uses pure GEMM instead of atomicAdd.
            self.rel_seg_bias = nn.Parameter(torch.zeros(self.heads, 11, 11))
            self.rel_ent_w = nn.Parameter(torch.zeros(self.heads))
            self.rel_card_w = nn.Parameter(torch.zeros(self.heads))
        if self.loop_cond:
            self.loop_step_emb = nn.Embedding(8, d)
            nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.02)
            self.loop_gate = nn.Linear(d, d)
            nn.init.normal_(self.loop_gate.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.loop_gate.bias, -1.5)
        self.out_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)

        if self.rel_policy:
            self.post_ref_proj = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(4)])
            self.cand_rel_proj = nn.Linear(d, d, bias=False)
            self.cand_ctx_proj = nn.Linear(d, d, bias=False)
            for m_ in (*self.post_ref_proj, self.cand_rel_proj, self.cand_ctx_proj):
                nn.init.normal_(m_.weight, mean=0.0, std=0.1 / (d ** 0.5))
            self.rel_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)
        if self.cand_xattn:
            self.cand_xattn_q = nn.Linear(d, d, bias=False)
            self.cand_xattn_kv = nn.Linear(d, 2 * d, bias=False)
            self.cand_xattn_qn = _RMSNorm(self.hd)
            self.cand_xattn_kn = _RMSNorm(self.hd)
            self.cand_xattn_proj = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.cand_xattn_proj.weight, mean=0.0, std=0.1 / (d ** 0.5))
            self.cand_xattn_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)
            # Lightweight candidate SwiGLU FFN (after cand_attn) for nonlinear candidate comparison
            self.cand_ffn_w12 = nn.Linear(d, 2 * d, bias=False)
            self.cand_ffn_w3 = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.cand_ffn_w3.weight, mean=0.0, std=0.1 / (d ** 0.5))
            self.cand_ffn_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)
            if self.cand_rel_bias:
                self.cx_seg_bias = nn.Parameter(torch.zeros(self.heads, 11))
                self.cx_ent_w = nn.Parameter(torch.zeros(self.heads))
                self.cx_card_w = nn.Parameter(torch.zeros(self.heads))
        if self.cand_attn:
            self.cand_attn_qkv = nn.Linear(d, 3 * d, bias=False)
            self.cand_attn_qn = _RMSNorm(self.hd)
            self.cand_attn_kn = _RMSNorm(self.hd)
            self.cand_attn_proj = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.cand_attn_proj.weight, mean=0.0, std=0.1 / (d ** 0.5))
            self.cand_attn_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)
            if self.cand_rel_bias:
                self.ca_card_w = nn.Parameter(torch.zeros(self.heads))
                self.ca_ent_w = nn.Parameter(torch.zeros(self.heads))
                self.ca_self_w = nn.Parameter(torch.zeros(self.heads))
        if self.val_xattn:
            self.val_xattn_q = nn.Parameter(torch.randn(2, d) * 0.02)
            self.val_xattn_qproj = nn.Linear(d, d, bias=False)
            self.val_xattn_kv = nn.Linear(d, 2 * d, bias=False)
            self.val_xattn_qn = _RMSNorm(self.hd)
            self.val_xattn_kn = _RMSNorm(self.hd)
            self.val_xattn_proj = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.val_xattn_proj.weight, mean=0.0, std=0.1 / (d ** 0.5))
            self.val_xattn_norm = _RMSNorm(d) if self.block_type == "swiglu" else nn.LayerNorm(d)

        self.policy_head = _mlp(d, d, 1)
        self.value_head = _mlp(d, d, self.val_bins)
        if self.val_bins > 1:
            self.register_buffer("val_bin_centers", torch.linspace(0.0, 1.0, self.val_bins))
        nn.init.normal_(self.policy_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        nn.init.normal_(self.value_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.value_head[-1].bias)
        self.aux = nn.ModuleDict({k: _mlp(d, d, 1) for k in AUX_HEADS})
        self.detach_heads = False
        self.skip_val_aux = False

    @staticmethod
    def _widen_old_inputs(state_dict, prefix, *_):
        """Checkpoints from before the relic status features have a narrower relic_proj; the new input columns get
        zero weights, so such a model computes exactly what it did before."""
        k = prefix + "relic_proj.weight"
        w = state_dict.get(k)
        if w is not None and w.shape[1] < FT.F_RELIC:
            state_dict[k] = torch.cat([w, w.new_zeros(w.shape[0], FT.F_RELIC - w.shape[1])], 1)

    def _add_text_inputs(self, state_dict, prefix, *_):
        """A checkpoint from before --text-emb (or the init model of a text run) has no text projections or
        tables: they keep this module's own (zero projections; tables as load_text filled them)."""
        if self.shared_text_proj:
            state_dict.setdefault(prefix + "text_proj.weight", self.text_proj.weight.detach().clone())
        for t in self.text_tables:
            state_dict.setdefault(prefix + f"{t}_text", getattr(self, f"{t}_text").detach().clone())
            if not self.shared_text_proj:
                state_dict.setdefault(prefix + f"{t}_tproj.weight", getattr(self, f"{t}_tproj").weight.detach().clone())

    def load_text(self, path: str):
        """Fills the text tables from a text_emb.py file (rows by vocab id; a table longer than the file keeps zeros)."""
        z = np.load(path)
        for t in self.text_tables:
            src, buf = z[TEXT_FILE_KEYS[t]], getattr(self, f"{t}_text")
            n = min(len(src), buf.shape[0])
            buf.zero_()
            buf[:n] = torch.as_tensor(src[:n], dtype=buf.dtype, device=buf.device)

    # ---------------------------------------------------------------------------------------

    @staticmethod
    def _ix(t, emb):
        """Clamps ids into the table. An out-of-range gather is an opaque GPU fault on ROCm."""
        return t.clamp(0, emb.num_embeddings - 1)

    def _build_fused_tables(self) -> dict:
        """Pre-fuses ID + text-projected embeddings once per vocab table (1,419 total rows vs ~65k tokens/batch)."""
        if not self.text_tables:
            return {}
        if self.shared_text_proj:
            bufs = [getattr(self, f"{t}_text") for t in self.text_tables]
            proj_all = self.text_proj(torch.cat(bufs, dim=0))
            sizes = [buf.shape[0] for buf in bufs]
            splits = proj_all.split(sizes, dim=0)
            return {t: getattr(self, f"{t}_emb").weight + sp for t, sp in zip(self.text_tables, splits)}
        return {t: getattr(self, f"{t}_emb").weight + getattr(self, f"{t}_tproj")(getattr(self, f"{t}_text"))
                for t in self.text_tables}

    def _e(self, emb, t, fused: dict | None = None):
        ix = self._ix(t, emb)
        name = getattr(emb, "text_name", None)
        if name is None:
            return emb(ix)
        if fused is not None and name in fused:
            return F.embedding(ix, fused[name])
        txt = getattr(self, f"{name}_text")[ix]
        proj = self.text_proj(txt) if self.shared_text_proj else getattr(self, f"{name}_tproj")(txt)
        return emb(ix) + proj

    def _gather(self, tokens, ref):
        """tokens (B,N,d), ref (B,A) with -1 = none -> (B,A,d), zero where ref < 0."""
        n = tokens.shape[1]
        idx = ref.clamp(0, max(0, n - 1)).unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
        g = tokens.gather(1, idx)
        return g * ((ref >= 0) & (ref < n)).unsqueeze(-1).to(g.dtype)

    @staticmethod
    def _gather_packed(h, off, ref, cnt):
        """Gather packed tokens at off[b] + ref[b, a] where 0 <= ref < cnt[b], else 0."""
        n = h.shape[1]
        valid = (ref >= 0) & (ref < cnt.unsqueeze(1))
        pos = (off.unsqueeze(1) + ref.clamp(min=0)).clamp(0, max(0, n - 1))
        g = h.gather(1, pos.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return g * valid.unsqueeze(-1).to(g.dtype)

    @staticmethod
    def _deck_summary_feats(card_ids: torch.Tensor, card_f: torch.Tensor, card_mask: torch.Tensor) -> torch.Tensor:
        """Computes 16 exact deck-composition aggregates from owned card tokens (loc in 1..5)."""
        loc = card_ids[..., 6]
        owned = card_mask & (loc >= FT.LOC_HAND) & (loc <= FT.LOC_DECK)
        raw_n = torch.expm1(card_f[..., -1].float().clamp(0.0, 6.0)).clamp(min=1.0)
        cnt = torch.where(owned, raw_n, torch.zeros_like(raw_n))
        tot_raw = cnt.sum(dim=1)
        tot = tot_raw.clamp(min=1.0)
        ctype = card_ids[..., 3]
        rarity = card_ids[..., 4]
        cf = card_f.float()
        known_play = (cf[..., 25] > 0.5) & (cf[..., 24] <= 0.5)
        k_cnt = cnt * known_play.float()
        k_tot = k_cnt.sum(dim=1).clamp(min=1.0)
        cost_n = cf[..., 23]
        return torch.stack((
            torch.log1p(tot_raw) / 4.0,
            (cnt * (ctype == 2).float()).sum(1) / tot,
            (cnt * (ctype == 3).float()).sum(1) / tot,
            (cnt * (ctype == 4).float()).sum(1) / tot,
            (cnt * ((ctype == 5) | (ctype == 6)).float()).sum(1) / tot,
            (cnt * (rarity == 2).float()).sum(1) / tot,
            (cnt * ((rarity >= 4) & (rarity <= 6)).float()).sum(1) / tot,
            (cnt * (cf[..., 0] > 0.5).float()).sum(1) / tot,
            (k_cnt * cost_n).sum(1) / k_tot,
            (k_cnt * (cost_n <= 0.05).float()).sum(1) / k_tot,
            (k_cnt * (cost_n >= 0.60).float()).sum(1) / k_tot,
            (cnt * (cf[..., 9] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 10] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 12] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 14] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 24] > 0.5).float()).sum(1) / tot,
        ), dim=-1)

    @staticmethod
    def _combat_class_summary_feats(ctx_f: torch.Tensor, card_ids: torch.Tensor, card_f: torch.Tensor,
                                    card_mask: torch.Tensor, ent_ids: torch.Tensor, ent_f: torch.Tensor,
                                    ent_mask: torch.Tensor, epow_ids: torch.Tensor, epow_amt: torch.Tensor,
                                    epow_mask: torch.Tensor, doom_power_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU-native Osty-soak, Doom-lethal, and extended class-deck aggregates (zero protocol change).
        Returns (ctx_extra (B, 16), ent_doom_extra (B, E, 3))."""
        ent_hp = torch.expm1(ent_f[..., 0].float().clamp(0.0, 10.0))
        ent_mx = torch.expm1(ent_f[..., 1].float().clamp(0.0, 10.0))
        is_alive = ent_mask & (ent_f[..., 4].float() > 0.5)
        is_enemy_alive = is_alive & (ent_ids[..., 2] == 1)
        is_ally_alive = is_alive & (ent_ids[..., 2] == 2)
        is_doom = epow_mask & (epow_ids == doom_power_idx)
        doom_amt = torch.where(is_doom, torch.expm1(epow_amt.float().clamp(0.0, 10.0)),
                               torch.zeros_like(epow_amt, dtype=torch.float32)).sum(dim=-1)
        doom_frac = torch.where(is_enemy_alive, (doom_amt / ent_hp.clamp(min=1.0)).clamp(0.0, 1.5),
                                torch.zeros_like(doom_amt))
        is_doomed_lethal = (is_enemy_alive & (doom_amt >= ent_hp) & (doom_amt > 0.0)).float()
        ent_doom = torch.stack((
            doom_frac,
            is_doomed_lethal,
            torch.where(is_enemy_alive, torch.log1p(doom_amt) / 5.0, torch.zeros_like(doom_amt)),
        ), dim=-1)

        in_c = (ctx_f[:, 18].float() > 0.5).float()
        ally_hp = torch.where(is_ally_alive, ent_hp, torch.zeros_like(ent_hp)).sum(dim=1)
        ally_mx = torch.where(is_ally_alive, ent_mx, torch.zeros_like(ent_mx)).sum(dim=1)
        p_hp = torch.expm1(ctx_f[:, 0].float().clamp(0.0, 10.0)).clamp(min=1.0)
        p_blk = torch.expm1(ctx_f[:, 3].float().clamp(0.0, 10.0))
        inc = torch.expm1(ctx_f[:, 19].float().clamp(0.0, 10.0))
        net_unblk_osty = ((inc - p_blk - ally_hp).clamp(min=0.0) / p_hp).clamp(0.0, 3.0)
        osty_soak_frac = (ally_hp / inc.clamp(min=1.0)).clamp(0.0, 1.0) * (inc > 0.5).float()
        n_alive_e = is_enemy_alive.float().sum(dim=1)
        n_doomed_e = is_doomed_lethal.sum(dim=1)
        n_need_kill_e = (n_alive_e - n_doomed_e).clamp(min=0.0)

        loc = card_ids[..., 6]
        owned = card_mask & (loc >= FT.LOC_HAND) & (loc <= FT.LOC_DECK)
        raw_n = torch.expm1(card_f[..., -1].float().clamp(0.0, 6.0)).clamp(min=1.0)
        cnt = torch.where(owned, raw_n, torch.zeros_like(raw_n))
        tot = cnt.sum(dim=1).clamp(min=1.0)
        cf = card_f.float()
        ctx_extra = torch.stack((
            in_c * (torch.log1p(ally_hp) / 4.0),
            in_c * (torch.log1p(ally_mx) / 4.0),
            in_c * (ally_hp > 0.5).float(),
            in_c * net_unblk_osty,
            in_c * osty_soak_frac,
            in_c * (n_doomed_e / 5.0),
            in_c * (n_need_kill_e / 5.0),
            in_c * (n_doomed_e > 0.5).float(),
            (cnt * (cf[..., 18] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 20] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 17] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 19] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 13] > 0.0).float()).sum(1) / tot,
            (cnt * (cf[..., 2] > 0.5).float()).sum(1) / tot,
            (cnt * (cf[..., 6] > 0.5).float()).sum(1) / tot,
            (cnt * (cf[..., 7] > 0.5).float()).sum(1) / tot,
        ), dim=-1)
        return ctx_extra, ent_doom

    def _embed_tensors(self, ctx_ids, ctx_f, card_ids, card_f, card_mask,
                       ent_ids, ent_f, ent_mask, epow_ids, epow_amt, epow_mask,
                       ppow_ids, ppow_amt, ppow_mask, orb_ids, orb_f, orb_mask,
                       relic_ids, relic_f, relic_mask, pot_ids, pot_f, pot_mask,
                       map_ids, map_f, map_mask,
                       cand_ids, cand_f, cand_mask, cand_ref, clist_cards, clist_toks,
                       pack_n: int | None):
        B = ctx_ids.shape[0]
        fused = self._build_fused_tables()
        ci = ctx_ids
        ctx = (self._e(self.dkind_emb, ci[:, 0], fused) + self._e(self.char_emb, ci[:, 1], fused)
               + self._e(self.room_emb, ci[:, 2], fused) + self._e(self.boss_emb, ci[:, 3], fused)
               + self._e(self.tok_emb, ci[:, 4], fused) + self._e(self.act_emb, ci[:, 5], fused)
               + self._e(self.phase_emb, ci[:, 6], fused) + self.ctx_proj(ctx_f))
        if self.deck_summary and self.deck_proj is not None:
            ctx = ctx + self.deck_proj(self._deck_summary_feats(card_ids, card_f, card_mask).to(ctx_f.dtype))
        ent_doom_extra = None
        if self.combat_summary and self.combat_sum_proj is not None and self.doom_ent_proj is not None:
            cs_ctx, cs_ent = self._combat_class_summary_feats(
                ctx_f, card_ids, card_f, card_mask, ent_ids, ent_f, ent_mask,
                epow_ids, epow_amt, epow_mask, self.doom_power_idx)
            ctx = ctx + self.combat_sum_proj(cs_ctx.to(ctx_f.dtype))
            ent_doom_extra = self.doom_ent_proj(cs_ent.to(ent_f.dtype))

        k = card_ids
        cards = (self._e(self.card_emb, k[..., 0], fused) + self._e(self.ench_emb, k[..., 1], fused)
                 + self._e(self.affl_emb, k[..., 2], fused) + self._e(self.ctype_emb, k[..., 3], fused)
                 + self._e(self.rarity_emb, k[..., 4], fused) + self._e(self.target_emb, k[..., 5], fused)
                 + self._e(self.loc_emb, k[..., 6], fused) + self.card_proj(card_f))

        pw = self._e(self.power_emb, epow_ids, fused) + self.pow_amt(epow_amt.unsqueeze(-1))
        e = ent_ids
        ents_base = (self._e(self.monster_emb, e[..., 0], fused) + self._e(self.tok_emb, e[..., 1], fused)
                     + self._e(self.side_emb, e[..., 2], fused) + self.ent_proj(ent_f))
        if ent_doom_extra is not None:
            ents_base = ents_base + ent_doom_extra
        slot = None
        if self.ent_slot_emb:
            ne = e.shape[1]
            slot = self.ent_slot(torch.arange(ne, device=e.device).clamp(max=self.ent_slot.num_embeddings - 1))
            ents_base = ents_base + slot.unsqueeze(0)
        if self.unpool_epow:
            ents = ents_base
            ep = pw + self.epow_ent_proj(ents_base).unsqueeze(2)
            if slot is not None:
                ep = ep + slot.unsqueeze(0).unsqueeze(2)
            epow_toks = ep.reshape(B, -1, self.d) + self.epow_seg
            epow_keep = (epow_mask & ent_mask.unsqueeze(-1)).reshape(B, -1)
        else:
            m = epow_mask.unsqueeze(-1).to(pw.dtype)
            epool = (pw * m).sum(2) / m.sum(2).clamp(min=1.0)
            ents = ents_base + epool

        ppow = self._e(self.power_emb, ppow_ids, fused) + self.pow_amt(ppow_amt.unsqueeze(-1))
        orbs = self._e(self.orb_emb, orb_ids, fused) + self.orb_proj(orb_f)
        relics = self._e(self.relic_emb, relic_ids, fused) + self.relic_proj(relic_f)
        pots = self._e(self.potion_emb, pot_ids, fused) + self.pot_proj(pot_f)
        maps = self._e(self.map_emb, map_ids, fused) + self.map_proj(map_f)

        a = cand_ids
        lc = clist_cards
        lt = clist_toks
        lcm = (lc > 0).unsqueeze(-1).to(cards.dtype)
        ltm = (lt > 0).unsqueeze(-1).to(cards.dtype)
        lpool = ((self._e(self.card_emb, lc, fused) * lcm).sum(2) / lcm.sum(2).clamp(min=1.0)
                 + (self._e(self.tok_emb, lt, fused) * ltm).sum(2) / ltm.sum(2).clamp(min=1.0))
        ref = cand_ref
        cand = (self._e(self.akind_emb, a[..., 0], fused) + self._e(self.tok_emb, a[..., 1], fused)
                + self._e(self.card_emb, a[..., 2], fused) + self._e(self.potion_emb, a[..., 3], fused)
                + self._e(self.relic_emb, a[..., 4], fused) + self._e(self.map_emb, a[..., 5], fused)
                + self.cand_proj(cand_f) + lpool
                + self.ref_proj[0](self._gather(cards, ref[..., 0]))
                + self.ref_proj[1](self._gather(ents, ref[..., 1]))
                + self.ref_proj[2](self._gather(maps, ref[..., 2]))
                + self.ref_proj[3](self._gather(pots, ref[..., 3])))

        if self.split_readout:
            prefix = self.prefix_toks.unsqueeze(0).expand(B, -1, -1)
            n_pre = 5
        else:
            prefix = self.cls.expand(B, 1, -1)
            n_pre = 2
        groups = [prefix, ctx.unsqueeze(1), cards, ents, ppow, orbs, relics, pots, maps, cand]
        masks = [torch.ones(B, n_pre, dtype=torch.bool, device=ci.device), card_mask,
                 ent_mask, ppow_mask, orb_mask, relic_mask, pot_mask, map_mask, cand_mask]
        seg_toks = [g + self.seg[i] for i, g in enumerate(groups)]
        if self.unpool_epow:
            # Insert unpooled enemy-power tokens right after ents (before cand, keeping cand_start intact)
            seg_toks.insert(4, epow_toks)
            masks.insert(3, epow_keep)
        toks = torch.cat(seg_toks, 1)
        keep = torch.cat(masks, 1)
        # Where each row's candidates start once padding is squeezed out: every real token
        # before the candidate group.
        cand_start = toks.shape[1] - cand.shape[1]
        cand_off = keep[:, :cand_start].sum(1)
        meta = None
        if self.rel_attn_bias or (self.cand_rel_bias and self.cand_xattn):
            dev_m = ci.device
            # 11 segment IDs: 0=prefix, 1=ctx, 2=card, 3=ent, 4=epow, 5=ppow, 6=orb, 7=relic, 8=pot, 9=map, 10=cand
            seg_ids_order = ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] if self.unpool_epow
                             else [0, 1, 2, 3, 5, 6, 7, 8, 9, 10])
            m_seg = torch.cat([torch.full((B, g_.shape[1]), sid, dtype=torch.int16, device=dev_m)
                               for g_, sid in zip(seg_toks, seg_ids_order)], 1)
            n_e = ents.shape[1]
            e_arange = torch.arange(n_e, dtype=torch.int16, device=dev_m).unsqueeze(0).expand(B, -1)
            n_c = cards.shape[1]
            c_arange = torch.arange(n_c, dtype=torch.int16, device=dev_m).unsqueeze(0).expand(B, -1)
            ent_parts, card_parts = [], []
            for g_, sid in zip(seg_toks, seg_ids_order):
                L_ = g_.shape[1]
                if sid == 3:
                    ent_parts.append(e_arange)
                elif sid == 4:
                    n_ep = epow_ids.shape[2]
                    ent_parts.append(e_arange.unsqueeze(2).expand(B, n_e, n_ep).reshape(B, -1))
                elif sid == 10:
                    ent_parts.append(ref[..., 1].to(torch.int16))
                else:
                    ent_parts.append(torch.full((B, L_), -1, dtype=torch.int16, device=dev_m))
                if sid == 2:
                    card_parts.append(c_arange)
                elif sid == 10:
                    card_parts.append(ref[..., 0].to(torch.int16))
                else:
                    card_parts.append(torch.full((B, L_), -1, dtype=torch.int16, device=dev_m))
            m_ent = torch.cat(ent_parts, 1)
            m_card = torch.cat(card_parts, 1)
            toks, keep, m_seg, m_ent, m_card = self._pack(toks, keep, pack_n, (m_seg, m_ent, m_card))
            meta = (m_seg, m_ent, m_card)
        else:
            toks, keep = self._pack(toks, keep, pack_n)
        cond = None
        if self.film_cond:
            cond_sum = (self._e(self.dkind_emb, ci[:, 0], fused) + self._e(self.char_emb, ci[:, 1], fused)
                        + self._e(self.room_emb, ci[:, 2], fused) + self._e(self.act_emb, ci[:, 5], fused))
            if self.film_boss:
                cond_sum = cond_sum + self._e(self.boss_emb, ci[:, 3], fused)
            cond = F.silu(cond_sum)
        return self.in_norm(toks), keep, cand_off, cond, meta

    def _embed_full(self, b: dict):
        args = tuple(b[k] for k in _EMBED_KEYS)
        pack_n = b.get("pack_n")
        ce = _COMPILED_EMBEDS.get(self)
        if ce is not None and pack_n is not None and not torch.compiler.is_compiling():
            return ce(*args, int(pack_n))
        return self._embed_tensors(*args, pack_n)

    def embed(self, b: dict):
        """Token embeddings (before the trunk) and the key-padding keep-mask."""
        x, keep, cand_off, _, _ = self._embed_full(b)
        return x, keep, cand_off

    @staticmethod
    def _pack(toks, keep, n=None, extra=None):
        """Moves each row's real tokens to the front, in order, and trims to the longest row.

        Each group is padded to ITS batch maximum, so without this a combat row carries the
        68 map-point slots a travel row needs, every row is ~166 tokens long, and attention
        (quadratic in length) pays for all of it: 13 GB and 0.7 s per 512-row step at 7M params.
        """
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)
        if n is None:     # b["pack_n"]: a fixed length (graphrun / train: no device->host sync)
            n = int(keep.sum(1).max().clamp(min=1))
        else:
            n = max(1, min(int(n), toks.shape[1]))
        order = order[:, :n]
        toks = toks.gather(1, order.unsqueeze(-1).expand(-1, -1, toks.shape[-1]))
        keep = keep.gather(1, order)
        if extra is not None:
            return (toks, keep) + tuple(t.gather(1, order) for t in extra)
        return toks, keep

    def _build_attn_mask(self, x, keep, meta_seg=None, meta_ent=None, meta_card=None):
        if self.block_type != "swiglu":
            return None
        if not self.rel_attn_bias or meta_seg is None:
            return keep[:, None, None, :]
        # Build float additive relational attention bias (B, H, N, N) once per forward via pure GEMM (zero atomics)
        S = F.one_hot(meta_seg.to(torch.long), 11).to(x.dtype)           # (B, N, 11)
        # (B, N, 11) @ (11, H*11) -> (B, H, N, 11) @ (B, 1, 11, N) -> (B, H, N, N)
        W = self.rel_seg_bias.to(x.dtype).permute(1, 0, 2).reshape(11, self.heads * 11)
        SW = (S @ W).view(x.shape[0], x.shape[1], self.heads, 11).permute(0, 2, 1, 3)
        am_b = torch.matmul(SW, S.unsqueeze(1).transpose(-1, -2))
        me_i = meta_ent.unsqueeze(2)
        same_ent = ((me_i >= 0) & (me_i == meta_ent.unsqueeze(1))).unsqueeze(1)
        mc_i = meta_card.unsqueeze(2)
        same_card = ((mc_i >= 0) & (mc_i == meta_card.unsqueeze(1))).unsqueeze(1)
        am_b = am_b + same_ent.to(x.dtype) * self.rel_ent_w.view(1, -1, 1, 1).to(x.dtype)
        am_b = am_b + same_card.to(x.dtype) * self.rel_card_w.view(1, -1, 1, 1).to(x.dtype)
        return am_b.masked_fill(~keep[:, None, None, :], float("-inf"))

    def _apply_layer(self, l, x, keep, pad, am, cond=None, v_first=None, return_v: bool = False):
        if self.block_type == "swiglu":
            return l(x, am, cond, v_first=v_first, return_v=return_v)
        out = l(x, src_key_padding_mask=pad)
        return (out, None) if return_v else out

    def _step_core(self, x, inject, step: int, keep, pad, am, cond=None, v_first=None):
        if self.loop_cond:
            if step > 0:
                x = x + torch.sigmoid(self.loop_gate(x)) * inject
            x = x + self.loop_step_emb.weight[min(step, 7)]
        elif step > 0:
            x = x + inject
        for l in self.core:
            x = self._apply_layer(l, x, keep, pad, am, cond, v_first=v_first)
        return x

    def _core_states_v(self, x, keep, max_loop, cond=None, meta=None):
        """Yields (hidden_state, v_first) after each pass of the core (before the coda), 1..max_loop."""
        pad = ~keep
        m_seg, m_ent, m_card = meta if meta is not None else (None, None, None)
        am = self._build_attn_mask(x, keep, m_seg, m_ent, m_card)
        v_first = None
        for i, l in enumerate(self.prelude):
            if self.val_res and i == 0:
                x, v_first = self._apply_layer(l, x, keep, pad, am, cond, return_v=True)
            else:
                x = self._apply_layer(l, x, keep, pad, am, cond, v_first=v_first)
        inject = x
        for step in range(max_loop):
            x = self._step_core(x, inject, step, keep, pad, am, cond, v_first=v_first)
            yield x, v_first

    def _core_states(self, x, keep, max_loop, cond=None, meta=None):
        """Yields the hidden state after each pass of the core (before the coda), 1..max_loop."""
        for state, _ in self._core_states_v(x, keep, max_loop, cond=cond, meta=meta):
            yield state

    def _run_trunk(self, x, keep, max_loop: int, cond=None, meta_seg=None, meta_ent=None, meta_card=None):
        """Full prelude -> core (x max_loop) -> coda -> out_norm pass (target of compile_trunk)."""
        pad = ~keep
        am = self._build_attn_mask(x, keep, meta_seg, meta_ent, meta_card)
        v_first = None
        for i, l in enumerate(self.prelude):
            if self.val_res and i == 0:
                x, v_first = self._apply_layer(l, x, keep, pad, am, cond, return_v=True)
            else:
                x = self._apply_layer(l, x, keep, pad, am, cond, v_first=v_first)
        inject = x
        for step in range(max_loop):
            x = self._step_core(x, inject, step, keep, pad, am, cond, v_first=v_first)
        for l in self.coda:
            x = self._apply_layer(l, x, keep, pad, am, cond, v_first=v_first)
        return self.out_norm(x)

    def compile_trunk(self, mode: str = "default", full: bool = False, compile_heads: bool = False):
        """Compiles the transformer trunk (and optionally heads / embed) with dynamic shapes.
        Leaves deepcopy/state_dict clean by storing compiled callables off-module."""
        try:
            torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
        except Exception:
            pass
        _COMPILED_TRUNKS[self] = torch.compile(self._run_trunk, mode=mode, dynamic=True)
        if full:
            _COMPILED_EMBEDS[self] = torch.compile(self._embed_tensors, mode=mode, dynamic=True)
        if full or compile_heads:
            _COMPILED_HEADS[self] = torch.compile(self._heads_tensors, mode=mode, dynamic=True)
        return self

    def _heads_tensors(self, h, keep, cand_mask, cand_ref, card_mask, ent_mask, epow_mask,
                       ppow_mask, orb_mask, relic_mask, pot_mask, map_mask, cand_off,
                       detach_heads: bool, meta_seg=None, meta_ent=None, meta_card=None,
                       skip_val_aux: bool = False):
        A = cand_mask.shape[1]
        pos = (cand_off.unsqueeze(1) + torch.arange(A, device=h.device)).clamp(max=h.shape[1] - 1)
        hc = h.gather(1, pos.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        if self.rel_policy:
            n_pre = 5 if self.split_readout else 2
            c_cnt = card_mask.sum(1)
            e_cnt = ent_mask.sum(1)
            ep_cnt = (epow_mask & ent_mask.unsqueeze(-1)).sum((1, 2)) if self.unpool_epow else 0
            pp_cnt = ppow_mask.sum(1)
            o_cnt = orb_mask.sum(1)
            r_cnt = relic_mask.sum(1)
            p_cnt = pot_mask.sum(1)
            m_cnt = map_mask.sum(1)
            card_off = torch.full_like(c_cnt, n_pre)
            ent_off = card_off + c_cnt
            pot_off = ent_off + e_cnt + ep_cnt + pp_cnt + o_cnt + r_cnt
            map_off = pot_off + p_cnt
            post_ref = (self.post_ref_proj[0](self._gather_packed(h, card_off, cand_ref[..., 0], c_cnt))
                        + self.post_ref_proj[1](self._gather_packed(h, ent_off, cand_ref[..., 1], e_cnt))
                        + self.post_ref_proj[2](self._gather_packed(h, map_off, cand_ref[..., 2], m_cnt))
                        + self.post_ref_proj[3](self._gather_packed(h, pot_off, cand_ref[..., 3], p_cnt)))
            cm = cand_mask.unsqueeze(-1).to(hc.dtype)
            hc_mean = (hc * cm).sum(1, keepdim=True) / cm.sum(1, keepdim=True).clamp(min=1.0)
            hc = self.rel_norm(
                hc + post_ref + self.cand_rel_proj(hc - hc_mean) + self.cand_ctx_proj(h[:, 0].detach()).unsqueeze(1)
            )
        if self.cand_xattn:
            B_c, N_h, D_h = h.shape
            # Exclude [VAL] (slot 0) and [FIGHT] (slot 1 when split_readout) by slicing so ZERO
            # policy gradients can ever leak into critic readout tokens; ctx token is always kept.
            n_ro = 2 if self.split_readout else 1
            h_kv = h[:, n_ro:]
            kv_keep = (keep[:, n_ro:] if keep is not None
                       else torch.ones((B_c, N_h - n_ro), dtype=torch.bool, device=h.device))
            qx = self.cand_xattn_qn(self.cand_xattn_q(hc).view(B_c, A, self.heads, self.hd)).transpose(1, 2)
            kx, vx = self.cand_xattn_kv(h_kv).view(B_c, N_h - n_ro, 2, self.heads, self.hd).unbind(2)
            kx = self.cand_xattn_kn(kx).transpose(1, 2)
            vx = vx.transpose(1, 2)
            if self.cand_rel_bias and meta_seg is not None:
                ms_kv = meta_seg[:, n_ro:]
                me_kv = meta_ent[:, n_ro:]
                mc_kv = meta_card[:, n_ro:]
                # Pure GEMM segment bias (zero atomicAdd contention)
                seg_oh = F.one_hot(ms_kv.to(torch.long), 11).to(qx.dtype)
                cx_am = (seg_oh @ self.cx_seg_bias.to(qx.dtype).t()).permute(0, 2, 1).unsqueeze(2)
                c_ref = cand_ref[..., 0].to(torch.int16).unsqueeze(2)
                e_ref = cand_ref[..., 1].to(torch.int16).unsqueeze(2)
                same_c = ((c_ref >= 0) & (c_ref == mc_kv.unsqueeze(1))).unsqueeze(1)
                same_e = ((e_ref >= 0) & (e_ref == me_kv.unsqueeze(1))).unsqueeze(1)
                cx_am = (cx_am + same_c.to(qx.dtype) * self.cx_card_w.view(1, -1, 1, 1).to(qx.dtype)
                         + same_e.to(qx.dtype) * self.cx_ent_w.view(1, -1, 1, 1).to(qx.dtype))
                cx_am = cx_am.masked_fill(~kv_keep[:, None, None, :], float("-inf"))
            else:
                cx_am = kv_keep[:, None, None, :]
            ax = F.scaled_dot_product_attention(qx, kx, vx, attn_mask=cx_am, dropout_p=0.0)
            hc = self.cand_xattn_norm(hc + self.cand_xattn_proj(ax.transpose(1, 2).reshape(B_c, A, D_h)))
        if self.cand_attn:
            B_c = hc.shape[0]
            # On padded GraphRunner rows with all-False cand_mask, unmask slot 0 so SDPA never sees all -inf
            has_c = cand_mask.any(dim=1, keepdim=True)
            cm_attn = cand_mask | (~has_c & (torch.arange(A, device=h.device).unsqueeze(0) == 0))
            qc, kc, vc = self.cand_attn_qkv(hc).view(B_c, A, 3, self.heads, self.hd).unbind(2)
            qc = self.cand_attn_qn(qc).transpose(1, 2)
            kc = self.cand_attn_kn(kc).transpose(1, 2)
            vc = vc.transpose(1, 2)
            if self.cand_rel_bias:
                c_ref = cand_ref[..., 0]
                e_ref = cand_ref[..., 1]
                same_c = ((c_ref.unsqueeze(2) >= 0) & (c_ref.unsqueeze(2) == c_ref.unsqueeze(1))).unsqueeze(1)
                same_e = ((e_ref.unsqueeze(2) >= 0) & (e_ref.unsqueeze(2) == e_ref.unsqueeze(1))).unsqueeze(1)
                eye = torch.eye(A, dtype=torch.bool, device=h.device).view(1, 1, A, A)
                ca_am = (same_c.to(qc.dtype) * self.ca_card_w.view(1, -1, 1, 1).to(qc.dtype)
                         + same_e.to(qc.dtype) * self.ca_ent_w.view(1, -1, 1, 1).to(qc.dtype)
                         + eye.to(qc.dtype) * self.ca_self_w.view(1, -1, 1, 1).to(qc.dtype))
                ca_am = ca_am.masked_fill(~cm_attn[:, None, None, :], float("-inf"))
            else:
                ca_am = cm_attn[:, None, None, :]
            ac = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=ca_am, dropout_p=0.0)
            hc = self.cand_attn_norm(hc + self.cand_attn_proj(ac.transpose(1, 2).reshape(B_c, A, self.d)))
        if self.cand_xattn:
            gc, uc = self.cand_ffn_w12(hc).chunk(2, dim=-1)
            hc = self.cand_ffn_norm(hc + self.cand_ffn_w3(F.silu(gc) * uc))
        logits = self.policy_head(hc).squeeze(-1)
        logits = logits.masked_fill(~cand_mask, torch.finfo(logits.dtype).min / 4)
        if skip_val_aux:
            z = h.new_zeros(h.shape[0])
            return {"logits": logits, "value_logit": z, "value": z, "aux": {}}
        val_tok = h[:, 0]
        fight_tok = h[:, 1] if self.split_readout else val_tok
        if detach_heads:
            # PPG policy phase (train_unified --ppg): value and aux gradients stop at the heads, so
            # they neither move the trunk nor share its AdamW second moments with the policy loss
            val_tok = val_tok.detach()
            fight_tok = fight_tok.detach()
        if self.val_xattn:
            h_v = h.detach() if detach_heads else h
            B_v, N_v, D_v = h_v.shape
            vk = keep if keep is not None else torch.ones((B_v, N_v), dtype=torch.bool, device=h.device)
            vq = self.val_xattn_qproj(self.val_xattn_q).unsqueeze(0).expand(B_v, -1, -1)
            vq = self.val_xattn_qn(vq.view(B_v, 2, self.heads, self.hd)).transpose(1, 2)
            vk_t, vv_t = self.val_xattn_kv(h_v).view(B_v, N_v, 2, self.heads, self.hd).unbind(2)
            vk_t = self.val_xattn_kn(vk_t).transpose(1, 2)
            vv_t = vv_t.transpose(1, 2)
            va = F.scaled_dot_product_attention(vq, vk_t, vv_t, attn_mask=vk[:, None, None, :], dropout_p=0.0)
            v_delta = self.val_xattn_proj(va.transpose(1, 2).reshape(B_v, 2, D_v))
            val_tok = self.val_xattn_norm(val_tok + v_delta[:, 0])
            fight_tok = self.val_xattn_norm(fight_tok + v_delta[:, 1]) if self.split_readout else val_tok
        if self.val_bins > 1:
            vl = self.value_head(val_tok)
            val = (F.softmax(vl.float(), -1) * self.val_bin_centers.float()).sum(-1)
            out = {"logits": logits, "value_logits": vl,
                   "value_logit": torch.logit(val.clamp(1e-5, 1.0 - 1e-5)),
                   "value": val.to(vl.dtype)}
        else:
            out = {"logits": logits, "value_logit": self.value_head(val_tok).squeeze(-1)}
            out["value"] = torch.sigmoid(out["value_logit"])
        out["aux"] = {k: head(fight_tok if k in FIGHT_AUX_HEADS else val_tok).squeeze(-1)
                      for k, head in self.aux.items()}
        return out

    def _heads(self, h, b, cand_off, keep=None, meta=None):
        ch = _COMPILED_HEADS.get(self)
        m_seg, m_ent, m_card = meta if meta is not None else (None, None, None)
        args = (h, keep, b["cand_mask"], b["cand_ref"], b["card_mask"], b["ent_mask"], b["epow_mask"],
                b["ppow_mask"], b["orb_mask"], b["relic_mask"], b["pot_mask"], b["map_mask"],
                cand_off, bool(self.detach_heads), m_seg, m_ent, m_card, bool(self.skip_val_aux))
        if ch is not None and not torch.compiler.is_compiling():
            return ch(*args)
        return self._heads_tensors(*args)

    def _readout(self, x, keep, b, cand_off, cond=None, meta=None, v_first=None):
        pad = ~keep
        m_seg, m_ent, m_card = meta if meta is not None else (None, None, None)
        am = self._build_attn_mask(x, keep, m_seg, m_ent, m_card)
        for l in self.coda:
            x = self._apply_layer(l, x, keep, pad, am, cond, v_first=v_first)
        return self._heads(self.out_norm(x), b, cand_off, keep=keep, meta=meta)

    def __call__(self, *args, **kw):
        # the lock is taken BEFORE nn.Module.__call__, the method torch.fx patches (in forward
        # it would be too late); traced by torch.compile: no lock in the graph
        if torch.compiler.is_compiling():
            return super().__call__(*args, **kw)
        with GRAPH_LOCK:
            return super().__call__(*args, **kw)

    def forward(self, b: dict, loop: int | None = None, loop_rows=None) -> dict:
        """One readout per row.

        ``loop`` sets one loop count for the batch; ``loop_rows`` (LongTensor, B) sets it per row,
        which is how a PPO update replays the counts recorded at rollout when an adaptive rule
        chose them. Each row's state is taken after ITS pass, so a row's output is exactly what
        it would be alone at that depth.
        """
        x, keep, cand_off, cond, meta = self._embed_full(b)
        m_seg, m_ent, m_card = meta if meta is not None else (None, None, None)
        if loop_rows is None:
            k = int(loop or self.cfg["loop"])
            ct = _COMPILED_TRUNKS.get(self)
            if ct is not None and not torch.compiler.is_compiling():
                h = ct(x, keep, k, cond, m_seg, m_ent, m_card)
            else:
                h = self._run_trunk(x, keep, k, cond, m_seg, m_ent, m_card)
            return self._heads(h, b, cand_off, keep=keep, meta=meta)
        loop_rows = loop_rows.to(x.device).clamp(min=1)
        picked = None
        v_first = None
        for step, (state, vf_) in enumerate(self._core_states_v(x, keep, int(loop_rows.max()), cond, meta), start=1):
            v_first = vf_
            hit = (loop_rows == step).view(-1, 1, 1)
            picked = state if picked is None else torch.where(hit, state, picked)
        return self._readout(picked, keep, b, cand_off, cond, meta, v_first=v_first)

    def forward_trajectory(self, b: dict, max_loop: int) -> list:
        with GRAPH_LOCK:
            return self._forward_trajectory(b, max_loop)

    def _forward_trajectory(self, b: dict, max_loop: int) -> list:
        """Readouts after every pass, 1..max_loop: what an adaptive stopping rule looks at.

        The prelude and core run once in total; only the coda and heads repeat per readout,
        which is 1 layer of the 4 at the default shape.
        """
        x, keep, cand_off, cond, meta = self._embed_full(b)
        return [self._readout(state, keep, b, cand_off, cond, meta, v_first=vf_)
                for state, vf_ in self._core_states_v(x, keep, max_loop, cond, meta)]


def choose_loops(trajectory: list, cand_mask, cap_rows, margin: float = 2.0,
                 stable_kl: float = 0.02):
    """Adaptive depth: uncertainty x stakes. Returns the loop count per row (LongTensor, B).

    A row stops at the first pass where the decision is settled:
      * the top two candidates are ``margin`` logits apart (a clear choice), or
      * the policy stopped moving since the previous pass (KL below ``stable_kl``),
    and never later than its own ``cap_rows`` entry. The CAP is the stakes: set it from the
    model's predicted risk in this fight, or from per-encounter loss rates while the risk head
    is not yet calibrated. A row with a single legal action stops at pass 1.

    Confidence readouts on a trajectory trained with a fixed depth prior were found to beat
    learned halting gates (Adaptive Depth in Looped Transformers, arXiv 2607.20519), which is
    why the rule is a readout rather than a trained gate. The thresholds are tuned in M3 on the
    accuracy-vs-average-loops frontier.
    """
    B = cand_mask.shape[0]
    dev = cand_mask.device
    cap = cap_rows.to(dev).clamp(min=1, max=len(trajectory))
    chosen = cap.clone()
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    prev_logp = None
    n_legal = cand_mask.sum(1)
    for k, out in enumerate(trajectory, start=1):
        lg = out["logits"].float()
        logp = F.log_softmax(lg, -1)
        top2 = lg.topk(min(2, lg.shape[1]), dim=-1).values
        clear = (top2[:, 0] - top2[:, -1] >= margin) | (n_legal <= 1)
        if prev_logp is not None:
            p = logp.exp()
            kl = (p * (logp - prev_logp)).masked_fill(~cand_mask, 0.0).sum(-1)
            clear |= kl < stable_kl
        stop = ~done & (clear | (k >= cap))
        chosen = torch.where(stop, torch.full_like(chosen, k), chosen)
        done |= stop
        prev_logp = logp
    return chosen


def pack_host_slabs(batch: dict, pin_memory: bool = False) -> list[tuple]:
    """Packs numpy batch arrays by dtype into contiguous host slabs (thread-safe CPU work).
    When pin_memory=True, pins each slab so slabs_to_device(..., non_blocking=True) runs async."""
    groups: dict = {}
    for k, v in batch.items():
        groups.setdefault(v.dtype, []).append(k)
    slabs = []
    for keys in groups.values():
        flat = np.concatenate([np.ascontiguousarray(batch[k]).reshape(-1) for k in keys])
        meta = [(k, batch[k].shape, batch[k].size) for k in keys]
        if pin_memory:
            flat = torch.from_numpy(flat).pin_memory()
        slabs.append((flat, meta))
    return slabs


def slabs_to_device(slabs: list, device, non_blocking: bool = True) -> dict:
    """Moves pre-packed host slabs to ``device`` (1 copy per dtype)."""
    is_cpu = torch.device(device).type == "cpu"
    out = {}
    for flat, meta in slabs:
        t = flat if isinstance(flat, torch.Tensor) else torch.from_numpy(flat)
        dev_flat = t if is_cpu else t.to(device, non_blocking=non_blocking)
        o = 0
        for k, shape, n in meta:
            out[k] = dev_flat[o:o + n].view(shape)
            o += n
    return out


def to_torch(batch: dict, device) -> dict:
    """One host->device copy per dtype instead of one per array: ~32 small copies per batch
    were ~1 ms of fixed overhead on ROCm."""
    if torch.device(device).type == "cpu":
        return {k: torch.from_numpy(v) for k, v in batch.items()}
    return slabs_to_device(pack_host_slabs(batch), device, non_blocking=False)


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
