"""Fixed text embeddings of the game's entities (UnifiedNet --text-emb): each card, relic, power, potion, monster,
enchantment, affliction and orb in vocab_m1.json, embedded from its English game text by a frozen sentence encoder.

A rare card or relic gets almost no gradient through its learned ID embedding; its text says what it does from the
first iteration, and similar texts land near each other. The text is the game's own localization (extracted from
SlayTheSpire2.pck, localization/eng/*.json) with the markup stripped and {Var} placeholders filled from the sim's
base values (data/cardvars.json, unupgraded), e.g. "Bash. Deal 8 damage. Apply 2 Vulnerable."

Usage (its own venv: the encoder needs onnxruntime, not ROCm torch):
  uv venv /tmp/te && uv pip install -p /tmp/te fastembed numpy
  /tmp/te/bin/python text_emb.py PCK OUT.npz [--model BAAI/bge-small-en-v1.5] [--dump texts.json]
OUT.npz holds one (n_ids, dim) float32 table per entity kind (row 0, the reserved "none" id, is zeros).
"""
import argparse
import json
import os
import re
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
# vocab table -> (localization file, key suffix of the name)
TABLES = {"cards": "cards", "relics": "relics", "powers": "powers", "potions": "potions", "monsters": "monsters",
          "enchantments": "enchantments", "afflictions": "afflictions", "orbs": "orbs"}


def read_loc(pck: str) -> dict:
    """localization/eng/<name>.json files out of a Godot 4 pack (format 3: the directory at dir_off)."""
    out = {}
    with open(pck, "rb") as f:
        magic, fmt, *_ = struct.unpack("<4sIIII", f.read(20))
        assert magic == b"GDPC", magic
        _flags, file_base = struct.unpack("<IQ", f.read(12))
        if fmt >= 3:
            f.seek(struct.unpack("<Q", f.read(8))[0])
        else:
            f.read(64)
        for _ in range(struct.unpack("<I", f.read(4))[0]):
            path = f.read(struct.unpack("<I", f.read(4))[0]).rstrip(b"\0").decode()
            off, size = struct.unpack("<QQ", f.read(16))
            f.read(20)                                   # md5, flags
            name = os.path.basename(path).rsplit(".", 1)[0]
            if path.startswith("res://localization/eng/") or "/localization/eng/" in "/" + path:
                if name in TABLES.values():
                    pos = f.tell()
                    f.seek(file_base + off)
                    out[name] = json.loads(f.read(size))
                    f.seek(pos)
    return out


def clean(text: str, values: dict) -> str:
    def var(m):
        v = values.get(m.group(1))
        return str(v) if v is not None else "X"
    text = re.sub(r"\{(\w+)(?::[^{}]*)?\}", var, text)
    text = re.sub(r"\[/?[a-z_]+(?:=[^\]]*)?\]", "", text)        # [gold] ... [/gold], [sine], [img=...]
    return re.sub(r"\s+", " ", text).strip()


def entity_texts(loc: dict, vocab: dict, cardvars: dict) -> dict:
    texts = {}
    for table, locname in TABLES.items():
        d = loc.get(locname, {})
        names = [re.match(r"\[(.+), (\d+)\]", s).groups() for s in vocab[table]]
        rows = {}
        for name, ix in names:
            vals = {}
            cv = cardvars.get(table, {}).get(name)
            if cv:                           # cards: [unupgraded, upgraded]; relics and potions: one record
                vals = {v["name"]: v["base"] for v in (cv[0] if isinstance(cv, list) else cv).get("vars", [])}
            if table == "monsters":
                moves = sorted({d[k] for k in d if k.startswith(name + ".moves.") and k.endswith(".title")})
                t = f"{d.get(name + '.name', name.title())}. Moves: {', '.join(moves)}." if moves else d.get(name + ".name", name)
            else:
                title = d.get(name + ".title", name.replace("_", " ").title())
                desc = d.get(name + ".description", "")
                t = f"{title}. {desc}" if desc else title
            rows[int(ix)] = clean(t, vals)
        texts[table] = rows
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pck")
    ap.add_argument("out")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--vocab", default=os.path.join(HERE, "vocab_m1.json"))
    ap.add_argument("--cardvars", default=os.path.join(HERE, "..", "sim", "simserve", "bin", "Release", "net9.0",
                                                       "data", "cardvars.json"))
    ap.add_argument("--dump", default=None, help="also write the texts (JSON) for inspection")
    a = ap.parse_args()
    import numpy as np
    from fastembed import TextEmbedding
    vocab = json.load(open(a.vocab))
    texts = entity_texts(read_loc(a.pck), vocab, json.load(open(a.cardvars)))
    if a.dump:
        json.dump({t: {str(k): v for k, v in r.items()} for t, r in texts.items()}, open(a.dump, "w"), indent=1)
    model = TextEmbedding(a.model)
    out = {}
    for table, rows in texts.items():
        n = max(2, len(vocab[table]) + 1)
        ids = sorted(rows)
        vec = np.array(list(model.embed([rows[i] for i in ids])), np.float32)
        tab = np.zeros((n, vec.shape[1]), np.float32)
        tab[ids] = vec
        out[table] = tab
        print(f"{table}: {len(ids)} texts, dim {vec.shape[1]}", flush=True)
    np.savez(a.out, model=a.model, **out)


if __name__ == "__main__":
    main()
