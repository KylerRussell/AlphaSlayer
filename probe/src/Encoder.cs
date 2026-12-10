using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;

namespace AlphaSlayer.Probe;

/// <summary>
/// The unified model's input encoding (python/alphaslayer/unified/features.py encode_one), done
/// here so the policy server does not have to: --probe-encode attaches it to every decision as
/// "enc" (base64 of a little-endian int32/float32 buffer, layout in Write). Encoding was the
/// server's largest cost (26-36% of its loop, measured 2026-10-18), and the server is one
/// Python thread shared by every game.
///
/// It must match features.py EXACTLY, Python quirks included: dict.get defaults apply only when
/// the key is absent (a key holding null keeps null), "x or y" on falsy values, int() truncation,
/// str() of null is "None". It reads the same objects the JSON is written from, normalised the way
/// Probe.ToJsonCompact writes them (float -> double, enums -> strings). python
/// alphaslayer/unified/features.py decode_enc reads it back; --verify-enc in search_eval checks
/// it against encode_one on every decision of real games.
/// </summary>
public static class Encoder
{
    private static readonly string[] Slots =
        { "damage", "block", "repeat", "cards", "power", "energy", "hp_loss", "heal", "stars", "summon",
          "forge", "osty_damage", "gold", "max_hp" };
    private const int NV = 14, KW = 8, NIntent = 16, PointTypes = 9;
    private const int CapCards = 160, CapEnts = 12, CapPpow = 24, CapEpow = 10, CapOrbs = 10,
                      CapRelics = 40, CapPots = 10, CapMap = 80, CapCand = 160, CapClist = 8;
    private const int FCtx = 24, FCard = 1 + KW + NV + 10, FEnt = 10 + NIntent, FRelic = 3 + NV + 2,
                      FPot = 3 + NV, FMap = 7, FCand = NV + KW + 12 + (PointTypes + 1) + NV;
    private static readonly string[] Characters = { "IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT" };
    private static readonly string[] DKinds =
        { "combat", "travel", "card_reward", "rest", "event", "shop", "potion_gate", "card_select",
          "treasure", "potion_ooc" };
    private static readonly string[] AKinds =
        { "play", "end_turn", "select_card", "select_done", "use_potion", "travel", "card", "alt", "relic",
          "potion", "remove_card", "leave", "allow", "deny", "drink", "hold", "rest_option", "event_option" };
    private static readonly HashSet<string> OptOut = new() { "end_turn", "select_done", "leave", "deny", "hold", "alt" };
    private const int LocHand = 1, LocDraw = 2, LocDiscard = 3, LocExhaust = 4, LocDeck = 5, LocOffer = 6, LocPrompt = 7;
    private static string[] _roomTypes;

    public static readonly bool On = Probe.HasFlag("probe-encode");

    // ---- Python-semantics helpers on JSON-normalised values ------------------------------------

    /// <summary>The value as Python's json.loads would hand it over: null, string, bool, long,
    /// double, a dict, or a list (anything else serialises as its string).</summary>
    private static object N(object o) => o switch
    {
        null => null,
        string s => s,
        bool b => b,
        float or double or decimal => Convert.ToDouble(o),
        sbyte or byte or short or ushort or int or uint or long or ulong => Convert.ToInt64(o),
        IDictionary<string, object> => o,
        IEnumerable => o,
        _ => o.ToString(),
    };

    private sealed class Missing { }
    private static readonly object Absent = new Missing();

    /// <summary>d.get(key, def): def only when the key is absent.</summary>
    private static object G(object d, string key, object def = null) =>
        d is IDictionary<string, object> m && m.TryGetValue(key, out var v) ? N(v) : def;

    private static bool Truthy(object o) => N(o) switch
    {
        null => false,
        bool b => b,
        long l => l != 0,
        double x => x != 0,
        string s => s.Length > 0,
        IDictionary<string, object> m => m.Count > 0,
        IEnumerable e => e.Cast<object>().Any(),
        _ => true,
    };

    /// <summary>features._i: int(x), def on TypeError/ValueError.</summary>
    private static long I(object o, long def = 0)
    {
        switch (N(o))
        {
            case bool b: return b ? 1 : 0;
            case long l: return l;
            case double x: return double.IsFinite(x) ? (long)Math.Truncate(x) : def;
            case string s:
                return long.TryParse(s.Trim(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var v) ? v : def;
            default: return def;
        }
    }

    /// <summary>float(x) for a value already known to be numeric-ish (x or 0 applied by callers).</summary>
    private static double F(object o) => N(o) switch
    {
        null => 0.0,
        bool b => b ? 1.0 : 0.0,
        long l => l,
        double x => x,
        string s => double.Parse(s, CultureInfo.InvariantCulture),
        _ => 0.0,
    };

    private static double Symlog(object o)
    {
        var x = Truthy(o) ? F(o) : 0.0;          // float(x or 0)
        return Math.CopySign(Math.Log(1.0 + Math.Abs(x)), x);
    }

    private static double Symlog(double x) => Math.CopySign(Math.Log(1.0 + Math.Abs(x)), x);

    private static string PyStr(object o) => N(o) switch
    {
        null => "None",
        bool b => b ? "True" : "False",
        long l => l.ToString(CultureInfo.InvariantCulture),
        double x => x == Math.Floor(x) && Math.Abs(x) < 1e16 ? x.ToString("0.0", CultureInfo.InvariantCulture)
                                                            : x.ToString("R", CultureInfo.InvariantCulture),
        string s => s,
        _ => o.ToString(),
    };

    private static readonly uint[] CrcTable = Enumerable.Range(0, 256).Select(n =>
    {
        var c = (uint)n;
        for (var k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        return c;
    }).ToArray();

    private static uint Crc32(byte[] b)
    {
        var c = 0xFFFFFFFFu;
        foreach (var x in b) c = CrcTable[(c ^ x) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }

    /// <summary>features.tok: 0 for a falsy value, else crc32(str(s)) % 4095 + 1.</summary>
    private static long Tok(object o) => !Truthy(o) ? 0 : Crc32(Encoding.UTF8.GetBytes(PyStr(o))) % 4095 + 1;

    private static List<object> L(object o) =>
        N(o) is IEnumerable e and not string and not IDictionary<string, object> ? e.Cast<object>().ToList() : new List<object>();

    /// <summary>(x or []) as a list.</summary>
    private static List<object> LOr(object o) => Truthy(o) ? L(o) : new List<object>();

    private static double[] Vals(object d)
    {
        var o = new double[NV];
        if (!Truthy(d) || N(d) is not IDictionary<string, object> m) return o;
        foreach (var kv in m)
        {
            var j = Array.IndexOf(Slots, kv.Key);
            if (j >= 0 && Truthy(kv.Value)) o[j] = Symlog(kv.Value);
        }
        return o;
    }

    private static double[] Kw(object m)
    {
        var v = Truthy(m) ? I(m) : 0;
        var o = new double[KW];
        for (var b = 0; b < KW; b++) o[b] = (v >> b) & 1;
        return o;
    }

    // ---- the decision ----------------------------------------------------------------------

    private sealed class Dec
    {
        public long[] CtxIds; public double[] CtxF;
        public List<long[]> CardIds = new(); public List<double[]> CardF = new();
        public List<long[]> EntIds = new(); public List<double[]> EntF = new();
        public List<List<(long, double)>> Epow = new();
        public List<(long, double)> Ppow = new();
        public List<long> OrbIds = new(); public List<double[]> OrbF = new();
        public List<long> RelicIds = new(); public List<double[]> RelicF = new();
        public List<long> PotIds = new(); public List<double[]> PotF = new();
        public List<long> MapIds = new(); public List<double[]> MapF = new();
        public List<long[]> CandIds = new(); public List<double[]> CandF = new(); public List<long[]> CandRef = new();
        public List<List<long>> ClistCards = new(), ClistToks = new();
        public int TCards, TEnts, TEpow, TMap;
    }

    private static (long[], double[]) CardRow(object c, long loc, long n = 1)
    {
        var ids = new[] { I(G(c, "card_idx")), I(G(c, "ench_idx")), I(G(c, "affl_idx")),
                          I(G(c, "type"), -1) + 1, I(G(c, "rarity"), -1) + 1, I(G(c, "target_type"), -1) + 1, loc };
        var up = G(c, "upgrade", G(c, "up", 0L));
        var raw = G(c, "energy_cost", G(c, "cost"));
        var known = raw != null;
        var cost = known ? I(raw, -1) : 0;
        var f = new List<double> { Truthy(up) ? F(up) : 0.0 };
        f.AddRange(Kw(G(c, "kw")));
        f.AddRange(Vals(G(c, "vals")));
        f.AddRange(new[]
        {
            Math.Max(-1, Math.Min(cost, 5)) / 3.0, known && cost < 0 ? 1.0 : 0.0, known ? 1.0 : 0.0,
            Truthy(G(c, "cost_x")) ? 1.0 : 0.0, I(G(c, "star_cost"), -1) / 3.0,
            Truthy(G(c, "playable", true)) ? 1.0 : 0.0, Symlog(G(c, "ench_amount")), Symlog(G(c, "affl_amount")),
            Truthy(G(c, "ench_disabled")) ? 1.0 : 0.0, Symlog((double)n),
        });
        return (ids, f.ToArray());
    }

    private static (long[], double[]) EntRow(object e, long side, double playerHp)
    {
        var counts = new double[NIntent];
        long dmg = 0, reps = 0, status = 0;
        foreach (var it in LOr(G(e, "intents")))
        {
            var t = I(G(it, "type_idx"), -1);
            if (t >= 0 && t < NIntent) counts[t] += 1;
            dmg += I(G(it, "damage"));
            reps += I(G(it, "repeats"));
            status += I(G(it, "count"));
        }
        long hp = I(G(e, "hp")), mx = Math.Max(1, I(G(e, "max_hp"), 1));
        var move = G(e, "move");
        var ids = new[] { I(G(e, "monster_idx")),
                          Truthy(move) ? Tok($"{PyStr(G(e, "monster", ""))}:{PyStr(G(e, "move", ""))}") : 0, side };
        var f = new List<double>
        {
            Symlog((double)hp), Symlog((double)mx), (double)hp / mx, Symlog(G(e, "block")),
            Truthy(G(e, "alive", true)) ? 1.0 : 0.0, Truthy(G(e, "hittable", true)) ? 1.0 : 0.0,
            Symlog((double)dmg), dmg / Math.Max(1.0, playerHp), Symlog((double)reps), Symlog((double)status),
        };
        f.AddRange(counts);
        return (ids, f.ToArray());
    }

    private static double[] Lookahead(object obs, long pi, int horizon = 6, double decay = 0.75)
    {
        var pts = LOr(G(obs, "points"));
        var o = new double[PointTypes + 1];
        if (pi < 0 || pi >= pts.Count) return o;
        var frontier = new List<long> { pi };
        var seen = new HashSet<long> { pi };
        var w = 1.0;
        for (var h = 0; h < horizon; h++)
        {
            var nxt = new List<long>();
            foreach (var i in frontier)
                foreach (var jo in L(G(pts[(int)i], "children")))
                {
                    var j = I(jo, -1);
                    if (seen.Contains(j) || j < 0 || j >= pts.Count) continue;
                    seen.Add(j);
                    var t = I(G(pts[(int)j], "type_idx"));
                    if (t >= 0 && t < PointTypes) o[t] += w;
                    nxt.Add(j);
                }
            if (nxt.Count == 0) break;
            frontier = nxt;
            w *= decay;
        }
        var boss = I(G(obs, "boss_point"), -1);
        if (boss >= 0 && boss < pts.Count)
            o[PointTypes] = (I(G(pts[(int)boss], "row")) - I(G(pts[(int)pi], "row"))) / 20.0;
        return o;
    }

    private static Dec EncodeOne(string kind, IDictionary<string, object> obs, object[] legal)
    {
        var d = new Dec();
        var combat = kind == "combat";
        var p = combat ? G(obs, "player", new Dictionary<string, object>()) : G(obs, "player", obs);
        var src = combat ? obs : p;
        var hpV = G(p, "hp", 0L);
        var hp = Truthy(hpV) ? F(hpV) : 0.0;
        var mxV = G(p, "max_hp", 1L);
        var mx = Math.Max(1.0, Truthy(mxV) ? F(mxV) : 1.0);

        var room = G(obs, "room_type");
        if (!Truthy(room)) room = "";
        _roomTypes ??= Enum.GetNames(typeof(MegaCrit.Sts2.Core.Rooms.RoomType));
        var roomIx = combat ? I(G(obs, "room_idx"), -1) : (room is string rs ? Array.IndexOf(_roomTypes, rs) : -1);
        var enemies = combat ? LOr(G(obs, "enemies")) : new List<object>();
        long incoming = 0;
        foreach (var e in enemies)
            if (Truthy(G(e, "alive", true)))
                foreach (var it in LOr(G(e, "intents"))) incoming += I(G(it, "damage"));
        var blockV = G(p, "block", 0L);
        var block = Truthy(blockV) ? F(blockV) : 0.0;
        var ch = G(src, "character", G(p, "character", ""));
        var ki = Array.IndexOf(DKinds, kind);
        var ci = ch is string chs ? Array.IndexOf(Characters, chs) : -1;
        d.CtxIds = new[]
        {
            ki >= 0 ? ki + 1 : 0, ci >= 0 ? ci + 1 : 0, roomIx + 1,
            I(G(src, "boss_idx", G(p, "boss_idx"))), Tok(G(obs, "encounter")),
            I(G(src, "act", G(p, "act")), -1) + 1, combat ? I(G(obs, "phase_idx")) : 0,
        };
        var potionsV = combat || G(p, "potion_slots") != null ? G(p, "potion_slots") : G(p, "potions");
        var potions = LOr(potionsV);
        long alive = enemies.Count(e => Truthy(G(e, "alive", true)));
        d.CtxF = new[]
        {
            Symlog(hp), Symlog(mx), hp / mx, Symlog(block),
            I(G(p, "energy")) / 5.0, I(G(p, "max_energy")) / 5.0, Symlog(G(p, "stars")), Symlog(G(p, "gold")),
            I(G(src, "act_floor", G(p, "act_floor"))) / 17.0, I(G(src, "total_floor", G(p, "total_floor"))) / 51.0,
            I(G(obs, "turn")) / 10.0, I(G(obs, "round")) / 10.0,
            Symlog(G(obs, "draw_count")), Symlog(G(obs, "discard_count")), Symlog(G(obs, "exhaust_count")),
            Symlog(G(p, "deck_size")), I(G(obs, "orb_slots")) / 5.0, potions.Count / 5.0, combat ? 1.0 : 0.0,
            Symlog((double)incoming), incoming / mx, Math.Max(0.0, incoming - block) / Math.Max(1.0, hp),
            alive / 5.0, Truthy(G(obs, "room_type")) || combat ? 1.0 : 0.0,
        };

        long AddCard(object c, long loc, long n = 1)
        {
            if (d.CardIds.Count >= CapCards) { d.TCards++; return -1; }
            var (ids, f) = CardRow(c, loc, n);
            d.CardIds.Add(ids);
            d.CardF.Add(f);
            return d.CardIds.Count - 1;
        }

        // ---- cards ----
        if (combat)
        {
            foreach (var c in LOr(G(obs, "hand"))) AddCard(c, LocHand);
            foreach (var (pile, loc) in new[] { ("draw_pile", LocDraw), ("discard_pile", LocDiscard), ("exhaust_pile", LocExhaust) })
                foreach (var g in LOr(G(obs, pile))) AddCard(g, loc, I(G(g, "n"), 1));
        }
        else
        {
            var order = new List<string>();
            var groups = new Dictionary<string, (object c, long n)>();
            foreach (var c in LOr(G(p, "deck_cards")))
            {
                var key = string.Join("|", new[] { G(c, "card_idx"), G(c, "up", G(c, "upgrade")), G(c, "kw"),
                                                   G(c, "ench_idx"), G(c, "affl_idx") }.Select(KeyRepr));
                if (groups.TryGetValue(key, out var gr)) groups[key] = (gr.c, gr.n + 1);
                else { groups[key] = (c, 1); order.Add(key); }
            }
            foreach (var k in order) AddCard(groups[k].c, LocDeck, groups[k].n);
        }

        // ---- entities ----
        foreach (var (side, lst) in new[] { (1L, LOr(G(obs, "enemies"))), (2L, LOr(G(obs, "allies"))) })
            foreach (var e in lst)
            {
                if (d.EntIds.Count >= CapEnts) { d.TEnts++; break; }
                var (ids, f) = EntRow(e, side, hp);
                d.EntIds.Add(ids);
                d.EntF.Add(f);
                var pw = LOr(G(e, "powers"));
                if (pw.Count > CapEpow) d.TEpow++;
                d.Epow.Add(pw.Take(CapEpow).Select(q => (I(G(q, "power_idx")), Symlog(G(q, "amount")))).ToList());
            }
        foreach (var q in LOr(G(p, "powers")).Take(CapPpow))
            d.Ppow.Add((I(G(q, "power_idx")), Symlog(G(q, "amount"))));
        var ok = 0;
        foreach (var o in LOr(G(obs, "orbs")).Take(CapOrbs))
        {
            d.OrbIds.Add(I(G(o, "orb_idx")));
            d.OrbF.Add(new[] { Symlog(G(o, "passive")), Symlog(G(o, "evoke")), ok++ / 10.0 });
        }
        foreach (var r in LOr(G(p, "relics")).Take(CapRelics))
        {
            if (N(r) is not IDictionary<string, object>) continue;
            var c = I(G(r, "counter"), -1);
            var status = I(G(r, "status"), 0);   // RelicStatus: 0 Normal, 1 Active, 2 Disabled
            d.RelicIds.Add(I(G(r, "relic_idx")));
            d.RelicF.Add(new[] { Symlog((double)Math.Max(c, 0)), c >= 0 ? 1.0 : 0.0, Truthy(G(r, "melted")) ? 1.0 : 0.0 }
                         .Concat(Vals(G(r, "vals"))).Concat(new[] { status == 1 ? 1.0 : 0.0, status == 2 ? 1.0 : 0.0 }).ToArray());
        }
        var potPos = new Dictionary<long, long>();
        var pk = 0;
        foreach (var q in potions.Take(CapPots))
        {
            var k = pk++;
            if (N(q) is not IDictionary<string, object>) continue;
            var slot = I(G(q, "slot"), k);
            potPos[slot] = d.PotIds.Count;
            d.PotIds.Add(I(G(q, "potion_idx")));
            d.PotF.Add(new[] { Truthy(G(q, "usable", true)) ? 1.0 : 0.0, Truthy(G(q, "gated")) ? 1.0 : 0.0, slot / 5.0 }
                       .Concat(Vals(G(q, "vals"))).ToArray());
        }

        // ---- map ----
        var pts = kind == "travel" ? LOr(G(obs, "points")) : new List<object>();
        if (pts.Count > CapMap) d.TMap++;
        long cur = I(G(obs, "cur_point"), -1), bossPt = I(G(obs, "boss_point"), -1);
        foreach (var q in pts.Take(CapMap))
        {
            d.MapIds.Add(I(G(q, "type_idx")) + 1);
            d.MapF.Add(new[]
            {
                I(G(q, "row")) / 16.0, I(G(q, "col")) / 6.0, Truthy(G(q, "visited")) ? 1.0 : 0.0,
                Truthy(G(q, "travelable")) ? 1.0 : 0.0, I(G(q, "i"), -2) == cur ? 1.0 : 0.0,
                I(G(q, "i"), -2) == bossPt ? 1.0 : 0.0, LOr(G(q, "children")).Count / 4.0,
            });
        }

        // ---- candidates ----
        if (legal.Length > CapCand) throw new InvalidOperationException($"{kind}: {legal.Length} legal actions > {CapCand}");
        foreach (var a in legal)
        {
            var ak = G(a, "kind") as string;
            if (kind == "rest") ak = G(a, "option") is "LEAVE" ? "leave" : "rest_option";
            else if (kind == "event") ak = "event_option";
            long cardRef = -1, entRef = -1, mapRef = -1, potRef = -1, tk = 0, cardI = 0, potI = 0, relicI = 0, pt = 0;
            var lcards = new List<long>();
            var ltoks = new List<long>();
            var fx = new double[12];
            var look = new double[PointTypes + 1];
            var evVals = new double[NV];
            switch (ak)
            {
                case "play":
                    cardRef = I(G(a, "hand"), -1); entRef = I(G(a, "target"), -1); cardI = I(G(a, "card_idx"));
                    break;
                case "select_card":
                    cardRef = AddCard(a, combat ? LocPrompt : LocOffer); cardI = I(G(a, "card_idx"));
                    tk = Tok(G(a, "purpose"));       // what the prompt is for (none in combat)
                    break;
                case "use_potion":
                    potRef = potPos.TryGetValue(I(G(a, "hand"), -1), out var pp) ? pp : -1;
                    entRef = I(G(a, "target"), -1); potI = I(G(a, "potion_idx"));
                    break;
                case "drink":
                    potRef = potPos.TryGetValue(I(G(a, "index"), -1), out var pd) ? pd : -1;
                    potI = I(G(a, "potion_idx"));
                    break;
                case "travel":
                    mapRef = I(G(a, "point"), -1);
                    if (mapRef >= d.MapIds.Count) mapRef = -1;
                    pt = I(G(a, "point_type_idx")) + 1;
                    tk = Tok(G(a, "point_type"));
                    look = Lookahead(obs, I(G(a, "point"), -1));
                    break;
                case "card":
                {
                    var offered = N(a) is IDictionary<string, object> ad ? new Dictionary<string, object>(ad)
                                                                         : new Dictionary<string, object>();
                    offered["card_idx"] = G(a, "card_idx", G(a, "model_idx"));
                    if (kind == "shop") offered["energy_cost"] = null;
                    cardRef = AddCard(offered, LocOffer);
                    cardI = I(G(a, "card_idx", G(a, "model_idx")));
                    break;
                }
                case "relic": relicI = I(G(a, "relic_idx", G(a, "model_idx"))); break;
                case "potion": potI = I(G(a, "potion_idx", G(a, "model_idx"))); break;
                case "rest_option" or "leave" when kind == "rest": tk = Tok(G(a, "option")); break;
                case "event_option":
                    tk = Tok(G(a, "key")); relicI = I(G(a, "relic_idx")); evVals = Vals(G(a, "event_vals"));
                    lcards = LOr(G(a, "card_idxs")).Select(x => I(x)).Take(CapClist).ToList();
                    ltoks = LOr(G(a, "tips")).Select(Tok).Take(CapClist).ToList();
                    break;
                case "alt": tk = Tok(G(a, "id")); break;
            }
            if (kind == "shop")
            {
                fx[0] = Symlog(G(a, "cost"));
                fx[1] = Truthy(G(a, "affordable", true)) ? 1 : 0;
                fx[2] = Truthy(G(a, "on_sale")) ? 1 : 0;
            }
            fx[3] = (I(G(a, "rarity"), -1) + 1) / 10.0;
            var upg = G(a, "upgrade", 0L);
            fx[4] = Truthy(upg) ? F(upg) : 0.0;
            fx[5] = Truthy(G(a, "locked")) ? 1 : 0;
            fx[6] = Truthy(G(a, "proceed")) ? 1 : 0;
            fx[7] = Truthy(G(a, "chosen")) ? 1 : 0;
            fx[8] = Truthy(G(a, "will_kill")) ? 1 : 0;
            fx[9] = Truthy(G(a, "enabled", true)) ? 1 : 0;
            fx[10] = ak != null && OptOut.Contains(ak) ? 1 : 0;
            fx[11] = ak == "remove_card" ? 1 : 0;
            var aki = ak == null ? -1 : Array.IndexOf(AKinds, ak);
            d.CandIds.Add(new[] { aki >= 0 ? aki + 1 : 0, tk, cardI, potI, relicI, pt });
            d.CandF.Add(Vals(G(a, "vals")).Concat(Kw(G(a, "kw"))).Concat(fx).Concat(look).Concat(evVals).ToArray());
            d.CandRef.Add(new[] { cardRef, entRef, mapRef, potRef });
            d.ClistCards.Add(lcards);
            d.ClistToks.Add(ltoks);
        }
        return d;
    }

    /// <summary>A grouping key part, equal where Python's tuple equality is (1 == 1.0 == True).</summary>
    private static string KeyRepr(object o) => N(o) switch
    {
        null => "N",
        bool b => b ? "1" : "0",
        long l => l.ToString(CultureInfo.InvariantCulture),
        double x => x == Math.Floor(x) && Math.Abs(x) < 1e15 ? ((long)x).ToString(CultureInfo.InvariantCulture)
                                                            : x.ToString("R", CultureInfo.InvariantCulture),
        string s => "s" + s,
        _ => "o" + o,
    };

    // ---- wire format --------------------------------------------------------------------------
    // int32 version, then sections, each preceded by its row count n:
    //   ctx: ids[7] i32, f[24] f32
    //   cards n: ids[n*7] i32, f[n*F_CARD] f32
    //   ents n: ids[n*3] i32, f[n*F_ENT] f32, then per ent: k, (id i32, amt f32) * k
    //   ppow n: (id i32, amt f32) * n
    //   orbs n: ids[n] i32, f[n*3] f32 ; relics n: ids, f[n*F_RELIC] ; pots n: ids, f[n*F_POT]
    //   map n: ids[n] i32, f[n*F_MAP] f32
    //   cands n: ids[n*6] i32, f[n*F_CAND] f32, ref[n*4] i32, then per cand: k, cards[k] i32, k, toks[k] i32
    //   trunc: cards, ents, epow, map (i32)
    public const int Version = 1;

    public static string EncodeBase64(string kind, IDictionary<string, object> obs, object[] legal)
    {
        var d = EncodeOne(kind, obs, legal);
        using var ms = new MemoryStream(4096);
        using var w = new BinaryWriter(ms);
        void Ints(IEnumerable<long> xs) { foreach (var x in xs) w.Write((int)x); }
        void Flts(IEnumerable<double> xs) { foreach (var x in xs) w.Write((float)x); }
        w.Write(Version);
        Ints(d.CtxIds); Flts(d.CtxF);
        w.Write(d.CardIds.Count); foreach (var r in d.CardIds) Ints(r); foreach (var r in d.CardF) Flts(r);
        w.Write(d.EntIds.Count); foreach (var r in d.EntIds) Ints(r); foreach (var r in d.EntF) Flts(r);
        foreach (var pw in d.Epow) { w.Write(pw.Count); foreach (var (i, a) in pw) { w.Write((int)i); w.Write((float)a); } }
        w.Write(d.Ppow.Count); foreach (var (i, a) in d.Ppow) { w.Write((int)i); w.Write((float)a); }
        w.Write(d.OrbIds.Count); Ints(d.OrbIds); foreach (var r in d.OrbF) Flts(r);
        w.Write(d.RelicIds.Count); Ints(d.RelicIds); foreach (var r in d.RelicF) Flts(r);
        w.Write(d.PotIds.Count); Ints(d.PotIds); foreach (var r in d.PotF) Flts(r);
        w.Write(d.MapIds.Count); Ints(d.MapIds); foreach (var r in d.MapF) Flts(r);
        w.Write(d.CandIds.Count); foreach (var r in d.CandIds) Ints(r); foreach (var r in d.CandF) Flts(r);
        foreach (var r in d.CandRef) Ints(r);
        for (var j = 0; j < d.CandIds.Count; j++)
        {
            w.Write(d.ClistCards[j].Count); Ints(d.ClistCards[j]);
            w.Write(d.ClistToks[j].Count); Ints(d.ClistToks[j]);
        }
        w.Write(d.TCards); w.Write(d.TEnts); w.Write(d.TEpow); w.Write(d.TMap);
        w.Flush();
        return Convert.ToBase64String(ms.GetBuffer(), 0, (int)ms.Length);
    }
}
