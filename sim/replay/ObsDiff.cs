using System.Text.Json;
using AlphaSlayer.SimObs;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Players;

/// <summary>OBS_DIFF=1: at every recorded decision, the sim-built observation (sim/simobs) is compared with the game's
/// recorded one; mismatched paths are tallied (array indices collapsed to []) with one example each and printed at the end.</summary>
static class ObsDiff
{
    public static readonly bool On = Environment.GetEnvironmentVariable("OBS_DIFF") == "1";
    static ObsBuilder? _b;
    static ObsBuilder B => _b ??= new ObsBuilder(GameData.Load(Path.Combine(AppContext.BaseDirectory, "data")));
    static LegalActions? _l;
    static LegalActions L => _l ??= new LegalActions(B);
    public static GameData Data => B.Data;
    static string Str(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";

    // recorder-only keys, and parts not ported yet
    static readonly HashSet<string> Skip = new HashSet<string> { "display", "draw_order", "discard_order" }
        .Concat((Environment.GetEnvironmentVariable("OBS_DIFF_SKIP") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries)).ToHashSet();

    public static readonly Dictionary<string, (int N, string Example)> Tally = new();
    public static readonly Dictionary<string, Dictionary<string, int>> ByCtx = new();
    static string _ctx = "";
    public static int Steps, CleanSteps;
    static readonly PotionGate Gate = new();

    static readonly string? Show = Environment.GetEnvironmentVariable("OBS_DIFF_SHOW");

    public static void Check(string kind, JsonElement step, Player player)
    {
        // the probe closes the gate when a fight ends; its run-level decisions come after that
        if (kind is not ("combat" or "potion_gate")) Gate.Clear();
        object? built = kind switch
        {
            "combat" when player.Creature.CombatState is CombatState cs =>
                B.CombatObs(player, cs, PotionState.Describe(B.Data, player, inCombat: true, Gate)),
            "travel" => B.MapObs(player),
            // the probe asks the gate at the fight's first decision, which is when the sim reaches this step
            "potion_gate" => B.GateObs(player, Gate),
            _ => B.PlayerObs(player),
        };
        if (kind == "potion_gate")
        {
            // the recorded choice: 1 = allow (every slot), else deny
            if (step.TryGetProperty("a", out var a) && a.ValueKind == JsonValueKind.Number && a.GetInt32() == 1) Gate.Set(null);
            else Gate.Clear();
        }
        JsonElement exp = step.GetProperty("obs");
        if (built == null) return;
        JsonElement got = JsonSerializer.SerializeToElement(built), g0 = got;
        // legal actions, for the kinds ported so far (a combat card prompt is not yet)
        object? legal = kind switch
        {
            "combat" when player.Creature.CombatState is CombatState lcs && !step.GetProperty("legal").EnumerateArray()
                .Any(x => Str(x, "kind") is "select_card" or "select_done")
                => L.Combat(player, lcs, Gate).Select(x => x.Dict).ToList(),
            "travel" => L.Travel((Sts2Sim.Core.Runs.RunState)player.RunState),
            "potion_gate" => LegalActions.Gate(),
            "potion_ooc" => L.PotionOoc(player),
            _ => null,
        };
        Steps++;
        _step = step; _kind = kind; _g0 = g0;
        int before = Tally.Values.Sum(v => v.N);
        Compare(exp, got, kind);
        if (legal != null) Compare(step.GetProperty("legal"), JsonSerializer.SerializeToElement(legal), "legal." + kind);
        if (Tally.Values.Sum(v => v.N) == before) CleanSteps++;
    }

    static JsonElement _step, _g0;
    static string _kind = "";

    /// <summary>A decision whose options come from a sim callback (card reward, rest, shop): its legal list.</summary>
    public static void CheckLegal(string kind, JsonElement step, Func<LegalActions, object> build)
    {
        if (!On) return;
        object built = build(L);
        _step = step; _kind = kind; _g0 = default;
        int before = Tally.Values.Sum(v => v.N);
        Compare(step.GetProperty("legal"), JsonSerializer.SerializeToElement(built), "legal." + kind);
        LegalSteps++;
        if (Tally.Values.Sum(v => v.N) == before) CleanLegalSteps++;
        else if (Dump != null)
            lock (Dump)
                Dump.WriteLine(JsonSerializer.Serialize(new { kind, game = step.GetProperty("legal"), sim = built }));
    }

    public static int LegalSteps, CleanLegalSteps;

    // OBS_DIFF_DUMP=path: every mismatching legal list (game and sim), one JSON line each
    static readonly StreamWriter? Dump = Environment.GetEnvironmentVariable("OBS_DIFF_DUMP") is { } path
        ? new StreamWriter(path) { AutoFlush = true } : null;

    static void Compare(JsonElement e, JsonElement g, string path)
    {
        if (e.ValueKind == JsonValueKind.Object && g.ValueKind == JsonValueKind.Object)
        {
            var keys = e.EnumerateObject().Select(p => p.Name).Union(g.EnumerateObject().Select(p => p.Name));
            foreach (string k in keys)
            {
                if (Skip.Contains(k)) continue;
                bool he = e.TryGetProperty(k, out var ev), hg = g.TryGetProperty(k, out var gv);
                if (!he || !hg) { Add($"{path}.{k}", he ? "missing in sim" : "extra in sim"); continue; }
                Compare(ev, gv, $"{path}.{k}");
            }
            return;
        }
        if (e.ValueKind == JsonValueKind.Array && g.ValueKind == JsonValueKind.Array)
        {
            int ne = e.GetArrayLength(), ng = g.GetArrayLength();
            if (ne != ng) { Add($"{path}[].len", $"{ne} vs {ng}"); return; }
            for (int i = 0; i < ne; i++)
            {
                string id = e[i].ValueKind == JsonValueKind.Object
                    ? (e[i].TryGetProperty("card", out var c) ? c.ToString() : e[i].TryGetProperty("monster", out var m) ? m.ToString()
                        : e[i].TryGetProperty("relic", out var rl) ? rl.ToString() : e[i].TryGetProperty("id", out var idv) ? idv.ToString() : "")
                    : "";
                _ctx = id.Length > 0 ? id : _ctx;
                Compare(e[i], g[i], $"{path}[]");
            }
            return;
        }
        string es = Scalar(e), gs = Scalar(g);
        if (es != gs) Add(path, $"game {es} sim {gs} ({_ctx})");
    }

    static void Add(string path, string ex)
    {
        JsonElement step = _step, g0 = _g0;
        string kind = _kind;
        if (!ByCtx.TryGetValue(path, out var bc)) ByCtx[path] = bc = new();
        string key = _ctx + " " + ex.Split(" (")[0];
        if (Show != null && key.Contains(Show) && bc.GetValueOrDefault(key) < 2)
        {
            JsonElement o = step.GetProperty("obs");
            string Part(JsonElement x, string k) => x.ValueKind == JsonValueKind.Object && x.TryGetProperty(k, out var v) ? v.ToString() : "-";
            string Hand(JsonElement x) => x.ValueKind == JsonValueKind.Object && x.TryGetProperty("hand", out var h)
                ? string.Join(" ", h.EnumerateArray().Select(c => $"{c.GetProperty("card")}[a{c.GetProperty("affl_idx")}/{c.GetProperty("affl_amount")} p{c.GetProperty("playable")} e{c.GetProperty("cost")}]"))
                : "-";
            string Pw(JsonElement x) => x.ValueKind == JsonValueKind.Object && x.TryGetProperty("player", out var pl) ? pl.GetProperty("powers").ToString() : "-";
            if (path.StartsWith("legal.")) Console.WriteLine($"SHOW {path} {key}\n  game legal: {step.GetProperty("legal").ToString()[..Math.Min(900, step.GetProperty("legal").ToString().Length)]}");
            else if (kind == "potion_gate") Console.WriteLine($"SHOW {path} {key} gate {Part(o, "encounter")} game potions {Part(o, "potions")[..Math.Min(300, Part(o, "potions").Length)]} sim {Part(g0, "potions")[..Math.Min(300, Part(g0, "potions").Length)]}");
            else Console.WriteLine($"SHOW {path} {key} turn {Part(o, "turn")} {Part(o, "encounter")}\n  game hand: {Hand(o)}\n  sim hand:  {Hand(g0)}\n  game powers: {Pw(o)}\n  sim powers:  {Pw(g0)}");
        }
        bc[key] = bc.GetValueOrDefault(key) + 1;
        Tally.TryGetValue(path, out var t);
        Tally[path] = (t.N + 1, t.Example ?? ex);
        if (t.N == 0) Tally[path] = (1, ex);
    }

    static string Scalar(JsonElement e) => e.ValueKind switch
    {
        JsonValueKind.Number => e.GetDecimal().ToString(System.Globalization.CultureInfo.InvariantCulture),
        JsonValueKind.True => "true", JsonValueKind.False => "false",
        JsonValueKind.Null => "null",
        _ => e.ToString(),
    };

    public static void Print()
    {
        Console.WriteLine($"obs diff: {CleanSteps}/{Steps} steps identical; callback legal lists {CleanLegalSteps}/{LegalSteps} identical");
        foreach (var (path, (n, ex)) in Tally.OrderByDescending(kv => kv.Value.N).Take(60))
        {
            Console.WriteLine($"  {n,7}  {path}  e.g. {ex}");
            if (ByCtx.TryGetValue(path, out var bc))
                Console.WriteLine("           " + string.Join(" | ", bc.OrderByDescending(x => x.Value).Take(8).Select(x => $"{x.Key} x{x.Value}")));
        }
    }
}
