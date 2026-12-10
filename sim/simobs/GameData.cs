using System.Text.Json;
using Sts2Sim.Core.ValueProps;

namespace AlphaSlayer.SimObs;

/// <summary>
/// The game-side tables the observations need, exported once from the real game by the probe:
/// data/vocab.json (--probe=vocab, identical to python/vocab_m1.json: id -> index per table, 0 = none) and
/// data/cardvars.json (--probe=cardvars: every card's DynamicVar slots per upgrade level, relics', potions') and
/// data/eventmeta.json (--probe=eventmeta: each event's vars and the vars each option's text names; hover-tip ids).
/// Both are only valid for the game build they were dumped from; re-dump on a game update.
/// </summary>
public sealed class GameData
{
    public static readonly string[] ValueSlots =
        { "damage", "block", "repeat", "cards", "power", "energy", "hp_loss", "heal",
          "stars", "summon", "forge", "osty_damage", "gold", "max_hp" };

    public Dictionary<string, int> Cards = new(), Relics = new(), Powers = new(), Potions = new(), Monsters = new(),
        Enchantments = new(), Afflictions = new(), Orbs = new(), Encounters = new();

    /// <summary>Base slot values per card id and upgrade level (index = level, capped at the last dumped level).</summary>
    public Dictionary<string, List<Dictionary<string, int>>> CardVals = new();
    public Dictionary<string, Dictionary<string, int>> RelicVals = new(), PotionVals = new();
    /// <summary>Per card id and level: the game's DynamicVar list (name, type, base, ValueProp, power) for the preview port.</summary>
    public Dictionary<string, List<List<CardVar>>> CardVars = new();
    /// <summary>Per event id: its DynamicVars (name, type, canonical base) in the game's order.</summary>
    public Dictionary<string, List<CardVar>> EventVars = new();
    /// <summary>Per option TextKey: the event var names its title and description reference.</summary>
    public Dictionary<string, string[]> EventOptionVars = new();
    /// <summary>Per event id: its option TextKeys in the events table.</summary>
    public Dictionary<string, List<string>> EventOptionKeys = new();
    /// <summary>Per tip source kind ("card", "relic", "enchantment", "static", ...) and id: the tip ids it adds.</summary>
    public Dictionary<string, Dictionary<string, string[]>> Tips = new();
    /// <summary>Per relic id: its title text (Doll Room's option keys).</summary>
    public Dictionary<string, string> RelicTitles = new();

    public static GameData Load(string dir)
    {
        var g = new GameData();
        using (var v = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "vocab.json"))))
        {
            g.Cards = Table(v.RootElement, "cards"); g.Relics = Table(v.RootElement, "relics");
            g.Powers = Table(v.RootElement, "powers"); g.Potions = Table(v.RootElement, "potions");
            g.Monsters = Table(v.RootElement, "monsters"); g.Enchantments = Table(v.RootElement, "enchantments");
            g.Afflictions = Table(v.RootElement, "afflictions"); g.Orbs = Table(v.RootElement, "orbs");
            g.Encounters = Table(v.RootElement, "encounters");
        }
        using (var c = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "cardvars.json"))))
        {
            foreach (var card in c.RootElement.GetProperty("cards").EnumerateObject())
            {
                var levels = new List<Dictionary<string, int>>();
                var vars = new List<List<CardVar>>();
                foreach (var level in card.Value.EnumerateArray())
                {
                    levels.Add(Vals(level.GetProperty("vals")));
                    vars.Add(level.GetProperty("vars").EnumerateArray()
                        .Select(x => new CardVar(x.GetProperty("name").GetString()!, x.GetProperty("type").GetString()!,
                            x.GetProperty("base").GetDecimal(), Props(x),
                            x.TryGetProperty("power", out var pw) ? pw.GetString() ?? "" : "")).ToList());
                }
                g.CardVals[card.Name] = levels;
                g.CardVars[card.Name] = vars;
            }
            foreach (var r in c.RootElement.GetProperty("relics").EnumerateObject()) g.RelicVals[r.Name] = Vals(r.Value.GetProperty("vals"));
            foreach (var p in c.RootElement.GetProperty("potions").EnumerateObject()) g.PotionVals[p.Name] = Vals(p.Value.GetProperty("vals"));
        }
        using (var e = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "eventmeta.json"))))
        {
            foreach (var ev in e.RootElement.GetProperty("events").EnumerateObject())
            {
                g.EventVars[ev.Name] = ev.Value.GetProperty("vars").EnumerateArray()
                    .Select(x => new CardVar(x.GetProperty("name").GetString()!, x.GetProperty("type").GetString()!,
                        x.GetProperty("base").GetDecimal(), ValueProp.Move, "")).ToList();
                var keys = new List<string>();
                foreach (var o in ev.Value.GetProperty("options").EnumerateObject())
                {
                    keys.Add(o.Name);
                    g.EventOptionVars[o.Name] = o.Value.EnumerateArray().Select(x => x.GetString()!).ToArray();
                }
                g.EventOptionKeys[ev.Name] = keys;
            }
            foreach (var r in e.RootElement.GetProperty("relic_titles").EnumerateObject()) g.RelicTitles[r.Name] = r.Value.GetString()!;
            foreach (var kind in e.RootElement.GetProperty("tips").EnumerateObject())
                g.Tips[kind.Name] = kind.Value.EnumerateObject().ToDictionary(x => x.Name,
                    x => x.Value.EnumerateArray().Select(t => t.GetString()!).ToArray());
        }
        return g;
    }

    public static int Get(Dictionary<string, int> table, string? id) => id != null && table.TryGetValue(id, out int v) ? v : 0;

    public static Dictionary<string, int> NoVals() => ValueSlots.ToDictionary(k => k, _ => 0);

    // the probe's dump writes each table entry as "[ID, index]"
    private static Dictionary<string, int> Table(JsonElement root, string name)
    {
        var d = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var e in root.GetProperty(name).EnumerateArray())
        {
            string s = e.GetString()!.Trim('[', ']');
            int comma = s.LastIndexOf(',');
            d[s[..comma].Trim()] = int.Parse(s[(comma + 1)..].Trim());
        }
        return d;
    }

    // the var's ValueProp as the game's enum prints it ("Unpowered, Move"); a var without one previews as Move
    private static ValueProp Props(JsonElement x) =>
        x.TryGetProperty("props", out var p) && p.GetString() is { Length: > 0 } s ? Enum.Parse<ValueProp>(s) : ValueProp.Move;

    private static Dictionary<string, int> Vals(JsonElement e) =>
        ValueSlots.ToDictionary(k => k, k => e.TryGetProperty(k, out var x) ? x.GetInt32() : 0);
}

/// <summary>One game DynamicVar: Props for the damage/block vars, Power (the PowerModel id) for a PowerVar&lt;T&gt;.</summary>
public readonly record struct CardVar(string Name, string Type, decimal Base, ValueProp Props, string Power);
