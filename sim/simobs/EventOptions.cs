using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Runs;

namespace AlphaSlayer.SimObs;

/// <summary>The probe's event options (RunRooms' EventOptionInfo.ToDict), built from a sim event: the choosable
/// options (locked ones are context the policy never gets), each with the game's text key, relic, lethal flag, the
/// event numbers its text names ("vals"), all the event's numbers ("event_vals") and its hover tips.</summary>
public sealed class EventOptions(GameData g)
{
    public List<Dictionary<string, object>> Build(EventModel ev, Player player)
    {
        string eventId = ev.Id.Entry;
        Dictionary<string, decimal> values = EventValues(ev);
        var all = g.EventVars.TryGetValue(eventId, out var vars) ? vars : new List<CardVar>();
        var result = new List<Dictionary<string, object>>();
        for (int i = 0; i < ev.CurrentOptions.Count; i++)
        {
            EventOption o = ev.CurrentOptions[i];
            if (o.IsLocked) continue;
            string textKey = o.TextKey is { } k
                ? k.StartsWith("relic_title:", StringComparison.Ordinal) ? g.RelicTitles.GetValueOrDefault(k[12..], k) : k
                : ResolveTextKey(eventId, o.Key);
            List<string> tips = Tips(o, player);
            var cards = tips.Where(t => t.StartsWith("CARD.", StringComparison.Ordinal))
                .Select(t => t["CARD.".Length..].TrimEnd('+')).ToList();
            result.Add(new Dictionary<string, object>
            {
                ["index"] = i,
                ["key"] = textKey,
                ["locked"] = false,
                ["proceed"] = o.IsProceed,
                ["chosen"] = o.WasChosen,
                ["relic"] = o.Relic?.Id.Entry ?? "",
                ["relic_idx"] = GameData.Get(g.Relics, o.Relic?.Id.Entry),
                ["will_kill"] = o.WillKillPlayer?.Invoke(player) ?? false,
                ["event"] = eventId,
                ["vals"] = OptionValues(all, values, textKey),
                ["event_vals"] = VarValues(all, values),
                ["tips"] = tips.ToArray(),
                ["cards"] = cards.ToArray(),
                ["card_idxs"] = cards.Select(c => (object)GameData.Get(g.Cards, c)).ToArray(),
            });
        }
        return result;
    }

    /// <summary>The event's current numbers by the game's var names: what the sim event displays (its visible
    /// values and DisplayVars), else the var's canonical value.</summary>
    public static Dictionary<string, decimal> EventValues(EventModel ev)
    {
        var d = new Dictionary<string, decimal>(StringComparer.Ordinal);
        foreach (var (name, value) in ev.DisplayVars) d.TryAdd(name, value);
        VisibleDecisionSnapshot state = ev.GetVisibleState();
        foreach (VisibleValue v in state.Metadata.ContextValues.Concat(state.Metadata.DisplayOptions.SelectMany(o => o.Values)))
            if (v.Kind is VisibleValueKind.Integer or VisibleValueKind.DisplayDecimal && decimal.TryParse(v.Value,
                    System.Globalization.NumberStyles.Number, System.Globalization.CultureInfo.InvariantCulture, out decimal x))
                d.TryAdd(v.Name, x);
        return d;
    }

    /// <summary>The option's TextKey when the sim names it only by its last part: the one key of the event that
    /// ends in it (the sim's page-prefixed names "PAGE_OPTION" as a fallback).</summary>
    public string ResolveTextKey(string eventId, string key)
    {
        if (!g.EventOptionKeys.TryGetValue(eventId, out var keys)) return key;
        var hits = keys.Where(k => k.EndsWith(".options." + key, StringComparison.OrdinalIgnoreCase)).ToList();
        if (hits.Count == 1) return hits[0];
        hits = keys.Where(k => k.Split('.') is { Length: 5 } p &&
            string.Equals(p[2] + "_" + p[4], key, StringComparison.OrdinalIgnoreCase)).ToList();
        return hits.Count == 1 ? hits[0] : key;
    }

    private List<string> Tips(EventOption o, Player player)
    {
        var tips = new List<string>();
        if (o.HoverTips.Count == 0 && o.Relic != null)   // EventOption.FromRelic: the relic's own tips
            return RelicOwnTips(o.Relic, player);
        IEnumerable<HoverTipSource> sources = o.HoverTips;
        foreach (HoverTipSource s in sources)
        {
            if (s.Kind is "card_only" or "card_only_upgraded")
            {
                string kind = s.Kind == "card_only" ? "card" : "card_upgraded";
                if (g.Tips[kind].TryGetValue(s.Id, out var cardTips)) tips.Add(cardTips[0]);
                continue;
            }
            if (s.Kind == "relic_wax")
            {
                // RelicModel.Title through ToyBox.WaxRelicPrefix
                string[] relicTips = Tip("relic", s.Id);
                tips.Add(relicTips[0].Replace($"Title=relics.{s.Id}.title", "Title=relics.TOY_BOX.waxRelicPrefix"));
                tips.AddRange(relicTips.Skip(1));
                continue;
            }
            if (g.Tips.TryGetValue(s.Kind, out var table) && table.TryGetValue(s.Id, out var ids)) tips.AddRange(ids);
            else tips.Add($"?{s.Kind}:{s.Id}");
        }
        return tips;
    }

    /// <summary>RelicModel.HoverTipsExcludingRelic for the relic as the option holds it: the dumped tips, except the
    /// relics that set theirs up for the player (Archaic Tooth's starter and transformed cards, Dusty Tome's ancient
    /// card, Touch of Orobas' starter and upgraded relics).</summary>
    private List<string> RelicOwnTips(RelicModel relic, Player player)
    {
        switch (relic)
        {
            case Sts2Sim.Core.Models.Relics.ArchaicTooth:
                var list = new List<string>();
                CardModel? starter = player.Deck.Cards.FirstOrDefault(Sts2Sim.Core.Models.Relics.ArchaicTooth.IsTranscendenceStarter);
                if (starter == null) return list;
                CardModel ancient = (CardModel)Sts2Sim.Core.Models.Relics.ArchaicTooth.TryGetTranscendenceUpgrade(starter)!.MutableClone();
                if (starter.IsUpgraded && ancient.IsUpgradable) ancient.Upgrade();
                if (starter.Enchantments.SingleOrDefault() is { } e && e.CanEnchant(ancient))
                    Sts2Sim.Core.Commands.CardCmd.Enchant((EnchantmentModel)e.MutableClone(), ancient, e.Magnitude).GetAwaiter().GetResult();
                foreach (CardModel c in new[] { starter, ancient })
                {
                    list.AddRange(CardTips(c));
                    list.Add(CardTip(c.Id.Entry, c.IsUpgraded));
                }
                return list;
            case Sts2Sim.Core.Models.Relics.DustyTome { AncientCard: { } card }:
                return [.. Tip("card", card.Entry).Skip(1), CardTip(card.Entry, upgraded: true)];
            case Sts2Sim.Core.Models.Relics.TouchOfOrobas { StarterRelic: { } from, UpgradedRelic: { } to }:
                return [.. Tip("relic", from.Entry), .. Tip("relic", to.Entry)];
            default:
                return Tip("relic_excluding_itself", relic.Id.Entry).ToList();
        }
    }

    private string[] Tip(string kind, string id) =>
        g.Tips.TryGetValue(kind, out var table) && table.TryGetValue(id, out var ids) ? ids : [$"?{kind}:{id}"];

    private static string CardTip(string id, bool upgraded) => "CARD." + id + (upgraded ? "+" : "");

    /// <summary>CardModel.HoverTips of a card instance: its extra tips, its enchantment's and affliction's tips, then
    /// the evoke/block/keyword tips, without repeats.</summary>
    private IEnumerable<string> CardTips(CardModel c)
    {
        string up = c.IsUpgraded ? "_upgraded" : "";
        var list = new List<string>(Tip("card_extra" + up, c.Id.Entry));
        foreach (EnchantmentModel e in c.Enchantments) list.AddRange(Tip("enchantment", e.Id.Entry));
        if (c.Affliction != null) list.AddRange(Tip("affliction", c.Affliction.Id.Entry));
        list.AddRange(Tip("card_tail" + up, c.Id.Entry));
        return list.Distinct();
    }

    /// <summary>The probe's OptionValues: the slots of the event vars the option's text names (nonzero values).</summary>
    private Dictionary<string, object> OptionValues(List<CardVar> vars, Dictionary<string, decimal> values, string textKey)
    {
        var d = GameData.ValueSlots.ToDictionary(k => k, _ => (object)0);
        if (!g.EventOptionVars.TryGetValue(textKey, out var named) || named.Length == 0) return d;
        foreach (CardVar v in vars)
        {
            if (!named.Contains(v.Name) || CardPreview.SlotOf(v.Type, v.Name) is not { } slot) continue;
            int x = (int)(values.TryGetValue(v.Name, out decimal now) ? now : v.Base);
            if (x != 0) d[slot] = x;
        }
        return d;
    }

    /// <summary>Obs.VarValues: each var's value, the first var per slot wins.</summary>
    private static Dictionary<string, object> VarValues(List<CardVar> vars, Dictionary<string, decimal> values)
    {
        var d = GameData.ValueSlots.ToDictionary(k => k, _ => (object)0);
        var filled = new HashSet<string>();
        foreach (CardVar v in vars)
        {
            if (CardPreview.SlotOf(v.Type, v.Name) is not { } slot || !filled.Add(slot)) continue;
            d[slot] = (int)(values.TryGetValue(v.Name, out decimal now) ? now : v.Base);
        }
        return d;
    }
}
