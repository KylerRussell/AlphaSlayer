using System;
using System.Collections.Generic;
using System.Linq;
using System.IO;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.HoverTips;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;

namespace AlphaSlayer.Probe;

/// <summary>
/// --probe=eventmeta: what the sim needs to build the event options' observation (RunRooms' EventOptionInfo).
/// Per event: its DynamicVars (name, kind, canonical value) and, per option text key in the events table, the var
/// names its title and description reference (OptionValues' attribution). Per hover-tip source: the tip ids the game's
/// HoverTipFactory produces (cards with their tips, relics, potions, enchantments, powers, orbs, afflictions, static
/// tips, keywords). Writes eventmeta.json to --probe-out.
/// </summary>
public static class EventMetaDump
{
    private static readonly Regex VarRef = new(@"\{([A-Za-z0-9_]+)");

    public static void Run()
    {
        var table = LocManager.Instance.GetTable("events");
        var events = new Dictionary<string, object>();
        foreach (var ev in ModelDb.All.OfType<EventModel>().OrderBy(e => e.Id.Entry))
        {
            var options = new SortedDictionary<string, object>();
            foreach (var loc in Try(() => table.GetLocStringsWithPrefix(ev.Id.Entry + ".pages."), Array.Empty<LocString>()))
            {
                var key = loc.LocEntryKey;
                if (!key.Contains(".options.")) continue;
                var cut = key.LastIndexOf('.');
                var textKey = key[..cut];
                var names = options.TryGetValue(textKey, out var o) ? (SortedSet<string>)o : new SortedSet<string>();
                foreach (Match m in VarRef.Matches(Try(() => loc.GetRawText(), "") ?? "")) names.Add(m.Groups[1].Value);
                options[textKey] = names;
            }
            events[ev.Id.Entry] = new Dictionary<string, object>
            {
                ["vars"] = Try(() => Describe(ev.DynamicVars.Values), Array.Empty<object>()),
                ["vals"] = Try(() => Obs.VarValues(ev.DynamicVars), Obs.NoValues),
                ["options"] = options.ToDictionary(kv => kv.Key, kv => (object)((SortedSet<string>)kv.Value).ToArray()),
            };
        }

        var tips = new Dictionary<string, object>
        {
            ["card"] = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => Ids(() => new[] { HoverTipFactory.FromCard(c) }.Concat(c.HoverTips))),
            ["card_upgraded"] = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => Ids(() => new[] { HoverTipFactory.FromCard(c, upgrade: true) }.Concat(c.HoverTips))),
            ["relic"] = ModelDb.AllRelics.ToDictionary(r => r.Id.Entry, r => Ids(() => HoverTipFactory.FromRelic(r))),
            ["relic_excluding_itself"] = ModelDb.AllRelics.ToDictionary(r => r.Id.Entry, r => Ids(() => HoverTipFactory.FromRelicExcludingItself(r))),
            ["potion"] = ModelDb.AllPotions.ToDictionary(p => p.Id.Entry, p => Ids(() => new[] { HoverTipFactory.FromPotion(p) })),
            // PotionModel.HoverTips: the potion with its own tips (The Future of Potions' options)
            ["potion_tips"] = ModelDb.AllPotions.ToDictionary(p => p.Id.Entry, p => Ids(() => p.HoverTips)),
            ["power"] = ModelDb.AllPowers.ToDictionary(p => p.Id.Entry, p => Ids(() => new[] { HoverTipFactory.FromPower(p) }.Concat(p.HoverTips))),
            ["enchantment"] = ModelDb.All.OfType<EnchantmentModel>().ToDictionary(e => e.Id.Entry, e => Ids(() =>
            {
                var m = (EnchantmentModel)e.ToMutable();
                m.Amount = 1;
                m.RecalculateValues();
                return m.HoverTips;
            })),
            ["affliction"] = ModelDb.All.OfType<AfflictionModel>().ToDictionary(a => a.Id.Entry, a => Ids(() =>
            {
                var m = (AfflictionModel)a.ToMutable();
                m.Amount = 1;
                return m.HoverTips;
            })),
            ["orb"] = ModelDb.All.OfType<OrbModel>().ToDictionary(o => o.Id.Entry, o => Ids(() => new IHoverTip[] { o.DumbHoverTip })),
            ["static"] = Enum.GetValues<StaticHoverTip>().ToDictionary(t => t.ToString(), t => Ids(() => new[] { HoverTipFactory.Static(t) })),
            ["keyword"] = Enum.GetValues<CardKeyword>().ToDictionary(k => k.ToString(), k => Ids(() => new[] { HoverTipFactory.FromKeyword(k) })),
        };

        var path = Path.Combine(Probe.OutDir, "eventmeta.json");
        // a card's hover tips in the parts CardModel.HoverTips joins (ExtraHoverTips, then the enchantment's and
        // affliction's tips, then replay/evoke/block/keyword tips, distinct), so an enchanted or upgraded instance's
        // tips can be rebuilt (Archaic Tooth's starter card)
        tips["card_extra"] = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => Ids(() => Extra(c)));
        tips["card_extra_upgraded"] = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => Ids(() => Extra(Upgraded(c))));
        tips["card_tail"] = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => Ids(() => Tail(c)));
        tips["card_tail_upgraded"] = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => Ids(() => Tail(Upgraded(c))));

        // a relic's title text: Doll Room's doll options use it as their text key
        var relicTitles = ModelDb.AllRelics.ToDictionary(r => r.Id.Entry, r => (object)Try(() => r.Title.GetRawText(), ""));
        File.WriteAllText(path, Probe.ToJson(new Dictionary<string, object>
            { ["events"] = events, ["tips"] = tips, ["relic_titles"] = relicTitles }));
        Probe.Log($"eventmeta written: {path} ({events.Count} events)");
    }

    private static CardModel Upgraded(CardModel c)
    {
        var u = (CardModel)c.MutableClone();
        u.UpgradeInternal();
        u.FinalizeUpgradeInternal();
        return u;
    }

    private static IEnumerable<IHoverTip> Extra(CardModel c) =>
        (IEnumerable<IHoverTip>)typeof(CardModel).GetProperty("ExtraHoverTips",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(c)!;

    // CardModel.HoverTips after the enchantment and affliction tips, before Distinct
    private static IEnumerable<IHoverTip> Tail(CardModel c)
    {
        var list = new List<IHoverTip>();
        if (c.OrbEvokeType != OrbEvokeType.None) list.Add(HoverTipFactory.Static(StaticHoverTip.Evoke));
        if (c.GainsBlock) list.Add(HoverTipFactory.Static(StaticHoverTip.Block));
        foreach (var keyword in c.Keywords)
        {
            list.Add(HoverTipFactory.FromKeyword(keyword));
            if (keyword == CardKeyword.Ethereal) list.Add(HoverTipFactory.FromKeyword(CardKeyword.Exhaust));
        }
        return list;
    }

    private static object Ids(Func<IEnumerable<IHoverTip>> tips) =>
        Try(() => tips().Select(t => t?.Id).Where(x => !string.IsNullOrEmpty(x)).Cast<object>().ToArray(), new object[] { "!error" });

    private static object[] Describe(IEnumerable<DynamicVar> vars) => vars.Select(v => (object)new Dictionary<string, object>
    {
        ["name"] = v.Name,
        ["type"] = v.GetType().Name,
        ["base"] = (double)v.BaseValue,
    }).ToArray();

    private static T Try<T>(Func<T> f, T fallback)
    {
        try { return f(); }
        catch { return fallback; }
    }
}
