using System.Collections.Generic;
using System.IO;
using System.Linq;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;

namespace AlphaSlayer.Probe;

/// <summary>
/// --probe=cardvars: every card's (per upgrade level), relic's, potion's and enchantment's DynamicVars as the
/// observation slots see them, plus each var's kind, so the sim server can emit the same "vals" vectors.
/// Writes cardvars.json to --probe-out.
/// </summary>
public static class CardVarsDump
{
    public static void Run()
    {
        var cards = new Dictionary<string, object>();
        foreach (var canonical in ModelDb.AllCards)
        {
            var levels = new List<object>();
            var c = canonical.ToMutable();
            for (var level = 0; level < 4; level++)
            {
                levels.Add(new Dictionary<string, object>
                {
                    ["vals"] = Obs.VarValues(c.DynamicVars),
                    ["vars"] = Describe(c.DynamicVars.Values),
                });
                if (!c.IsUpgradable) break;
                c.UpgradeInternal();
            }
            cards[canonical.Id.Entry] = levels;
        }
        var payload = new Dictionary<string, object>
        {
            ["cards"] = cards,
            ["relics"] = ModelDb.AllRelics.ToDictionary(r => r.Id.Entry,
                r => (object)new Dictionary<string, object> { ["vals"] = Obs.VarValues(r.DynamicVars), ["vars"] = Describe(r.DynamicVars.Values) }),
            ["potions"] = ModelDb.AllPotions.ToDictionary(p => p.Id.Entry,
                p => (object)new Dictionary<string, object> { ["vals"] = Obs.VarValues(p.DynamicVars), ["vars"] = Describe(p.DynamicVars.Values) }),
        };
        var path = Path.Combine(Probe.OutDir, "cardvars.json");
        File.WriteAllText(path, Probe.ToJson(payload));
        Probe.Log($"cardvars written: {path} ({cards.Count} cards)");
    }

    private static object[] Describe(IEnumerable<DynamicVar> vars) => vars.Select(v => (object)new Dictionary<string, object>
    {
        ["name"] = v.Name,
        ["type"] = v.GetType().Name,
        ["base"] = (double)v.BaseValue,
        // DamageVar, BlockVar, OstyDamageVar and the Calculated damage/block vars carry the ValueProp their preview hooks see
        ["props"] = v.GetType().GetProperty("Props")?.GetValue(v)?.ToString() ?? "",
        // PowerVar<T>: the power T whose ModifyPowerAmountGiven hooks the preview runs
        ["power"] = v.GetType().IsGenericType ? ModelDb.GetId(v.GetType().GetGenericArguments()[0]).Entry : "",
    }).ToArray();
}
