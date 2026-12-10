using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Orbs;

namespace AlphaSlayer.Probe;

/// <summary>
/// The game crashes of M13/M14 (2026-10-21; kernel "segfault at 0 ... memfd:doublemapper", the IPs
/// resolved against the crashed games' perf maps in logs/crash_evidence): 52 of 55 were a hook of
/// a model already detached from its combat - LightningOrb.ApplyLightningDamage (Defect, ~40),
/// Regret.BeforeSideTurnEnd (9), GlassOrb.Passive (3) - dereferencing a null CombatState / owner /
/// pile at the hook's first lines. A stale continuation of a torn-down combat (fight restore, a
/// rollout's end) calls them after the teardown (the drain, Probe.DrainGameWaitsAsync, only waits
/// for counted game waits), and in this process a null dereference in game code is a SIGSEGV
/// that kills the game, not an exception. A detached model does nothing in the shipped game, so
/// the hook is skipped (counted). --probe-no-stale-models turns this off.
/// </summary>
public static class StaleModels
{
    public static long Skipped;
    private static readonly FieldInfo OrbOwner = AccessTools.Field(typeof(OrbModel), "_owner");
    private static readonly FieldInfo CardOwner = AccessTools.Field(typeof(CardModel), "_owner");

    public static void Install()
    {
        if (Probe.HasFlag("probe-no-stale-models")) return;
        var h = new Harmony("alphaslayer.probe.stalemodels");
        var n = 0;
        foreach (var t in typeof(OrbModel).Assembly.GetTypes().Where(t => t.IsSubclassOf(typeof(OrbModel)) && !t.IsAbstract))
        {
            var passive = t.GetMethod("Passive", BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly);
            if (passive != null && passive.ReturnType == typeof(Task))
            { h.Patch(passive, prefix: new HarmonyMethod(typeof(StaleModels), nameof(OrbTask))); n++; }
            var evoke = t.GetMethod("Evoke", BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly);
            if (evoke != null && evoke.ReturnType == typeof(Task<IEnumerable<Creature>>))
            { h.Patch(evoke, prefix: new HarmonyMethod(typeof(StaleModels), nameof(OrbTargets))); n++; }
        }
        h.Patch(AccessTools.Method(typeof(LightningOrb), "ApplyLightningDamage"),
            prefix: new HarmonyMethod(typeof(StaleModels), nameof(OrbTargets)));
        h.Patch(AccessTools.Method(typeof(Regret), nameof(Regret.BeforeSideTurnEnd)),
            prefix: new HarmonyMethod(typeof(StaleModels), nameof(CardTask)));
        Probe.Log($"stale model guard installed ({n + 2} hooks)");
    }

    private static bool OrbDetached(OrbModel orb) =>
        OrbOwner.GetValue(orb) is not Player p || p.Creature?.CombatState == null;

    private static bool CardDetached(CardModel card) =>
        CardOwner.GetValue(card) is not Player p || p.Creature?.CombatState == null || card.Pile == null;

    private static bool OrbTask(OrbModel __instance, ref Task __result)
    {
        if (!OrbDetached(__instance)) return true;
        Skipped++;
        __result = Task.CompletedTask;
        return false;
    }

    private static bool OrbTargets(OrbModel __instance, ref Task<IEnumerable<Creature>> __result)
    {
        if (!OrbDetached(__instance)) return true;
        Skipped++;
        __result = Task.FromResult<IEnumerable<Creature>>(Array.Empty<Creature>());
        return false;
    }

    private static bool CardTask(CardModel __instance, ref Task __result)
    {
        if (!CardDetached(__instance)) return true;
        Skipped++;
        __result = Task.CompletedTask;
        return false;
    }
}
