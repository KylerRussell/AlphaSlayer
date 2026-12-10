using System;
using System.Collections.Generic;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rewards;

namespace AlphaSlayer.Probe;

/// <summary>
/// The headless game runs with TestMode.IsOn (the engine's node-layer bypass, see README), and a
/// few TestMode branches change GAME RULES, not just visuals. Found by auditing every TestMode
/// branch in sts2.dll v0.111 against the sim replay (sim/replay, 2026-10-27); these put the
/// real game's (TestMode.IsOff) rule back:
///
///  - MerchantPotionEntry.CalcCost: the real game scales each potion's price by
///    Shops.NextFloat(0.95, 1.05); TestMode keeps the flat 50/75/100 and skips that draw, which
///    also shifts every later roll of the player's shop RNG.
///  - CallingBell: the real bell offers a random Common, Uncommon and Rare relic; TestMode gives
///    Anchor, Gremlin Horn and Mummified Hand.
///  - Cauldron: the real one offers 5 random potions; TestMode gives a fixed five.
///  - Choose-a-card prompts that may not be skipped (canSkip false) were skippable through a selector.
///  - A fight ended as won when no enemy was hittable: the Test Subject boss (revives twice) was
///    "beaten" at its first form (Episodes.EnemiesCleared).
///
/// - Trial's Double Down opens an abandon-run confirmation TestMode never creates, so the option did nothing;
///   it ends the run as a death (RunRooms event loop).
///
/// Also probe bugs (not TestMode): after a card prompt in a fight, the next observation was taken
/// before the card finished resolving (RunServe.ApplyCombatChoiceAsync); a shop kept offering its bought, now empty slots;
/// and its card removal stayed for sale after use (RunRooms.ResolveShopAsync)
/// (RunRooms.DescribeShop); with this flag they are not offered.
///
/// Still TestMode (no rule to restore here): ScrollBoxes' "choose a bundle" takes the first
/// bundle (CardSelectCmd.FromChooseABundleScreen); the agent is not asked.
///
/// On by default since 2026-10-28 (Kyler: as accurate to the real game as possible, even if earlier evals are no longer
/// comparable); --probe-legacy-rules restores the old TestMode behaviour. --probe-real-rules is accepted and redundant.
/// </summary>
public static class RealGame
{
    public static bool On => !Probe.HasFlag("probe-legacy-rules");
    private static bool _installed;

    public static void Install()
    {
        if (_installed || !On) return;
        _installed = true;
        var h = new Harmony("alphaslayer.probe.realgame");
        h.Patch(AccessTools.Method(typeof(MerchantPotionEntry), nameof(MerchantPotionEntry.CalcCost)),
            postfix: new HarmonyMethod(typeof(RealGame), nameof(PotionCostPostfix)));
        h.Patch(AccessTools.Method(typeof(CallingBell), "GenerateRewards"),
            prefix: new HarmonyMethod(typeof(RealGame), nameof(CallingBellPrefix)));
        h.Patch(AccessTools.Method(typeof(Cauldron), "GenerateRewards"),
            prefix: new HarmonyMethod(typeof(RealGame), nameof(CauldronPrefix)));
        h.Patch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.Commands.CardSelectCmd), "FromChooseACardScreen"),
            prefix: new HarmonyMethod(typeof(RealGame), nameof(ChooseACardPrefix)));
        Probe.Log("RealGame: potion prices, Calling Bell, Cauldron and unskippable choose-a-card follow the real rules");
    }

    private static readonly AccessTools.FieldRef<MerchantEntry, int> Cost =
        AccessTools.FieldRefAccess<MerchantEntry, int>("_cost");
    private static readonly AccessTools.FieldRef<MerchantEntry, Player> Owner =
        AccessTools.FieldRefAccess<MerchantEntry, Player>("_player");

    private static void PotionCostPostfix(MerchantPotionEntry __instance)
    {
        // MerchantPotionEntry.CalcCost's TestMode.IsOff branch, verbatim
        ref var cost = ref Cost(__instance);
        cost = (int)Godot.Mathf.Round((float)cost * Owner(__instance).PlayerRng.Shops.NextFloat(0.95f, 1.05f));
    }

    /// <summary>CardSelectCmd.FromChooseACardScreen hands a registered selector (ours) min 0 whatever
    /// canSkip says; the real screen only offers a skip when canSkip (3 of 13 callers, e.g. Knowledge
    /// Demon's curse, may not be skipped). Read by CardSelect.GetSelectedCards, which it calls
    /// synchronously.</summary>
    [ThreadStatic] public static bool ChooseACardNoSkip;

    private static void ChooseACardPrefix(System.Collections.Generic.IReadOnlyList<MegaCrit.Sts2.Core.Models.CardModel> cards, bool canSkip) =>
        ChooseACardNoSkip = !canSkip && cards is { Count: > 0 } && cards.Count <= 3;   // else it returns before asking

    private static bool CallingBellPrefix(CallingBell __instance, ref List<Reward> __result)
    {
        __result = new List<Reward>
        {
            new RelicReward(RelicRarity.Common, __instance.Owner),
            new RelicReward(RelicRarity.Uncommon, __instance.Owner),
            new RelicReward(RelicRarity.Rare, __instance.Owner),
        };
        return false;
    }

    private static bool CauldronPrefix(Cauldron __instance, ref List<Reward> __result)
    {
        var n = __instance.DynamicVars["Potions"].IntValue;
        __result = new List<Reward>();
        for (var i = 0; i < n; i++) __result.Add(new PotionReward(__instance.Owner));
        return false;
    }
}
