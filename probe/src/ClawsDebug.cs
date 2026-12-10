using System.Linq;
using HarmonyLib;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;

namespace AlphaSlayer.Probe;

/// <summary>
/// --probe=clawsdebug: does a Claws transform keep the card's enchantment in the real game? The decompiled
/// Claws.CreateMaulFromOriginal copies it, but recorded runs (sim replay SIMREF_1337, 4267, 4621) show plain Mauls.
/// Starts a run, enchants a Strike with Sharp, obtains Claws, picks that Strike, and logs the deck's Mauls.
/// </summary>
public static class ClawsDebug
{
    public static async Task RunAsync()
    {
        var h = new RunHarness();
        await h.StartRunAsync(Probe.ArgValue("probe-seed") ?? "CLAWSDEBUG", 0, "DEFECT");
        CardSelect.Install();
        var m = AccessTools.Method(typeof(Claws), "CreateMaulFromOriginal");
        Probe.Log($"CLAWSDEBUG assembly {typeof(Claws).Assembly.Location} mvid={typeof(Claws).Module.ModuleVersionId}" +
                  $" il={m.GetMethodBody()?.GetILAsByteArray()?.Length}");
        var harmony = new Harmony("alphaslayer.clawsdebug");
        harmony.Patch(AccessTools.Method(typeof(Claws), "CreateMaulFromOriginal"),
            prefix: new HarmonyMethod(typeof(ClawsDebug), Probe.HasFlag("probe-claws-reimpl") ? nameof(ReimplCreateMaul) : nameof(BeforeCreateMaul)),
            postfix: new HarmonyMethod(typeof(ClawsDebug), nameof(AfterCreateMaul)));
        harmony.Patch(AccessTools.Method(typeof(CardModel), nameof(CardModel.AfterTransformedTo)),
            prefix: new HarmonyMethod(typeof(ClawsDebug), nameof(BeforeTransformedTo)));
        harmony.Patch(AccessTools.Method(typeof(CardCmd), nameof(CardCmd.Enchant),
                new[] { typeof(EnchantmentModel), typeof(CardModel), typeof(decimal) }),
            prefix: new HarmonyMethod(typeof(ClawsDebug), nameof(BeforeEnchant)),
            postfix: new HarmonyMethod(typeof(ClawsDebug), nameof(AfterEnchant)));
        harmony.Patch(AccessTools.Method(typeof(EnchantmentModel), nameof(EnchantmentModel.CanEnchant)),
            postfix: new HarmonyMethod(typeof(ClawsDebug), nameof(AfterCanEnchant)));
        var strike = h.Player.Deck.Cards.First(c => c.Id.Entry.StartsWith("STRIKE"));
        CardCmd.Enchant<Sharp>(strike, 2m);
        Probe.Log($"CLAWSDEBUG strike enchant before: {Describe(strike)}");
        // the same steps by hand, then the private method by reflection on an unobtained Claws
        var clone = (EnchantmentModel)strike.Enchantment!.MutableClone();
        var manual = h.RunState.CreateCard<MegaCrit.Sts2.Core.Models.Cards.Maul>(h.Player);
        var can = clone.CanEnchant(manual);
        if (can) CardCmd.Enchant(clone, manual, clone.Amount);
        Probe.Log($"CLAWSDEBUG manual: canEnchant={can} -> {Describe(manual)}");

        await RunRooms.DriveWithSelections(RelicCmd.Obtain(ModelDb.Relic<Claws>().ToMutable(), h.Player), p =>
        {
            Probe.Log($"CLAWSDEBUG prompt: {string.Join(",", p.Options.Select(Describe))}");
            if (p.Options.Contains(strike)) p.Pick(strike);
            if (CardSelect.Pending == p) p.Finish();
            return Task.CompletedTask;
        });

        foreach (var c in h.Player.Deck.Cards.Where(c => c.Id.Entry == "MAUL"))
            Probe.Log($"CLAWSDEBUG deck maul: {Describe(c)}");
        Probe.Log($"CLAWSDEBUG strike still in deck: {h.Player.Deck.Cards.Contains(strike)}; real rules {RealGame.On}");
        var owned = h.Player.Relics.OfType<Claws>().Single();
        var strike2 = h.Player.Deck.Cards.First(c => c.Id.Entry.StartsWith("STRIKE") && c.Enchantment == null);
        CardCmd.Enchant<Sharp>(strike2, 2m);
        var viaReflection = (CardModel)m.Invoke(owned, new object[] { strike2, false })!;
        Probe.Log($"CLAWSDEBUG reflection on owned Claws: {Describe(strike2)} -> {Describe(viaReflection)}");
        Probe.Log("CLAWSDEBUG done");
    }

    private static bool ReimplCreateMaul(Claws __instance, CardModel original, bool forPreview, ref CardModel __result)
    {
        var card = forPreview ? ModelDb.Card<MegaCrit.Sts2.Core.Models.Cards.Maul>().ToMutable()
            : __instance.Owner.RunState.CreateCard<MegaCrit.Sts2.Core.Models.Cards.Maul>(__instance.Owner);
        Probe.Log($"CLAWSDEBUG reimpl created {Describe(card)} runState={__instance.Owner.RunState.GetType().Name}");
        var ench = original.Enchantment;
        Probe.Log($"CLAWSDEBUG reimpl original.Enchantment={ench?.Id.Entry ?? "null"}");
        if (ench != null)
        {
            var clone = (EnchantmentModel)ench.MutableClone();
            var can = clone.CanEnchant(card);
            Probe.Log($"CLAWSDEBUG reimpl canEnchant={can}");
            if (can)
            {
                if (forPreview) { card.EnchantInternal(clone, clone.Amount); clone.ModifyCard(); }
                else CardCmd.Enchant(clone, card, clone.Amount);
            }
        }
        Probe.Log($"CLAWSDEBUG reimpl result {Describe(card)}");
        __result = card;
        return false;
    }

    private static void BeforeCreateMaul(CardModel original, bool forPreview) =>
        Probe.Log($"CLAWSDEBUG enter CreateMaul(preview={forPreview}) original={Describe(original)} hash={original.GetHashCode()}");

    private static void AfterCreateMaul(CardModel original, bool forPreview, CardModel __result) =>
        Probe.Log($"CLAWSDEBUG CreateMaul(preview={forPreview}) from {Describe(original)} hash={original.GetHashCode()} -> {Describe(__result)}" +
                  $" canEnchant={(original.Enchantment != null ? ((EnchantmentModel)original.Enchantment.MutableClone()).CanEnchant(__result).ToString() : "-")}");

    private static void BeforeTransformedTo(CardModel __instance) =>
        Probe.Log($"CLAWSDEBUG AfterTransformedTo {Describe(__instance)}");

    private static void BeforeEnchant(EnchantmentModel enchantment, CardModel card, decimal amount) =>
        Probe.Log($"CLAWSDEBUG Enchant {enchantment.Id.Entry}:{amount} -> {Describe(card)}");

    private static void AfterEnchant(CardModel card) => Probe.Log($"CLAWSDEBUG after Enchant {Describe(card)}");

    private static void AfterCanEnchant(EnchantmentModel __instance, CardModel card, bool __result) =>
        Probe.Log($"CLAWSDEBUG CanEnchant {__instance.Id.Entry} {Describe(card)} pile={card.Pile?.Type} -> {__result}");

    private static string Describe(CardModel c) =>
        $"{c.Id.Entry}{(c.Enchantment != null ? "~" + c.Enchantment.Id.Entry + ":" + c.Enchantment.Amount : "")}";
}
