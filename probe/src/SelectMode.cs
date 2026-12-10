using System;
using System.Collections.Generic;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace AlphaSlayer.Probe;

/// <summary>
/// What an out-of-combat card prompt is FOR. The selector the probe implements
/// (CardSelect.GetSelectedCards) only gets the options, so the deck-selection commands that raise
/// those prompts are patched to note their mode first: upgrade, enchant (which enchantment, how
/// much), transform, remove, or a generic deck pick. RunServe.SelectionAnswer sends the mode as
/// the options' "purpose" and previews each option as the mode would leave it (upgraded,
/// enchanted), so "which card" is a choice the policy can actually see.
/// </summary>
public static class SelectMode
{
    public static string Mode;                  // "upgrade", "enchant:<ID>", "transform", "remove", "deck"
    public static EnchantmentModel Enchantment; // mode enchant: the canonical model and amount
    public static int EnchantAmount;
    private static bool _installed;

    public static void Install()
    {
        if (_installed) return;
        var h = new Harmony("alphaslayer.probe.selectmode");
        var t = typeof(CardSelectCmd);
        Patch(h, t, "FromDeckForUpgrade", new[] { typeof(Player), typeof(CardSelectorPrefs) }, nameof(Upgrade));
        Patch(h, t, "FromDeckForTransformation", null, nameof(Transform));
        Patch(h, t, "FromDeckForEnchantment",
              new[] { typeof(IReadOnlyList<CardModel>), typeof(EnchantmentModel), typeof(int), typeof(CardSelectorPrefs) },
              nameof(Enchant));
        Patch(h, t, "FromDeckForRemoval", null, nameof(Remove));
        Patch(h, t, "FromDeckGeneric", null, nameof(Generic));
        _installed = true;
        Probe.Log("select mode: deck-selection commands patched");
    }

    private static void Patch(Harmony h, Type t, string name, Type[] args, string prefix)
    {
        try
        {
            var m = args == null ? AccessTools.Method(t, name) : AccessTools.Method(t, name, args);
            if (m == null) { Probe.Log($"  select mode: {name} not found"); return; }
            h.Patch(m, prefix: new HarmonyMethod(AccessTools.Method(typeof(SelectMode), prefix)));
        }
        catch (Exception e) { Probe.Log($"  select mode: patching {name} failed: {e.Message}"); }
    }

    public static void Clear() { Mode = null; Enchantment = null; EnchantAmount = 0; }

    private static void Upgrade() => Mode = "upgrade";
    private static void Transform() => Mode = "transform";
    private static void Remove() => Mode = "remove";
    private static void Generic() { Mode ??= "deck"; }   // removal calls the generic pick: keep "remove"
    private static void Enchant(EnchantmentModel enchantment, int amount)
    {
        Mode = $"enchant:{enchantment?.Id.Entry}";
        Enchantment = enchantment;
        EnchantAmount = amount;
    }
}
