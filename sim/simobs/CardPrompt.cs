using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Models;

namespace AlphaSlayer.SimObs;

/// <summary>What an out-of-combat card prompt is for, kept the way the probe keeps it (SelectMode + RunServe's
/// _selPurpose): the deck command that raised it notes its mode (also when it picks without asking, so the mode
/// stays for a later prompt in the same room); the rest / event / shop choice notes a fallback purpose. Both are
/// cleared when a run card prompt has been answered and when a room starts.</summary>
public sealed class CardPrompt
{
    public string? Mode;                    // "upgrade", "enchant:<ID>", "transform", "remove", "deck"
    public EnchantmentModel? Enchantment;   // mode enchant: which enchantment and how much
    public int EnchantAmount;
    public string? ChoicePurpose;           // "rest:<OPTION>", "event:<TextKey>", "shop:<kind>"

    public string Purpose => Mode ?? ChoicePurpose ?? "";

    public void Clear()
    {
        Mode = null;
        Enchantment = null;
        EnchantAmount = 0;
        ChoicePurpose = null;
    }

    /// <summary>The probe's SelectMode prefixes: a generic deck pick keeps an earlier mode (the removal command
    /// calls it); an upgrade, transform or removal leaves an earlier enchantment in place.</summary>
    public void Note(CardSelectionRequest request) => Note(request.Mode, request.Enchantment, request.EnchantAmount);

    public void Note(string? mode, EnchantmentModel? enchantment = null, int amount = 0)
    {
        if (mode == null) return;
        if (mode == "deck") { Mode ??= mode; return; }
        Mode = mode;
        if (enchantment != null)
        {
            Enchantment = enchantment;
            EnchantAmount = amount;
        }
    }
}
