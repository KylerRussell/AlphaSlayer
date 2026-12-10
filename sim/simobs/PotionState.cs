using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Potions;
using Sts2Sim.Core.Models;

namespace AlphaSlayer.SimObs;

/// <summary>The run policy's potion gate for the current fight (the probe's Potions.Enabled / Allowed): "allow" at
/// the potion_gate decision opens every slot, "deny" (or no potions, so no decision) keeps it closed; it closes when
/// the fight ends.</summary>
public sealed class PotionGate
{
    public bool Enabled;
    public HashSet<int>? Allowed;

    public void Set(IEnumerable<int>? allowedSlots)
    {
        Enabled = true;
        Allowed = allowedSlots == null ? null : new HashSet<int>(allowedSlots);
    }

    public void Clear()
    {
        Enabled = false;
        Allowed = null;
    }

    public bool IsGated(int slot) => !Enabled || (Allowed != null && !Allowed.Contains(slot));
}

/// <summary>The probe's Potions: the belt as the policy sees it and which potions can be drunk now. Slots index the
/// held potions in belt order without the empty slots (the game's Player.Potions).</summary>
public static class PotionState
{
    public static List<PotionModel> Held(Player player) => player.PotionSlots.Where(p => p != null).Select(p => p!).ToList();

    /// <summary>The probe's IsUsableNow: what the potion popup lets the player click, ignoring the gate.</summary>
    public static bool IsUsableNow(PotionModel p, Player player, bool inCombat)
    {
        if (player.Creature == null || player.Creature.IsDead) return false;
        if (!player.CanUseOrRemovePotions || !p.PassesCustomUsabilityCheck) return false;
        switch (p.Usage)
        {
            case PotionUsage.AnyTime:
                return true;
            case PotionUsage.CombatOnly:
                if (!inCombat) return false;
                return player.Creature.CombatState is CombatState { Engine: { IsInProgress: true } } cs &&
                       cs.CurrentSide == player.Creature.Side;
            default:   // Automatic fires on its own
                return false;
        }
    }

    /// <summary>The game's PotionModel.IsValidTarget.</summary>
    public static bool IsValidTarget(PotionModel p, Creature? target)
    {
        if (target == null)
            return p.TargetType == TargetType.TargetedNoCreature || !IsSingleTarget(p.TargetType);
        if (!target.IsAlive) return false;
        Creature owner = p.Owner.Creature;
        return p.TargetType switch
        {
            TargetType.AnyEnemy => target.Side != owner.Side,
            TargetType.AnyAlly => target.Side == owner.Side && target != owner,
            TargetType.AnyPlayer => target.IsPlayer,
            TargetType.Self => target == owner,
            _ => false,
        };
    }

    private static bool IsSingleTarget(TargetType t) =>
        t is TargetType.Self or TargetType.AnyEnemy or TargetType.AnyPlayer or TargetType.AnyAlly or TargetType.TargetedNoCreature;

    /// <summary>The probe's Potions.Describe.</summary>
    public static object[] Describe(GameData g, Player player, bool inCombat, PotionGate gate) =>
        Held(player).Select((p, i) => (object)new Dictionary<string, object>
        {
            ["slot"] = i,
            ["potion"] = p.Id.Entry,
            ["potion_idx"] = GameData.Get(g.Potions, p.Id.Entry),
            ["usage"] = p.Usage.ToString(),
            ["target_type"] = (int)p.TargetType,
            ["usable"] = IsUsableNow(p, player, inCombat),
            ["gated"] = gate.IsGated(i),
            ["vals"] = g.PotionVals.TryGetValue(p.Id.Entry, out var v) ? v.ToDictionary(kv => kv.Key, kv => (object)kv.Value) : GameData.NoVals().ToDictionary(kv => kv.Key, kv => (object)kv.Value),
        }).ToArray();
}
