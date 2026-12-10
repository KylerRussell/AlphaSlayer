using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Orbs;
using Sts2Sim.Core.Models.Powers;
using Sts2Sim.Core.ValueProps;

namespace AlphaSlayer.SimObs;

/// <summary>
/// The game's card preview (CardModel.UpdateDynamicVarPreview + each DynamicVar.UpdateCardPreview) on sim state: the
/// numbers Obs.CardValues reads in combat. The card's var list (name, type, base) per upgrade level comes from the
/// game dump; Calculated* vars use the game's multiplier formulas (base + extra x multiplier), computed from the sim's
/// own counters for the same events.
/// </summary>
public static class CardPreview
{
    private static readonly HashSet<string> CalcTypes = new() { "CalculatedVar", "CalculatedDamageVar", "CalculatedBlockVar" };
    private static readonly HashSet<string> FromOsty = new() { "PROTECTOR", "SQUEEZE", "UNLEASH" };

    /// <summary>Obs.SlotOf by var type (and name for the Osty calc).</summary>
    internal static string? SlotOf(string type, string name) => type switch
    {
        "GoldVar" => "gold",
        "MaxHpVar" => "max_hp",
        "OstyDamageVar" => "osty_damage",
        "CalculatedDamageVar" when name.Contains("Osty") => "osty_damage",
        "DamageVar" or "CalculatedDamageVar" or "ExtraDamageVar" => "damage",
        "BlockVar" or "CalculatedBlockVar" => "block",
        "RepeatVar" => "repeat",
        "CardsVar" => "cards",
        "EnergyVar" => "energy",
        "HpLossVar" => "hp_loss",
        "HealVar" => "heal",
        "StarsVar" => "stars",
        "SummonVar" => "summon",
        "ForgeVar" => "forge",
        _ when type.StartsWith("PowerVar", StringComparison.Ordinal) => "power",
        _ => null,
    };

    /// <summary>Obs.VarValues out of combat: each var's BaseValue, the first var per slot wins.</summary>
    public static Dictionary<string, object> BaseValues(GameData g, CardModel card)
    {
        var d = GameData.ValueSlots.ToDictionary(k => k, _ => (object)0);
        if (!g.CardVars.TryGetValue(card.Id.Entry, out var levels) || levels.Count == 0) return d;
        var filled = new HashSet<string>();
        foreach (var (name, type, baseValue, _, _) in levels[Math.Min(card.CurrentUpgradeLevel, levels.Count - 1)])
        {
            string? slot = SlotOf(type, name);
            if (slot == null || !filled.Add(slot)) continue;
            d[slot] = (int)CurrentBase(card, type, baseValue);
        }
        return d;
    }

    /// <summary>A var's current BaseValue: the dumped canonical value, except the cards whose slot var changes in play
    /// (the game's UpgradeValueBy / BaseValue writes outside OnUpgrade), read from the sim card's own state. Dowsing,
    /// Guilty and Monologue also change a var, but a plain DynamicVar has no slot.</summary>
    private static decimal CurrentBase(CardModel card, string type, decimal dumped) => (type, card) switch
    {
        ("DamageVar", Wither w) => w.TurnEndDamage,
        ("BlockVar", GeneticAlgorithm ga) => ga.CurrentBlock,
        (_, Disintegration d) when type.StartsWith("PowerVar", StringComparison.Ordinal) => d.PowerAmount,   // Knowledge Demon's choice
        ("DamageVar", ICardDamageVariableProvider p) when p.TryGetThrashDamageVariable(out decimal now) => now,
        _ => dumped,
    };

    public static Dictionary<string, object> Values(GameData g, CardModel card, Creature? target)
    {
        var d = GameData.ValueSlots.ToDictionary(k => k, _ => (object)0);
        if (!g.CardVars.TryGetValue(card.Id.Entry, out var levels) || levels.Count == 0) return d;
        var vars = levels[Math.Min(card.CurrentUpgradeLevel, levels.Count - 1)];
        // runGlobalHooks: in combat and in the hand or play pile
        bool global = card.CombatState != null && card.Pile?.Type is PileType.Hand or PileType.Play;
        decimal calcBase = vars.FirstOrDefault(v => v.Type == "CalculationBaseVar").Base;
        // GetExtraVar: the CalculationExtraVar, or the card's ExtraDamageVar
        decimal calcExtra = vars.Any(v => v.Type == "CalculationExtraVar")
            ? vars.First(v => v.Type == "CalculationExtraVar").Base
            : vars.FirstOrDefault(v => v.Type == "ExtraDamageVar").Base;
        var calculated = new HashSet<string>();
        foreach (var (name, type, baseValue, props, power) in vars)
        {
            string? slot = SlotOf(type, name);
            if (slot == null) continue;
            bool isCalc = CalcTypes.Contains(type);
            if (calculated.Contains(slot) && !isCalc) continue;
            d[slot] = (int)(type.StartsWith("PowerVar", StringComparison.Ordinal)
                ? PowerPreview(card, target, power, CurrentBase(card, type, baseValue), global)
                : Preview(card, target, type, CurrentBase(card, type, baseValue), props, global, calcBase, calcExtra, vars));
            if (isCalc) calculated.Add(slot);
        }
        return d;
    }

    private static decimal Preview(CardModel card, Creature? target, string type, decimal baseValue, ValueProp props, bool global,
        decimal calcBase, decimal calcExtra, List<CardVar> vars)
    {
        EnchantmentModel? ench = card.Enchantments.Count > 0 ? card.Enchantments[0] : null;
        ICombatState? combat = card.CombatState;
        Creature owner = card.Owner.Creature;
        switch (type)
        {
            case "DamageVar":
                return global ? Damage(card, target, owner, baseValue, props) : EnchantDamage(ench, baseValue, props);
            case "OstyDamageVar":
                return global ? Damage(card, target, card.Owner.Osty, baseValue, props) : EnchantDamage(ench, baseValue, props);
            case "BlockVar":
                return global ? Block(card, baseValue, props) : EnchantBlock(ench, baseValue);
            case "ExtraDamageVar":
                return ench == null ? baseValue : baseValue * ench.EnchantDamageMultiplicative(baseValue, props);
            case "CalculatedDamageVar":
            {
                decimal num = calcBase + calcExtra * Multiplier(card, target, vars);
                decimal v = global
                    ? Damage(card, target, FromOsty.Contains(card.Id.Entry) ? card.Owner.Osty : owner, num, props)
                    : EnchantDamage(ench, num, props);
                return Math.Max(v, 0m);
            }
            case "CalculatedBlockVar":
            {
                decimal num = calcBase + calcExtra * Multiplier(card, target, vars);
                return global ? Block(card, num, props) : EnchantBlock(ench, num);
            }
            case "CalculatedVar":
                return calcBase + calcExtra * Multiplier(card, target, vars);
            default:
                return baseValue;
        }
    }

    /// <summary>PowerVar&lt;T&gt;.UpdateCardPreview: ModifyPowerAmountGiven for the canonical T, only with global hooks.</summary>
    private static decimal PowerPreview(CardModel card, Creature? target, string powerId, decimal baseValue, bool global)
    {
        if (!global || card.CombatState is not ICombatState combat) return baseValue;
        var power = ModelDb.GetByIdOrNull<PowerModel>(new ModelId(ModelDb.GetCategory(typeof(PowerModel)), powerId));
        return power == null ? baseValue
            : Hook.ModifyPowerAmountGiven(combat, power, card.Owner.Creature, baseValue, target, card, out _);
    }

    private static decimal Damage(CardModel card, Creature? target, Creature? dealer, decimal amount, ValueProp props) =>
        Hook.ModifyDamage(card.Owner.RunState, card.CombatState, target, dealer, amount, props, card, null, out _);

    private static decimal Block(CardModel card, decimal amount, ValueProp props) =>
        Hook.ModifyBlock(card.CombatState!, card.Owner.Creature, amount, props, card, null, out _);

    private static decimal EnchantDamage(EnchantmentModel? e, decimal v, ValueProp props)
    {
        if (e == null) return v;
        v += e.EnchantDamageAdditive(v, props);
        return v * e.EnchantDamageMultiplicative(v, props);
    }

    private static decimal EnchantBlock(EnchantmentModel? e, decimal v) => e == null ? v : v + e.EnchantBlockAdditive(v);

    /// <summary>The game's WithMultiplier formulas (0 outside an in-progress combat, as CalculatedVar.Calculate).</summary>
    public static decimal Multiplier(CardModel card, Creature? target, List<CardVar> vars)
    {
        if (card.CombatState is not CombatState state || card.Owner.PlayerCombatState is not PlayerCombatState pcs) return 0m;
        Player owner = card.Owner;
        Creature me = owner.Creature;
        IEnumerable<CardModel> all = pcs.AllPiles.SelectMany(p => p.Cards);
        switch (card.Id.Entry)
        {
            case "ASHEN_STRIKE": return pcs.ExhaustPile.Cards.Count;
            case "BARRAGE": return pcs.OrbQueue.Orbs.Count;
            case "BEAT_INTO_SHAPE":
                return state.DamageHistory.Entries.Count(e => e.HappenedThisTurn(state) && ReferenceEquals(e.Receiver, target)
                    && ReferenceEquals(e.Dealer, me) && e.Result.Props.IsPoweredAttack());
            case "BODY_SLAM": case "DEMONIC_SHIELD": return me.Block;
            case "BULLY": return target?.GetPower<VulnerablePower>()?.Amount ?? 0m;
            case "COMPILE_DRIVER": case "SYNCHRONIZE": return pcs.OrbQueue.Orbs.Select(o => o.Id).Distinct().Count();
            case "CRESCENT_SPEAR": return all.Count(c => c.HasStarCost);
            case "DEATH_MARCH": return state.SemanticHistory.CountCardsDrawnOutsideHandDrawThisTurn(state, owner);
            case "EXPECT_A_FIGHT": return Math.Max(0m, me.GetPower<StrengthPower>()?.Amount ?? 0m);
            case "FINISHER": return pcs.AttackCardsPlayedThisTurn;
            case "FLAK_CANNON":
                return pcs.AllPiles.Where(p => p.Type != PileType.Exhaust).SelectMany(p => p.Cards).Count(c => c.Type == CardType.Status);
            case "FLECHETTES": return pcs.Hand.Cards.Count(c => c.Type == CardType.Skill);
            case "GANG_UP":
                return state.DamageHistory.Entries.Count(e => e.HappenedThisTurn(state) && ReferenceEquals(e.Receiver, target)
                    && e.Dealer != null && !ReferenceEquals(e.Dealer, me) && e.Dealer.Side == me.Side && e.Result.Props.IsPoweredAttack());
            case "GOLD_AXE": return pcs.CardsPlayedThisCombat;
            case "HELIX_DRILL":
            {
                if (card.Pile == null) return 0m;
                decimal n = state.SemanticHistory.SumEnergySpentThisTurn(state, owner);
                if (card.Pile.Type == PileType.Play) n -= card.EnergyCost;
                return n;
            }
            case "KNIFE_TRAP": return pcs.ExhaustPile.Cards.Count(c => c.Tags.Contains(CardTag.Shiv));
            case "LUNAR_BLAST": return pcs.SkillCardsPlayedThisTurn;
            case "MEMENTO_MORI": return pcs.CardsDiscardedThisTurn;
            case "MIMIC": return target?.Block ?? 0;
            case "MIND_BLAST": return pcs.DrawPile.Cards.Count;
            case "MIRAGE": return state.Enemies.Where(e => e.IsAlive).Sum(e => e.GetPower<PoisonPower>()?.Amount ?? 0m);
            case "MURDER": return pcs.CardsDrawnThisCombat;
            case "NO_ESCAPE":
            {
                decimal doom = target?.GetPower<DoomPower>()?.Amount ?? 0m;
                decimal threshold = vars.FirstOrDefault(v => v.Name == "DoomThreshold").Base;
                return threshold == 0m ? 0m : Math.Floor(doom / threshold);
            }
            case "NORMALITY": return Math.Min(3, pcs.CardsPlayedThisTurn);
            case "PERFECTED_STRIKE": return all.Count(c => c.Tags.Contains(CardTag.Strike));
            case "PRECISE_CUT":
            {
                int n = pcs.Hand.Cards.Count;
                if (card.Pile?.Type == PileType.Hand) n--;
                return -n;
            }
            case "PROTECTOR": return owner.Osty is { IsAlive: true } o1 ? o1.MaxHp : 0;
            case "PULL_FROM_BELOW":
                return state.SemanticHistory.CountThisCombat(state, CombatSemanticHistory.ActorEvent.EtherealPlayFinished, owner);
            case "RADIATE": return pcs.StarsGainedThisTurn;
            case "RATTLE": return 1 + state.SemanticHistory.CountThisTurn(state, CombatSemanticHistory.ActorEvent.OstyAttack, owner);
            case "REND":
                return target?.Powers.Count(p => p.GetTypeForAmount(p.Amount) == PowerType.Debuff && p is not ITemporaryPower) ?? 0;
            case "SACRIFICE": return owner.Osty is { IsAlive: true } o2 ? o2.MaxHp * 3 : 0;
            case "SOUL_STORM": return pcs.ExhaustPile.Cards.Count(c => c is Soul);
            case "SOVEREIGN_BLADE": return me.Powers.OfType<ParryPower>().Sum(p => p.Amount);
            case "SQUEEZE": return all.Count(c => c.Tags.Contains(CardTag.OstyAttack) && !ReferenceEquals(c, card));
            case "STACK": return pcs.DiscardPile.Cards.Count;
            case "SUPERMASSIVE": return pcs.CardsGeneratedThisCombat;
            case "TEAR_ASUNDER":
                return 1 + state.DamageHistory.Entries.Count(e => ReferenceEquals(e.Receiver, me) && e.Result.UnblockedDamage > 0m);
            case "TIMES_UP": return target?.GetPower<DoomPower>()?.Amount ?? 0m;
            case "UNLEASH": return owner.Osty is { IsAlive: true } o3 ? o3.CurrentHp : 0;
            case "VOLTAIC": return state.SemanticHistory.CountOrbsChanneledThisCombat<LightningOrb>(state, owner);
            default: return 0m;
        }
    }
}
