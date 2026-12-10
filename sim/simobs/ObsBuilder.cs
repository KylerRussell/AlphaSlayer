using Sts2Sim.Core.Helpers;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Orbs;
using Sts2Sim.Core.MonsterMoves;
using Sts2Sim.Core.MonsterMoves.Intents;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.ValueProps;

namespace AlphaSlayer.SimObs;

/// <summary>
/// The probe's observations (probe/src/Obs.cs, RunHarness.PlayerObs/MapObs), built from sim state with the same keys
/// and values, so the policy reads the sim exactly as it reads the real game. The replay (sim/replay, OBS_DIFF=1)
/// diffs these against the recorded game observations at every step.
/// </summary>
public sealed class ObsBuilder(GameData g)
{
    public GameData Data => g;

    // ---------- shared tokens ----------

    /// <summary>The game's CardKeyword ordinals (None, Exhaust, Ethereal, Innate, Unplayable, Retain, Sly, Eternal);
    /// the sim's enum orders Retain/Sly before Unplayable.</summary>
    private static int GameKeywordBit(CardKeyword k) => k switch
    {
        CardKeyword.Exhaust => 1, CardKeyword.Ethereal => 2, CardKeyword.Innate => 3, CardKeyword.Unplayable => 4,
        CardKeyword.Retain => 5, CardKeyword.Sly => 6, CardKeyword.Eternal => 7, _ => 0,
    };

    public static int Keywords(CardModel c)
    {
        int m = 0;
        foreach (CardKeyword k in c.Keywords)
        {
            int b = GameKeywordBit(k);
            if (b > 0) m |= 1 << b;
        }
        return m;
    }

    /// <summary>Base slot values (the game's DynamicVar BaseValue) for this card's id and upgrade level.</summary>
    public Dictionary<string, object> BaseCardVals(CardModel c) => CardPreview.BaseValues(g, c);

    /// <summary>Obs.CardInfo: the card fields every context shares.</summary>
    public Dictionary<string, object> CardInfo(CardModel c)
    {
        EnchantmentModel? ench = c.Enchantments.Count > 0 ? c.Enchantments[0] : null;
        return new Dictionary<string, object>
        {
            ["card"] = c.Id.Entry,
            ["card_idx"] = GameData.Get(g.Cards, c.Id.Entry),
            ["upgrade"] = c.CurrentUpgradeLevel,
            ["kw"] = Keywords(c),
            ["vals"] = CardValues(c, null),
            ["ench_idx"] = ench == null ? 0 : GameData.Get(g.Enchantments, ench.Id.Entry),
            ["ench_amount"] = ench == null ? 0 : (int)ench.Magnitude,
            ["affl_idx"] = c.Affliction == null ? 0 : GameData.Get(g.Afflictions, c.Affliction.Id.Entry),
            ["affl_amount"] = c.Affliction?.Amount ?? 0,
            // CardEnergyCost.GetResolved: the captured X for X cards (0 until played), else the cost with every
            // modifier clamped at 0 (unplayable -1 reads 0)
            // a card outside the combat piles (the deck) has no CombatState in the game, so no combat-wide hooks;
            // the sim's card always sees its owner's combat
            ["cost"] = c.CostsXEnergy ? c.CapturedEnergyXValue
                : Math.Max(0, c.Pile?.Type is PileType.Hand or PileType.Draw or PileType.Discard or PileType.Exhaust or PileType.Play
                    ? c.EnergyCost : c.LocalEnergyCost),
            ["type"] = (int)c.Type,
            ["rarity"] = (int)c.Rarity,
        };
    }

    /// <summary>Obs.CardValues: base values outside combat; the game's preview against the target in combat.</summary>
    public Dictionary<string, object> CardValues(CardModel c, Creature? target) =>
        InCombat(c) ? CardPreview.Values(g, c, target) : BaseCardVals(c);

    /// <summary>The game's card.CombatState != null: a combat copy in a combat pile. Sim deck cards read the
    /// player's combat state during a fight, and reward/shop cards have no pile.</summary>
    public static bool InCombat(CardModel c) =>
        c.CombatState != null && c.Pile?.Type is PileType.Hand or PileType.Draw or PileType.Discard or PileType.Exhaust or PileType.Play;

    public Dictionary<string, object> RelicVals(RelicModel r) =>
        Boxed(g.RelicVals.TryGetValue(r.Id.Entry, out var v) ? v : GameData.NoVals());

    public Dictionary<string, object> RelicToken(RelicModel r) => new()
    {
        ["relic"] = r.Id.Entry,
        ["relic_idx"] = GameData.Get(g.Relics, r.Id.Entry),
        ["counter"] = RelicState.Counter(r),
        ["status"] = RelicState.Status(r),
        ["melted"] = r.IsMelted,
        ["vals"] = Boxed(g.RelicVals.TryGetValue(r.Id.Entry, out var v) ? v : GameData.NoVals()),
    };

    public Dictionary<string, object> PotionVals(PotionModel p) =>
        Boxed(g.PotionVals.TryGetValue(p.Id.Entry, out var v) ? v : GameData.NoVals());

    // ---------- run-level ----------

    /// <summary>RunHarness.PlayerObs: what every out-of-combat decision sends.</summary>
    public Dictionary<string, object> PlayerObs(Player player)
    {
        RunState run = (RunState)player.RunState;
        var deck = player.Deck.Cards;
        var bag = new Dictionary<string, object>();
        foreach (var grp in deck.GroupBy(c => GameData.Get(g.Cards, c.Id.Entry)))
            bag[grp.Key.ToString()] = grp.Count();
        string boss = BossId(run);
        return new Dictionary<string, object>
        {
            ["character"] = player.Character.Id.Entry,
            ["act"] = run.CurrentActIndex,
            ["act_floor"] = ActFloor(run),
            ["total_floor"] = run.TotalFloor,
            ["boss"] = boss,
            ["boss_idx"] = GameData.Get(g.Encounters, boss),
            ["hp"] = player.Creature.CurrentHp,
            ["max_hp"] = player.Creature.MaxHp,
            ["gold"] = player.Gold,
            ["deck_size"] = deck.Count,
            ["deck_bag"] = bag,
            ["deck_cards"] = deck.Select(c =>
            {
                var d = CardInfo(c);
                d["up"] = c.CurrentUpgradeLevel;
                return (object)d;
            }).ToArray(),
            ["deck_upgrades"] = deck.Count(c => c.CurrentUpgradeLevel > 0),
            ["relics"] = player.Relics.Select(r => (object)RelicToken(r)).ToArray(),
            ["potions"] = player.PotionSlots.Where(p => p != null).Select(p => (object)new Dictionary<string, object>
            {
                ["potion"] = p!.Id.Entry,
                ["potion_idx"] = GameData.Get(g.Potions, p.Id.Entry),
                ["vals"] = PotionVals(p),
            }).ToArray(),
        };
    }

    public static string BossId(RunState run) => run.CurrentActBossEncounter?.IdEntry ?? "";

    // the game's RunState.ActFloor counts the map points entered this act
    /// <summary>The game's RunState.ActFloor: the row of the point last entered, plus one (RunManager.EnterMapPoint;
    /// 0 before the act's first point). The count of points visited is the same except after a run search's teleport
    /// to the boss.</summary>
    public static int ActFloor(RunState run) => run.VisitedMapCoords.Count == 0 ? 0 : run.VisitedMapCoords[^1].row + 1;

    // ---------- combat ----------

    /// <summary>Obs.Extract.</summary>
    /// <summary>The probe's RunHarness.MapObs for the travel decision: every point of the act's map (start, grid,
    /// boss, second boss; by row then column) with type, visited/travelable and children as indices.</summary>
    public Dictionary<string, object> MapObs(Player player)
    {
        RunState run = (RunState)player.RunState;
        var map = run.Map;
        var pts = AllPoints(run);
        var index = new Dictionary<MapCoord, int>();
        for (int i = 0; i < pts.Count; i++) index[pts[i].coord] = i;
        var visited = run.VisitedMapCoords.ToHashSet();
        var travelable = TravelablePoints(run).Select(p => p.coord).ToHashSet();
        MapCoord? cur = run.CurrentMapCoord;
        return new Dictionary<string, object>
        {
            ["act"] = run.CurrentActIndex,
            ["act_id"] = StringHelper.Slugify(run.Act.GetType().Name),
            ["act_count"] = run.Acts.Count,
            ["act_floor"] = ActFloor(run),
            ["total_floor"] = run.TotalFloor,
            ["ascension"] = run.Ascension.Level,
            ["rows"] = map?.GetRowCount() ?? 0,
            ["cols"] = map?.GetColumnCount() ?? 0,
            ["cur_point"] = cur.HasValue && index.TryGetValue(cur.Value, out int ci) ? ci : -1,
            ["boss_point"] = map?.BossMapPoint != null && index.TryGetValue(map.BossMapPoint.coord, out int bi) ? bi : -1,
            ["points"] = pts.Select((p, i) => (object)new Dictionary<string, object>
            {
                ["i"] = i,
                ["col"] = p.coord.col,
                ["row"] = p.coord.row,
                ["type"] = p.PointType.ToString(),
                ["type_idx"] = (int)p.PointType,
                ["visited"] = visited.Contains(p.coord),
                ["travelable"] = travelable.Contains(p.coord),
                ["children"] = p.Children.Select(c => index.TryGetValue(c.coord, out int j) ? j : -1)
                    .Where(j => j >= 0).OrderBy(j => j).ToArray(),
            }).ToArray(),
            ["player"] = PlayerObs(player),
        };
    }

    /// <summary>The probe's RunHarness.AllPoints.</summary>
    public static List<MapPoint> AllPoints(RunState run)
    {
        var map = run.Map;
        if (map == null) return new List<MapPoint>();
        var pts = new List<MapPoint>();
        if (map.StartingMapPoint != null) pts.Add(map.StartingMapPoint);
        pts.AddRange(map.GetAllMapPoints());
        if (map.BossMapPoint != null) pts.Add(map.BossMapPoint);
        if (map.SecondBossMapPoint != null) pts.Add(map.SecondBossMapPoint);
        return pts.Distinct().OrderBy(p => p.coord.row).ThenBy(p => p.coord.col).ToList();
    }

    /// <summary>The probe's RunHarness.TravelablePoints (MapTravel, so Winged Boots' extra options are included).</summary>
    public static List<MapPoint> TravelablePoints(RunState run)
    {
        var map = run.Map;
        if (map == null) return new List<MapPoint>();
        MapPoint? current = run.CurrentMapPoint;
        if (current == null) return map.StartingMapPoint == null ? new List<MapPoint>() : new List<MapPoint> { map.StartingMapPoint };
        return MapTravel.GetTravelablePointsFrom(run, current).OrderBy(p => p.coord.col).ToList();
    }

    /// <summary>The probe's RunServe.GateObs: the player obs plus the fight about to start and the belt as seen
    /// outside combat, for the run policy's potion_gate decision.</summary>
    public Dictionary<string, object> GateObs(Player player, PotionGate gate)
    {
        RunState run = (RunState)player.RunState;
        var o = PlayerObs(player);
        var room = run.CurrentRoom as Sts2Sim.Core.Rooms.CombatRoom;
        o["room_type"] = room?.RoomType.ToString() ?? "";
        o["encounter"] = room?.Encounter?.IdEntry ?? room?.ForcedEncounterId ?? "";
        o["act"] = run.CurrentActIndex;
        o["act_floor"] = ActFloor(run);
        o["potion_slots"] = PotionState.Describe(g, player, inCombat: false, gate);
        return o;
    }

    /// <param name="run">the run (a search clone's player holds only a snapshot of it)</param>
    public Dictionary<string, object> CombatObs(Player player, CombatState combat, object[] potionSlots, RunState? run = null)
    {
        PlayerCombatState? pcs = player.PlayerCombatState;
        run ??= (RunState)player.RunState;
        var hand = pcs?.Hand.Cards.ToList() ?? new List<CardModel>();
        string boss = BossId(run);
        var room = run.CurrentRoom as Sts2Sim.Core.Rooms.CombatRoom;
        // an event's forced combat has no EncounterDefinition in the sim; the event names the game's encounter
        string? encounter = room?.Encounter?.IdEntry ?? room?.ForcedEncounterId;
        return new Dictionary<string, object>
        {
            ["turn"] = pcs?.TurnNumber ?? 0,
            ["phase"] = Phase(pcs, combat).ToString(),
            ["phase_idx"] = (int)Phase(pcs, combat),
            ["side"] = combat.CurrentSide.ToString(),
            ["side_idx"] = (int)combat.CurrentSide,
            ["round"] = combat.RoundNumber,
            ["player"] = new Dictionary<string, object>
            {
                ["hp"] = player.Creature.CurrentHp,
                ["max_hp"] = player.Creature.MaxHp,
                ["block"] = player.Creature.Block,
                ["energy"] = pcs?.Energy ?? 0,
                ["max_energy"] = pcs?.MaxEnergy ?? 0,
                ["stars"] = pcs?.Stars ?? 0,
                ["gold"] = player.Gold,
                ["powers"] = Powers(player.Creature),
                ["relics"] = player.Relics.Select(r => (object)RelicToken(r)).ToArray(),
                ["potions"] = player.PotionSlots.Where(p => p != null).Select(p => (object)GameData.Get(g.Potions, p!.Id.Entry)).ToArray(),
                ["potion_slots"] = potionSlots,
            },
            ["hand"] = hand.Select(c => (object)CardToken(c)).ToArray(),
            ["draw_bag"] = Bag(pcs?.DrawPile.Cards),
            ["discard_bag"] = Bag(pcs?.DiscardPile.Cards),
            ["exhaust_bag"] = Bag(pcs?.ExhaustPile.Cards),
            ["draw_pile"] = Pile(pcs?.DrawPile.Cards),
            ["discard_pile"] = Pile(pcs?.DiscardPile.Cards),
            ["exhaust_pile"] = Pile(pcs?.ExhaustPile.Cards),
            ["draw_count"] = pcs?.DrawPile.Cards.Count ?? 0,
            ["discard_count"] = pcs?.DiscardPile.Cards.Count ?? 0,
            ["exhaust_count"] = pcs?.ExhaustPile.Cards.Count ?? 0,
            ["enemies"] = combat.Enemies.Select(e => (object)CreatureToken(e, player)).ToArray(),
            ["allies"] = (pcs?.Pets ?? (IReadOnlyList<Creature>)Array.Empty<Creature>()).Select(e => (object)CreatureToken(e, player)).ToArray(),
            ["orbs"] = (pcs?.OrbQueue?.Orbs ?? (IReadOnlyList<OrbModel>)Array.Empty<OrbModel>()).Select(o => (object)new Dictionary<string, object>
            {
                ["orb"] = o.Id.Entry,
                ["orb_idx"] = GameData.Get(g.Orbs, o.Id.Entry),
                ["passive"] = (int)o.PassiveVal,
                ["evoke"] = (int)o.EvokeVal,
            }).ToArray(),
            ["orb_slots"] = pcs?.OrbQueue?.Capacity ?? 0,
            ["act"] = run.CurrentActIndex,
            ["room_type"] = encounter == null ? "" : room!.RoomType.ToString(),
            ["room_idx"] = encounter == null ? -1 : (int)room!.RoomType,
            ["encounter"] = encounter ?? "",
            ["act_floor"] = ActFloor(run),
            ["total_floor"] = run.TotalFloor,
            ["character"] = player.Character.Id.Entry,
            ["boss"] = boss,
            ["boss_idx"] = GameData.Get(g.Encounters, boss),
        };
    }

    /// <summary>The game resets the player's turn phase to None when the side passes (a prompt during the enemy turn,
    /// e.g. Knowledge Demon's curse, reads None); the sim keeps End.</summary>
    private static PlayerTurnPhase Phase(PlayerCombatState? pcs, CombatState combat) =>
        pcs == null || combat.CurrentSide != CombatSide.Player ? PlayerTurnPhase.None : pcs.Phase;

    public Dictionary<string, object> CardToken(CardModel c)
    {
        var d = CardInfo(c);
        EnchantmentModel? ench = c.Enchantments.Count > 0 ? c.Enchantments[0] : null;
        d["ench_disabled"] = ench != null && ench.Status == EnchantmentStatus.Disabled;
        d["cost_x"] = c.CostsXEnergy;
        // CurrentStarCost: the card-local cost (the latest temporary cost, else the base) without hooks; a temporary
        // 0 on a card with no star cost keeps showing none
        int localStar = c.LocalStarCost;
        d["star_cost"] = localStar == 0 && c.BaseStarCost < 0 ? c.BaseStarCost : localStar;
        d["target_type"] = (int)c.TargetType;
        d["playable"] = c.CanPlay(out _);
        return d;
    }

    public Dictionary<string, object> CreatureToken(Creature e, Player me) => new()
    {
        ["monster"] = e.Monster?.Id.Entry ?? "",
        ["monster_idx"] = GameData.Get(g.Monsters, e.Monster?.Id.Entry),
        ["hp"] = e.CurrentHp,
        ["max_hp"] = e.MaxHp,
        ["block"] = e.Block,
        ["alive"] = e.IsAlive,
        ["hittable"] = e.IsHittable,
        ["powers"] = Powers(e),
        ["intents"] = Intents(e, me),
        ["move"] = e.Monster?.NextMove?.StateId ?? "UNSET_MOVE",
    };

    private object[] Powers(Creature c) => c.Powers.Select(p => (object)new Dictionary<string, object>
    {
        ["power_idx"] = GameData.Get(g.Powers, p.Id.Entry),
        ["power"] = p.Id.Entry,
        ["amount"] = p.Amount,
    }).ToArray();

    /// <summary>AttackIntent.GetSingleDamage: the move's damage through Hook.ModifyDamage against the local player
    /// (the targets argument is not used), times Repeats for a multi-attack.</summary>
    private static object[] Intents(Creature e, Player me)
    {
        MoveState? move = e.Monster?.NextMove;
        if (move?.Intents == null) return Array.Empty<object>();
        return move.Intents.Select(i => (object)new Dictionary<string, object>
        {
            ["type"] = i.IntentType.ToString(),
            ["type_idx"] = (int)i.IntentType,
            ["damage"] = i is AttackIntent a ? Safe(() => IntentDamage(a, e, me)) : 0,
            ["repeats"] = i is AttackIntent a2 ? Safe(() => a2.Repeats) : 0,
            ["count"] = i is StatusIntent si ? si.Count : 0,
        }).ToArray();
    }

    private static int IntentDamage(AttackIntent a, Creature owner, Player me)
    {
        decimal single = Hook.ModifyDamage(me.RunState, me.Creature.CombatState, me.Creature, owner, a.DamageCalc!(),
            ValueProp.Move, null, null, out _);
        int s = Math.Max(0, (int)single);
        return a is MultiAttackIntent ? s * a.Repeats : s;
    }

    public object[] Pile(IReadOnlyList<CardModel>? cards) => cards == null ? Array.Empty<object>() : cards
        .GroupBy(c => (id: c.Id.Entry, up: c.CurrentUpgradeLevel, kw: Keywords(c)))
        .OrderBy(x => x.Key.id, StringComparer.Ordinal).ThenBy(x => x.Key.up).ThenBy(x => x.Key.kw)
        .Select(x => (object)new Dictionary<string, object>
        {
            ["card"] = x.Key.id,
            ["card_idx"] = GameData.Get(g.Cards, x.Key.id),
            ["up"] = x.Key.up,
            ["kw"] = x.Key.kw,
            ["n"] = x.Count(),
        }).ToArray();

    private Dictionary<string, object> Bag(IReadOnlyList<CardModel>? cards)
    {
        var d = new Dictionary<string, object>();
        if (cards == null) return d;
        foreach (var grp in cards.GroupBy(c => GameData.Get(g.Cards, c.Id.Entry)))
            d[grp.Key.ToString()] = grp.Count();
        return d;
    }

    public static Dictionary<string, object> Boxed(Dictionary<string, int> v) => v.ToDictionary(kv => kv.Key, kv => (object)kv.Value);

    private static int Safe(Func<int> f)
    {
        try { return f(); } catch { return 0; }
    }
}
