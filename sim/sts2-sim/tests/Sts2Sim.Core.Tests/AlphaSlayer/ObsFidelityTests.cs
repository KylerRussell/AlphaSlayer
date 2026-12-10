using System.Reflection;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Afflictions;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Events;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.Models.Powers;
using Sts2Sim.Core.Models.Relics;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>Draws a card as the turn starts and when the energy resets: draws between the side switch and the
/// engine's turn increment (Gremlin Horn on a kill by Lightning Rod's channel, replay seed SIMREF_10177).</summary>
file sealed class DrawOnEnergyResetPower : PowerModel
{
    public override PowerType Type => PowerType.Buff;
    public override PowerStackType StackType => PowerStackType.Counter;

    public override async Task BeforeSideTurnStart(CombatSide side, IReadOnlyList<Creature> participants)
    {
        if (side == CombatSide.Player && Owner.Player!.PlayerCombatState!.TurnNumber >= 1)
            await CardPileCmd.Draw(Owner.CombatState!, 1, Owner.Player, fromHandDraw: false);
    }

    public override async Task AfterEnergyReset(Player player)
    {
        if (player == Owner.Player && player.PlayerCombatState!.TurnNumber >= 1)
            await CardPileCmd.Draw(Owner.CombatState!, 1, player, fromHandDraw: false);
    }
}

file sealed class ModeRecorder : ICardSelectionTraceObserver
{
    public readonly List<CardSelectionRequest> Requests = new();
    public void BeforeSelection(CardSelectionRequest request) => Requests.Add(request);
    public void AfterSelection(CardSelectionRequest request, IReadOnlyList<CardModel> selected, bool automatic) { }
}

/// <summary>AlphaSlayer: game rules found by diffing sim-built observations against the game's recorded ones
/// (sim/simobs, replay OBS_DIFF=1 on logs/simref/model_k.jsonl). sim/CHANGES.md.</summary>
[Collection("ModelDb")]
public sealed class ObsFidelityTests : IDisposable
{
    public ObsFidelityTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(ContentRegistry.AllTypes.Append(typeof(DrawOnEnergyResetPower)));
    }

    public void Dispose() => ModelDb.ResetForTests();

    private static async Task<(CombatRoom Room, Player Player)> EnterCombat(string seed, Type character)
    {
        var run = new RunState(seed, new Overgrowth());
        Player player = Player.CreateForNewRun((CharacterModel)ModelDb.Get(character), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        return (room, player);
    }

    private static TCard AddTo<TCard>(Player player, CardPile pile) where TCard : CardModel
    {
        var card = (TCard)ModelDb.Card<TCard>().MutableClone();
        card.AssignOwner(player);
        pile.AddInternal(card);
        return card;
    }

    [Theory]
    [InlineData(9, 12)]   // the next attack is the tenth: the card in hand previews doubled
    [InlineData(8, 6)]
    public async Task PenNib_PreviewsTheTenthAttackDoubled(int attacksPlayed, int expected)
    {
        (CombatRoom room, Player player) = await EnterCombat("pen-nib-preview", typeof(Ironclad));
        var nib = (PenNib)ModelDb.Relic<PenNib>().MutableClone();
        nib.AssignOwner(player);
        player.AddRelicInternal(nib);
        typeof(PenNib).GetField("_attacksPlayed", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(nib, attacksPlayed);
        StrikeIronclad strike = AddTo<StrikeIronclad>(player, player.PlayerCombatState!.Hand);

        decimal preview = Hook.ModifyDamage(player.RunState, room.Engine.State, null, player.Creature, 6m, ValueProp.Move, strike, null, out _);

        Assert.Equal(expected, preview);
    }

    [Fact]
    public async Task RelicStatus_FollowsTheGamesWrites()
    {
        (CombatRoom room, Player player) = await EnterCombat("relic-status", typeof(Ironclad));
        Creature enemy = room.Engine.State.Enemies.Single();
        // Pen Nib: UpdateDisplay on its count; the ninth attack makes the next one doubled (Active)
        var nib = (PenNib)ModelDb.Relic<PenNib>().MutableClone();
        nib.AssignOwner(player);
        player.AddRelicInternal(nib);
        typeof(PenNib).GetField("_attacksPlayed", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(nib, 8);
        await room.Engine.PlayCardAsync(player, AddTo<StrikeIronclad>(player, player.PlayerCombatState!.Hand), enemy);
        Assert.Equal((RelicStatus.Active, 9), (nib.Status, nib.DisplayAmount));
        // Kusarigama: combat end keeps the turn's count and re-runs UpdateDisplay on it (IsActivating = false)
        var kusarigama = (Kusarigama)ModelDb.Relic<Kusarigama>().MutableClone();
        kusarigama.AssignOwner(player);
        typeof(Kusarigama).GetField("_attacksThisTurn", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(kusarigama, 2);
        await kusarigama.AfterCombatEnd();
        Assert.Equal(RelicStatus.Active, kusarigama.Status);
        // a melted wax relic shows Disabled even where its status is otherwise derived (Lizard Tail: used up)
        var tail = (LizardTail)ModelDb.Relic<LizardTail>().MutableClone();
        tail.AssignOwner(player);
        tail.IsWax = true;
        player.AddRelicInternal(tail);
        await RelicCmd.Melt(tail);
        Assert.Equal(RelicStatus.Disabled, tail.Status);
    }

    [Fact]
    public async Task ChainsOfBinding_CountsABindAtTheEnergyReset_AsTheNewTurns()
    {
        // the game counts the turn at the side switch: cards bound as the turn starts and during the energy reset
        // are this turn's first two, so the hand draw binds none
        (CombatRoom room, Player player) = await EnterCombat("chains-energy-reset", typeof(Silent));
        CombatState state = room.Engine.State;
        await PowerCmd.Apply<ChainsOfBindingPower>(state, player.Creature, 2m, null, null);
        await PowerCmd.Apply<DrawOnEnergyResetPower>(state, player.Creature, 1m, null, null);

        await room.Engine.EndPlayerTurnAsync();

        Assert.Equal(2, player.PlayerCombatState!.TurnNumber);
        Assert.Equal(2, player.PlayerCombatState.Hand.Cards.Count(card => card.Affliction is Bound));
    }

    [Fact]
    public async Task TurnCountersRead_TheGamesTurnStartAndCombatEnd()
    {
        (CombatRoom room, Player player) = await EnterCombat("turn-counters", typeof(Ironclad));
        Creature enemy = room.Engine.State.Enemies.Single();
        var watch = (Pocketwatch)ModelDb.Relic<Pocketwatch>().MutableClone();
        watch.AssignOwner(player);
        player.AddRelicInternal(watch);
        var fan = (OrnamentalFan)ModelDb.Relic<OrnamentalFan>().MutableClone();
        fan.AssignOwner(player);
        player.AddRelicInternal(fan);
        for (int i = 0; i < 2; i++)
            await room.Engine.PlayCardAsync(player, AddTo<StrikeIronclad>(player, player.PlayerCombatState!.Hand), enemy);

        // Pocketwatch moves the count to last turn before the turn starts (0 during turn-start prompts)
        await watch.BeforeSideTurnStart(CombatSide.Player, [player.Creature]);
        Assert.Equal(0, watch.DisplayAmount);
        // Ornamental Fan keeps its count past the combat (a melted fan shows it in the next fight)
        await fan.AfterCombatEnd();
        Assert.Equal(2, fan.DisplayAmount);
    }

    [Theory]
    [InlineData(typeof(PunchDagger), "enchant:MOMENTUM", 5)]
    [InlineData(typeof(Kifuda), "enchant:ADROIT", 3)]
    [InlineData(typeof(Pomander), "upgrade", 0)]
    [InlineData(typeof(Astrolabe), "transform", 0)]
    [InlineData(typeof(EmptyCage), "remove", 0)]
    [InlineData(typeof(DollysMirror), "deck", 0)]
    public async Task DeckPrompts_NameTheGamesSelectionCommand(Type relicType, string mode, int amount)
    {
        var run = new RunState($"deck-prompt-{relicType.Name}", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        var recorder = new ModeRecorder();
        using (CardSelectCmd.PushTraceObserver(recorder))
            await RelicCmd.Obtain((RelicModel)ModelDb.Get(relicType), player);

        CardSelectionRequest request = Assert.Single(recorder.Requests);
        Assert.Equal((mode, amount), (request.Mode, request.EnchantAmount));
    }

    [Fact]
    public async Task ChainsOfBinding_CountsTheWholeTurn_IncludingDrawsAfterTurnEndHooks()
    {
        // replay seed SIMREF_7651: Joss Paper drew Noxious Fumes on Clumsy's end-of-turn exhaust, after Chains'
        // BeforeSideTurnEnd. The game's this-turn history already held 3 Bound, so it stayed unbound.
        (CombatRoom room, Player player) = await EnterCombat("chains-turn-end-draw", typeof(Silent));
        CombatState state = room.Engine.State;
        PlayerCombatState pcs = player.PlayerCombatState!;
        foreach (CardModel card in pcs.Hand.Cards.ToArray()) pcs.Hand.RemoveInternal(card);
        foreach (CardModel card in pcs.DrawPile.Cards.ToArray()) pcs.DrawPile.RemoveInternal(card);
        for (int i = 0; i < 4; i++) AddTo<DefendSilent>(player, pcs.DrawPile);
        await PowerCmd.Apply<ChainsOfBindingPower>(state, player.Creature, 3m, null, null);
        ChainsOfBindingPower chains = player.Creature.GetPower<ChainsOfBindingPower>()!;

        IReadOnlyList<CardModel> drawn = await CardPileCmd.Draw(state, 3, player, fromHandDraw: true);
        Assert.All(drawn, card => Assert.IsType<Bound>(card.Affliction));
        await chains.BeforeSideTurnEnd(CombatSide.Player, [player.Creature]);
        CardModel late = Assert.Single(await CardPileCmd.Draw(state, 1, player, fromHandDraw: false));

        Assert.Null(late.Affliction);
    }

    [Theory]
    [InlineData(typeof(BattleFriendV1))]
    [InlineData(typeof(BattleFriendV3))]
    public async Task BattleFriend_HasTheGamesIntentlessNothingMove(Type monsterType)
    {
        var state = new CombatState(new RunState($"battle-friend-move-{monsterType.Name}", new Overgrowth()));
        state.AddPlayerCreature(Creature.CreateStandaloneForTests(1_000, 1_000));
        var monster = (MonsterModel)ModelDb.Get(monsterType).MutableClone();
        state.AddMonster(monster, CombatSide.Enemy);
        monster.SetUpForCombat();
        await monster.AfterAddedToRoom();
        monster.RollMove(state.Allies);

        Assert.Equal("NOTHING_MOVE", monster.NextMove!.Id);
        Assert.Empty(monster.NextMove.Intents);
    }

    [Fact]
    public void Stardust_HasTheGamesBaseStarCostOfMinusOne()
    {
        var stardust = (Stardust)ModelDb.Card<Stardust>().MutableClone();

        Assert.Equal(-1, stardust.BaseStarCost);
        Assert.True(stardust.HasStarCost);
        Assert.True(stardust.CostsXStar);
    }

    [Fact]
    public async Task EventOptions_CarryTheGamesDisplay()
    {
        var run = new RunState("event-display", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        player.Creature.SetCurrentHpInternal(8m);
        var room = new EventRoom(() => (EventModel)ModelDb.Event<TheLegendsWereTrue>().MutableClone());
        run.PushRoom(room);
        await room.Enter(run);
        EventOption nab = room.Event.CurrentOptions.Single(option => option.Key == "NAB_THE_MAP");
        EventOption exit = room.Event.CurrentOptions.Single(option => option.Key == "SLOWLY_FIND_AN_EXIT");

        // HoverTipFactory.FromCardWithCardHoverTips<SpoilsMap>(); ThatDoesDamage(8) at 8 HP
        Assert.Equal([HoverTipSource.Card<SpoilsMap>()], nab.HoverTips);
        Assert.True(exit.WillKillPlayer!(player));
        await room.Event.ChooseOption(nab);
        Assert.True(nab.WasChosen);
    }

    [Fact]
    public async Task AncientRelicOptions_UseTheGamesTextKeyAndRelic()
    {
        var run = new RunState("ancient-display", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        var room = new EventRoom(() => (EventModel)ModelDb.Event<Neow>().MutableClone());
        run.PushRoom(room);
        await room.Enter(run);

        Assert.All(room.Event.CurrentOptions, option =>
            Assert.Equal($"NEOW.pages.INITIAL.options.{option.Relic!.Id.Entry}", option.TextKey));
    }

    [Fact]
    public async Task FoulPotion_IsNotInCombat_InAnEventRoomBeforeItsFight()
    {
        // replay seed SIMREF_11209: The Lantern Key's room holds a combat state before its fight; the game asks
        // CombatManager.IsInProgress, so the potion is neither usable there nor aimed at enemies
        var run = new RunState("foul-lantern-key", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        var potion = player.AddPotionInternal(ModelDb.Potion<Sts2Sim.Core.Models.Potions.FoulPotion>());
        var room = new EventRoom(() => (EventModel)ModelDb.Event<TheLanternKey>().MutableClone());
        run.PushRoom(room);
        await room.Enter(run);

        Assert.NotNull(player.Creature.CombatState);
        Assert.False(potion.PassesCustomUsabilityCheck);
        Assert.Equal(TargetType.TargetedNoCreature, potion.TargetType);
    }

    [Fact]
    public async Task DenseVegetation_ForcedCombatRoom_NamesTheGamesEncounter()
    {
        var run = new RunState("dense-encounter-id", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Regent>(), run);
        run.AddPlayer(player);
        var room = new EventRoom(() => (EventModel)ModelDb.Event<DenseVegetation>().MutableClone());
        run.PushRoom(room);
        await room.Enter(run);
        await room.Event.ChooseOption(room.Event.CurrentOptions.Single(option => option.Key == "REST"));
        await room.Event.ChooseOption(room.Event.CurrentOptions.Single(option => option.Key == "FIGHT"));

        CombatRoom combat = room.CreatePendingForcedCombatRoom();

        Assert.Equal("DENSE_VEGETATION_EVENT_ENCOUNTER", combat.ForcedEncounterId);
    }
}
