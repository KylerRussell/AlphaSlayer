using Sts2Sim.Core.Content;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: a card's replays stop once the combat is over or ending (the game's CardModel.OnPlayWrapper
/// checks before every play). Uproar replayed (Echo Form) after its first play killed the last enemy shuffled its
/// candidates again with the run's Shuffle RNG, which the next combat's opening shuffle also uses. (sim/CHANGES.md;
/// replay seeds SIMREF_8362, SIMREF_8492: the act-1 boss opened with a different draw pile.)</summary>
[Collection("ModelDb")]
public sealed class UproarKillTests : IDisposable
{
    public UproarKillTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(ContentRegistry.AllTypes);
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Fact]
    public async Task UproarKill_IsNotReplayedAfterTheCombatEnds()
    {
        var run = new RunState("uproar-kill", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Defect>(), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        PlayerCombatState pcs = player.PlayerCombatState!;
        Creature enemy = room.Engine.State.Enemies.Single();
        enemy.SetCurrentHpInternal(1m);
        var uproar = (Uproar)ModelDb.Card<Uproar>().MutableClone();
        uproar.AssignOwner(player);
        uproar.BaseReplayCount = 1;
        pcs.Hand.AddInternal(uproar);
        int attacks = pcs.DrawPile.Cards.Count(c => c.Type == CardType.Attack && !c.HasKeyword(CardKeyword.Unplayable));
        Assert.True(attacks >= 2, $"need two attack candidates, have {attacks}");
        int before = run.Rng.Shuffle.Counter;

        await room.Engine.PlayCardAsync(player, uproar, enemy);

        // one play: its own OnPlay finishes (one shuffle of the candidates), the replay does not run
        Assert.True(enemy.IsDead);
        Assert.Equal(before + attacks - 1, run.Rng.Shuffle.Counter);
    }
}
