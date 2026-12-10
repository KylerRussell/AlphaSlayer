using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.Models.Powers;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: an X attack at X = 0 still executes its attack command (the game's Stardust calls
/// DamageCmd.Attack(...).WithHitCount(X) unconditionally), so BeforeAttack/AfterAttack fire and Vigor is spent.
/// (sim/CHANGES.md; replay seeds SIMREF_2673, SIMREF_2788: Patter's Vigor survived a 0-star Stardust.)</summary>
[Collection("ModelDb")]
public sealed class XAttackAtZeroTests : IDisposable
{
    public XAttackAtZeroTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(ContentRegistry.AllTypes);
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Fact]
    public async Task ZeroStarStardust_SpendsVigor()
    {
        var run = new RunState("x-attack-zero", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Regent>(), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        var stardust = (Stardust)ModelDb.Card<Stardust>().MutableClone();
        stardust.AssignOwner(player);
        CardPileCmd.Add(stardust, PileType.Hand, CardPilePosition.Bottom);
        await PowerCmd.Apply<VigorPower>(room.Engine.State, player.Creature, 4m, player.Creature, null);
        player.PlayerCombatState!.LoseStars(player.PlayerCombatState.Stars);
        Assert.Equal(0, player.PlayerCombatState.Stars);

        Assert.NotNull(await room.Engine.PlayCardWithResultAsync(player, stardust, target: null));

        Assert.Empty(player.Creature.Powers.OfType<VigorPower>());
    }
}
