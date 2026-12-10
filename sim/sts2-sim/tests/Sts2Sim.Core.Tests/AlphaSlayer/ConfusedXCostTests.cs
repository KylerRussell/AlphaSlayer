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

/// <summary>AlphaSlayer: Confused (Snecko Eye) rolls a cost for a drawn X-cost card too, because the game's
/// EnergyCost.Canonical is 0 for X cards. (sim/CHANGES.md; replay seed SIMREF_2625: drawing Cascade skipped a roll and
/// shifted every later Snecko cost.)</summary>
[Collection("ModelDb")]
public sealed class ConfusedXCostTests : IDisposable
{
    public ConfusedXCostTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(ContentRegistry.AllTypes);
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Fact]
    public async Task DrawingAnXCard_ConsumesOneCostRoll()
    {
        var run = new RunState("confused-x-cost", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        await PowerCmd.Apply<ConfusedPower>(room.Engine.State, player.Creature, 1m, player.Creature, null);
        var cascade = (Cascade)ModelDb.Card<Cascade>().MutableClone();
        cascade.AssignOwner(player);
        CardPileCmd.Add(cascade, PileType.Draw, CardPilePosition.Top);
        int before = run.Rng.CombatEnergyCosts.Counter;

        await CardPileCmd.Draw(room.Engine.State, 1, player, fromHandDraw: false);

        Assert.Equal(PileType.Hand, cascade.Pile!.Type);
        Assert.Equal(before + 1, run.Rng.CombatEnergyCosts.Counter);
        Assert.True(cascade.CostsXEnergy);
    }
}
