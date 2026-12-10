using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: CreatureCmd guards ported from the game. Heal does nothing for a non-player once the combat is ending, so a monster
/// that dies mid-move is not healed back. (sim/CHANGES.md; replay seed SIMREF_2837: Knowledge Demon killed by Thorns during
/// Ponder healed 30 and the fight went on.)</summary>
[Collection("ModelDb")]
public sealed class HealWhileEndingTests : IDisposable
{
    public HealWhileEndingTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(ContentRegistry.AllTypes);
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Fact]
    public async Task DeadLastEnemy_IsNotHealed()
    {
        var run = new RunState("heal-while-ending", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        Creature enemy = room.Engine.State.Enemies.Single();
        await CreatureCmd.Damage(room.Engine.State, [enemy], 9999m, ValueProp.Unpowered, player.Creature, null, null);
        Assert.True(room.Engine.State.IsEnding());

        await CreatureCmd.Heal(enemy, 30m);

        Assert.Equal(0, enemy.CurrentHp);
        Assert.True(enemy.IsDead);
    }

    [Fact]
    public async Task DeadDealer_DealsNoDamage()
    {
        // AlphaSlayer: the game's CreatureCmd.Damage returns empty results for a dead dealer (replay seed SIMREF_3629:
        // Necro Mastery's owner died to the hit that killed Osty, before reviving, and its damage did nothing)
        var run = new RunState("dead-dealer", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        Creature enemy = room.Engine.State.Enemies.Single();
        int hp = enemy.CurrentHp;
        await CreatureCmd.Damage(room.Engine.State, [player.Creature], 9999m, ValueProp.Unpowered, null, null, null);
        Assert.True(player.Creature.IsDead);

        await CreatureCmd.Damage(room.Engine.State, [enemy], 5m, ValueProp.Unblockable | ValueProp.Unpowered, player.Creature, null, null);

        Assert.Equal(hp, enemy.CurrentHp);
    }
}
