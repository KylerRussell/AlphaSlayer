using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Enchantments;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.Models.Powers;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: the game's Hook.ModifyDamage applies the card's own enchantment (additive, then
/// multiplicative) before every other listener, so Strength is added after Corrupted/Instinct scale the base.
/// (sim/CHANGES.md; replay seed SIMREF_1088: Corrupted Shining Strike at -1 Strength dealt 11, not 10.)</summary>
[Collection("ModelDb")]
public sealed class EnchantmentDamageOrderTests : IDisposable
{
    public EnchantmentDamageOrderTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(new[]
        {
            typeof(Regent), typeof(StrikeRegent), typeof(DefendRegent), typeof(FallingStar), typeof(Venerate),
            typeof(Sts2Sim.Core.Models.Relics.DivineRight), typeof(Corrupted), typeof(Instinct),
            typeof(StrengthPower), typeof(WanderingGrunt),
        });
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Theory]
    [InlineData("Corrupted", 8)]   // 6 x 1.5 - 1; listener order would give (6 - 1) x 1.5 = 7.5
    [InlineData("Instinct", 11)]   // 6 x 2 - 1; listener order would give 10
    public async Task EnchantmentScalesBeforeStrength(string enchantment, int expected)
    {
        var run = new RunState("enchant-damage-order", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Regent>(), run);
        run.AddPlayer(player);
        var room = new CombatRoom(() => (WanderingGrunt)ModelDb.Monster<WanderingGrunt>().MutableClone());
        await room.Enter(run);
        var state = room.Engine.State;
        Creature enemy = state.HittableEnemies.Single();

        var strike = (StrikeRegent)ModelDb.Card<StrikeRegent>().MutableClone();
        strike.AssignOwner(player);
        player.PlayerCombatState!.Hand.AddInternal(strike);
        if (enchantment == "Corrupted") await CardCmd.Enchant<Corrupted>(strike, 1m);
        else await CardCmd.Enchant<Instinct>(strike, 1m);
        await PowerCmd.Apply<StrengthPower>(state, player.Creature, -1m, player.Creature, null);

        decimal damage = Hook.ModifyDamage(state, enemy, player.Creature, 6m, ValueProp.Move, strike, null, out _);
        Assert.Equal(expected, (int)damage);
    }
}
