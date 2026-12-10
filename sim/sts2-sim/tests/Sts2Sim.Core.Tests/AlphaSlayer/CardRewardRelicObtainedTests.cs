using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Relics;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: the game's CardReward.OnRelicObtained. A relic obtained while a card reward is open
/// runs its reward-option modifiers on that reward (sim/CHANGES.md; replay seeds SIMREF_1092, SIMREF_1357:
/// Frozen/Molten Egg from the same reward screen upgraded the shown options).</summary>
[Collection("ModelDb")]
public sealed class CardRewardRelicObtainedTests : IDisposable
{
    public CardRewardRelicObtainedTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(new[]
        {
            typeof(Regent), typeof(StrikeRegent), typeof(DefendRegent), typeof(FallingStar), typeof(Venerate),
            typeof(DivineRight), typeof(MoltenEgg),
        });
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Fact]
    public async Task EggObtainedWhileRewardOpen_UpgradesMatchingOptions()
    {
        var run = new RunState("reward-relic-obtained", new Overgrowth());
        Player player = Player.CreateForNewRun(ModelDb.Character<Regent>(), run);
        run.AddPlayer(player);
        var reward = new CardReward(player, new CardModel[] { ModelDb.Card<StrikeRegent>(), ModelDb.Card<DefendRegent>() });
        reward.Populate(run);
        Assert.All(reward.Options, card => Assert.False(card.IsUpgraded));

        await RelicCmd.Obtain(ModelDb.Relic<MoltenEgg>(), player);
        reward.ApplyObtainedRelic(player.Relics.OfType<MoltenEgg>().Single());

        Assert.True(reward.Options.Single(c => c is StrikeRegent).IsUpgraded);    // Attack
        Assert.False(reward.Options.Single(c => c is DefendRegent).IsUpgraded);   // Skill
    }
}
