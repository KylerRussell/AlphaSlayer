using Sts2Sim.Core.Content;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: the game's CardEnergyCost.UpgradeBy lowers every absolute local cost above the new base, so a
/// Snecko-rolled card whose upgrade drops its cost costs the new base. (sim/CHANGES.md; replay seed SIMREF_2347: Zap and
/// Dualcast at 1 and 2 under Snecko Oil cost 0 after an in-hand upgrade.)</summary>
[Collection("ModelDb")]
public sealed class UpgradeLowersLocalCostTests : IDisposable
{
    public UpgradeLowersLocalCostTests()
    {
        ModelDb.ResetForTests();
        ModelDb.Init(ContentRegistry.AllTypes);
    }

    public void Dispose() => ModelDb.ResetForTests();

    [Theory]
    [InlineData(3, 0)]   // Confused/Snecko roll above the new base: lowered to it
    [InlineData(0, 0)]   // already below: kept
    public void UpgradeClampsAbsoluteLocalCost(int rolled, int expected)
    {
        var zap = (Zap)ModelDb.Card<Zap>().MutableClone();
        zap.SetTemporaryCostOverrideThisCombat(rolled);
        zap.SetTemporaryCostOverrideThisTurnOrUntilPlayed(rolled);

        zap.Upgrade();

        Assert.Equal(expected, zap.EnergyCost);
        Assert.Equal(expected, zap.TemporaryCostOverrideThisCombat);
    }
}
