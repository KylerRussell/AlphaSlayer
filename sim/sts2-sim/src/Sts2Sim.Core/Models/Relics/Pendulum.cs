using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

/// <summary>AlphaSlayer: ported as the game has it (MegaCrit.Sts2.Core.Models.Relics.Pendulum). The turn
/// count is kept for the whole run (a saved property), advanced in BeforeHandDraw, and every third turn adds
/// one card to the normal hand draw (ModifyHandDraw). Upstream counted turns per relic instance from
/// AfterSideTurnStart and drew a separate card after the hand (deviation #114), so the extra card arrived
/// after turn-start effects (Fencing Manual's Sovereign Blade) instead of with the hand.</summary>
public sealed class Pendulum : RelicModel
{
    private const int Turns = 3;
    private int _turnCounter;

    public override RelicRarity Rarity => RelicRarity.Common;

    public override bool ShowCounter => true;

    public override int DisplayAmount => _turnCounter;

    public override Task BeforeHandDraw(Player player)
    {
        if (player != Owner)
        {
            return Task.CompletedTask;
        }
        AssertMutable();
        _turnCounter = (_turnCounter + 1) % Turns;
        Status = _turnCounter == Turns - 1 ? RelicStatus.Active : RelicStatus.Normal;
        return Task.CompletedTask;
    }

    public override decimal ModifyHandDraw(Player player, decimal originalCardCount) =>
        player == Owner && _turnCounter == 0 ? originalCardCount + 1m : originalCardCount;

    public override Task AfterCombatEnd()
    {
        Status = RelicStatus.Normal;
        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_turnCounter);
    }
}
