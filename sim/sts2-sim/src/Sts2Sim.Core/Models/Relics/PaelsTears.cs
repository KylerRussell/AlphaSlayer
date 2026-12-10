using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class PaelsTears : RelicModel
{
    private bool _gainNextTurn;
    public override RelicRarity Rarity => RelicRarity.Ancient;
    public override Task BeforeSideTurnEnd(CombatSide side, IEnumerable<Creature> participants)
    {
        if (participants.Contains(Owner.Creature))
            _gainNextTurn = Owner.PlayerCombatState!.Energy > 0;
        return Task.CompletedTask;
    }
    // AlphaSlayer: as the game, granted in AfterSideTurnStart (upstream: AfterEnergyReset, before the hand draw).
    public override Task AfterSideTurnStart(CombatSide side, IReadOnlyList<Creature> participants) =>
        participants.Contains(Owner.Creature) && _gainNextTurn ? PlayerCmd.GainEnergy(2m, Owner) : Task.CompletedTask;
    public override Task AfterCombatEnd() { _gainNextTurn = false; return Task.CompletedTask; }
    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context) => builder.Append(_gainNextTurn);
}
