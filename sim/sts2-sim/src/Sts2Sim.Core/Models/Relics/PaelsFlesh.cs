using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class PaelsFlesh : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Ancient;

    public override Task AfterCombatEnd()
    {
        Status = RelicStatus.Normal;
        return Task.CompletedTask;
    }

    public override bool ShowCounter => CombatInProgress && Status == RelicStatus.Normal;

    // the game's TurnNumber starts at 1; the sim's counts the first turn when it starts (0 before it)
    public override int DisplayAmount => Math.Max(1, Owner.PlayerCombatState?.TurnNumber ?? 1);

    // the game: Active from the owner's third turn start until combat end
    public override Task AfterSideTurnStart(CombatSide side, IReadOnlyList<Creature> participants)
    {
        if (participants.Contains(Owner.Creature) && Owner.PlayerCombatState is { TurnNumber: >= 3 })
            Status = RelicStatus.Active;
        return Task.CompletedTask;
    }
    public override decimal ModifyMaxEnergy(Player player, decimal amount) =>
        player == Owner && player.PlayerCombatState?.GameTurnNumber >= 3 ? amount + 1m : amount;   // AlphaSlayer: the game's turn count at the reset
}
