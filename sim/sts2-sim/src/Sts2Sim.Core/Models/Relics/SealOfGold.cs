using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Gold;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class SealOfGold : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Ancient;
    // AlphaSlayer: as the game, AfterSideTurnStart (upstream: AfterEnergyReset, before the hand draw).
    public override async Task AfterSideTurnStart(CombatSide side, IReadOnlyList<Creature> participants)
    {
        if (!participants.Contains(Owner.Creature) || Owner.Gold < 3) return;
        await PlayerCmd.GainEnergy(1m, Owner);
        await PlayerCmd.LoseGold(3m, Owner, GoldLossType.Lost);
    }
}
