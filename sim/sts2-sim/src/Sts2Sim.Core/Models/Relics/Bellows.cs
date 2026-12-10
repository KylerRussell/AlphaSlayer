using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class Bellows : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Rare;

    public override Task AfterPlayerTurnStart(Player player)
    {
        // AlphaSlayer: AfterPlayerTurnStart as in the game (upstream used AfterSideTurnStart, which runs after it).
        if (player != Owner ||
            Owner.PlayerCombatState?.TurnNumber != 1)
        {
            return Task.CompletedTask;
        }

        foreach (CardModel card in Owner.PlayerCombatState.Hand.Cards)
        {
            if (card.IsUpgradable)
            {
                card.Upgrade();
            }
        }

        return Task.CompletedTask;
    }
}
