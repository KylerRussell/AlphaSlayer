using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class GamblingChip : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Rare;

    public override async Task AfterPlayerTurnStart(Player player)
    {
        // AlphaSlayer: AfterPlayerTurnStart as in the game (upstream used AfterSideTurnStart, which runs after it).
        if (player != Owner ||
            Owner.PlayerCombatState?.TurnNumber != 1)
        {
            return;
        }

        IReadOnlyList<CardModel> selected = await CardSelectCmd.FromHand(
            Owner.Creature.CombatState!, Owner, Owner.PlayerCombatState.Hand.Cards,
            0, Owner.PlayerCombatState.Hand.Cards.Count, this);
        await CardCmd.DiscardAndDraw(selected, selected.Count);
    }
}
