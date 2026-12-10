using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class UnceasingTop : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Rare;

    public override async Task AfterHandEmptied(Player player)
    {
        // As the game: only in AutoPrePlay, Play or AutoPostPlay, never before the hand draw or after the hand
        // flush (upstream drew at turn start too, when the hand is empty before the draw).
        if (player == Owner && player.PlayerCombatState?.Phase is
                PlayerTurnPhase.AutoPrePlay or PlayerTurnPhase.Play or PlayerTurnPhase.AutoPostPlay)
        {
            await CardPileCmd.Draw(Owner.Creature.CombatState!, 1, Owner, fromHandDraw: false);
        }
    }
}
