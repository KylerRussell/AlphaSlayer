using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class EmptyCage : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Ancient;
    public override bool HasUponPickupEffect => true;

    public override async Task AfterObtained()
    {
        foreach (CardModel card in await CardSelectCmd.FromDeckForRemoval(Owner, 2, this) /* AlphaSlayer: game order, curses first */)
            await CardPileCmd.RemoveFromDeck(Owner, card);
    }
}
