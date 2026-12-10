using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Merchant;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Rooms;

namespace Sts2Sim.Core.Models.Relics;

public sealed class LordsParasol : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Ancient;

    public override async Task AfterRoomEntered(AbstractRoom room)
    {
        if (room is not MerchantRoom merchant)
        {
            return;
        }

        MerchantInventory inventory = merchant.InventoryFor(Owner);
        foreach (MerchantCardEntry entry in inventory.Cards.ToArray())
        {
            if (!entry.Purchased)
            {
                await merchant.Buy(entry, Owner, ignoreCost: true);
            }
        }
        foreach (MerchantRelicEntry entry in inventory.Relics.ToArray())
        {
            if (!entry.Purchased)
            {
                await merchant.Buy(entry, Owner, ignoreCost: true);
            }
        }
        foreach (MerchantPotionEntry entry in inventory.Potions.ToArray())
        {
            if (!entry.Purchased)
            {
                await merchant.Buy(entry, Owner, ignoreCost: true);
            }
        }

        // As the game: the removal entry is only offered while still stocked (MerchantCardRemovalEntry.IsStocked).
        if (inventory.CardRemoval.Purchased)
        {
            return;
        }
        CardModel? cardToRemove = (await CardSelectCmd.FromDeckForRemoval(Owner, 1, this)).FirstOrDefault();
        if (cardToRemove is not null)
        {
            await merchant.BuyCardRemoval(cardToRemove, Owner, ignoreCost: true);
        }
    }
}
