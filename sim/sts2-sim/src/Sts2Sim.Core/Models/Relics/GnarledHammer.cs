using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Models.Enchantments;

namespace Sts2Sim.Core.Models.Relics;

public sealed class GnarledHammer : RelicModel
{
    private const decimal SharpAmount = 3m;

    public override RelicRarity Rarity => RelicRarity.Shop;

    public override bool HasUponPickupEffect => true;

    public override async Task AfterObtained()
    {
        var sharp = (Sharp)ModelDb.Get(typeof(Sharp));
        var selected = await CardSelectCmd.FromDeckForEnchantment(Owner, sharp, (int)SharpAmount, 0, 3, this);
        foreach (var card in selected)
        {
            await CardCmd.Enchant<Sharp>(card, SharpAmount);
        }
    }
}
