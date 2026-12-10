using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Models.Enchantments;

namespace Sts2Sim.Core.Models.Relics;

public sealed class ElectricShrymp : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Ancient;
    public override bool HasUponPickupEffect => true;

    public override async Task AfterObtained()
    {
        Imbued imbued = ModelDb.GetById<Imbued>(ModelDb.GetId<Imbued>());
        CardModel? selected = (await CardSelectCmd.FromDeckForEnchantment(Owner, imbued, 1, 1, 1, this)).SingleOrDefault();
        if (selected is not null)
        {
            await CardCmd.Enchant<Imbued>(selected, 1m);
        }
    }
}