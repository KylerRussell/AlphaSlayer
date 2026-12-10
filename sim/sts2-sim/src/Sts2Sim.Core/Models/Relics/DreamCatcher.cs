using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Models.Relics;

public sealed class DreamCatcher : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Event;

    public override bool TryModifyRestSiteHealRewards(Player player, List<Reward> rewards, bool isMimicked)
    {
        if (player != Owner) return false;
        rewards.Add(new CardReward(Owner, CardCreationOptions.ForRoom(player, RoomType.Monster), 3));
        return true;
    }
}
