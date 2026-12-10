using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rooms;

namespace Sts2Sim.Core.Models.Powers;

/// <summary>Adds a gold reward equal to this power's amount after combat victory.</summary>
public sealed class RoyaltiesPower : PowerModel
{
    public override PowerType Type => PowerType.Buff;

    public override PowerStackType StackType => PowerStackType.Counter;

    // AlphaSlayer: as the game, an extra gold reward added at combat end (CombatRoom.AddExtraReward), while the
    // power still exists; upstream used ModifyRewards, which runs after the fight's powers are gone.
    public override Task AfterCombatEnd()
    {
        if ((Owner.CombatState as CombatState)?.IsProjection == true ||
            Owner.Player is not Player player ||
            Owner.CombatState?.RunState.CurrentRoom is not CombatRoom room)
            return Task.CompletedTask;

        room.AddExtraReward(player, new GoldReward((int)Amount, player));
        return Task.CompletedTask;
    }
}
