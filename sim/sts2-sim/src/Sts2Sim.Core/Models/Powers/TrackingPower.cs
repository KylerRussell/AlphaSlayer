using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Powers;

public sealed class TrackingPower : PowerModel
{
    public override PowerType Type => PowerType.Buff;
    public override PowerStackType StackType => PowerStackType.Counter;
    public override decimal ModifyDamageMultiplicative(Creature? target, decimal amount, ValueProp props, Creature? dealer, CardModel? cardSource, CardPlay? cardPlay)
    {
        if (!props.IsPoweredAttack() || cardSource is null || target is null || !target.HasPower<WeakPower>()) return 1m;
        // AlphaSlayer: the owner's pets (Osty) count too, as in the game; upstream predates pets.
        if (dealer != Owner && !Owner.Pets.Contains(dealer!)) return 1m;
        return 1m + Amount / 100m;
    }
}
