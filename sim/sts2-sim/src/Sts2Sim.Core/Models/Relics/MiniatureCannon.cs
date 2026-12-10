using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Relics;

public sealed class MiniatureCannon : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Uncommon;

    public override decimal ModifyDamageAdditive(
        Creature? target,
        decimal amount,
        ValueProp props,
        Creature? dealer,
        CardModel? cardSource,
        CardPlay? cardPlay) =>
        // As the game: the dealer OR the card's owner must be the relic's owner (Osty's attacks from the
        // owner's cards count); upstream required both.
        props.IsPoweredAttack() &&
        cardSource is { IsUpgraded: true } &&
        (dealer == Owner.Creature || cardSource.Owner == Owner)
            ? 3m
            : 0m;
}
