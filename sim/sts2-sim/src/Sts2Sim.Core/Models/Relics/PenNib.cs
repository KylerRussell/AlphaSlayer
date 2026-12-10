using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Relics;

public sealed class PenNib : RelicModel
{
    private const int AttacksThreshold = 10;

    // the game's AttacksPlayed, kept modulo the threshold
    private int _attacksPlayed;
    private CardModel? _attackToDouble;

    public override RelicRarity Rarity => RelicRarity.Uncommon;

    public override bool ShowCounter => true;

    public override int DisplayAmount => _attacksPlayed;

    public override Task BeforeCardPlayed(CardPlay cardPlay)
    {
        if (cardPlay.Card.Type != CardType.Attack || cardPlay.Card.Owner != Owner)
        {
            return Task.CompletedTask;
        }

        _attacksPlayed = (_attacksPlayed + 1) % AttacksThreshold;
        Status = _attacksPlayed == AttacksThreshold - 1 ? RelicStatus.Active : RelicStatus.Normal;
        if (_attacksPlayed == 0)
        {
            _attackToDouble = cardPlay.Card;
        }

        return Task.CompletedTask;
    }

    /// <summary>The game's: while no attack is being doubled, an attack outside the Play pile on the tenth count
    /// (the card preview) doubles too.</summary>
    public override decimal ModifyDamageMultiplicative(
        Creature? target,
        decimal amount,
        ValueProp props,
        Creature? dealer,
        CardModel? cardSource,
        CardPlay? cardPlay)
    {
        if (!props.IsPoweredAttack() || cardSource == null)
        {
            return 1m;
        }

        if (dealer != Owner.Creature && dealer != Owner.Osty)
        {
            return 1m;
        }

        if (_attackToDouble == null)
        {
            return cardSource.Pile?.Type != PileType.Play && _attacksPlayed == AttacksThreshold - 1 ? 2m : 1m;
        }

        return ReferenceEquals(cardSource, _attackToDouble) ? 2m : 1m;
    }

    public override Task AfterCardPlayed(CardPlay cardPlay)
    {
        if (_attackToDouble != null && ReferenceEquals(cardPlay.Card, _attackToDouble))
        {
            _attackToDouble = null;
        }

        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_attacksPlayed);
        context.AssertTransientEmpty(_attackToDouble is null, nameof(_attackToDouble));
    }
}
