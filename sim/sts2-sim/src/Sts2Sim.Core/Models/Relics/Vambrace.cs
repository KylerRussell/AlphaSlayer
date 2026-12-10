using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Relics;

/// <summary>AlphaSlayer: ported as the game has it (<c>MegaCrit.Sts2.Core.Models.Relics.Vambrace</c>): the first
/// card of the combat whose block it doubles becomes the triggering card, every Move block from that card
/// is doubled until that card's play finishes (AfterCardPlayed), and the target is not checked. Upstream
/// doubled exactly one block gain on the owner (deviation #122), so a card that gains block twice got
/// the second gain undoubled.</summary>
public sealed class Vambrace : RelicModel
{
    private CardModel? _triggeringCard;
    private bool _blockGainedThisCombat;

    public override RelicRarity Rarity => RelicRarity.Uncommon;

    // the game: Active at combat start, Normal from the block gain it doubles and at combat end
    protected override RelicStatus? DerivedStatus =>
        CombatInProgress && _triggeringCard is null && !_blockGainedThisCombat ? RelicStatus.Active : RelicStatus.Normal;

    public override Task BeforeCombatStart()
    {
        _triggeringCard = null;
        _blockGainedThisCombat = false;
        return Task.CompletedTask;
    }

    public override decimal ModifyBlockMultiplicative(
        Creature target,
        decimal amount,
        ValueProp props,
        CardModel? cardSource,
        CardPlay? cardPlay)
    {
        if (!props.HasFlag(ValueProp.Move) ||
            cardSource is null ||
            (_triggeringCard is not null && _triggeringCard != cardSource) ||
            cardSource.Owner != Owner ||
            _blockGainedThisCombat)
        {
            return 1m;
        }
        return 2m;
    }

    public override Task AfterModifyingBlockAmount(decimal modifiedAmount, CardModel? cardSource, CardPlay? cardPlay)
    {
        if (modifiedAmount > 0m && cardSource is not null)
        {
            AssertMutable();
            _triggeringCard = cardSource;
        }
        return Task.CompletedTask;
    }

    public override Task AfterCardPlayed(CardPlay cardPlay)
    {
        if (cardPlay.Card.Owner == Owner && cardPlay.Card == _triggeringCard)
        {
            _blockGainedThisCombat = true;
        }
        return Task.CompletedTask;
    }

    public override Task AfterCombatEnd()
    {
        Status = RelicStatus.Normal;
        _triggeringCard = null;
        _blockGainedThisCombat = false;
        return Task.CompletedTask;
    }

    internal override void RestoreCombatCloneReferencesFrom(
        RelicModel source,
        IReadOnlyDictionary<CardModel, CardModel> cardMap)
    {
        base.RestoreCombatCloneReferencesFrom(source, cardMap);
        CardModel? sourceCard = ((Vambrace)source)._triggeringCard;
        _triggeringCard = sourceCard is not null && cardMap.TryGetValue(sourceCard, out CardModel? mapped)
            ? mapped
            : sourceCard;   // a card outside the combat piles keeps its identity, as with no clone
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_blockGainedThisCombat);
        context.AppendCardReferences(ref builder, new CardModel?[] { _triggeringCard });
    }
}
