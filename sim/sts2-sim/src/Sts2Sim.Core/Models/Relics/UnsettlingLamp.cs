using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Models.Powers;

namespace Sts2Sim.Core.Models.Relics;

public sealed class UnsettlingLamp : RelicModel
{
    private CardModel? _triggeringCard;
    private bool _finished;
    private Type? _doubledTemporaryInnerType;

    public override RelicRarity Rarity => RelicRarity.Rare;

    // the game: Active at combat start, Normal once its card finished and at combat end
    protected override RelicStatus? DerivedStatus => CombatInProgress && !_finished ? RelicStatus.Active : RelicStatus.Normal;

    public override Task BeforeCombatStart()
    {
        Reset();
        return Task.CompletedTask;
    }

    public override Task BeforePowerAmountChanged(
        PowerModel power,
        decimal amount,
        Creature target,
        Creature? applier,
        CardModel? cardSource)
    {
        // AlphaSlayer: as the game (MegaCrit.Sts2.Core.Models.Relics.UnsettlingLamp), the debuff test is
        // power.GetTypeForAmount(amount) (a negative Strength is a debuff) and a temporary power remembers
        // the power it applies internally so that one is not doubled again. power.IsVisible only hides
        // Ambergris and other players' powers, neither an enemy debuff, so it is not checked here.
        if (_finished ||
            _triggeringCard is not null ||
            cardSource is null ||
            applier != Owner.Creature ||
            target.Side == Owner.Creature.Side ||
            power.GetTypeForAmount(amount) != PowerType.Debuff ||
            target.HasPower<ArtifactPower>())
        {
            return Task.CompletedTask;
        }

        _triggeringCard = cardSource;
        _doubledTemporaryInnerType = (power as ITemporaryPower)?.InternallyAppliedPower.GetType();
        return Task.CompletedTask;
    }

    // The game checks neither giver nor target here: every debuff from the triggering card is doubled.
    public override decimal ModifyPowerAmountGivenMultiplicative(
        PowerModel power,
        Creature giver,
        decimal amount,
        Creature? target,
        CardModel? cardSource) =>
        _triggeringCard is not null &&
        ReferenceEquals(_triggeringCard, cardSource) &&
        !_finished &&
        power.GetType() != _doubledTemporaryInnerType &&
        power.GetTypeForAmount(amount) == PowerType.Debuff
            ? 2m
            : 1m;

    public override Task AfterCardPlayed(CardPlay cardPlay)
    {
        if (!_finished && ReferenceEquals(_triggeringCard, cardPlay.Card))
        {
            _finished = true;
        }

        return Task.CompletedTask;
    }

    public override Task AfterCombatEnd()
    {
        Status = RelicStatus.Normal;
        Reset();
        return Task.CompletedTask;
    }

    internal override void RestoreCombatCloneReferencesFrom(
        RelicModel source,
        IReadOnlyDictionary<CardModel, CardModel> cardMap)
    {
        base.RestoreCombatCloneReferencesFrom(source, cardMap);
        var sourceLamp = (UnsettlingLamp)source;
        if (sourceLamp._triggeringCard is not { } sourceCard)
        {
            _triggeringCard = null;
            return;
        }

        if (cardMap.TryGetValue(sourceCard, out CardModel? mappedCard))
        {
            _triggeringCard = mappedCard;
            return;
        }

        if (sourceLamp._finished)
        {
            _triggeringCard = null;
            return;
        }

        throw new InvalidOperationException(
            "UnsettlingLamp cannot clone an active triggering card that is absent from the combat card graph.");
    }

    private void Reset()
    {
        _triggeringCard = null;
        _finished = false;
        _doubledTemporaryInnerType = null;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_finished);
        builder.Append(_doubledTemporaryInnerType?.Name ?? "");
        context.AppendCardReferences(ref builder, new CardModel?[] { _triggeringCard });
    }
}
