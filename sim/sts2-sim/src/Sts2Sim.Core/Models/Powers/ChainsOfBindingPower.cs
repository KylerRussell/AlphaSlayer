namespace Sts2Sim.Core.Models.Powers;

using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.Models.Afflictions;

/// <summary>
/// Binds the first <see cref="PowerModel.Amount"/> cards the owner draws each turn with a <see cref="Bound"/> of
/// that same amount, and allows only one Bound card play per turn.
/// </summary>
/// <remarks>
/// The native power counts this turn's <c>CardAfflictedEntry</c> rows for Bound, so a card drawn during the owner's
/// turn end (after BeforeSideTurnEnd, e.g. Joss Paper on an end-of-turn exhaust) still sees that turn's count.
/// </remarks>
public sealed class ChainsOfBindingPower : PowerModel
{
    private bool _boundCardPlayedThisTurn;

    public override PowerType Type => PowerType.Debuff;
    public override PowerStackType StackType => PowerStackType.Counter;

    public override async Task AfterCardDrawn(CardModel card, bool fromHandDraw)
    {
        if (Owner.CombatState is not CombatState state ||
            state.CurrentSide != Owner.Side ||
            !ReferenceEquals(card.Owner, Owner.Player) ||
            card.Affliction is not null ||
            state.SemanticHistory.CountThisTurn(state, CombatSemanticHistory.ActorEvent.BoundAfflicted, Owner.Player!) >= Amount)
        {
            return;
        }

        if (await CardCmd.Afflict<Bound>(card, Amount) is not null)
        {
            state.SemanticHistory.Record(state, CombatSemanticHistory.ActorEvent.BoundAfflicted, Owner.Player!);
        }
    }

    public override Task BeforeCardPlayed(CardPlay cardPlay)
    {
        if (!cardPlay.Card.IsDupe &&
            ReferenceEquals(cardPlay.Card.Owner.Creature, Owner) &&
            cardPlay.Card.Affliction is Bound)
        {
            _boundCardPlayedThisTurn = true;
        }

        return Task.CompletedTask;
    }

    public override bool ShouldPlay(CardModel card, bool isAutoPlay) =>
        !ReferenceEquals(card.Owner, Owner.Player) ||
        card.Affliction is not Bound ||
        !_boundCardPlayedThisTurn;

    public override Task BeforeSideTurnEnd(CombatSide side, IEnumerable<Creature> participants)
    {
        if (!participants.Contains(Owner))
        {
            return Task.CompletedTask;
        }

        _boundCardPlayedThisTurn = false;
        foreach (CardModel card in Owner.Player!.PlayerCombatState!.AllPiles.SelectMany(pile => pile.Cards))
        {
            if (card.Affliction is Bound)
            {
                CardCmd.ClearAffliction(card);
            }
        }

        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_boundCardPlayedThisTurn);
    }
}
