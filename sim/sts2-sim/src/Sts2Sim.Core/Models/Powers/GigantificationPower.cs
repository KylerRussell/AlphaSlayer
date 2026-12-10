using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Commands.Builders;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Powers;

public sealed class GigantificationPower : PowerModel
{
    private AttackCommand? _claimedCommand;
    private CardModel? _claimedCard;

    public override PowerType Type => PowerType.Buff;
    public override PowerStackType StackType => PowerStackType.Counter;

    public override Task BeforeAttack(AttackCommand command)
    {
        // AlphaSlayer: as the game, the card's owner must be this power's owner (not the attacker), so Osty's
        // attacks from the owner's cards count; upstream required the owner to be the attacker.
        if (_claimedCommand is null &&
            command.ModelSource is CardModel { Type: CardType.Attack } card &&
            card.Owner?.Creature == Owner &&
            command.DamageProps.IsPoweredAttack())
        {
            _claimedCommand = command;
            _claimedCard = card;
        }

        return Task.CompletedTask;
    }

    public override decimal ModifyDamageMultiplicative(
        Creature? target,
        decimal amount,
        ValueProp props,
        Creature? dealer,
        CardModel? cardSource,
        CardPlay? cardPlay) =>
        // As the game: any powered damage from the owner's cards while no attack is claimed (previews), else
        // only the claimed attack's card; no dealer check.
        cardSource is not null &&
        cardSource.Owner?.Creature == Owner &&
        props.IsPoweredAttack() &&
        (_claimedCommand is null || ReferenceEquals(cardSource, _claimedCard))
            ? 3m
            : 1m;

    public override async Task AfterAttack(AttackCommand command)
    {
        if (!ReferenceEquals(command, _claimedCommand))
        {
            return;
        }

        await PowerCmd.ModifyAmount(Owner.CombatState!, this, -1m, null, null) /* AlphaSlayer: the game Decrements (no skip of a debuff's first tick) */;
        _claimedCommand = null;
        _claimedCard = null;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        context.AssertTransientEmpty(
            _claimedCommand is null && _claimedCard is null,
            $"{nameof(_claimedCommand)}/{nameof(_claimedCard)}");
    }
}
