using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Relics;

public sealed class OrnamentalFan : RelicModel
{
    private int _attacksThisTurn;

    public override bool ShowCounter => CombatInProgress;

    public override int DisplayAmount => _attacksThisTurn % 3;

    // the game's UpdateDisplay, run on every change of the count
    private void UpdateDisplay() =>
        Status = !CombatInProgress || _attacksThisTurn % 3 != 2 ? RelicStatus.Normal : RelicStatus.Active;

    public override RelicRarity Rarity => RelicRarity.Uncommon;

    public override Task BeforeSideTurnStart(
        CombatSide side,
        IReadOnlyList<Creature> participants)
    {
        if (participants.Contains(Owner.Creature))
        {
            _attacksThisTurn = 0;
            UpdateDisplay();
        }

        return Task.CompletedTask;
    }

    public override async Task AfterCardPlayed(CardPlay cardPlay)
    {
        if (cardPlay.Player != Owner ||
            cardPlay.Card.Type != CardType.Attack)
        {
            return;
        }

        _attacksThisTurn++;

        UpdateDisplay();
        if (_attacksThisTurn % 3 != 0)
        {
            return;
        }

        await CreatureCmd.GainBlock(
            Owner.Creature.CombatState!,
            Owner.Creature,
            4m,
            ValueProp.Unpowered,
            null,
            cardPlay);
    }

    // the game clears only its activation flag (which re-runs UpdateDisplay): the count stays, and a melted fan
    // (no hooks, so no turn-start reset) shows it in later fights
    public override Task AfterCombatEnd()
    {
        UpdateDisplay();
        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_attacksThisTurn);
    }
}
