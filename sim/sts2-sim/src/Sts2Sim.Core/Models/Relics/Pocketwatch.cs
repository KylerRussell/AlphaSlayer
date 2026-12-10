using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

/// <summary>AlphaSlayer: ported literally (MegaCrit.Sts2.Core.Models.Relics.Pocketwatch). The count moves to "last
/// turn" before the turn starts, so it reads 0 during the turn-start draw and prompts (Tyranny's exhaust); upstream
/// reset it after the turn start.</summary>
public sealed class Pocketwatch : RelicModel
{
    private const int CardThreshold = 3;
    private const int ExtraDraw = 3;

    private int _cardsPlayedThisTurn;
    private int _cardsPlayedLastTurn;

    internal int CardsPlayedThisTurn => _cardsPlayedThisTurn;
    internal int CardsPlayedPreviousTurn => _cardsPlayedLastTurn;
    internal bool ShouldDrawExtra =>
        Owner.PlayerCombatState is { TurnNumber: > 1 } && _cardsPlayedLastTurn <= CardThreshold;
    internal bool CanStillTriggerThisTurn => _cardsPlayedThisTurn <= CardThreshold;
    internal int CardPlayThresholdSnapshot => CardThreshold;

    public int CardsPlayedThisTurnSnapshot => CardsPlayedThisTurn;
    public int CardsPlayedPreviousTurnSnapshot => CardsPlayedPreviousTurn;
    public bool ShouldDrawExtraSnapshot => ShouldDrawExtra;
    public bool CanStillTriggerThisTurnSnapshot => CanStillTriggerThisTurn;

    public override RelicRarity Rarity => RelicRarity.Rare;

    public override bool ShowCounter => CombatInProgress;

    public override int DisplayAmount => _cardsPlayedThisTurn;

    public override Task AfterCardPlayed(CardPlay cardPlay)
    {
        // the game also checks CombatManager.IsInProgress, which holds while the combat ends (the killing card counts)
        if (cardPlay.Player != Owner) return Task.CompletedTask;
        _cardsPlayedThisTurn++;
        RefreshCounter();
        return Task.CompletedTask;
    }

    public override decimal ModifyHandDraw(Player player, decimal originalCardCount)
    {
        if (player != Owner) return originalCardCount;
        if (Owner.PlayerCombatState!.TurnNumber == 1) return originalCardCount;
        if (_cardsPlayedLastTurn > CardThreshold) return originalCardCount;
        return originalCardCount + ExtraDraw;
    }

    public override Task BeforeSideTurnStart(CombatSide side, IReadOnlyList<Creature> participants)
    {
        if (!participants.Contains(Owner.Creature)) return Task.CompletedTask;
        _cardsPlayedLastTurn = _cardsPlayedThisTurn;
        _cardsPlayedThisTurn = 0;
        return Task.CompletedTask;
    }

    public override Task AfterSideTurnStart(CombatSide side, IReadOnlyList<Creature> participants)
    {
        if (participants.Contains(Owner.Creature)) RefreshCounter();
        return Task.CompletedTask;
    }

    private void RefreshCounter() =>
        Status = _cardsPlayedThisTurn <= CardThreshold ? RelicStatus.Active : RelicStatus.Normal;

    public override Task AfterCombatEnd()
    {
        _cardsPlayedThisTurn = 0;
        _cardsPlayedLastTurn = 0;
        Status = RelicStatus.Normal;
        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_cardsPlayedThisTurn);
        builder.Append(_cardsPlayedLastTurn);
    }
}
