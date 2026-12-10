using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Powers;
using Sts2Sim.Core.Combat.StateDescription;

namespace Sts2Sim.Core.Models.Powers;

/// <summary>AlphaSlayer: ported as the game has it (<c>MegaCrit.Sts2.Core.Models.Powers.NightmarePower</c>): the chosen
/// card is kept as a clone (CreateClone, affliction cleared) and each copy added before the hand draw is a clone of
/// that, so enchantments, upgrades and other card state carry over. Upstream rebuilt the copies from the canonical
/// card plus upgrades, dropping enchantments (a Slither Survivor came back plain).</summary>
public sealed class NightmarePower : PowerModel
{
    private CardModel? _selectedCard;

    public override PowerType Type => PowerType.Buff;
    public override PowerStackType StackType => PowerStackType.Counter;
    public override PowerInstanceType InstanceType => PowerInstanceType.Instanced;

    public void SetSelectedCard(CardModel card)
    {
        AssertMutable();
        CardModel snapshot = card.CreateClone();
        CardCmd.ClearAffliction(snapshot);
        _selectedCard = snapshot;
    }

    public override async Task BeforeHandDraw(Player player)
    {
        if (player != Owner.Player || _selectedCard is null)
        {
            return;
        }

        for (int index = 0; index < Amount; index++)
        {
            await CardPileCmd.Generate(Owner.CombatState!, _selectedCard.CreateClone(), PileType.Hand, Owner.Player);
        }

        await PowerCmd.Remove(this);
    }

    internal override IEnumerable<CardModel> EnumerateCombatCloneCards() =>
        _selectedCard is null ? [] : [_selectedCard];

    internal override void RestoreCombatCloneReferencesFrom(
        PowerModel source,
        IReadOnlyDictionary<CardModel, CardModel> cardMap,
        IReadOnlyDictionary<Creature, Creature> creatureMap)
    {
        base.RestoreCombatCloneReferencesFrom(source, cardMap, creatureMap);
        CardModel? selected = ((NightmarePower)source)._selectedCard;
        _selectedCard = selected is null ? null
            : cardMap.TryGetValue(selected, out CardModel? mapped) ? mapped : selected.CloneForCombat(Owner.Player);
    }

    internal override void AppendCombatStateDescription(
        ref CombatStateDescriptionBuilder builder,
        CombatStateDescriptionContext context)
    {
        builder.Append(_selectedCard is not null);
        if (_selectedCard is not null)
        {
            context.AppendDetachedCard(ref builder, _selectedCard);
        }
    }
}
