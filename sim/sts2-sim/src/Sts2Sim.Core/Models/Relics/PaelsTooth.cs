using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Combat.StateDescription;

namespace Sts2Sim.Core.Models.Relics;

/// <summary>
/// Removes up to five upgradable cards on pickup and returns one random stored card, upgraded,
/// after each survived combat. Deviation #215 is limited to cross-process serialization of the
/// stored-card list; the complete in-memory lifecycle is represented.
/// </summary>
public sealed class PaelsTooth : RelicModel
{
    private List<CardModel> _removedCards = new();

    public override bool ShowCounter => _removedCards.Count > 0;

    public override int DisplayAmount => _removedCards.Count;

    // the game's UpdateCardList (end of AfterObtained and of each restore)
    private void UpdateCardList() => Status = _removedCards.Count <= 0 ? RelicStatus.Disabled : RelicStatus.Normal;

    public override RelicRarity Rarity => RelicRarity.Ancient;
    public override bool HasUponPickupEffect => true;

    public override async Task AfterObtained()
    {
        IReadOnlyList<CardModel> selected = (await CardSelectCmd.FromDeckForRemoval(Owner, 5, this, card => card.IsUpgradable))
            .OrderBy(card => card.Id.Entry, StringComparer.Ordinal)
            .ToList();
        foreach (CardModel card in selected)
        {
            var stored = (CardModel)card.MutableClone();
            stored.AssignOwner(Owner);
            _removedCards.Add(stored);
            await CardPileCmd.RemoveFromDeck(Owner, card);
        }
        UpdateCardList();
    }

    public override async Task AfterCombatEnd()
    {
        if (Owner.Creature.IsDead || _removedCards.Count == 0)
            return;

        int index = Owner.PlayerRng.Rewards.NextInt(_removedCards.Count);
        CardModel card = _removedCards[index];
        // AlphaSlayer: the game keeps SerializableCards and removes the drawn one with List.Remove, whose
        // Equals is by value (id, upgrade, enchantment): the FIRST equal entry goes, not necessarily the one
        // drawn, which changes later draws when copies repeat. The drawn instance goes to the deck; an equal
        // copy takes its slot when the first equal entry is another one.
        int first = _removedCards.FindIndex(c => SameSerialized(c, card));
        if (first != index) _removedCards[index] = _removedCards[first];
        _removedCards.RemoveAt(first);
        card.AssignOwner(Owner);
        if (card.IsUpgradable)
        {
            CardCmd.Upgrade(card);
        }
        await CardPileCmd.AddToDeck(card);
        UpdateCardList();
    }

    private static bool SameSerialized(CardModel a, CardModel b) =>
        a.Id == b.Id && a.CurrentUpgradeLevel == b.CurrentUpgradeLevel &&
        (a.Enchantments.FirstOrDefault() is var ea) && (b.Enchantments.FirstOrDefault() is var eb) &&
        (ea is null ? eb is null : eb is not null && ea.Id == eb.Id && ea.Magnitude == eb.Magnitude);

    protected override void DeepCloneFields()
    {
        base.DeepCloneFields();
        _removedCards = _removedCards
            .Select(card => (CardModel)card.MutableClone())
            .ToList();
    }

    internal override void RestoreCombatCloneReferencesFrom(
        RelicModel source,
        IReadOnlyDictionary<CardModel, CardModel> cardMap)
    {
        base.RestoreCombatCloneReferencesFrom(source, cardMap);
        foreach (CardModel card in _removedCards)
        {
            card.AssignOwner(Owner);
        }
    }

    internal override void AppendCombatStateDescription(
        ref CombatStateDescriptionBuilder builder,
        CombatStateDescriptionContext context)
    {
        builder.Append(_removedCards.Count);
        foreach (CardModel card in _removedCards)
        {
            var cardBuilder = new CombatStateDescriptionBuilder();
            CombatStateDescription.AppendCard(ref cardBuilder, card, card.CombatState as Combat.CombatState);
            CombatStateDescriptionDigest fingerprint = cardBuilder.Build();
            builder.Append(fingerprint.First);
            builder.Append(fingerprint.Second);
        }
    }
}