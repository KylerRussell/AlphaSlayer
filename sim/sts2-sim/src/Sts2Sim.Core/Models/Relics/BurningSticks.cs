using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Rooms;

namespace Sts2Sim.Core.Models.Relics;

public sealed class BurningSticks : RelicModel
{
    private bool _wasUsedThisCombat;

    public override RelicRarity Rarity => RelicRarity.Shop;

    // the game: Active on entering a combat room, Normal once used and at combat end
    protected override RelicStatus? DerivedStatus =>
        CombatInProgress && !_wasUsedThisCombat ? RelicStatus.Active : RelicStatus.Normal;

    public override Task AfterRoomEntered(AbstractRoom room)
    {
        if (room is CombatRoom)
        {
            _wasUsedThisCombat = false;
        }

        return Task.CompletedTask;
    }

    public override async Task AfterCardExhausted(CardModel card, bool causedByEthereal)
    {
        if (_wasUsedThisCombat || card.Owner != Owner || card.Type != CardType.Skill)
        {
            return;
        }

        // AlphaSlayer: CreateClone as the game (a combat clone: no deck link, exhaust-next-play cleared).
        CardModel copy = card.CreateClone();
        await CardPileCmd.Generate(card.CombatState!, copy, PileType.Hand);
        _wasUsedThisCombat = true;
    }

    public override Task AfterCombatEnd()
    {
        Status = RelicStatus.Normal;
        _wasUsedThisCombat = false;
        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionBuilder builder,
        global::Sts2Sim.Core.Combat.StateDescription.CombatStateDescriptionContext context)
    {
        builder.Append(_wasUsedThisCombat);
    }
}
