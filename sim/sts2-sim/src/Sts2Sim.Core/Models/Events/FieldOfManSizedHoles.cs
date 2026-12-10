using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Enchantments;
using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Models.Events;

public sealed class FieldOfManSizedHoles : EventModel
{
    protected override VisibleDecisionMetadata BuildVisibleState() => new([], [
        new("RESIST", [VisibleValue.Int("RemoveCount", 2), VisibleValue.Id("ResistCurse", "NORMALITY"), VisibleValue.Int("CurseCount", 1)])
        { Contents = [VisibleContentProjection.ForCard(ModelDb.Card<Normality>())] },
        new("ENTER_YOUR_HOLE", [VisibleValue.Int("EnchantCount", 1), VisibleValue.Id("Enchantment", "PERFECT_FIT")])
        { Contents = [VisibleContentProjection.ForEnchantment(ModelDb.GetById<PerfectFit>(ModelDb.GetId<PerfectFit>()))] },
    ]);

    public override bool IsAllowed(IRunState runState)
    {
        PerfectFit perfectFit = ModelDb.GetById<PerfectFit>(ModelDb.GetId<PerfectFit>());
        return runState.Players.All(player => player.Deck.Cards.Any(perfectFit.CanEnchant));
    }

    protected override IReadOnlyList<EventOption> GenerateInitialOptions() =>
    [
        new EventOption("RESIST", ResistAsync).WithHoverTips(HoverTipSource.Card<Cards.Normality>()),
        new EventOption("ENTER_YOUR_HOLE", EnterAsync).WithHoverTips(HoverTipSource.Enchantment<Enchantments.PerfectFit>()),
    ];

    private async Task ResistAsync()
    {
        foreach (CardModel card in (await CardSelectCmd.FromDeckForRemoval(Owner, 2, this)).ToList())
            await CardPileCmd.RemoveFromDeck(Owner, card);
        await CardPileCmd.AddCursesToDeck([ModelDb.Card<Normality>()], Owner);
        Finish();
    }

    private async Task EnterAsync()
    {
        PerfectFit perfectFit = ModelDb.GetById<PerfectFit>(ModelDb.GetId<PerfectFit>());
        // AlphaSlayer: the player's choice (game: FromDeckForEnchantment, 1); upstream took the first
        CardModel? selected = (await CardSelectCmd.FromDeckForEnchantment(Owner, perfectFit, 1, 1, 1, this)).FirstOrDefault();
        if (selected is not null) await CardCmd.Enchant<PerfectFit>(selected, 1m);
        Finish();
    }
}
