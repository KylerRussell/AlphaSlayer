using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Hooks;

namespace Sts2Sim.Core.Models.Cards;

/// <summary>Exhaust,抽3张,选1技能牌重复出3次。逐字移植（<c>MegaCrit.Sts2.Core.Models.Cards.DecisionsDecisions</c>），
/// 选择经过选牌决策源。</summary>
public sealed class DecisionsDecisions : CardModel
{
    private int _draw = 3;
    private int _repeat = 3;

    public override CardType Type => CardType.Skill;

    public override CardRarity Rarity => CardRarity.Rare;

    public override TargetType TargetType => TargetType.Self;

    protected override int CanonicalEnergyCost => 0;

    protected override int CanonicalStarCost => 6;

    protected override IReadOnlyCollection<CardKeyword> CanonicalKeywords => new[] { CardKeyword.Exhaust };

    protected override async Task OnPlay(CardPlay cardPlay)
    {
        await CardPileCmd.Draw(CombatState!, _draw, Owner, fromHandDraw: false);
        CardModel? selected = (await CardSelectCmd.FromHand(
            CombatState!, Owner, Owner.PlayerCombatState!.Hand.Cards.Where(c => c.Type == CardType.Skill && c != this && !c.HasKeyword(CardKeyword.Unplayable)),
            1, 1, this, cancelable: false)).FirstOrDefault();
        if (selected is null)
        {
            return;
        }

        // AlphaSlayer: CardCmd.AutoPlay(card, null) per repeat, as the game: the shared autoplay picks
        // AnyEnemy/AnyAlly targets only (RandomEnemy/AnyPlayer draw no target RNG here), and a repeat with
        // no legal target goes to the result pile while later repeats still run. Upstream drew targets for
        // RandomEnemy/AnyPlayer too and stopped repeating at the first missing target.
        for (int i = 0; i < _repeat; i++)
        {
            await AutoPlayCmd.FromCards(CombatState!, Owner, [selected]);
        }
    }

    protected override void OnUpgrade() => _draw += 2;
}
