using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Helpers;

namespace Sts2Sim.Core.Models.Cards;

/// <summary>随机自动打出抽牌堆2张可用卡。逐字移植选牌行为（<c>MegaCrit.Sts2.Core.Models.Cards.Catastrophe</c>）。
/// 被选中的牌经 <see cref="AutoPlayCmd"/> 打出（对应 CardCmd.AutoPlay(card, null)）。</summary>
public sealed class Catastrophe : CardModel
{
    private int _count = 2;

    public override CardType Type => CardType.Skill;

    public override CardRarity Rarity => CardRarity.Uncommon;

    public override TargetType TargetType => TargetType.Self;

    public override bool IsColorless => true;

    protected override int CanonicalEnergyCost => 2;

    protected override async Task OnPlay(CardPlay cardPlay)
    {
        for (int i = 0; i < _count; i++)
        {
            List<CardModel> candidates = Owner.PlayerCombatState!.DrawPile.Cards
                .Where(c => !c.Keywords.Contains(CardKeyword.Unplayable))
                .ToList()
                .StableShuffle(CombatState!.RunState.Rng.Shuffle);
            CardModel? picked = candidates.FirstOrDefault() ?? Owner.PlayerCombatState.DrawPile.Cards
                .ToList()
                .StableShuffle(CombatState.RunState.Rng.Shuffle)
                .FirstOrDefault();
            if (picked is null)
            {
                continue;
            }

            // AlphaSlayer: CardCmd.AutoPlay(card, null) as the game does: the shared autoplay picks an
            // AnyEnemy/AnyAlly target (an AnyPlayer card keeps a null target), checks ShouldPlay, and
            // moves a card with no legal target to its result pile. Upstream picked targets here
            // (AnyPlayer from all allies, consuming CombatTargets) and left a target-less card in the draw pile.
            await AutoPlayCmd.FromCards(CombatState!, Owner, [picked]);
        }
    }

    protected override void OnUpgrade() => _count += 1;
}
