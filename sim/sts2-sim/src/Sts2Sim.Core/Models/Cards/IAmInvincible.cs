using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Cards;

/// <summary>10 格挡；若抽牌堆顶是本卡则自动出牌。AlphaSlayer: as the game
/// (<c>MegaCrit.Sts2.Core.Models.Cards.IAmInvincible</c>), the check runs once when the owner's turn
/// enters AutoPostPlay (turn end) and plays it from the draw pile; upstream checked after every card
/// played and played it there (deviation #103).</summary>
public sealed class IAmInvincible : CardModel
{
    public override bool GainsBlock => true;

    private decimal _block = 10m;

    public override CardType Type => CardType.Skill;

    public override CardRarity Rarity => CardRarity.Rare;

    public override TargetType TargetType => TargetType.Self;

    protected override int CanonicalEnergyCost => 1;

    protected override async Task OnPlay(CardPlay cardPlay)
    {
        await CreatureCmd.GainBlock(CombatState!, Owner.Creature, _block, ValueProp.Move, this, cardPlay);
    }

    public override async Task AfterAutoPostPlayPhaseEntered(Player player)
    {
        if (player == Owner && Owner.PlayerCombatState!.DrawPile.Cards.FirstOrDefault() == this)
        {
            await AutoPlayCmd.FromTopOfDrawPile(CombatState!, Owner, 1, forceExhaust: false);
        }
    }

    protected override void OnUpgrade() => _block += 3m;
}
