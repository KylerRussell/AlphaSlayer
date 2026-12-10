using Sts2Sim.Core.Entities.Cards;

namespace Sts2Sim.Core.Models.Enchantments;

public sealed class Glam : EnchantmentModel
{
    // AlphaSlayer: as in the game, reading the play count has no side effect; the extra play is used up
    // after the card is played (AfterCardPlayed). Upstream disabled it on the read, so a read that is not
    // a play (Drum of Battle's exhaust count) spent it.
    public override int EnchantPlayCount(int originalPlayCount) =>
        Status != EnchantmentStatus.Normal ? originalPlayCount : originalPlayCount + 1;

    public override Task AfterCardPlayed(CardPlay cardPlay)
    {
        if (Status == EnchantmentStatus.Normal && ReferenceEquals(cardPlay.Card, Owner))
            Status = EnchantmentStatus.Disabled;
        return Task.CompletedTask;
    }

    protected override void DeepCloneFields()
    {
        base.DeepCloneFields();
        Status = EnchantmentStatus.Normal;
    }
}
