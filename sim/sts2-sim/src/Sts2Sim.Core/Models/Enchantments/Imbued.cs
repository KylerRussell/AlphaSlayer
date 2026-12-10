using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Players;

namespace Sts2Sim.Core.Models.Enchantments;

/// <summary>
/// Uses the same Skill-only identity introduced by Task 5 commit 7aabe48, extended with the
/// authoritative initial-bottom placement and first-turn autoplay lifecycle required by Electric Shrymp.
/// </summary>
public sealed class Imbued : EnchantmentModel
{
    public override bool ShouldStartAtBottomOfDrawPile => true;

    public override bool CanEnchant(CardModel card) =>
        base.CanEnchant(card) && card.Type == CardType.Skill;

    // AlphaSlayer: no ModifyShuffleOrder, as the game: ShouldStartAtBottomOfDrawPile moves the card down at the first
    // turn's setup (CombatEngine). Moving it at the initial shuffle too changed the draw pile that room-entry effects
    // see (replay seed SIMREF_2172: Stone Cracker's StableShuffle upgraded a different Defend).

    public override Task AfterAutoPrePlayPhaseEntered(Player player)
    {
        if (player != Owner.Owner || player.PlayerCombatState?.TurnNumber > 1 || Owner.CombatState is null)
            return Task.CompletedTask;

        return AutoPlayCmd.FromCards(Owner.CombatState, player, [Owner]);
    }
}
