using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Relics;

namespace Sts2Sim.Core.Models.Relics;

public sealed class MeatOnTheBone : RelicModel
{
    public override RelicRarity Rarity => RelicRarity.Rare;

    private bool WillHealOnCombatFinished() => Owner.Creature.CurrentHp <= (int)(Owner.Creature.MaxHp * 0.5m);

    public override Task BeforeCombatStart()
    {
        if (WillHealOnCombatFinished())
            Status = RelicStatus.Active;
        return Task.CompletedTask;
    }

    public override Task AfterCurrentHpChanged(Creature creature, decimal delta)
    {
        if (creature == Owner.Creature && CombatInProgress)
            Status = WillHealOnCombatFinished() ? RelicStatus.Active : RelicStatus.Normal;
        return Task.CompletedTask;
    }

    public override Task AfterCombatVictoryEarly()
    {
        if (!Owner.Creature.IsAlive || !WillHealOnCombatFinished())
        {
            return Task.CompletedTask;
        }

        Status = RelicStatus.Normal;
        return CreatureCmd.Heal(Owner.Creature, 12m);
    }
}
