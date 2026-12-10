using Sts2Sim.Core.Combat.StateDescription;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Relics;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.ValueProps;

namespace Sts2Sim.Core.Models.Relics;

public sealed class Metronome : RelicModel
{
    private int _orbsChanneled;

    public override RelicRarity Rarity => RelicRarity.Rare;

    // the game hides the counter once it reached 7 (it shows only during the activation visual)
    public override bool ShowCounter => CombatInProgress && _orbsChanneled < 7;

    public override int DisplayAmount => Math.Min(_orbsChanneled, 7);

    private void UpdateDisplay() => Status = _orbsChanneled == 6 ? RelicStatus.Active : RelicStatus.Normal;

    public override Task AfterRoomEntered(AbstractRoom room)
    {
        if (room is CombatRoom)
        {
            _orbsChanneled = 0;
            UpdateDisplay();
        }
        return Task.CompletedTask;
    }

    public override async Task AfterOrbChanneled(Player player, OrbModel orb)
    {
        if (player != Owner) return;
        _orbsChanneled++;
        UpdateDisplay();
        if (_orbsChanneled != 7) return;
        Flash();
        await CreatureCmd.Damage(Owner.Creature.CombatState!,
            Owner.Creature.CombatState!.HittableEnemies,
            30m, ValueProp.Unpowered, Owner.Creature, null, null);
    }

    public override Task AfterCombatEnd()
    {
        _orbsChanneled = 0;
        UpdateDisplay();
        return Task.CompletedTask;
    }

    internal override void AppendCombatStateDescription(
        ref CombatStateDescriptionBuilder builder, CombatStateDescriptionContext context) =>
        builder.Append(_orbsChanneled);
}
