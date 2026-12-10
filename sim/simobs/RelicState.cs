using Sts2Sim.Core.Models;

namespace AlphaSlayer.SimObs;

/// <summary>A relic's live counter and status for the observation, as the probe's Obs.RelicCounter / RelicStatus:
/// the game's DisplayAmount where ShowCounter (without the activation visual), else -1; RelicStatus as an int
/// (0 Normal, 1 Active, 2 Disabled). Both are ported per relic in the sim's RelicModel.</summary>
public static class RelicState
{
    public static int Counter(RelicModel r) => r.ShowCounter ? r.DisplayAmount : -1;

    public static int Status(RelicModel r) => (int)r.Status;
}
