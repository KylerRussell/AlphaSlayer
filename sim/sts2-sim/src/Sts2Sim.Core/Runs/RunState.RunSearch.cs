using Sts2Sim.Core.Content;

namespace Sts2Sim.Core.Runs;

/// <summary>AlphaSlayer run search (sim/simserve RunSearch): what the probe's RunSearch.RewriteFuture reaches by
/// reflection in the game (ActModel._rooms: each act's encounter and event queues, read at visited % count).</summary>
public sealed partial class RunState
{
    /// <summary>The current act's visited counts (the game's RoomSet.eventsVisited, normalEncountersVisited,
    /// eliteEncountersVisited).</summary>
    internal (int Events, int Normal, int Elite) CurrentActVisits =>
        (_eventsVisited, _normalEncountersVisited, _eliteEncountersVisited);

    internal int GeneratedActCount => _generatedRooms?.Length ?? 0;

    /// <summary>One act's queues, the lists the run reads (shuffling them in place changes what comes next).</summary>
    internal (List<Type> Events, List<EncounterDefinition> Normal, List<EncounterDefinition> Elite) ActQueues(int act)
    {
        GeneratedActRooms rooms = _generatedRooms![act];
        return (rooms.Events, rooms.NormalEncounters, rooms.EliteEncounters);
    }
}
