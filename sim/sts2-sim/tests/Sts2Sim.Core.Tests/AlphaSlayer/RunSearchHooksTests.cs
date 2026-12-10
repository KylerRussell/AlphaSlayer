using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Demo;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>The driver hooks sim/simserve's run search uses: a boss playout goes straight to the act boss (the
/// probe's teleport), and observes and samples the fight once it has started and before its first turn (where the
/// game's CombatManager.StartCombatInternal waits before StartTurn, and the probe restores a fight's entry).</summary>
[Collection("ModelDb")]
public sealed class RunSearchHooksTests
{
    [Fact]
    public async Task Teleport_and_before_first_turn()
    {
        const string seed = "RUNSEARCHHOOKS01";
        RunReplayDemo.EnsureModelsRegistered();
        var run = new RunState(seed, 10);
        run.AddPlayer(Player.CreateForNewRun(ModelDb.Character<Silent>(), run));
        run.AddVisitedMapCoord(run.Map.StartingMapPoint.coord);
        MapPoint boss = run.Map.BossMapPoint!;
        var source = new EndTurnSource();

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            new RunDriver(run.CloneExact(), source).RunOneCombatFromTransplantAsync(run.CloneExact().Map.GetPoint(boss.coord)!));

        var calls = new List<string>();
        void Note(string who, CombatState state)
        {
            Player p = state.Players[0];
            Assert.True(state.Engine!.IsInProgress, $"seed={seed}, {who}: the combat has started");
            Assert.True(p.PlayerCombatState!.TurnNumber == 0 && p.PlayerCombatState.Hand.Cards.Count == 0 &&
                p.PlayerCombatState.DrawPile.Cards.Count == p.Deck.Cards.Count,
                $"seed={seed}, {who}: before the first turn's draw");
            calls.Add(who);
        }
        source.Started = state => Note("observer", state);
        CombatRoom room = await new RunDriver(run, source).RunOneCombatFromTransplantAsync(boss, teleport: true,
            beforeFirstTurn: (_, state) => Note("callback", state));
        Assert.True(room.RoomType == RoomType.Boss && run.VisitedMapCoords[^1].Equals(boss.coord), $"seed={seed}");
        Assert.Equal(["callback", "observer"], calls);
    }

    private sealed class EndTurnSource : IRunDecisionSource, ICombatStartObserver
    {
        public Action<CombatState>? Started;
        public void BeforeFirstTurn(CombatRoom room, CombatState state) => Started?.Invoke(state);
        public Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> options) => Task.FromResult(options[0]);
        public Task<CombatDecision> ChooseCombatActionAsync(CombatState state) =>
            Task.FromResult<CombatDecision>(new CombatDecision.EndTurn());
    }
}
