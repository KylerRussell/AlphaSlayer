using System;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Encounters;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace AlphaSlayer.Probe;

/// <summary>
/// --probe=tsdebug: the Test Subject boss headless. Starts a run, enters TestSubjectBoss directly,
/// sets the boss to 1 hp, plays a Strike at it, then ends turns, logging the combat state every
/// 100 ms (is the boss dead / hittable, its next move, what the action executor runs, whose side it
/// is) so a revive that never happens shows where it stops.
/// </summary>
public static class TsDebug
{
    public static async Task RunAsync()
    {
        var h = new RunHarness();
        await h.StartRunAsync(Probe.ArgValue("probe-seed") ?? "TSDEBUG", 0, "IRONCLAD");
        CardSelect.Install();
        var enc = ModelDb.Encounter<TestSubjectBoss>().ToMutable();
        await RunManager.Instance.EnterRoom(new CombatRoom(enc, h.RunState));
        RunManager.Instance.ActionExecutor.Unpause();
        Probe.Log($"TSDEBUG entered; real rules {RealGame.On}");

        for (var round = 0; round < 6; round++)
        {
            var o = await Episodes.WaitForDecisionPublic(h.Player);
            Log(h, $"decision wait -> {o ?? "decision"}");
            if (o != null) break;
            var st = CombatManager.Instance.DebugOnlyGetState();
            var ts = st.Enemies.FirstOrDefault();
            if (ts != null && !ts.IsDead && ts.CurrentHp > 1)
            {
                ts.SetCurrentHpInternal(1);
                Log(h, "boss set to 1 hp");
            }
            var legal = Obs.LegalActions(h.Player, st);
            var hit = legal.FirstOrDefault(a => a.Kind == "play" && a.Target != null && a.Card.Id.Entry.StartsWith("STRIKE"));
            if (hit != null)
            {
                RunManager.Instance.ActionQueueSet.EnqueueWithoutSynchronizing(new PlayCardAction(hit.Card, hit.Target));
                await Watch(h, "after strike", 3000);
            }
            Log(h, $"legal now: {string.Join(",", Obs.LegalActions(h.Player, CombatManager.Instance.DebugOnlyGetState()).Select(a => a.Kind + ":" + a.CardId + "@" + a.TargetIndex))}");
            var expect = h.Player.PlayerCombatState.TurnNumber + 1;
            CombatManager.Instance.SetReadyToEndTurn(h.Player, false, null);
            Log(h, "end turn");
            var t = await Episodes.WaitForTurnPublic(h.Player, expect);
            Log(h, $"turn wait -> {t ?? "next turn"}");
            if (t != null) await Watch(h, "after turn wait", 5000);
        }
        Probe.Log("TSDEBUG done");
    }

    private static async Task Watch(RunHarness h, string what, int ms)
    {
        var sw = Stopwatch.StartNew();
        var last = "";
        while (sw.ElapsedMilliseconds < ms)
        {
            var s = Describe(h);
            if (s != last) { Probe.Log($"  [{what} {sw.ElapsedMilliseconds} ms] {s}"); last = s; }
            await Task.Delay(50);
        }
    }

    private static void Log(RunHarness h, string what) => Probe.Log($"TSDEBUG {what}: {Describe(h)}");

    private static string Describe(RunHarness h)
    {
        try
        {
            var st = CombatManager.Instance.DebugOnlyGetState();
            if (st == null) return "no combat";
            var ex = RunManager.Instance.ActionExecutor;
            var en = string.Join(" | ", st.Enemies.Select(e =>
                $"{e.Monster?.Id.Entry} {e.CurrentHp}/{e.MaxHp} dead={e.IsDead} hittable={e.IsHittable} next={e.Monster?.NextMove?.Id} " +
                $"[{string.Join(",", e.Powers.Select(p => p.Id.Entry))}]"));
            return $"side {st.CurrentSide} round {st.RoundNumber} turn {h.Player.PlayerCombatState?.TurnNumber} phase {h.Player.PlayerCombatState?.Phase} " +
                   $"hp {h.Player.Creature.CurrentHp} | running {ex.CurrentlyRunningAction?.GetType().Name ?? "-"} paused {RunManager.Instance.ActionQueueSet.ActionQueueIsPaused(h.Player.NetId)} " +
                   $"over {CombatManager.Instance.IsOverOrEnding} inprog {CombatManager.Instance.IsInProgress} | {en}";
        }
        catch (Exception e) { return "describe failed: " + e.Message; }
    }
}
