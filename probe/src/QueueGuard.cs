using System;
using System.Collections;
using System.Linq;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Runs;

namespace AlphaSlayer.Probe;

/// <summary>
/// The rollout stalls of 2026-10-21 (full game, ~6 a training iteration, Silent): the game's
/// ActionQueueSet.EnqueueWithoutSynchronizing replaces its "queues became empty" task source with
/// a fresh one FIRST and only then checks whether the owner's queue is cancelling player-driven
/// actions (end-of-turn flow), combat actions (combat over) or card plays (a player choice); a
/// rejected action is cancelled and never added, so nothing ever completes that task source.
/// Episodes.WaitForQueueOrSelection awaited exactly it: a card or potion offered as a decision in
/// that window waited forever (the stall dumps show only that await, the executor idle, and a
/// stale CurrentlyRunningAction from the play before). This reads the queues' cancelling flags
/// (private) so a decision is not offered while the game would reject it, and lets the wait
/// return when the queues are already idle.
/// </summary>
public static class QueueGuard
{
    private static readonly FieldInfo Queues = AccessTools.Field(typeof(ActionQueueSet), "_actionQueues");
    private static readonly Type QType = AccessTools.Inner(typeof(ActionQueueSet), "ActionQueue");
    private static readonly FieldInfo Owner = AccessTools.Field(QType, "ownerId");
    private static readonly FieldInfo Actions = AccessTools.Field(QType, "actions");
    private static readonly FieldInfo CancelPlays = AccessTools.Field(QType, "actionCancellingPlayCardActions");
    private static readonly FieldInfo CancelDriven = AccessTools.Field(QType, "isCancellingPlayerDrivenCombatActions");
    private static readonly FieldInfo CancelCombat = AccessTools.Field(QType, "isCancellingCombatActions");
    private static readonly FieldInfo Paused = AccessTools.Field(QType, "isPaused");

    /// <summary>Waits that found the queues idle while the empty-task was still pending (an action rejected at enqueue).</summary>
    public static long Rejected;
    /// <summary>Decision polls held back because the player's queue was cancelling actions.</summary>
    public static long HeldDecisions;

    private static ActionQueueSet Set => RunManager.Instance.ActionQueueSet;

    /// <summary>True when an action this player enqueued now would be cancelled instead of run.</summary>
    public static bool Rejecting(ulong owner)
    {
        foreach (var q in (IEnumerable)Queues.GetValue(Set))
        {
            if ((ulong)Owner.GetValue(q) != owner) continue;
            return (bool)CancelDriven.GetValue(q) || (bool)CancelCombat.GetValue(q) || CancelPlays.GetValue(q) != null;
        }
        return false;
    }

    /// <summary>Nothing queued, nothing executing, but the empty-task never completed: the stall.</summary>
    public static bool IdleButPending()
    {
        var set = Set;
        return set.IsEmpty && !RunManager.Instance.ActionExecutor.IsRunning && !set.BecameEmpty().IsCompleted;
    }

    /// <summary>Every queue's flags and actions (type:state), for logs.</summary>
    public static string Describe()
    {
        try
        {
            var qs = ((IEnumerable)Queues.GetValue(Set)).Cast<object>().Select(q =>
                $"q{Owner.GetValue(q)}(paused {Paused.GetValue(q)}, cancel driven {CancelDriven.GetValue(q)} combat {CancelCombat.GetValue(q)} " +
                $"plays {CancelPlays.GetValue(q) != null}: [{string.Join(",", ((IEnumerable)Actions.GetValue(q)).Cast<GameAction>().Select(a => $"{a.GetType().Name}:{a.State}"))}])");
            var ex = RunManager.Instance.ActionExecutor;
            return $"executor running {ex.IsRunning}, empty-task done {Set.BecameEmpty().IsCompleted}; {string.Join(" ", qs)}";
        }
        catch (Exception e) { return "queues: " + e.Message; }
    }
}
