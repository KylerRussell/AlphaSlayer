using System.Diagnostics;
using HarmonyLib;
using MegaCrit.Sts2.Core.Nodes.CommonUi;

namespace AlphaSlayer.Probe;

/// <summary>
/// Per-frame platform polling that does nothing for a headless training game, measured with
/// dotnet-trace on M11's pool games (2026-10-18): ~61% of the main thread went to it, ~39% to
/// the game itself.
///
/// - SteamInitializer.RunCallbacksAsync calls SteamAPI.IsSteamRunning() EVERY frame (~42% of
///   the main thread: a native process check) and SteamAPI.RunCallbacks() (~5%). The check is
///   cached for 2 s and the callbacks run at most 20 times a second.
/// - NControllerManager._Process polls controller input every frame (~9%); there is no
///   controller. Skipped.
///
/// None of it touches game rules or RNG (10 fixed-seed runs identical with and without). But it
/// bought NOTHING measurable (1 and 8 games, fixed seeds): the polling fills frames that run
/// while the game waits on the policy server (55-70% of its wall time), so it is opt-in:
/// --probe-quiet.
/// </summary>
public static class HeadlessQuiet
{
    private static readonly Stopwatch Clock = Stopwatch.StartNew();
    private static long _steamCheckedAt = long.MinValue / 2, _callbacksAt = long.MinValue / 2;
    private static bool _steamRunning = true;
    public static long SteamChecksSkipped, CallbacksSkipped;

    public static void Install()
    {
        if (!Probe.HasFlag("probe-quiet")) return;
        var h = new Harmony("alphaslayer.probe.quiet");
        var api = AccessTools.TypeByName("Steamworks.SteamAPI");
        if (api != null)
        {
            h.Patch(AccessTools.Method(api, "IsSteamRunning"),
                prefix: new HarmonyMethod(typeof(HeadlessQuiet), nameof(IsRunningPrefix)),
                postfix: new HarmonyMethod(typeof(HeadlessQuiet), nameof(IsRunningPostfix)));
            h.Patch(AccessTools.Method(api, "RunCallbacks"),
                prefix: new HarmonyMethod(typeof(HeadlessQuiet), nameof(CallbacksPrefix)));
        }
        h.Patch(AccessTools.Method(typeof(NControllerManager), "_Process"),
            prefix: new HarmonyMethod(typeof(HeadlessQuiet), nameof(Skip)));
        Probe.Log($"headless quiet installed (steam api {(api != null ? "patched" : "not found")})");
    }

    private static bool IsRunningPrefix(ref bool __result, out bool __state)
    {
        __state = Clock.ElapsedMilliseconds - _steamCheckedAt >= 2000;
        if (__state) return true;                       // stale: ask Steam (postfix caches it)
        SteamChecksSkipped++;
        __result = _steamRunning;
        return false;
    }

    private static void IsRunningPostfix(bool __result, bool __state)
    {
        if (!__state) return;
        _steamRunning = __result;
        _steamCheckedAt = Clock.ElapsedMilliseconds;
    }

    private static bool CallbacksPrefix()
    {
        var now = Clock.ElapsedMilliseconds;
        if (now - _callbacksAt < 50) { CallbacksSkipped++; return false; }
        _callbacksAt = now;
        return true;
    }

    private static bool Skip() => false;
}
