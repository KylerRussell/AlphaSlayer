using System.Diagnostics;
using System.Net.Sockets;
using System.Text.Json;
using AlphaSlayer.SimObs;
using AlphaSlayer.SimServe;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Runs;

// SimServe: the probe's runserve protocol (probe/src/RunServe.cs) over the sim, so a trainer's RunPool can use the sim
// in place of the game. It connects to --probe-port, says hello, and in run-queue mode (--probe-run-queue) asks for runs
// ("next_run") until told to quit; every decision goes out as {"t":"decision","kind",...,"obs","legal"} and waits for
// {"a":i}; each fight ends with "fight_end", each run with "terminal". Fight search (turn mode,
// --probe-search) is FightSearch; run search (--probe-run-search: ctx, rollout jobs) and restarts are RunSearch.

static string? Arg(string[] args, string name) =>
    args.Select(a => a.StartsWith($"--{name}=", StringComparison.Ordinal) ? a[(name.Length + 3)..] : null).LastOrDefault(a => a != null);
static int ArgInt(string[] args, string name, int dflt) => int.TryParse(Arg(args, name), out int v) ? v : dflt;

AlphaSlayer.Probe.Probe.Args = args;
bool encode = AlphaSlayer.Probe.Encoder.On;
ModelDb.Init(ContentRegistry.AllTypes);
var data = GameData.Load(Path.Combine(AppContext.BaseDirectory, "data"));
var b = new ObsBuilder(data);
int port = ArgInt(args, "probe-port", 0);
int ascension = ArgInt(args, "probe-ascension", 0);
int turnCap = ArgInt(args, "probe-turn-cap", 50);
int floorCap = ArgInt(args, "probe-floor-cap", 200);
int actCap = ArgInt(args, "probe-act-cap", int.MaxValue);
bool queue = args.Contains("--probe-run-queue");
bool encOnlyRollouts = args.Contains("--probe-enc-only-rollouts");
// with --probe-enc-only-rollouts: a rollout decision's / fight-search rollout choice's legal list goes out as empty
// placeholders (the server only needs its length; decoding the full lists was most of its read time)
bool lightLegal = encOnlyRollouts && args.Contains("--probe-light-legal");
// --probe-slim-live (with --probe-encode): slim live decisions' obs & legal down to only the metadata
// RunBuffer/eval/RunSearcher read (~150 bytes vs ~20 KB JSON per decision, bit-for-bit identical enc)
bool slimLive = encode && args.Contains("--probe-slim-live");
// a save on the first live decision of every boss fight (ctx with "boss_entry"): the trainer's grouped boss-entry
// restarts resume from them (train_unified --boss-restarts); the potion gate asks only when a potion is held
bool bossSaves = args.Contains("--probe-boss-saves");
// the same at EVERY fight's entry (ctx with "fight_entry", plus "boss_entry" at a boss): restarts from hard fights
// (train_unified --hard-restarts) pick among them after the fight ends
bool fightSaves = args.Contains("--probe-fight-saves");
var search = new FightSearch(name => Arg(args, name));
var runSearchKinds = new HashSet<string>((Arg(args, "probe-run-search") ?? "").Split(',',
    StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries), StringComparer.Ordinal);
if (!queue) { Console.Error.WriteLine("simserve: only --probe-run-queue is supported"); return 2; }

using var client = new TcpClient();
client.NoDelay = true;
client.Connect("127.0.0.1", port);
using var stream = client.GetStream();
using var reader = new StreamReader(stream);
using var writer = new StreamWriter(stream) { AutoFlush = false, NewLine = "\n" };
var jsonOpts = new JsonSerializerOptions();

void Send(Dictionary<string, object?> msg)
{
    writer.WriteLine(JsonSerializer.Serialize(msg, jsonOpts));
    writer.Flush();
}

Send(new Dictionary<string, object?>
{
    ["t"] = "hello", ["mode"] = "run", ["engine"] = "sim", ["character"] = "",
    ["cards"] = data.Cards.Count + 1, ["relics"] = data.Relics.Count + 1, ["powers"] = data.Powers.Count + 1,
    ["monsters"] = data.Monsters.Count + 1, ["enchantments"] = data.Enchantments.Count + 1,
    ["potions"] = data.Potions.Count + 1, ["afflictions"] = data.Afflictions.Count + 1, ["orbs"] = data.Orbs.Count + 1,
    ["encounter_vocab"] = data.Encounters.Count + 1,
});

var total = Stopwatch.StartNew();
int runs = 0, steps = 0;
while (true)
{
    Send(new Dictionary<string, object?> { ["t"] = "next_run" });
    string? line = reader.ReadLine();
    if (line == null) break;
    using var job = JsonDocument.Parse(line);
    var root = job.RootElement;
    if (root.TryGetProperty("quit", out var q) && q.GetBoolean()) break;
    int runId = root.GetProperty("run").GetInt32();
    string seed = root.GetProperty("seed").GetString()!;
    string character = root.GetProperty("character").GetString()!;
    int asc = ascension;
    // a rollout (run search) or a restart: the run a save leads back to, replayed from its start (RunSearch.Save)
    RunSearch.Spec? rollout = root.TryGetProperty("rollout", out var ro) && ro.ValueKind == JsonValueKind.Object
        ? RunSearch.Spec.Parse(ro) : null;
    string? restartSave = null;
    int restartWorld = 0;
    if (root.TryGetProperty("restart", out var rst) && rst.ValueKind == JsonValueKind.Object)
    {
        restartSave = rst.GetProperty("restore").GetString();
        restartWorld = rst.TryGetProperty("world", out var rw) ? rw.GetInt32() : 0;
    }
    RunSearch.Save? save = null;
    if (rollout != null || restartSave != null)
    {
        save = RunSearch.Save.Decode(rollout?.Restore ?? restartSave!);
        (seed, character, asc) = (save.Seed, save.Character, save.Ascension);
    }

    var acts = ActDefinition.GetRandomList(seed);
    var run = new RunState(seed, acts, ascensionLevel: asc);
    CharacterModel ch = character.ToUpperInvariant() switch
    {
        "IRONCLAD" => ModelDb.Character<Ironclad>(), "SILENT" => ModelDb.Character<Silent>(),
        "DEFECT" => ModelDb.Character<Defect>(), "REGENT" => ModelDb.Character<Regent>(),
        _ => ModelDb.Character<Necrobinder>(),
    };
    var player = Player.CreateForNewRun(ch, run);
    run.AddPlayer(player);

    var tRun = Stopwatch.StartNew();
    double wait = 0;
    int decisions = 0, step = 0;
    var cpu0 = Process.GetCurrentProcess().TotalProcessorTime;
    bool disconnected = false;
    int AskPolicy(string kind, object obs, IReadOnlyList<Dictionary<string, object>> legal, Dictionary<string, object?>? extra)
    {
        var tw = Stopwatch.GetTimestamp();
        var msg = new Dictionary<string, object?>
        {
            ["t"] = "decision", ["kind"] = kind, ["run"] = runId, ["step"] = step++, ["obs"] = obs, ["legal"] = legal,
        };
        if (extra != null)                    // q (fight search), ctx (run search), verify
            foreach (var (k, v) in extra) msg[k] = v;
        bool verify = extra?.ContainsKey("verify") == true;
        if (encode)   // the model inputs, encoded here as the probe does (--probe-encode)
        {
            msg["enc"] = AlphaSlayer.Probe.Encoder.EncodeBase64(kind, (IDictionary<string, object>)obs,
                legal.Cast<object>().ToArray());
            // a rollout's decision needs nothing else (--probe-enc-only-rollouts)
            if (encOnlyRollouts && rollout != null && !verify)
            {
                msg["obs"] = null;
                if (lightLegal) msg["legal"] = Placeholders(legal.Count);
            }
            else if (slimLive && rollout == null && !verify && obs is IDictionary<string, object> liveOd)
            {
                msg["obs"] = SlimLiveObs(kind, liveOd);
                msg["legal"] = SlimLiveLegal(kind, legal);
            }
        }
        Send(msg);
        string? reply = reader.ReadLine();
        wait += Stopwatch.GetElapsedTime(tw).TotalSeconds;
        decisions++;
        steps++;
        if (reply == null) { disconnected = true; return -1; }
        using var d = JsonDocument.Parse(reply);
        return d.RootElement.TryGetProperty("a", out var a) ? a.GetInt32() : 0;
    }

    // fight search's prior, rollout and leaf observations, encoded like decisions (--probe-encode); with
    // --probe-enc-only-rollouts they carry only what the server reads besides the encoding (a leaf's hp, max hp
    // and act price it): the full JSON observation was ~40% of the server's time (decode + Python encoding)
    static Dictionary<string, object> Light(IDictionary<string, object> o, object act)
    {
        var p = (IDictionary<string, object>)o["player"];
        return new() { ["__light__"] = true, ["act"] = act, ["player"] = new Dictionary<string, object>
            { ["hp"] = p["hp"], ["max_hp"] = p["max_hp"] } };
    }
    static object[] Placeholders(int n)
    {
        var a = new object[n];
        for (int i = 0; i < n; i++) a[i] = new Dictionary<string, object>();
        return a;
    }
    static Dictionary<string, object?> SlimLiveObs(string kind, IDictionary<string, object> o)
    {
        var outD = new Dictionary<string, object?> { ["__light__"] = true };
        foreach (string k in new[] { "character", "total_floor", "act", "room_type", "encounter", "hp", "max_hp" })
            if (o.TryGetValue(k, out var v)) outD[k] = v;
        if (o.TryGetValue("player", out var pv) && pv is IDictionary<string, object> pl)
        {
            var p2 = new Dictionary<string, object?>();
            foreach (string k in new[] { "character", "total_floor", "act", "hp", "max_hp" })
                if (pl.TryGetValue(k, out var v)) p2[k] = v;
            if (p2.Count > 0) outD["player"] = p2;
        }
        if (kind == "combat" && o.TryGetValue("enemies", out var ev) && ev is System.Collections.IEnumerable en)
        {
            var elist = new List<Dictionary<string, object?>>();
            foreach (var item in en)
                if (item is IDictionary<string, object> ed)
                    elist.Add(new Dictionary<string, object?>
                    {
                        ["hp"] = ed.TryGetValue("hp", out var ehp) ? ehp : 0,
                        ["max_hp"] = ed.TryGetValue("max_hp", out var emh) ? emh : 0,
                        ["alive"] = ed.TryGetValue("alive", out var eal) ? eal : true,
                    });
            outD["enemies"] = elist;
        }
        return outD;
    }
    static object[] SlimLiveLegal(string kind, IReadOnlyList<Dictionary<string, object>> legal)
    {
        if (kind is "rest" or "potion_gate" or "card_reward" or "shop")
        {
            var a = new object[legal.Count];
            for (int i = 0; i < legal.Count; i++)
            {
                var d = new Dictionary<string, object?>();
                if (legal[i].TryGetValue("option", out var ov)) d["option"] = ov;
                if (legal[i].TryGetValue("kind", out var kv)) d["kind"] = kv;
                a[i] = d;
            }
            return a;
        }
        if (kind == "combat")
        {
            var a = new object[legal.Count];
            for (int i = 0; i < legal.Count; i++)
            {
                var d = new Dictionary<string, object?>();
                if (legal[i].TryGetValue("kind", out var kv)) d["kind"] = kv;
                a[i] = d;
            }
            return a;
        }
        return Placeholders(legal.Count);
    }
    void EncodeSearch(Dictionary<string, object?> msg)
    {
        string? t = msg.TryGetValue("t", out var tv) ? tv as string : null;
        if ((t == "roll" || t == "prior") && msg["obs"] is IDictionary<string, object> od)
        {
            var lg = (IEnumerable<Dictionary<string, object>>)msg["legal"]!;
            msg["enc"] = AlphaSlayer.Probe.Encoder.EncodeBase64("combat", od, lg.Cast<object>().ToArray());
            if (encOnlyRollouts) msg["obs"] = Light(od, run.CurrentActIndex);
            if (lightLegal && t == "roll") msg["legal"] = Placeholders(lg.Count());
        }
        else if (t == "prior_batch" && msg["items"] is List<object> items)
            foreach (var io in items)
                if (io is Dictionary<string, object?> it && it.TryGetValue("obs", out var iobs) && iobs is IDictionary<string, object> iod)
                {
                    var lg = (IEnumerable<Dictionary<string, object>>)it["legal"]!;
                    it["enc"] = AlphaSlayer.Probe.Encoder.EncodeBase64("combat", iod, lg.Cast<object>().ToArray());
                    if (encOnlyRollouts) it["obs"] = Light(iod, run.CurrentActIndex);
                    if (lightLegal) it["legal"] = Placeholders(lg.Count());
                }
        else if (t == "eval" && msg["leaves"] is List<object> leaves)
            foreach (var lo in leaves)
                if (lo is Dictionary<string, object> lf && lf.TryGetValue("obs", out var lobs) && lobs is IDictionary<string, object> lod)
                {
                    var lg = (IEnumerable<Dictionary<string, object>>)lf["legal"];
                    lf["enc"] = AlphaSlayer.Probe.Encoder.EncodeBase64("combat", lod, lg.Cast<object>().ToArray());
                    if (encOnlyRollouts)
                    {
                        lf["obs"] = Light(lod, lf["act"]);
                        lf.Remove("legal");
                    }
                }
    }

    string? RoundTrip(Dictionary<string, object?> msg)
    {
        if (encode) EncodeSearch(msg);
        var tw = Stopwatch.GetTimestamp();
        Send(msg);
        string? reply = reader.ReadLine();
        wait += Stopwatch.GetElapsedTime(tw).TotalSeconds;
        if (reply == null) disconnected = true;
        return reply;
    }
    var src = new ServeSource(player, b, AskPolicy, Send, runId)
    {
        TurnCap = turnCap, ActCap = actCap, Search = search.On ? search : null, RoundTrip = RoundTrip, Step = () => step,
        // no fight search inside a rollout
        JobSearch = rollout == null && (!root.TryGetProperty("search", out var se) || se.GetBoolean()),
        JobFightSearch = rollout == null && (root.TryGetProperty("fight_search", out var fse) ? fse.GetBoolean()
            : !root.TryGetProperty("search", out var se2) || se2.GetBoolean()),
        JobBossSearch = rollout == null && root.TryGetProperty("boss_search", out var bse) && bse.GetBoolean(),
        JobBossMinAct = (rollout == null && root.TryGetProperty("boss_min_act", out var bma) && bma.ValueKind == JsonValueKind.Number)
            ? bma.GetInt32() : (int?)null,
        RunSearchKinds = runSearchKinds, BossSaves = bossSaves, FightSaves = fightSaves, Seed = seed, Character = character, Ascension = asc,
        Rollout = rollout != null ? new RunSearch(rollout) : null,
    };
    if (save != null)
    {
        src.Replay(rollout != null ? save.Answers.Concat(rollout.Forced) : save.Answers, save.Answers.Length);
        foreach (var r in save.Rewrites) src.RewriteAt(r[0], r[1]);
        // the save's room re-rolled: a restart's fresh future, or a rollout from a restart's room ("rewrite")
        if (restartSave != null) src.RewriteAt(save.Room, restartWorld, restartSave);
        else if (rollout?.Rewrite is int rw0) src.RewriteAt(save.Room, rw0);
    }
    var driver = new RunDriver(run, src, useAvailablePotions: false);
    string outcome;
    try
    {
        var res = await driver.RunAsync(maxFloors: floorCap);
        src.CloseFight();
        outcome = res.Won ? "run_complete" : player.Creature.IsDead ? "player_dead" : "floor_cap";
    }
    catch (ServeSource.RunCut cut)
    {
        outcome = cut.Message;
    }
    catch (Exception e)
    {
        Console.Error.WriteLine($"simserve: run {runId} ({seed} {character}) failed: {e}");
        outcome = "sim_exception";
    }
    if (disconnected) break;
    runs++;
    var proc = Process.GetCurrentProcess();
    Send(new Dictionary<string, object?>
    {
        ["t"] = "terminal", ["run"] = runId, ["outcome"] = outcome, ["rollout"] = src.Rollout?.Report(player, run),
        ["won"] = outcome == "run_complete",
        ["floors"] = src.Floors, ["act"] = Math.Min(run.CurrentActIndex, actCap - 1), ["acts"] = Math.Min(acts.Count, actCap),
        ["hp"] = player.Creature.CurrentHp, ["max_hp"] = player.Creature.MaxHp,
        ["gold"] = player.Gold, ["deck"] = player.Deck.Cards.Count, ["relics"] = player.Relics.Count,
        ["fights"] = src.Fights, ["fight_wins"] = src.FightWins,
        ["timing"] = new Dictionary<string, object>
        {
            ["wall_s"] = Math.Round(tRun.Elapsed.TotalSeconds, 3), ["wait_s"] = Math.Round(wait, 3),
            ["decisions"] = decisions, ["frames"] = 0,
            ["cpu_s"] = Math.Round((proc.TotalProcessorTime - cpu0).TotalSeconds, 3),
            ["gc_heap_mb"] = GC.GetGCMemoryInfo().HeapSizeBytes >> 20,
            ["gc_committed_mb"] = GC.GetGCMemoryInfo().TotalCommittedBytes >> 20,
            ["rss_mb"] = proc.WorkingSet64 >> 20,
        },
    });
}
Send(new Dictionary<string, object?> { ["t"] = "done", ["runs"] = runs, ["steps"] = steps, ["wall_s"] = total.Elapsed.TotalSeconds });
return 0;
