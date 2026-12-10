using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Rngs;
using Sts2Sim.Core.Runs;

namespace AlphaSlayer.SimServe;

/// <summary>Run-level search, the probe's RunSearch (probe/src/RunSearch.cs) over the sim. LIVE side: a decision of a
/// --probe-run-search kind carries "ctx" = {save, log}: the save leads back to the current room's entry, the log is
/// every answer since. ROLLOUT side: a job {"rollout": {restore, forced, world, ...}} replays the save and the forced
/// answers silently; the moment the last forced answer is given, the hidden future is re-rolled from the world seed
/// (StartWorld), and the policy plays on to the next act boss, played BossPlays times (or --floors map steps).
///
/// The probe's save is the game's room-entry save; the sim is deterministic, so a sim save is the run's seed and
/// every answer from the run's start to the room entry (Save), replayed silently.</summary>
sealed class RunSearch(RunSearch.Spec job)
{
    /// <summary>A rollout job (RunServe.NextRun's "rollout").</summary>
    public sealed class Spec
    {
        public string Restore = "";
        public int[] Forced = [];
        public int World;
        public int? Rewrite;
        public int BossPlays = 4;
        public bool Verify;
        public string? ExpectKind;
        public int ExpectN = -1;
        public bool Teleport;
        public int Acts = 1;
        public bool Reseed;
        public bool RecordPath;
        public int Floors;
        public string? Plant;

        public static Spec Parse(JsonElement ro) => new()
        {
            Restore = ro.GetProperty("restore").GetString()!,
            Forced = ro.GetProperty("forced").EnumerateArray().Select(x => x.GetInt32()).ToArray(),
            World = ro.GetProperty("world").GetInt32(),
            BossPlays = ro.TryGetProperty("boss_plays", out var bp) ? bp.GetInt32() : 4,
            Verify = ro.TryGetProperty("verify", out var vf) && vf.GetBoolean(),
            ExpectKind = ro.TryGetProperty("expect_kind", out var ek) ? ek.GetString() : null,
            Teleport = ro.TryGetProperty("teleport", out var tp) && tp.GetBoolean(),
            ExpectN = ro.TryGetProperty("expect_n", out var en) ? en.GetInt32() : -1,
            Acts = ro.TryGetProperty("acts", out var ac) ? ac.GetInt32() : 1,
            Reseed = ro.TryGetProperty("reseed", out var rsd) && rsd.GetBoolean(),
            RecordPath = ro.TryGetProperty("record_path", out var rp) && rp.GetBoolean(),
            Floors = ro.TryGetProperty("floors", out var fl) ? fl.GetInt32() : 0,
            Plant = ro.TryGetProperty("plant", out var pl) && pl.ValueKind == JsonValueKind.String ? pl.GetString() : null,
            Rewrite = ro.TryGetProperty("rewrite", out var rw) && rw.ValueKind == JsonValueKind.Number ? rw.GetInt32() : null,
        };
    }

    /// <summary>A sim save: the run's seed, character and ascension, every answer up to the entry of room Room (rooms
    /// counted from the run's start), and the future re-rolls (restarts) made before it, each at its room's entry.</summary>
    public sealed record Save(string Seed, string Character, int Ascension, int[] Answers, int Room, int[][] Rewrites)
    {
        static readonly JsonSerializerOptions Opts = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
        public string Encode() => JsonSerializer.Serialize(this, Opts);
        public static Save Decode(string s) => JsonSerializer.Deserialize<Save>(s, Opts)
            ?? throw new InvalidDataException("not a sim save");
    }

    public readonly Spec Job = job;
    public bool WorldStarted, Done, ReplayError;
    public int BossWon, BossPlayed, BossesPassed, HpAtBoss, DeckAtBoss, Steps;
    public readonly List<int> BossHp = [];
    public readonly List<string> BossOutcomes = [];
    public readonly List<int> BossTurns = [];
    public readonly List<double> BossDmg = [];
    public string Boss = "";
    public readonly List<object?> LeafObs = [];
    public readonly List<Dictionary<string, object>> Path = [];
    public bool FloorsDone;
    public object? EntryObs, DeathObs;
    public double DeathDmg = -1;
    public string Planted = "";

    /// <summary>Spec.Plant (12-02, the planted-improvement benchmark): a small change of KNOWN sign applied to the run the
    /// moment the world starts (the valued option's answer), e.g. "max_hp:3", "gold:15", "hp:5", "upgrade:1",
    /// "remove_strike:1" (comma-separated). A rollout pair with and without it, same worlds, measures whether a leaf
    /// sees a small real improvement. Planted reports what was actually applied (delivery check).</summary>
    public void ApplyPlant(Player p)
    {
        if (string.IsNullOrEmpty(Job.Plant)) return;
        var done = new List<string>();
        foreach (var part in Job.Plant.Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = part.Split(':');
            int n = kv.Length > 1 ? int.Parse(kv[1]) : 1;
            var c = p.Creature;
            switch (kv[0])
            {
                case "max_hp":
                    c.SetMaxHpInternal(c.MaxHp + n);
                    c.SetCurrentHpInternal(c.CurrentHp + n);
                    done.Add($"max_hp:{n}");
                    break;
                case "hp":
                    int heal = Math.Min(n, c.MaxHp - c.CurrentHp);
                    c.SetCurrentHpInternal(c.CurrentHp + heal);
                    done.Add($"hp:{heal}");
                    break;
                case "gold":
                    p.Gold += n;
                    done.Add($"gold:{n}");
                    break;
                case "upgrade":
                    for (int i = 0; i < n; i++)
                    {
                        // deterministic (the same card in every world): the first upgradable non-basic card, else any
                        var card = p.Deck.Cards.FirstOrDefault(x => x.IsUpgradable && x.Rarity != CardRarity.Basic)
                                   ?? p.Deck.Cards.FirstOrDefault(x => x.IsUpgradable);
                        if (card == null) break;
                        CardCmd.Upgrade(card);
                        done.Add("upgrade");
                    }
                    break;
                case "remove_strike":
                    for (int i = 0; i < n; i++)
                    {
                        var card = p.Deck.Cards.FirstOrDefault(x => x.Rarity == CardRarity.Basic
                                                                    && x.Tags.Contains(CardTag.Strike) && x.IsRemovable);
                        if (card == null) break;
                        CardPileCmd.Remove(card);
                        done.Add("remove_strike");
                    }
                    break;
                default:
                    throw new InvalidDataException($"unknown plant {kv[0]}");
            }
        }
        Planted = string.Join(",", done);
    }

    static ulong Mix(int world, int salt) =>
        unchecked((ulong)(uint)world * 0x9E3779B97F4A7C15UL + (ulong)(uint)salt * 0xBF58476D1CE4E5B9UL + 0x632BE59BD9B4E019UL);

    /// <summary>Re-rolls everything the player cannot know, from the world seed.</summary>
    public void StartWorld(RunState rs, IReadOnlyDictionary<int, (int Events, int Normal, int Elite)> visits)
    {
        WorldStarted = true;
        RewriteFuture(rs, Job.World, visits);
    }

    /// <summary>StartWorld's re-roll for any world seed (also a restart's fresh future): every run and player RNG,
    /// and the entries not yet reached in every act's encounter and event queues. Past acts' visited counts are the
    /// ones they ended with (the game keeps a RoomSet per act; the sim keeps the current act's, so SimServe notes
    /// them at each room entry).</summary>
    public static void RewriteFuture(RunState rs, int w, IReadOnlyDictionary<int, (int Events, int Normal, int Elite)> visits)
    {
        SeedRngs(rs, w, 0);
        var shuffle = new System.Random(unchecked((int)Mix(w, 300)));
        for (int a = 0; a < rs.GeneratedActCount; a++)
        {
            var (events, normal, elite) = rs.ActQueues(a);
            (int Events, int Normal, int Elite) v = a == rs.CurrentActIndex ? rs.CurrentActVisits
                : visits.TryGetValue(a, out var past) ? past : (0, 0, 0);
            ShuffleTail(normal, v.Normal, shuffle);
            ShuffleTail(elite, v.Elite, shuffle);
            ShuffleTail(events, v.Events, shuffle);
        }
    }

    /// <summary>Every run and player RNG from (world, salt); salt 0 is the world start.</summary>
    static void SeedRngs(RunState rs, int w, int salt)
    {
        int i = 0;
        foreach (var t in Enum.GetValues<RunRngType>())
            rs.Rng.MockRng(t, Mix(w, 100 + i++ + salt));
        foreach (Player p in rs.Players)
            foreach (var t in Enum.GetValues<PlayerRngType>())
                p.PlayerRng.MockRng(t, Mix(w, 200 + (int)t + salt));
    }

    /// <summary>Spec.Reseed: the RNGs for the room about to be entered on this floor.</summary>
    public void ReseedRoom(RunState rs, int floor)
    {
        if (!WorldStarted || !Job.Reseed) return;
        SeedRngs(rs, Job.World, 10007 * (floor + 1));
    }

    /// <summary>Shuffles the entries not yet reached (the queues are read at visited % count).</summary>
    static void ShuffleTail<T>(List<T> list, int visited, System.Random rng)
    {
        if (list.Count < 2) return;
        int start = visited < list.Count ? visited : 0;
        for (int k = list.Count - 1; k > start; k--)
        {
            int j = start + rng.Next(k - start + 1);
            (list[k], list[j]) = (list[j], list[k]);
        }
    }

    static bool IsFinalAct(RunState rs) => rs.CurrentActIndex >= rs.Acts.Count - 1;

    /// <summary>The rollout's horizon: an act boss after the world started, played Job.BossPlays times.</summary>
    public bool IsHorizon(RunState rs) => WorldStarted && (BossesPassed + 1 >= Math.Max(1, Job.Acts) || IsFinalAct(rs));

    /// <summary>The fraction of the enemies' total hp removed (1 = all dead).</summary>
    public static double DamageFraction(CombatState? st)
    {
        if (st == null) return 0;
        double cur = 0, max = 0;
        foreach (var e in st.Enemies)
        {
            cur += Math.Max(0, (double)e.CurrentHp);
            max += Math.Max(1, (double)e.MaxHp);
        }
        return max > 0 ? 1 - cur / max : 0;
    }

    public Dictionary<string, object?> Report(Player player, RunState rs) => new()
    {
        ["reached_boss"] = BossPlayed > 0, ["boss"] = Boss, ["boss_plays"] = BossPlayed,
        ["boss_won"] = BossWon, ["boss_hp"] = BossHp.ToArray(),
        ["boss_outcomes"] = BossOutcomes.ToArray(), ["boss_turns"] = BossTurns.ToArray(),
        ["boss_dmg"] = BossDmg.Select(x => Math.Round(x, 4)).ToArray(),
        ["hp_at_boss"] = HpAtBoss, ["deck"] = DeckAtBoss, ["max_hp"] = player.Creature.MaxHp,
        ["act"] = rs.CurrentActIndex, ["replay_error"] = ReplayError, ["world_started"] = WorldStarted,
        ["bosses_passed"] = BossesPassed, ["acts_horizon"] = Job.Acts,
        ["final_act"] = IsFinalAct(rs), ["reseeded"] = Job.Reseed,
        ["path"] = Path.ToArray(), ["steps"] = Steps, ["floors_done"] = FloorsDone, ["leaf_obs"] = LeafObs.ToArray(),
        ["entry_obs"] = EntryObs, ["death_obs"] = DeathObs, ["death_dmg"] = Math.Round(DeathDmg, 4),
        ["planted"] = Planted,
    };
}
