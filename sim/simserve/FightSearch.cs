using System.Globalization;
using System.Text.Json;
using AlphaSlayer.SimObs;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Rngs;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace AlphaSlayer.SimServe;

/// <summary>Fight search in turn mode, as the probe's RunServe.SearchTurnAsync (probe/src/FightSearch.cs has the
/// flags): the policy's top choices by prior (at most k, stopping at the prior mass), each played to the end of the
/// turn by the policy in several sampled worlds, the leaves valued by the server. Where the probe restores the
/// room-entry save and replays the fight, the sim clones the combat (CombatState.Clone, exact and independent). Each
/// world shuffles the draw pile and replaces the combat RNG streams, the same seeds for every candidate (paired).
/// The live fight never sees a search.</summary>
sealed class FightSearch
{
    /// <summary>A round trip to the server: {"t":...} out, the reply line back (null: gone).</summary>
    public delegate string? RoundTrip(Dictionary<string, object?> msg);

    readonly HashSet<string> _rooms;
    readonly string _mode;
    readonly int _k, _samples, _rollCap, _minAct, _bossMinAct, _turns, _beam, _beamDepth;
    readonly double _mass, _skipPrior;
    readonly int? _monsterK, _monsterSamples;
    readonly int? _boss1K, _boss1Samples, _boss1Turns;
    readonly int? _bossK, _bossSamples, _boss3K, _boss3Samples, _bossTurns, _boss3Turns;
    readonly double? _bossMass;
    public long Searches, Leaves, Rolls, ForcedRolls, RollCapped, Errors;

    static readonly RunRngType[] CombatRngs =
    [
        RunRngType.Shuffle, RunRngType.MonsterAi, RunRngType.CombatTargets, RunRngType.CombatCardGeneration,
        RunRngType.CombatPotionGeneration, RunRngType.CombatCardSelection, RunRngType.CombatEnergyCosts,
        RunRngType.CombatOrbs,
    ];

    public FightSearch(Func<string, string?> arg)
    {
        int Int(string name, int dflt) => int.TryParse(arg(name), out int v) ? v : dflt;
        int? IntOpt(string name) => int.TryParse(arg(name), out int v) ? v : null;
        double? Dbl(string name) => double.TryParse(arg(name), NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? v : null;
        _rooms = new HashSet<string>((arg("probe-search") ?? "").Split(',',
            StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries), StringComparer.OrdinalIgnoreCase);
        _mode = (arg("probe-search-mode") ?? "turn").Trim().ToLowerInvariant();
        if (_mode != "turn" && _mode != "beam")
            throw new NotSupportedException($"SimServe: unsupported --probe-search-mode={_mode} (use turn or beam)");
        _k = Int("probe-search-k", 4);
        _samples = Int("probe-search-samples", 2);
        _mass = Dbl("probe-search-mass") ?? 0.95;
        _rollCap = Int("probe-search-roll-cap", 40);
        _minAct = Int("probe-search-min-act", 0);
        _bossMinAct = Int("probe-search-boss-min-act", 1);
        _monsterK = IntOpt("probe-search-monster-k");
        _monsterSamples = IntOpt("probe-search-monster-samples");
        _boss1K = IntOpt("probe-search-boss1-k");
        _boss1Samples = IntOpt("probe-search-boss1-samples");
        _boss1Turns = IntOpt("probe-search-boss1-turns");
        _bossK = IntOpt("probe-search-boss-k");
        _bossSamples = IntOpt("probe-search-boss-samples");
        _boss3K = IntOpt("probe-search-boss3-k");
        _boss3Samples = IntOpt("probe-search-boss3-samples");
        _bossMass = Dbl("probe-search-boss-mass");
        _turns = Math.Max(1, Int("probe-search-turns", 1));
        _bossTurns = IntOpt("probe-search-boss-turns");
        _boss3Turns = IntOpt("probe-search-boss3-turns");
        _skipPrior = Dbl("probe-search-skip-prior") ?? 0.0;
        _beam = Math.Max(4, Int("probe-search-beam", 12));
        _beamDepth = Math.Max(1, Int("probe-search-depth", 3));
    }

    public bool On => _rooms.Count > 0;

    /// <summary>The probe searches fights entered from the map (a fight an event starts is a nested room: no room-entry
    /// save to restore), in the --probe-search room types, when the job enables fight search or boss search.</summary>
    public bool Wants(RunState run, bool jobSearch, bool jobBossSearch = false, int? jobBossMinAct = null) =>
        _rooms.Count > 0 && run.CurrentRoomCount <= 1
        && run.CurrentRoom is CombatRoom room && _rooms.Contains(room.RoomType.ToString())
        && ((jobSearch && run.CurrentActIndex >= _minAct)
            || (jobBossSearch && room.RoomType == RoomType.Boss && run.CurrentActIndex >= (jobBossMinAct ?? _bossMinAct)));

    /// <summary>Where a search starts: a fight state and the answers that lead from it to the searched decision
    /// (empty at a combat choice; at a card prompt in a fight, the state before the choice that raised the prompt,
    /// then that choice and the picks made since). The probe gets there the same way: a restore and a replay.</summary>
    public sealed record Base(CombatState State, Player Player, IReadOnlyList<int> Forced);

    /// <summary>A searched decision's values: Q = the mean leaf value per legal choice (-1e9 for the ones not
    /// valued); Samples = each valued choice's leaf values by world (null for the rest). The worlds are the same for
    /// every candidate, so Samples[a][w] - Samples[b][w] is a paired difference (the trainer's sample-split gate).</summary>
    public sealed record Result(double[] Q, double[]?[] Samples);

    /// <summary>One searched decision (obs and legal: what the live decision shows), or null (not searched; the
    /// decision goes out without q).</summary>
    public Result? Search(Player livePlayer, object obs, IReadOnlyList<Dictionary<string, object>> legal0, Base from,
        PotionGate gate, ObsBuilder b, RoundTrip ask, int runId, int step, int? jobBossMinAct = null)
    {
        var run = (RunState)livePlayer.RunState;
        int nLegal = legal0.Count;
        if (nLegal < 2) return null;
        var priorReply = ask(new Dictionary<string, object?> { ["t"] = "prior", ["run"] = runId, ["obs"] = obs, ["legal"] = legal0 });
        if (priorReply == null) throw new ServeSource.RunCut("policy_disconnected");
        double[] prior;
        using (var d = JsonDocument.Parse(priorReply))
            prior = d.RootElement.GetProperty("p").EnumerateArray().Select(x => x.GetDouble()).ToArray();
        if (prior.Length < nLegal) return null;
        if (_skipPrior > 0.0)
        {
            double maxP = 0.0;
            for (int i = 0; i < nLegal; i++) if (prior[i] > maxP) maxP = prior[i];
            if (maxP >= _skipPrior) return null;
        }

        // the budget: Monster (-monster-*), Elite (default), Act 1 boss (-boss1-*), Act 2 boss (-boss-*), Act 3+ boss (-boss3-*)
        var room = run.CurrentRoom as CombatRoom;
        bool isMon = room?.RoomType == RoomType.Monster;
        int effBossMin = jobBossMinAct ?? _bossMinAct;
        bool boss = room?.RoomType == RoomType.Boss && run.CurrentActIndex >= effBossMin;
        bool boss1 = boss && run.CurrentActIndex == 0;
        bool boss3 = boss && run.CurrentActIndex >= 2;
        int kMax = boss ? (boss3 ? _boss3K ?? _bossK ?? _k : boss1 ? _boss1K ?? _k : _bossK ?? _k)
                        : (isMon ? _monsterK ?? _k : _k);
        int samples = Math.Max(1, boss ? (boss3 ? _boss3Samples ?? _bossSamples ?? _samples : boss1 ? _boss1Samples ?? _samples : _bossSamples ?? _samples)
                                       : (isMon ? _monsterSamples ?? _samples : _samples));
        int turnHorizon = Math.Max(1, !boss ? _turns : boss3 ? _boss3Turns ?? _bossTurns ?? _turns : boss1 ? _boss1Turns ?? _turns : _bossTurns ?? _turns);
        double massMax = boss ? _bossMass ?? _mass : _mass;
        var cands = new List<int>();
        double mass = 0;
        foreach (int i in Enumerable.Range(0, nLegal).OrderByDescending(i => prior[i]))
        {
            if (cands.Count >= Math.Max(2, kMax) || (cands.Count >= 2 && mass >= massMax)) break;
            cands.Add(i);
            mass += prior[i];
        }

        bool leafBoss = room?.RoomType == RoomType.Boss;
        var l = new LegalActions(b);
        if (_mode == "beam" && from.Forced.Count == 0)
            return SearchBeam(run, from, gate, b, l, ask, runId, step, nLegal, cands, prior, samples, leafBoss, turnHorizon);
        var leaves = new List<object>();
        foreach (int c in cands)
            for (int smp = 0; smp < samples; smp++)
            {
                int world = unchecked(runId * 1_000_003 + step * 131 + smp * 7919);   // the same for every candidate
                leaves.Add(Rollout(run, from, gate, b, l, ask, runId, c, nLegal, world, leafBoss, turnHorizon));
            }
        Searches++;
        Leaves += leaves.Count;
        var vReply = ask(new Dictionary<string, object?> { ["t"] = "eval", ["run"] = runId, ["leaves"] = leaves });
        if (vReply == null) throw new ServeSource.RunCut("policy_disconnected");
        double[] v;
        using (var d = JsonDocument.Parse(vReply))
            v = d.RootElement.GetProperty("v").EnumerateArray().Select(x => x.GetDouble()).ToArray();
        if (v.Length != leaves.Count) return null;
        var q = Enumerable.Repeat(-1e9, nLegal).ToArray();
        var qs = new double[]?[nLegal];
        for (int ci = 0; ci < cands.Count; ci++)
        {
            qs[cands[ci]] = v.Skip(ci * samples).Take(samples).ToArray();
            q[cands[ci]] = Enumerable.Range(0, samples).Average(s => v[ci * samples + s]);
        }
        return new Result(q, qs);
    }

    sealed class BeamNode
    {
        public int CandIx, Smp, TurnsEnded, Steps;
        public double LogP;
        public CombatState State = null!;
        public Player Player = null!;
    }

    static ulong BeamStateKey(CombatState st, Player p)
    {
        ulong h = 14695981039346656037UL;
        void Mix(long v) { h ^= (ulong)v; h *= 1099511628211UL; }
        Mix(p.Creature.CurrentHp);
        Mix(p.Creature.Block);
        var pcs = p.PlayerCombatState;
        if (pcs != null)
        {
            Mix(pcs.Energy);
            Mix(pcs.Stars);
            Mix(pcs.DrawPile.Cards.Count);
            Mix(pcs.DiscardPile.Cards.Count);
            // Order-independent hand signature (sum + xor of card entry hashes)
            ulong hSum = 0, hXor = 0;
            foreach (var c in pcs.Hand.Cards)
            {
                ulong ch = (ulong)(uint)(c.Id.Entry.GetHashCode() * 397 ^ c.EnergyCost ^ (c.CurrentUpgradeLevel * 17));
                hSum += ch;
                hXor ^= ch;
            }
            Mix((long)hSum);
            Mix((long)hXor);
            if (pcs.OrbQueue != null)
            {
                Mix(pcs.OrbQueue.Orbs.Count);
                foreach (var o in pcs.OrbQueue.Orbs) Mix(o.Id.Entry.GetHashCode());
            }
        }
        foreach (var a in st.Allies)
        {
            if (a == p.Creature) continue;
            Mix(a.CurrentHp);
            Mix(a.MaxHp);
            Mix(a.Block);
            Mix(a.IsAlive ? 1 : 0);
            int aps = 0;
            foreach (var pw in a.Powers) aps = unchecked(aps * 31 + pw.Id.Entry.GetHashCode() + pw.Amount);
            Mix(aps);
        }
        foreach (var e in st.Enemies)
        {
            Mix(e.CurrentHp);
            Mix(e.Block);
            Mix(e.IsAlive ? 1 : 0);
            int ps = 0;
            foreach (var pw in e.Powers) ps = unchecked(ps * 31 + pw.Id.Entry.GetHashCode() + pw.Amount);
            Mix(ps);
        }
        int pps = 0;
        foreach (var pw in p.Creature.Powers) pps = unchecked(pps * 31 + pw.Id.Entry.GetHashCode() + pw.Amount);
        Mix(pps);
        Mix(p.PotionSlots.Count(pt => pt != null));
        return h;
    }

    static Dictionary<string, object> MakeLeaf(RunState run, CombatState st, Player player, ObsBuilder b, bool leafBoss,
        string? end, object? obs, IReadOnlyList<Dictionary<string, object>>? legal)
    {
        var leaf = new Dictionary<string, object>
        {
            ["act"] = run.CurrentActIndex, ["boss"] = leafBoss, ["floors"] = run.TotalFloor,
            ["hp"] = player.Creature.CurrentHp, ["max_hp"] = player.Creature.MaxHp,
            ["potions"] = player.PotionSlots.Where(p => p != null)
                .Select(p => (object)GameData.Get(b.Data.Potions, p!.Id.Entry)).ToArray(),
        };
        if (obs != null) { leaf["obs"] = obs; leaf["legal"] = legal ?? []; }
        if (end != null) leaf["end"] = end;
        if (end == "player_dead")
        {
            long eHp = 0, eMax = 0;
            foreach (var e in st.Enemies) { eHp += Math.Max(0, e.CurrentHp); eMax += Math.Max(0, e.MaxHp); }
            if (eMax > 0) leaf["boss_dmg"] = Math.Clamp(1.0 - (double)eHp / eMax, 0.0, 1.0);
        }
        return leaf;
    }

    void AttachBeamSelector(CombatState clone, Player player, RunState run, PotionGate gate, ObsBuilder b,
        LegalActions l, RoundTrip ask, int runId)
    {
        clone.CardSelectionSource = new RolloutSelector(req =>
        {
            var remaining = req.Candidates.ToList();
            var picked = new List<CardModel>();
            while (picked.Count < req.MaxCount && remaining.Count > 0)
            {
                var legal = l.CombatSelect(remaining, picked.Count, req.MinCount, req.MaxCount);
                int idx;
                if (legal.Count <= 1) { ForcedRolls++; idx = 0; }
                else
                {
                    var obs = b.CombatObs(player, clone, PotionState.Describe(b.Data, player, inCombat: true, gate), run);
                    var reply = ask(new Dictionary<string, object?> { ["t"] = "roll", ["run"] = runId, ["obs"] = obs, ["legal"] = legal });
                    if (reply == null) throw new ServeSource.RunCut("policy_disconnected");
                    Rolls++;
                    using var d = JsonDocument.Parse(reply);
                    idx = Math.Clamp(d.RootElement.TryGetProperty("a", out var a) ? a.GetInt32() : 0, 0, legal.Count - 1);
                }
                var act = legal[idx];
                if ((string)act["kind"] == "select_done") break;
                int ix = (int)act["hand"];
                picked.Add(remaining[ix]);
                remaining.RemoveAt(ix);
            }
            return picked;
        });
    }

    /// <summary>Stage U: Batched In-Turn Transposition Beam Search with Max-Backup.
    /// Explores multi-card combos within the turn across all candidates and paired worlds in parallel
    /// via batched prior_batch calls (~5 round trips total instead of ~60-120 sequential roll calls),
    /// deduplicating equivalent states per (candidate, world), and backing up max leaf value per (candidate, world).</summary>
    Result? SearchBeam(RunState run, Base from, PotionGate gate, ObsBuilder b, LegalActions l,
        RoundTrip ask, int runId, int step, int nLegal, List<int> cands, double[] rootPrior,
        int samples, bool leafBoss, int turnHorizon)
    {
        int effRollCap = Math.Max(_rollCap, 20 * turnHorizon);
        int perCandCap = Math.Max(1, _beam / Math.Max(1, cands.Count));
        var leaves = new List<object>();
        var leafOwner = new List<(int ci, int smp)>();
        var active = new List<BeamNode>();

        void FinishNode(BeamNode nd, string? end, object? obs, IReadOnlyList<Dictionary<string, object>>? legal)
        {
            leaves.Add(MakeLeaf(run, nd.State, nd.Player, b, leafBoss, end, obs, legal));
            leafOwner.Add((nd.CandIx, nd.Smp));
        }

        bool StepAndCheck(BeamNode nd, LegalActions.CombatAction act)
        {
            bool endedTurn = act.Kind == "end_turn";
            try
            {
                Apply(nd.State, nd.Player, act);
                nd.State.Engine!.CheckWinCondition();
                if (!nd.State.Engine.IsInProgress)
                {
                    string end = nd.State.Engine.Won ? "enemies_cleared" : "player_dead";
                    if (nd.State.Engine.Won)
                    {
                        using (nd.State.BeginPhaseRngScope("combat_end"))
                            Sts2Sim.Core.Hooks.Hook.AfterCombatEnd(nd.State).GetAwaiter().GetResult();
                        Sts2Sim.Core.Hooks.Hook.AfterCombatVictory(nd.State).GetAwaiter().GetResult();
                    }
                    FinishNode(nd, end, null, null);
                    return false;
                }
            }
            catch (ServeSource.RunCut) { throw; }
            catch (Exception e)
            {
                Errors++;
                FinishNode(nd, "error:" + e.GetType().Name, null, null);
                return false;
            }
            nd.Steps++;
            if (endedTurn && ++nd.TurnsEnded >= turnHorizon)
            {
                var lg = l.Combat(nd.Player, nd.State, gate).Select(x => x.Dict).ToList();
                var obs = b.CombatObs(nd.Player, nd.State, PotionState.Describe(b.Data, nd.Player, inCombat: true, gate), run);
                FinishNode(nd, null, obs, lg);
                return false;
            }
            if (nd.Steps >= effRollCap)
            {
                RollCapped++;
                var lg = l.Combat(nd.Player, nd.State, gate).Select(x => x.Dict).ToList();
                var obs = b.CombatObs(nd.Player, nd.State, PotionState.Describe(b.Data, nd.Player, inCombat: true, gate), run);
                FinishNode(nd, null, obs, lg);
                return false;
            }
            return true;
        }

        // Ply 0: apply each root candidate in each paired world (no extra GPU call needed)
        for (int ci = 0; ci < cands.Count; ci++)
        {
            int cand = cands[ci];
            double lp0 = Math.Log(Math.Max(1e-9, rootPrior[cand]));
            for (int smp = 0; smp < samples; smp++)
            {
                int world = unchecked(runId * 1_000_003 + step * 131 + smp * 7919);
                CombatState clone = from.State.Clone(out CombatCloneMap map);
                Player player = map.Player(from.Player);
                ShuffleDrawPile(player, world);
                MockCombatRngs(clone.RunState, world);
                AttachBeamSelector(clone, player, run, gate, b, l, ask, runId);
                var lg0 = l.Combat(player, clone, gate);
                if (lg0.Count != nLegal) throw new InvalidOperationException("clone legal list differs");
                var nd = new BeamNode { CandIx = ci, Smp = smp, LogP = lp0, State = clone, Player = player };
                if (StepAndCheck(nd, lg0[cand])) active.Add(nd);
            }
        }

        // Plies 1..effRollCap: batched expansion + per-(cand, world) transposition dedup + beam pruning
        int ply = 1;
        while (active.Count > 0)
        {
            // Fast-forward forced single-action nodes without GPU calls
            var needPrior = new List<(BeamNode nd, List<LegalActions.CombatAction> lg)>();
            foreach (var nd in active)
            {
                bool alive = true;
                List<LegalActions.CombatAction> lg = [];
                while (alive)
                {
                    lg = l.Combat(nd.Player, nd.State, gate);
                    if (lg.Count == 0)
                    {
                        var obs = b.CombatObs(nd.Player, nd.State, PotionState.Describe(b.Data, nd.Player, inCombat: true, gate), run);
                        FinishNode(nd, null, obs, []);
                        alive = false;
                        break;
                    }
                    if (lg.Count == 1)
                    {
                        ForcedRolls++;
                        alive = StepAndCheck(nd, lg[0]);
                        continue;
                    }
                    break;
                }
                if (alive) needPrior.Add((nd, lg));
            }
            if (needPrior.Count == 0) break;

            // Transposition dedup + beam cap per (cand, world)
            var deduped = new List<(BeamNode nd, List<LegalActions.CombatAction> lg)>();
            foreach (var grp in needPrior.GroupBy(x => (x.nd.CandIx, x.nd.Smp)))
            {
                var bestByKey = new Dictionary<ulong, (BeamNode nd, List<LegalActions.CombatAction> lg)>();
                foreach (var item in grp)
                {
                    ulong key = BeamStateKey(item.nd.State, item.nd.Player);
                    if (!bestByKey.TryGetValue(key, out var cur) || item.nd.LogP > cur.nd.LogP)
                        bestByKey[key] = item;
                }
                int cap = ply < _beamDepth ? perCandCap : Math.Min(perCandCap, 2);
                foreach (var item in bestByKey.Values.OrderByDescending(x => x.nd.LogP).Take(cap))
                    deduped.Add(item);
            }
            if (deduped.Count == 0) break;

            // ONE batched prior_batch call for the entire beam!
            var items = new List<object>(deduped.Count);
            foreach (var (nd, lg) in deduped)
            {
                var obs = b.CombatObs(nd.Player, nd.State, PotionState.Describe(b.Data, nd.Player, inCombat: true, gate), run);
                items.Add(new Dictionary<string, object?> { ["obs"] = obs, ["legal"] = lg.Select(x => x.Dict).ToList() });
            }
            var pReply = ask(new Dictionary<string, object?> { ["t"] = "prior_batch", ["run"] = runId, ["items"] = items });
            if (pReply == null) throw new ServeSource.RunCut("policy_disconnected");
            Rolls += deduped.Count;
            double[][] ps;
            using (var doc = JsonDocument.Parse(pReply))
                ps = doc.RootElement.GetProperty("ps").EnumerateArray()
                    .Select(arr => arr.EnumerateArray().Select(x => x.GetDouble()).ToArray()).ToArray();
            if (ps.Length != deduped.Count) return null;

            var nextActive = new List<BeamNode>();
            for (int i = 0; i < deduped.Count; i++)
            {
                var (nd, lg) = deduped[i];
                var pr = ps[i];
                int nL = Math.Min(lg.Count, pr.Length);
                if (nL <= 0) continue;
                // Multi-card branching within turn 1 up to _beamDepth; greedy completion afterward
                int branch = (nd.TurnsEnded == 0 && ply < _beamDepth) ? (ply == 1 ? 3 : 2) : 1;
                var topA = Enumerable.Range(0, nL).OrderByDescending(a => pr[a]).Take(Math.Min(branch, nL)).ToList();
                // Clone for secondary branches first, then reuse nd.State for primary branch (0)
                for (int bi = topA.Count - 1; bi >= 0; bi--)
                {
                    int a = topA[bi];
                    if (bi > 0 && pr[a] < 0.03) continue;   // skip negligible <3% tail branches
                    BeamNode child;
                    if (bi == 0)
                    {
                        child = nd;
                        child.LogP += Math.Log(Math.Max(1e-9, pr[a]));
                    }
                    else
                    {
                        CombatState c2 = nd.State.Clone(out CombatCloneMap m2);
                        Player p2 = m2.Player(nd.Player);
                        AttachBeamSelector(c2, p2, run, gate, b, l, ask, runId);
                        var lg2 = l.Combat(p2, c2, gate);
                        if (a >= lg2.Count) continue;
                        child = new BeamNode
                        {
                            CandIx = nd.CandIx, Smp = nd.Smp, TurnsEnded = nd.TurnsEnded, Steps = nd.Steps,
                            LogP = nd.LogP + Math.Log(Math.Max(1e-9, pr[a])), State = c2, Player = p2,
                        };
                        if (StepAndCheck(child, lg2[a])) nextActive.Add(child);
                        continue;
                    }
                    if (StepAndCheck(child, lg[a])) nextActive.Add(child);
                }
            }
            active = nextActive;
            ply++;
        }

        if (leaves.Count == 0) return null;
        Searches++;
        Leaves += leaves.Count;
        var vReply = ask(new Dictionary<string, object?> { ["t"] = "eval", ["run"] = runId, ["leaves"] = leaves });
        if (vReply == null) throw new ServeSource.RunCut("policy_disconnected");
        double[] v;
        using (var d = JsonDocument.Parse(vReply))
            v = d.RootElement.GetProperty("v").EnumerateArray().Select(x => x.GetDouble()).ToArray();
        if (v.Length != leaves.Count) return null;

        // Max-backup over all beam continuations per (candidate, world), then average across worlds
        var best = new double[cands.Count, samples];
        var hasVal = new bool[cands.Count, samples];
        for (int i = 0; i < leaves.Count; i++)
        {
            var (ci, smp) = leafOwner[i];
            if (!hasVal[ci, smp] || v[i] > best[ci, smp]) { best[ci, smp] = v[i]; hasVal[ci, smp] = true; }
        }
        var q = Enumerable.Repeat(-1e9, nLegal).ToArray();
        var qs = new double[]?[nLegal];
        for (int ci = 0; ci < cands.Count; ci++)
        {
            var arr = new List<double>(samples);
            for (int smp = 0; smp < samples; smp++)
                if (hasVal[ci, smp]) arr.Add(best[ci, smp]);
            if (arr.Count > 0)
            {
                qs[cands[ci]] = arr.ToArray();
                q[cands[ci]] = arr.Average();
            }
        }
        return new Result(q, qs);
    }

    sealed class LeafReached : Exception;

    /// <summary>One candidate in one world: a clone of the base replays the forced answers with the real draw order
    /// and RNGs; at the searched decision the world starts (draw pile shuffled, combat RNGs mocked) and the candidate
    /// is played; then the policy plays on to the end of the turn (or --probe-search-roll-cap choices). The leaf is
    /// the next decision (its observation and legal list), or how the fight ended.</summary>
    Dictionary<string, object> Rollout(RunState run, Base from, PotionGate gate, ObsBuilder b, LegalActions l,
        RoundTrip ask, int runId, int cand, int nLegal, int world, bool leafBoss, int turnHorizon = 1)
    {
        CombatState clone = from.State.Clone(out CombatCloneMap map);
        Player player = map.Player(from.Player);
        var leaf = new Dictionary<string, object> { ["act"] = run.CurrentActIndex, ["boss"] = leafBoss, ["floors"] = run.TotalFloor };
        int forced = 0;                // forced answers given
        bool started = false;          // the world has started (the candidate is played)
        bool atLeaf = false;           // the next decision is the leaf
        int steps = 0;                 // rollout decisions after the candidate (the probe counts card prompts too)
        int turnsEnded = 0;            // player turns completed after the candidate (Stage F multi-turn Boss lookahead)
        int effRollCap = Math.Max(_rollCap, 20 * turnHorizon);
        object Obs() => b.CombatObs(player, clone, PotionState.Describe(b.Data, player, inCombat: true, gate), run);
        // the answer at a decision with this legal list (the observation only when the policy is asked)
        int Answer(IReadOnlyList<Dictionary<string, object>> legal)
        {
            if (forced < from.Forced.Count) return Math.Clamp(from.Forced[forced++], 0, Math.Max(0, legal.Count - 1));
            if (!started)
            {
                started = true;
                if (legal.Count != nLegal) throw new InvalidOperationException("clone legal list differs");
                ShuffleDrawPile(player, world);
                MockCombatRngs(clone.RunState, world);
                return cand;
            }
            if (!atLeaf && steps++ >= effRollCap) { RollCapped++; atLeaf = true; }
            object obs = Obs();
            if (atLeaf || legal.Count == 0)
            {
                leaf["obs"] = obs;
                leaf["legal"] = legal;
                throw new LeafReached();
            }
            if (legal.Count == 1) { ForcedRolls++; return 0; }
            var reply = ask(new Dictionary<string, object?> { ["t"] = "roll", ["run"] = runId, ["obs"] = obs, ["legal"] = legal });
            if (reply == null) throw new ServeSource.RunCut("policy_disconnected");
            Rolls++;
            using var d = JsonDocument.Parse(reply);
            return Math.Clamp(d.RootElement.TryGetProperty("a", out var a) ? a.GetInt32() : 0, 0, legal.Count - 1);
        }
        clone.CardSelectionSource = new RolloutSelector(req =>
        {
            var remaining = req.Candidates.ToList();
            var picked = new List<CardModel>();
            while (picked.Count < req.MaxCount && remaining.Count > 0)
            {
                var legal = l.CombatSelect(remaining, picked.Count, req.MinCount, req.MaxCount);
                var a = legal[Answer(legal)];
                if ((string)a["kind"] == "select_done") break;
                int ix = (int)a["hand"];
                picked.Add(remaining[ix]);
                remaining.RemoveAt(ix);
            }
            return picked;
        });

        string? end = null;
        try
        {
            while (true)
            {
                clone.Engine!.CheckWinCondition();
                if (!clone.Engine.IsInProgress)
                {
                    end = clone.Engine.Won ? "enemies_cleared" : "player_dead";
                    // the game has run the victory hooks when the probe sees the fight end (Burning Blood's heal)
                    if (clone.Engine.Won)
                    {
                        using (clone.BeginPhaseRngScope("combat_end"))
                            Sts2Sim.Core.Hooks.Hook.AfterCombatEnd(clone).GetAwaiter().GetResult();
                        Sts2Sim.Core.Hooks.Hook.AfterCombatVictory(clone).GetAwaiter().GetResult();
                    }
                    break;
                }
                var lg = l.Combat(player, clone, gate);
                var act = lg[Answer(lg.Select(x => x.Dict).ToList())];
                // ending turnHorizon player turns after the world started: next choice is the leaf
                if (started && act.Kind == "end_turn" && ++turnsEnded >= turnHorizon) atLeaf = true;
                Apply(clone, player, act);
            }
        }
        catch (LeafReached) { }
        catch (ServeSource.RunCut) { throw; }
        catch (Exception e) { Errors++; end = "error:" + e.GetType().Name; }
        leaf["hp"] = player.Creature.CurrentHp;
        leaf["max_hp"] = player.Creature.MaxHp;
        if (end == "player_dead")
        {
            long eHp = 0, eMax = 0;
            foreach (var e in clone.Enemies) { eHp += Math.Max(0, e.CurrentHp); eMax += Math.Max(0, e.MaxHp); }
            if (eMax > 0) leaf["boss_dmg"] = Math.Clamp(1.0 - (double)eHp / eMax, 0.0, 1.0);
        }
        // held potions (vocab ids): the search prices potions kept, also on won leaves
        leaf["potions"] = player.PotionSlots.Where(p => p != null)
            .Select(p => (object)GameData.Get(b.Data.Potions, p!.Id.Entry)).ToArray();
        if (end != null) leaf["end"] = end;
        return leaf;
    }

    /// <summary>The probe's FightSearch.MockCombatRngs: a sample of the combat's randomness.</summary>
    public static void MockCombatRngs(IRunState rs, int world)
    {
        for (int i = 0; i < CombatRngs.Length; i++)
            rs.Rng.MockRng(CombatRngs[i], unchecked((ulong)(uint)world * 0x9E3779B97F4A7C15UL + (ulong)i * 0xBF58476D1CE4E5B9UL));
    }

    /// <summary>Plays one combat choice on the clone.</summary>
    static void Apply(CombatState state, Player player, LegalActions.CombatAction a)
    {
        var engine = state.Engine!;
        switch (a.Kind)
        {
            case "end_turn":
                engine.EndPlayerTurnAsync().GetAwaiter().GetResult();
                return;
            case "play":
                engine.PlayCardAsync(player, a.Card!, a.Target).GetAwaiter().GetResult();
                return;
            default:
                Creature? target = a.Target;
                if (target == null && a.Potion!.TargetType is TargetType.Self or TargetType.AnyPlayer or TargetType.AnyAlly)
                    target = player.Creature;
                PotionCmd.Use(a.Potion!, player, target).GetAwaiter().GetResult();
                return;
        }
    }

    /// <summary>The probe's FightSearch.ShuffleDrawPile: draws inside the search are a sample.</summary>
    public static void ShuffleDrawPile(Player player, int seed)
    {
        var pile = player.PlayerCombatState!.DrawPile;
        var cards = pile.Cards.ToList();
        if (cards.Count < 2) return;
        var rng = new System.Random(seed);
        for (int i = cards.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (cards[i], cards[j]) = (cards[j], cards[i]);
        }
        foreach (var c in pile.Cards.ToList()) pile.RemoveInternal(c);
        foreach (var c in cards) pile.AddInternal(c);
    }

    sealed class RolloutSelector(Func<CardSelectionRequest, List<CardModel>> choose) : ICardSelectionDecisionSource
    {
        public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
        {
            if (request.IsBundleSelection) return Task.FromResult<IReadOnlyList<CardModel>>(new[] { request.Candidates[0] });
            return Task.FromResult<IReadOnlyList<CardModel>>(choose(request));
        }
    }
}
