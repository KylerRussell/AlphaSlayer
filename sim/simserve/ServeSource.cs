using AlphaSlayer.SimObs;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Merchant;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

namespace AlphaSlayer.SimServe;

/// <summary>The run's decisions put to the policy the way the probe's runserve puts them (probe/src/RunServe.cs):
/// the same decision kinds, at the same points, with the same observations and legal lists (sim/simobs). Where the
/// sim and the game decide at different points (Smith's card, a shop removal's card, potion gate, out-of-combat
/// potions, the act-start travel to the Ancient), this follows the probe; sim/replay checks the same mapping
/// against recorded runs.</summary>
sealed class ServeSource : IRunDecisionSource, IAutomaticCardSelectionObserver, IRunTeleportSource, ICombatStartObserver
{
    /// <summary>A decision put to the policy; extra fields (q, ctx, verify) go with it when given.</summary>
    public delegate int Ask(string kind, object obs, IReadOnlyList<Dictionary<string, object>> legal,
        Dictionary<string, object?>? extra);

    readonly Player _player;
    readonly RunState _run;
    readonly ObsBuilder _b;
    readonly LegalActions _l;
    readonly EventOptions _e;
    readonly Ask _ask;
    readonly Action<Dictionary<string, object?>> _send;
    readonly int _runId;
    readonly PotionGate _gate = new();
    readonly CardPrompt _prompt = new();
    readonly HashSet<object> _rewardDone = new(ReferenceEqualityComparer.Instance);
    readonly HashSet<object> _rerolled = new(ReferenceEqualityComparer.Instance);
    public int TurnCap = 50;

    /// <summary>Fight search (--probe-search), its round trips to the server, the next decision's step number, and
    /// whether the job allows it ("search": false does not).</summary>
    public FightSearch? Search;
    public FightSearch.RoundTrip? RoundTrip;
    public Func<int> Step = () => 0;
    public bool JobSearch = true;
    /// <summary>Whether the job allows FIGHT search; defaults to JobSearch. A job's "fight_search" overrides it, so a
    /// restart can search its fights without run search ("search": false, "fight_search": true: python
    /// train_unified --boss-restart-search).</summary>
    public bool JobFightSearch = true;
    /// <summary>Whether the job searches Act 2/3 Boss fights even when JobFightSearch is false (Stage D --search-boss-all).</summary>
    public bool JobBossSearch = false;
    /// <summary>Optional per-job override of --probe-search-boss-min-act (Stage I per-character Act 1 Boss taper).</summary>
    public int? JobBossMinAct = null;

    /// <summary>--probe-act-cap: the run is complete once this many acts are cleared (RunHarness.AtRunEnd).</summary>
    public int ActCap = int.MaxValue;

    // the fight in progress (fight_end goes out before the next non-combat decision)
    CombatState? _fight;
    // fight search at a card prompt: the fight before the last combat choice, that choice and the picks since
    FightSearch.Base? _searchBase;
    int _fightTurns, _fightStartHp, _fightAct, _fightActFloor;
    string _fightRoom = "", _fightEncounter = "";

    public int Floors, Fights, FightWins;

    // ---------- run search (RunSearch) ----------

    /// <summary>--probe-run-search: the decision kinds that carry ctx (a live run's).</summary>
    public HashSet<string> RunSearchKinds = new(StringComparer.Ordinal);
    /// <summary>--probe-boss-saves: the first live decision of a boss fight carries ctx {save, log, boss_entry}.</summary>
    public bool BossSaves;
    /// <summary>--probe-fight-saves: the same at every fight (ctx "fight_entry"; "boss_entry" too at a boss).</summary>
    public bool FightSaves;
    bool _bossSaveDue, _saveIsBoss;
    /// <summary>A rollout job's state (null: an ordinary run).</summary>
    public RunSearch? Rollout;
    /// <summary>What a save of this run names (RunSearch.Save).</summary>
    public string Seed = "", Character = "";
    public int Ascension;
    /// <summary>Every answer from the run's start (a save's replay), and the answers still to be replayed.</summary>
    public readonly List<int> Answers = [];
    Queue<int>? _forced;
    int _prefix;                                   // answers that came from the save (not counted as played)
    int _rooms, _boundary;                         // rooms entered; answers given before the current room's entry
    readonly List<int[]> _rewrites = [];           // future re-rolls made so far: [room, world]
    readonly List<(int Room, int World, string? Save)> _pendingRewrites = [];
    string? _roomSave, _roomSaveOverride;
    int? _roomRewrite;
    readonly Dictionary<int, (int Events, int Normal, int Elite)> _actVisits = [];
    MapPoint? _teleportTo;
    object? _deathEntry;
    bool _fightSilent, _fightRolloutBoss;

    bool Replaying => _forced is { Count: > 0 };

    /// <summary>Answers to give before asking anything (a save's, then a rollout's forced ones).</summary>
    public void Replay(IEnumerable<int> answers, int prefix)
    {
        _forced = new Queue<int>(answers);
        _prefix = prefix;
    }

    /// <summary>Re-roll the hidden future with this world on entering room <paramref name="room"/> (counted from the
    /// run's start; 0: now). A restart's room carries its save and world as ctx (RunServe: _roomSave, _roomRewrite).</summary>
    public void RewriteAt(int room, int world, string? restartSave = null)
    {
        if (room <= 0) { ApplyRewrite(world); return; }
        _pendingRewrites.Add((room, world, restartSave));
    }

    void ApplyRewrite(int world)
    {
        _actVisits[_run.CurrentActIndex] = _run.CurrentActVisits;
        RunSearch.RewriteFuture(_run, world, _actVisits);
        _rewrites.Add([_rooms, world]);
    }

    string RoomSave() => _roomSaveOverride ?? (_roomSave ??= new RunSearch.Save(Seed, Character, Ascension,
        Answers.Take(_boundary).ToArray(), _rooms, _rewrites.ToArray()).Encode());

    // ---------- boss playouts (a rollout's horizon) ----------

    /// <summary>A boss playout: the fight is all this source plays (no fight_end, no rewards).</summary>
    public bool Playout;
    public string PlayoutOutcome = "";
    public int PlayoutTurns;
    public double PlayoutDmg;
    public string PlayoutEncounter = "";
    sealed class PlayoutEnd : Exception;

    /// <summary>Set when the run ends early the way the probe ends it (a fight stopped at the turn cap).</summary>
    public string? Outcome;

    public ServeSource(Player player, ObsBuilder b, Ask ask, Action<Dictionary<string, object?>> send, int runId)
    {
        _player = player;
        _run = (RunState)player.RunState;
        _b = b;
        _l = new LegalActions(b);
        _e = new EventOptions(b.Data);
        _ask = ask;
        _send = send;
        _runId = runId;
    }

    /// <summary>The probe stops deciding: the run ends with <see cref="Outcome"/>.</summary>
    public sealed class RunCut(string outcome) : Exception(outcome);

    /// <summary>One decision (RunServe.Decide): a replayed answer, or the policy's. The observation is built only
    /// when the policy is asked.</summary>
    int Decide(string kind, Func<object> obs, IReadOnlyList<Dictionary<string, object>> legal, FightSearch.Result? q = null)
    {
        if (_forced is { Count: > 0 })
        {
            // a save's answers, then a rollout's (the log, then the option being valued)
            int f = _forced.Dequeue();
            if (f < 0 || f >= legal.Count)
            {
                if (Rollout != null) Rollout.ReplayError = true;
                f = Math.Clamp(f, 0, Math.Max(0, legal.Count - 1));
            }
            Answers.Add(f);
            if (_forced.Count == 0 && Rollout is { Job.Verify: false } ro)
            {
                // the rollout lands on the decision it values: anywhere else, its leaf is discarded
                if ((ro.Job.ExpectKind != null && ro.Job.ExpectKind != kind) || (ro.Job.ExpectN >= 0 && ro.Job.ExpectN != legal.Count))
                    ro.ReplayError = true;
                _actVisits[_run.CurrentActIndex] = _run.CurrentActVisits;
                ro.StartWorld(_run, _actVisits);
                ro.ApplyPlant(_player);
            }
            return f;
        }
        Dictionary<string, object?>? extra = null;
        if (q != null) extra = new() { ["q"] = q.Q, ["q_s"] = q.Samples };   // search values, one per legal choice (+ per world)
        else if (Rollout == null && JobSearch && legal.Count > 1 && RunSearchKinds.Contains(kind))
        {
            // run search: what a rollout needs to get back here
            var ctx = new Dictionary<string, object?> { ["save"] = RoomSave(), ["log"] = Answers.Skip(_boundary).ToArray() };
            if (_roomRewrite is int rw) ctx["rewrite"] = rw;
            extra = new() { ["ctx"] = ctx };
        }
        if (_bossSaveDue && Rollout == null && legal.Count > 1)
        {
            // a boss fight's (--probe-fight-saves: any fight's) entry, for grouped restarts (beside a run-search ctx
            // or fight-search q)
            _bossSaveDue = false;
            if (extra?.GetValueOrDefault("ctx") is not Dictionary<string, object?> c0)
            {
                c0 = new Dictionary<string, object?> { ["save"] = RoomSave(), ["log"] = Answers.Skip(_boundary).ToArray() };
                if (_roomRewrite is int rw) c0["rewrite"] = rw;
                (extra ??= [])["ctx"] = c0;
            }
            if (_saveIsBoss && BossSaves) c0["boss_entry"] = true;
            if (FightSaves) c0["fight_entry"] = true;
        }
        if (Rollout is { Job.Verify: true }) (extra ??= [])["verify"] = true;
        int i = _ask(kind, obs(), legal, extra);
        if (i < 0) throw new RunCut("policy_disconnected");
        if (Rollout is { Job.Verify: true } v)
        {
            v.Done = true;              // landed: the server compares this decision with the live one
            throw new RunCut("rollout_verified");
        }
        i = Math.Clamp(i, 0, legal.Count - 1);
        Answers.Add(i);
        return i;
    }

    // ---------- fights ----------

    void StartFight(CombatState state)
    {
        CloseFight();
        _fight = state;
        _searchBase = null;
        _fightTurns = 0;
        _fightStartHp = _player.Creature.CurrentHp;
        // no fight_end for a replayed fight, a rollout's or a boss playout's (the server reads only live runs')
        _fightSilent = Replaying || Rollout != null || Playout;
        if (!_fightSilent)
        {
            var o = _b.CombatObs(_player, state, PotionState.Describe(_b.Data, _player, inCombat: true, _gate));
            _fightRoom = o.TryGetValue("room_type", out var rt) ? rt?.ToString() ?? "" : "";
            _fightEncounter = o.TryGetValue("encounter", out var en) ? en?.ToString() ?? "" : "";
        }
        _fightAct = _run.CurrentActIndex;
        _fightActFloor = ObsBuilder.ActFloor(_run);
        if (Playout) PlayoutEncounter = (_run.CurrentRoom as CombatRoom)?.Encounter?.IdEntry ?? "";
        _fightRolloutBoss = Rollout is { WorldStarted: true } && _run.CurrentRoom is CombatRoom { RoomType: RoomType.Boss };
        _saveIsBoss = _run.CurrentRoom is CombatRoom { RoomType: RoomType.Boss };
        _bossSaveDue = !_fightSilent && Rollout == null && JobSearch && _run.CurrentRoom is CombatRoom
            && (FightSaves || (BossSaves && _saveIsBoss));
        // the potion gate: asked at the fight's first decision when a potion is held (RunServe.FightAsync)
        _gate.Clear();
        if (PotionState.Held(_player).Count > 0)
        {
            int g = Decide("potion_gate", () => _b.GateObs(_player, _gate), LegalActions.Gate());
            if (g == 1) _gate.Set(null);
        }
    }

    /// <summary>Sends fight_end for the fight just played (RunServe: after the fight, before its rewards).</summary>
    public void CloseFight()
    {
        if (_fight == null) return;
        CombatState state = _fight;
        // a callback from inside the fight (a card prompt that is not a live combat selection)
        if (state.Engine is { IsInProgress: true } && _fightTurns < TurnCap && !_player.Creature.IsDead) return;
        _fight = null;
        _gate.Clear();
        bool dead = _player.Creature.IsDead;
        bool won = !dead && state.Engine is { Won: true } && _fightTurns < TurnCap;
        string outcome = won ? "enemies_cleared" : dead ? "player_dead" : "turn_cap";
        if (Playout)
        {
            PlayoutOutcome = outcome;
            PlayoutTurns = _fightTurns;
            PlayoutDmg = won ? 1.0 : RunSearch.DamageFraction(state);
            if (!won && !dead) throw new PlayoutEnd();      // the turn cap: stop the playout's fight here
            return;
        }
        if (Rollout != null)
        {
            if (dead && _deathEntry != null)
            {
                Rollout.DeathObs = _deathEntry;
                Rollout.DeathDmg = RunSearch.DamageFraction(state);
            }
            if (won && _fightRolloutBoss) Rollout.BossesPassed++;   // a boss on the way to a later act's horizon
        }
        _deathEntry = null;
        if (!_fightSilent || !Replaying)
        {
            Fights++;
            if (won) FightWins++;
        }
        if (!_fightSilent) _send(new Dictionary<string, object?>
        {
            ["t"] = "fight_end", ["run"] = _runId, ["won"] = won, ["outcome"] = outcome,
            ["room"] = _fightRoom, ["encounter"] = _fightEncounter, ["act"] = _fightAct, ["act_floor"] = _fightActFloor,
            ["turns"] = _fightTurns, ["hp_start"] = _fightStartHp, ["hp_end"] = _player.Creature.CurrentHp,
            ["max_hp"] = _player.Creature.MaxHp,
        });
        // a fight that stopped without a winner ends the run (--probe-real-rules)
        if (!won && !dead) { Outcome = "fight_unfinished"; throw new RunCut(Outcome); }
    }

    public Task<CombatDecision> ChooseCombatActionAsync(CombatState state)
    {
        if (!ReferenceEquals(_fight, state)) StartFight(state);
        var legal = _l.Combat(_player, state, _gate);
        object? obsv = null;
        object Obs() => obsv ??= _b.CombatObs(_player, state, PotionState.Describe(_b.Data, _player, inCombat: true, _gate));
        var dicts = legal.Select(a => a.Dict).ToList();
        // fight search values the choices on clones of this fight; the live fight is not touched
        bool search = Search != null && !Replaying && Rollout == null && !Playout && Search.Wants(_run, JobFightSearch, JobBossSearch, JobBossMinAct);
        FightSearch.Result? q = search ? Search!.Search(_player, Obs(), dicts, new FightSearch.Base(state, _player, []), _gate, _b,
            RoundTrip!, _runId, Step(), JobBossMinAct) : null;
        int idx = Decide("combat", Obs, dicts, q);
        // a card prompt this choice raises is searched from here: the fight before the choice, then the choice
        // and the picks (a fight cannot be cloned in the middle of a card)
        if (search)
        {
            var before = state.Clone(out CombatCloneMap map);
            _searchBase = new FightSearch.Base(before, map.Player(_player), [idx]);
        }
        else _searchBase = null;
        var act = legal[idx];
        switch (act.Kind)
        {
            case "end_turn":
                _fightTurns++;
                if (_fightTurns >= TurnCap) CloseFight();   // the probe stops deciding at the cap
                return Task.FromResult<CombatDecision>(new CombatDecision.EndTurn());
            case "play":
                return Task.FromResult<CombatDecision>(new CombatDecision.PlayCard(act.Card!, act.Target));
            default:   // use_potion: no target for a potion aimed at the player (the game defaults to its owner)
                Creature? target = act.Target;
                if (target == null && act.Potion!.TargetType is TargetType.Self or TargetType.AnyPlayer or TargetType.AnyAlly)
                    target = _player.Creature;
                return Task.FromResult<CombatDecision>(new CombatDecision.UsePotion(act.Potion!, target));
        }
    }

    // ---------- card prompts ----------

    void IAutomaticCardSelectionObserver.ObserveAutomaticSelection(CardSelectionRequest request, IReadOnlyList<CardModel> selected) =>
        _prompt.Note(request);

    Task<IReadOnlyList<CardModel>> ICardSelectionDecisionSource.ChooseCardsAsync(CardSelectionRequest request)
    {
        // "choose a bundle" (Scroll Boxes): the headless game takes the first bundle without asking
        if (request.IsBundleSelection) return Task.FromResult<IReadOnlyList<CardModel>>(new[] { request.Candidates[0] });
        _prompt.Note(request);
        bool inCombat = _player.PlayerCombatState != null && request.IsLiveCombatSelection;
        if (!inCombat) CloseFight();
        var remaining = request.Candidates.ToList();
        var picked = new List<CardModel>();
        while (picked.Count < request.MaxCount && remaining.Count > 0)
        {
            List<Dictionary<string, object>> legal;
            int i;
            if (inCombat && _player.Creature.CombatState is CombatState cs)
            {
                if (!ReferenceEquals(_fight, cs)) StartFight(cs);   // a fight can open on a card prompt
                legal = _l.CombatSelect(remaining, picked.Count, request.MinCount, request.MaxCount);
                object? obsv = null;
                object Obs() => obsv ??= _b.CombatObs(_player, cs, PotionState.Describe(_b.Data, _player, inCombat: true, _gate));
                FightSearch.Result? q = _searchBase != null && Search != null && !Replaying && Search.Wants(_run, JobFightSearch, JobBossSearch, JobBossMinAct)
                    ? Search.Search(_player, Obs(), legal, _searchBase, _gate, _b, RoundTrip!, _runId, Step(), JobBossMinAct) : null;
                i = Decide("combat", Obs, legal, q);
                if (_searchBase != null) _searchBase = _searchBase with { Forced = [.. _searchBase.Forced, i] };
            }
            else
            {
                legal = _l.CardSelect(remaining, _prompt, picked.Count >= request.MinCount);
                i = Decide("card_select", () => _b.PlayerObs(_player), legal);
            }
            if ((string)legal[i]["kind"] == "select_done") break;
            int ix = (int)legal[i][inCombat ? "hand" : "index"];
            picked.Add(remaining[ix]);
            remaining.RemoveAt(ix);
        }
        if (!inCombat) _prompt.Clear();   // the probe clears it once a run prompt is answered
        return Task.FromResult<IReadOnlyList<CardModel>>(picked);
    }

    /// <summary>A card prompt the sim folds into the decision that raises it (Smith, a shop removal).</summary>
    CardModel SelectOne(List<CardModel> pool, string mode)
    {
        _prompt.Note(mode);
        var legal = _l.CardSelect(pool, _prompt, canFinish: false);
        int i = Decide("card_select", () => _b.PlayerObs(_player), legal);
        _prompt.Clear();
        return pool[(int)legal[i]["index"]];
    }

    // ---------- map and rooms ----------

    public async Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> options)
    {
        CloseFight();
        _prompt.Clear();
        var legal = _l.Travel(_run);
        // a rollout valuing a deck change goes straight to the act boss (RunSearch.Spec.Teleport)
        bool teleport = Rollout is { WorldStarted: true, Job.Teleport: true, BossesPassed: 0 } && _run.Map.BossMapPoint != null;
        MapPoint target;
        if (teleport) target = _run.Map.BossMapPoint!;
        else
        {
            BeforeTravel();
            var c = legal[Decide("travel", () => _b.MapObs(_player), legal)];
            int col = (int)c["col"], row = (int)c["row"];
            target = options.First(p => p.coord.col == col && p.coord.row == row);
            // a rollout comparing options (Spec.Reseed): this floor's randomness from (world, floor), before the room
            Rollout?.ReseedRoom(_run, _run.TotalFloor + 1);
        }
        if (Answers.Count > _prefix || teleport) Floors++;
        if (Rollout != null && target.PointType == MapPointType.Boss && Rollout.IsHorizon(_run))
        {
            await BossPlayoutsAsync(target, teleport);
            throw new RunCut("rollout_done");
        }
        _teleportTo = teleport ? target : null;
        return target;
    }

    public bool AllowsTeleport(MapPoint point) => ReferenceEquals(point, _teleportTo);

    /// <summary>A fight has started, before its first turn: where the probe observes a fight's entry. A rollout prices
    /// a death before its horizon by the state it entered the fatal fight with.</summary>
    public void BeforeFirstTurn(CombatRoom room, CombatState state) =>
        _deathEntry = Rollout is { WorldStarted: true, DeathObs: null } && !Replaying ? _b.PlayerObs(_player) : null;

    /// <summary>A rollout's map step after the world started: its run state for a learned value (Spec.RecordPath),
    /// and the floor horizon (Spec.Floors).</summary>
    void BeforeTravel()
    {
        if (Rollout is not { WorldStarted: true } ro) return;
        if (ro.Job.RecordPath || ro.Job.Floors > 0)
            ro.Path.Add(new Dictionary<string, object>
            {
                ["act"] = _run.CurrentActIndex, ["floor"] = _run.TotalFloor,
                ["enc"] = AlphaSlayer.Probe.Encoder.EncodeBase64("travel",
                    (IDictionary<string, object>)_b.MapObs(_player), Array.Empty<object>()),
            });
        if (ro.Job.Floors > 0 && ro.Steps >= ro.Job.Floors)
        {
            ro.FloorsDone = ro.Done = true;
            throw new RunCut("rollout_floors");
        }
        ro.Steps++;
    }

    public async Task OnRoomEnteredAsync(AbstractRoom room)
    {
        CloseFight();
        _prompt.Clear();   // a card prompt's purpose never carries over from another room
        // the room's entry: a save of this run leads back here (RunServe: the room-entry save, _runLog cleared)
        _rooms++;
        _roomSaveOverride = null;
        _roomRewrite = null;
        foreach (var (r, w, save) in _pendingRewrites.Where(x => x.Room == _rooms).ToList())
        {
            // a restart's room: its rollouts load the restart's save and re-roll with its world
            if (save != null) { _roomSaveOverride = save; _roomRewrite = w; }
            ApplyRewrite(w);
        }
        _boundary = Answers.Count;
        _roomSave = null;
        _actVisits[_run.CurrentActIndex] = _run.CurrentActVisits;
        if (room is not CombatRoom) await OfferPotionAsync();
    }

    /// <summary>A rollout's horizon (RunServe.BossPlayoutsAsync): the boss fight, played Job.BossPlays times from the
    /// state before it (copies of the run between rooms; the first with the world's RNGs, the others each with
    /// their own draw order and combat RNGs), by the policy. The live run stops here.</summary>
    async Task BossPlayoutsAsync(MapPoint target, bool teleport)
    {
        var ro = Rollout!;
        RunState before = _run.CloneExact();
        int n = Math.Max(1, ro.Job.BossPlays);
        for (int b = 0; b < n; b++)
        {
            RunState rs = b == n - 1 ? before : before.CloneExact();
            Player p = rs.Players[0];
            var src = new ServeSource(p, _b, _ask, _send, _runId)
            {
                TurnCap = TurnCap, Playout = true, JobSearch = false, JobFightSearch = false,
            };
            // playouts after the first: their own draw order and combat RNGs. The probe restores the room's entry
            // save and samples once the fight has started (draw pile shuffled, combat-start hooks run) and before
            // its first turn: the opening draw and the enemies' first moves are sampled too
            int seed = unchecked(ro.Job.World * 7919 + b * 104729 + 17);
            Action<CombatRoom, CombatState> sample = b > 0
                ? (_, _) =>
                {
                    FightSearch.ShuffleDrawPile(p, seed);
                    FightSearch.MockCombatRngs(rs, seed);
                }
                : (_, _) =>
                {
                    // the run as it enters the boss fight (prices a lost playout's damage)
                    ro.HpAtBoss = p.Creature.CurrentHp;
                    ro.DeckAtBoss = p.Deck.Cards.Count;
                    ro.EntryObs = _b.PlayerObs(p);
                };
            var driver = new RunDriver(rs, src, useAvailablePotions: false);
            try
            {
                await driver.RunOneCombatFromTransplantAsync(rs.Map.GetPoint(target.coord)!, teleport: teleport,
                    beforeFirstTurn: sample);
                src.CloseFight();
            }
            catch (PlayoutEnd) { }
            bool won = src.PlayoutOutcome == "enemies_cleared";
            ro.Boss = src.PlayoutEncounter;
            ro.BossDmg.Add(src.PlayoutDmg);
            ro.BossPlayed++;
            if (won) ro.BossWon++;
            ro.BossHp.Add(won ? p.Creature.CurrentHp : 0);
            ro.BossOutcomes.Add(src.PlayoutOutcome);
            ro.BossTurns.Add(src.PlayoutTurns);
            ro.LeafObs.Add(won ? _b.PlayerObs(p) : null);
        }
        ro.Done = true;
    }

    /// <summary>Acts 2-3: the game travels to the act's Ancient point (the only choice); the sim enters it directly.</summary>
    public Task OnAncientTravelAsync(MapPoint start)
    {
        CloseFight();
        if (_run.CurrentActIndex >= ActCap) { Outcome = "run_complete"; throw new RunCut(Outcome); }
        var pts = ObsBuilder.AllPoints(_run);
        BeforeTravel();
        Decide("travel", () => _b.MapObs(_player), new[] { new Dictionary<string, object>
        {
            ["kind"] = "travel", ["kind_idx"] = 0, ["point"] = pts.FindIndex(p => p.coord.Equals(start.coord)),
            ["col"] = start.coord.col, ["row"] = start.coord.row,
            ["point_type"] = start.PointType.ToString(), ["point_type_idx"] = (int)start.PointType,
        } });
        Rollout?.ReseedRoom(_run, _run.TotalFloor + 1);
        if (Answers.Count > _prefix) Floors++;
        return Task.CompletedTask;
    }

    /// <summary>RunServe.OfferOutOfCombatPotionAsync: one drink or hold, when a potion can be drunk.</summary>
    async Task OfferPotionAsync()
    {
        var legal = _l.PotionOoc(_player);
        if (!legal.Any(a => (string)a["kind"] == "drink")) return;
        var c = legal[Decide("potion_ooc", () => _b.PlayerObs(_player), legal)];
        if ((string)c["kind"] != "drink") return;
        PotionModel potion = PotionState.Held(_player)[(int)c["index"]];
        Creature? target = potion.TargetType is TargetType.Self or TargetType.AnyPlayer or TargetType.AnyAlly ? _player.Creature : null;
        await PotionCmd.Use(potion, _player, target);
    }

    // ---------- rewards ----------

    public Task<RewardDecision> ChooseRewardActionAsync(RewardsSet rewards)
    {
        CloseFight();
        // the probe takes rewards in the game's list order (Reward.RewardsSetIndex), ties in insertion order
        foreach (var x in rewards.ExtraRewards)
            if (!x.IsResolved && _rewardDone.Contains(x))
                return Task.FromResult<RewardDecision>(new RewardDecision.ResolveExtra(x, Skip: true));
        var pending = new List<(int Index, Reward Reward, bool Main)>();
        if (!rewards.Gold.IsResolved) pending.Add((1, rewards.Gold, true));
        if (rewards.Potion is { IsResolved: false } && !_rewardDone.Contains(rewards.Potion)) pending.Add((2, rewards.Potion, true));
        if (rewards.Relic is { IsResolved: false }) pending.Add((3, rewards.Relic, true));
        if (!rewards.Card.IsResolved && rewards.Card.Options.Count > 0 && !_rewardDone.Contains(rewards.Card))
            pending.Add((5, rewards.Card, true));
        foreach (var x in rewards.ExtraRewards)
            if (!x.IsResolved && !_rewardDone.Contains(x)) pending.Add((GameRewardIndex(x), x, false));
        if (pending.Count == 0) return Task.FromResult<RewardDecision>(new RewardDecision.Done());
        var next = pending.Select((p, n) => (p, n)).OrderBy(t => t.p.Index).ThenBy(t => t.n).First().p;
        if (next.Main && ReferenceEquals(next.Reward, rewards.Gold)) return Task.FromResult<RewardDecision>(new RewardDecision.TakeGold());
        if (next.Main && ReferenceEquals(next.Reward, rewards.Relic)) return Task.FromResult<RewardDecision>(new RewardDecision.TakeRelic());
        _rewardDone.Add(next.Reward);
        if (next.Main && ReferenceEquals(next.Reward, rewards.Potion)) return Task.FromResult<RewardDecision>(new RewardDecision.TakePotion());
        if (next.Main) return Task.FromResult(AskCardReward(rewards.Card, extra: null));
        if (next.Reward is CardReward cr && cr.Options.Count > 0) return Task.FromResult(AskCardReward(cr, next.Reward));
        return Task.FromResult<RewardDecision>(new RewardDecision.ResolveExtra(next.Reward, Skip: false));
    }

    static int GameRewardIndex(Reward r) => r switch
    {
        GoldReward => 1,
        PotionReward => 2,
        RelicReward => 3,
        SpecialCardReward => 4,
        CardReward => 5,
        CardRemovalReward => 7,
        _ => 6,
    };

    RewardDecision AskCardReward(CardReward reward, Reward? extra)
    {
        // the probe cannot ask again after REROLL (the game's selector is synchronous): it skips the new cards
        if (_rerolled.Remove(reward))
            return extra != null ? new RewardDecision.ResolveExtra(extra) : new RewardDecision.SkipCard();
        var legal = _l.CardReward(reward);
        var c = legal[Decide("card_reward", () => _b.PlayerObs(_player), legal)];
        if ((string)c["kind"] == "card")
        {
            CardModel card = reward.Options[(int)c["index"]];
            return extra != null ? new RewardDecision.ResolveExtra(extra, card) : new RewardDecision.TakeCard(card);
        }
        string alt = (string)c["id"];
        if (alt.Equals("skip", StringComparison.OrdinalIgnoreCase))
            return extra != null ? new RewardDecision.ResolveExtra(extra) : new RewardDecision.SkipCard();
        var a = reward.Alternatives.First(x => x.OptionId.Equals(alt, StringComparison.OrdinalIgnoreCase));
        _rewardDone.Remove(reward);
        if (extra != null) _rewardDone.Remove(extra);
        _rerolled.Add(reward);
        return new RewardDecision.SelectCardAlternative(reward, a);
    }

    // ---------- shop, rest site, events ----------

    MerchantEntry? _lastPurchase;

    public Task<ShopDecision> ChooseShopActionAsync(MerchantInventory inventory, Player player)
    {
        CloseFight();
        // the probe leaves without asking when nothing is affordable, and after a purchase the game refused
        // (a potion with a full belt, any potion with Sozu)
        var legal = _l.Shop(inventory, player);
        bool refused = _lastPurchase is { Purchased: false };
        _lastPurchase = null;
        if (refused || legal.Count == 1) return Task.FromResult<ShopDecision>(new ShopDecision.Leave());
        var c = legal[Decide("shop", () => _b.PlayerObs(player), legal)];
        string kind = (string)c["kind"], id = (string)c["id"];
        if (kind != "leave") _prompt.ChoicePurpose = "shop:" + kind;
        switch (kind)
        {
            case "card":
                var ce = inventory.Cards.First(e => !e.Purchased && e.Card.Id.Entry == id);
                _lastPurchase = ce;
                return Task.FromResult<ShopDecision>(new ShopDecision.BuyCard(ce));
            case "relic":
                var re = inventory.Relics.First(e => !e.Purchased && e.Relic.Id.Entry == id);
                _lastPurchase = re;
                return Task.FromResult<ShopDecision>(new ShopDecision.BuyRelic(re));
            case "potion":
                var pe = inventory.Potions.First(e => !e.Purchased && e.Potion.Id.Entry == id);
                _lastPurchase = pe;
                return Task.FromResult<ShopDecision>(new ShopDecision.BuyPotion(pe));
            case "remove_card":
                // the game's removal prompt lists curses first (CardSelectCmd.FromDeckForRemoval)
                var card = SelectOne(player.Deck.Cards.Where(x => x.IsRemovable)
                    .OrderBy(x => x.Type == CardType.Curse ? 0 : 1).ToList(), "remove");
                return Task.FromResult<ShopDecision>(new ShopDecision.BuyCardRemoval(card));
            default: return Task.FromResult<ShopDecision>(new ShopDecision.Leave());
        }
    }

    public Task<RestSiteDecision> ChooseRestSiteActionAsync(Player player, IReadOnlyList<RestSiteDecision> candidates)
    {
        CloseFight();
        var legal = LegalActions.Rest(candidates);
        string opt = ((string)legal[Decide("rest", () => _b.PlayerObs(player), legal)]["option"]).ToLowerInvariant();
        if (opt == "leave") return Task.FromResult<RestSiteDecision>(new RestSiteDecision.Leave());
        _prompt.ChoicePurpose = "rest:" + opt.ToUpperInvariant();
        if (opt == "smith")
        {
            var card = SelectOne(player.Deck.Cards.Where(c => c.IsUpgradable).ToList(), "upgrade");
            return Task.FromResult<RestSiteDecision>(candidates.OfType<RestSiteDecision.Smith>().First(c => ReferenceEquals(c.Card, card)));
        }
        return Task.FromResult(candidates.First(c => c.IsEnabled && c.OptionId.ToLowerInvariant() == opt));
    }

    public Task<EventOption> ChooseEventOptionAsync(IReadOnlyList<EventOption> options)
    {
        CloseFight();
        var ev = ((EventRoom)_run.CurrentRoom!).Event!;
        var legal = _e.Build(ev, _player);
        var c = legal[Decide("event", () => _b.PlayerObs(_player), legal)];
        _prompt.ChoicePurpose = "event:" + (string)c["key"];
        return Task.FromResult(ev.CurrentOptions[(int)c["index"]]);
    }

    public Task<CustomEventDecision> ChooseCustomEventActionAsync(EventModel @event)
    {
        switch (@event)
        {
            // the probe's crystal sphere (--probe-real-rules) divines the first hidden cell, x then y, with the
            // default (big) tool; no decision
            case Sts2Sim.Core.Models.Events.CrystalSphere { Game: { } g }:
                for (int x = 0; x < g.Width; x++)
                    for (int y = 0; y < g.Height; y++)
                        if (g.IsHidden(x, y)) return Task.FromResult<CustomEventDecision>(new CustomEventDecision.RevealSphere(x, y, true));
                break;
            // the fake merchant has no options headless: the probe leaves
            case Sts2Sim.Core.Models.Events.FakeMerchant:
                return Task.FromResult<CustomEventDecision>(new CustomEventDecision.Leave());
        }
        return Task.FromResult(CustomEventDecisionPolicy.ChooseDefault(@event));
    }
}
