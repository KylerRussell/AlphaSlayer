using AlphaSlayer.SimObs;
// Differential replay against the REAL game: runs recorded in the Godot probe (python/simref_record.py,
// --probe=runserve, the game AlphaSlayer trains on) are replayed in sts2-sim with the same seed, character and
// choices. At every decision the sim's state is compared with the recorded observation; the first mismatch per
// run is reported (everything after it depends on it).
//
//   Replay probe_runs.jsonl out.jsonl            (env RANDOM_ACTS=1: the game's real act roll instead of the default list)
//
// The probe's decision protocol differs from the sim driver's in a few places, mapped here:
//  - potion_gate (may this fight use potions) has no sim counterpart: skipped; it only shapes the combat legal list.
//  - potion_ooc "hold" is skipped; a drink is reported as unsupported.
//  - rest SMITH / shop remove_card are followed by a card_select step naming the card; the sim takes the card in
//    the rest/shop decision itself, so the replay reads ahead.
//  - card prompts are answered one card at a time (select_card ... select_done); the sim takes the whole list.
//  - gold, potion and relic rewards are taken automatically (RunServe.InstallPolicyHooks); card rewards are asked.
using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Entities.Merchant;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.Random;
using Sts2Sim.Core.Entities.Rngs;
using Creature = Sts2Sim.Core.Entities.Creatures.Creature;

sealed class Divergence : Exception
{
    public readonly string Kind, Field, Expected, Got;
    public Divergence(string kind, string field, object? expected, object? got)
        : base($"{kind}/{field}")
    { Kind = kind; Field = field; Expected = Fmt(expected); Got = Fmt(got); }
    static string Fmt(object? o) => o is string s ? s : JsonSerializer.Serialize(o);
}

sealed class ProbeReplaySource : IRunDecisionSource, IAutomaticCardSelectionObserver
{
    // what a run card prompt is for (the probe's SelectMode + RunServe._selPurpose)
    readonly CardPrompt _prompt = new();

    // a deck command that picks without asking still notes its mode (the probe's SelectMode prefix runs first)
    void IAutomaticCardSelectionObserver.ObserveAutomaticSelection(CardSelectionRequest request, IReadOnlyList<CardModel> selected) =>
        _prompt.Note(request);

    readonly JsonElement[] _steps;
    public int Cursor;
    public string LastAction = "";
    readonly Player _player;
    readonly HashSet<object> _rewardDone = new(ReferenceEqualityComparer.Instance);

    /// <summary>The probe stopped the recorded run itself (turn or floor cap), not by death or victory.</summary>
    public bool RecordedCut;

    public ProbeReplaySource(JsonElement steps, Player player)
    {
        _steps = steps.EnumerateArray().ToArray();
        _player = player;
    }

    public JsonElement Step => _steps[Cursor];
    static string Kind(JsonElement s) => s.GetProperty("kind").GetString() ?? "";
    static JsonElement Chosen(JsonElement s) => s.GetProperty("legal")[s.GetProperty("a").GetInt32()];
    static string Str(JsonElement o, string k) => o.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : "";
    static int Int(JsonElement o, string k, int dflt = 0) => o.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : dflt;

    /// <summary>The next recorded decision, which must be of kind <paramref name="want"/>; decisions the sim has no
    /// counterpart for are skipped on the way.</summary>
    static string SelectIds(JsonElement step) =>
        string.Join(",", step.GetProperty("legal").EnumerateArray().Select(x => Str(x, "id")));

    JsonElement Next(string want, bool check = true)
    {
        while (true)
        {
            if (Cursor >= _steps.Length) throw new Divergence(RecordedCut ? "cut" : "flow", "extra_decision", "end of recorded run", want + " " + SimCombatSummary());
            var k = Kind(Step);
            if (k == "potion_gate") { if (ObsDiff.On) ObsDiff.Check(k, Step, _player); Cursor++; continue; }
            if (k == "potion_ooc")
            {
                if (Str(Chosen(Step), "kind") == "hold") { Cursor++; continue; }
                throw new Divergence("unsupported", "potion_ooc_drink", Str(Chosen(Step), "id"), want);
            }
            if (k == "treasure" && want != "treasure")
            {
                // the sim takes the treasure room's relic itself; only a lone relic can match
                if (Step.GetProperty("a").GetInt32() != 0) throw new Divergence("unsupported", "treasure_choice", Step.GetProperty("a").GetInt32(), 0);
                Cursor++; continue;
            }
            if (k == "travel" && want != "travel" && Step.GetProperty("legal").GetArrayLength() == 1
                && Str(Step.GetProperty("legal")[0], "point_type") == "Ancient")
            {
                // acts 2-3: the game travels to the act's Ancient point (the only choice); the sim enters it directly
                Cursor++; continue;
            }
            if (k == "card_select" && want != "card_select" && Cursor > 0 && Kind(_steps[Cursor - 1]) == "card_select"
                && SelectIds(_steps[Cursor - 1]) == SelectIds(Step))
            {
                // probe artifact: a choose-a-card prompt (Hefty Tablet) surfaced a second time with the same cards
                // after it was answered; the game kept the first pick only
                Cursor++; continue;
            }
            if (k != want) throw new Divergence("flow", "decision_kind", k, want + " in " + (_player.RunState.CurrentRoom switch
                { Sts2Sim.Core.Rooms.EventRoom er => "event " + er.Event?.GetType().Name, { } r => r.GetType().Name, null => "no room" })
                + (want == "combat" ? " | " + SimCombatSummary() : ""));
            if (check) CheckRun(Step.GetProperty("obs"));
            if (ObsDiff.On) ObsDiff.Check(k, Step, _player);
            return Step;
        }
    }

    void Done(string action) { LastAction = action; Cursor++; }

    string SimCombatSummary()
    {
        if (_player.Creature.CombatState is not CombatState cs) return "";
        var en = cs.Enemies.Select(e => $"{MonsterId(e)} {e.CurrentHp}/{e.MaxHp} alive={e.IsAlive} [{string.Join(",", e.Powers.Select(p => p.Id.Entry + ":" + p.Amount))}]");
        return $"player hp {_player.Creature.CurrentHp} | " + string.Join(" | ", en);
    }

    /// <summary>The kind of the next recorded decision that the sim has a counterpart for (past potion
    /// gates and held out-of-combat potions); null at the end of the run.</summary>
    string? PeekKind()
    {
        for (int i = Cursor; i < _steps.Length; i++)
        {
            var k = Kind(_steps[i]);
            if (k == "potion_gate") continue;
            if (k == "potion_ooc" && Str(Chosen(_steps[i]), "kind") == "hold") continue;
            return k;
        }
        return null;
    }

    // ---------- state checks ----------

    static void Eq(string kind, string field, int exp, int got)
    {
        if (exp != got) throw new Divergence(kind, field, exp, got);
    }

    // a select prompt shows an upgrade preview (SMITH) or an enchant preview: compare enchantments only there
    static string CardTail(JsonElement x) =>
        Int(x, "ench_idx") == 0 || Str(x, "purpose").StartsWith("enchant") ? "" : $"~{EnchName(Int(x, "ench_idx"))}";
    static string SimTail(CardModel c) => c.Enchantments.Count == 0 || _enchantPrompt ? "" : $"~{c.Enchantments[0].Id.Entry}";
    static bool _enchantPrompt;

    static readonly string[] EnchNames = LoadEnchNames();
    static string[] LoadEnchNames()
    {
        var path = Environment.GetEnvironmentVariable("VOCAB") ?? Path.Combine(AppContext.BaseDirectory, "../../../../../python/vocab_m1.json");
        if (!File.Exists(path)) return Array.Empty<string>();
        using var d = JsonDocument.Parse(File.ReadAllText(path));
        var arr = d.RootElement.GetProperty("enchantments").EnumerateArray().ToArray();
        var names = new string[arr.Length + 2];
        foreach (var e in arr)
        {   // entries look like "[NAME, idx]"
            var t = e.ToString().Trim('[', ']').Split(',');
            if (t.Length == 2 && int.TryParse(t[1].Trim(), out var ix) && ix < names.Length) names[ix] = t[0].Trim();
        }
        return names;
    }
    static string EnchName(int ix) => ix < EnchNames.Length && EnchNames[ix] != null ? EnchNames[ix] : $"ench{ix}";

    static List<string> DeckKeys(IEnumerable<CardModel> cards) =>
        cards.Select(c => c.Id.Entry + (c.CurrentUpgradeLevel > 0 ? "+" + c.CurrentUpgradeLevel : "")).OrderBy(x => x, StringComparer.Ordinal).ToList();

    /// <summary>Out-of-combat state, from a run-level observation (h.PlayerObs()).</summary>
    void CheckRun(JsonElement o)
    {
        if (o.ValueKind != JsonValueKind.Object) return;
        if (o.TryGetProperty("player", out var pl) && pl.ValueKind == JsonValueKind.Object) { CheckPlayerCore(pl); return; }
        if (!o.TryGetProperty("hp", out _)) return;      // travel: the map observation carries no player state
        CheckPlayerCore(o);
        // potion belt in slot order (the probe lists Player.Potions, the filled slots)
        if (o.TryGetProperty("potion_slots", out var ps) && ps.ValueKind == JsonValueKind.Array)
        {
            var expPot = ps.EnumerateArray().Select(x => Str(x, "potion")).ToList();
            var gotPot = _player.PotionSlots.Where(x => x != null).Select(x => x!.Id.Entry).ToList();
            if (!expPot.SequenceEqual(gotPot)) throw new Divergence("run", "potions", expPot, gotPot);
        }
        if (TraceSeed == Seed && _player.Relics.FirstOrDefault(r => r.Id.Entry == "PAELS_TOOTH") is { } tooth
            && tooth.GetType().GetField("_removedCards", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(tooth) is List<CardModel> stored)
            Console.Error.WriteLine("TOOTH " + string.Join(",", stored.Select(c => c.Id.Entry + (c.CurrentUpgradeLevel > 0 ? "+" : "") + (c.Enchantments.Count > 0 ? "~" + c.Enchantments[0].Id.Entry : ""))));
        if (TraceSeed == Seed) Console.Error.WriteLine("POTSLOTS " + string.Join(",", _player.PotionSlots.Select(x => x?.Id.Entry ?? "_")) + " RELICS " + string.Join(",", _player.Relics.Select(r => r.Id.Entry)));
        if (TraceSeed == Seed) Console.Error.WriteLine($"RUNCHECK step {Cursor} {Kind(Step)} pcs={( _player.PlayerCombatState == null ? "null" : "set")} deck=[{string.Join(",", _player.Deck.Cards.Where(c => c.Id.Entry.StartsWith("DEFEND")).Select(c => (c.CurrentUpgradeLevel > 0 ? "D+" : "D") + (c.Enchantments.Count > 0 ? "~" + c.Enchantments[0].Id.Entry : "")))}]");
        // debug: RNGLOG=a-b logs every draw on the run's Shuffle stream (with its caller) from step a to step b
        if (TraceSeed == Seed && Environment.GetEnvironmentVariable("RNGLOG") is { } rngLog)
        {
            var parts = rngLog.Split('-');
            RngDiagnostics.DrawObserver ??= (rng, kind, lo, hi, _) =>
                {
                    if (Cursor < int.Parse(parts[0]) || Cursor > int.Parse(parts[1])) return;
                    bool all = Environment.GetEnvironmentVariable("RNGLOG_ALL") == "1";
                    if (!all && !ReferenceEquals(rng, _player.RunState.Rng.Shuffle)) return;
                    var frames = new System.Diagnostics.StackTrace().GetFrames().Skip(2)
                        .Select(f => f.GetMethod()).Where(m => m?.DeclaringType?.Namespace?.StartsWith("Sts2Sim") == true)
                        .Take(5).Select(m => m!.DeclaringType!.Name + "." + m.Name);
                    Console.Error.WriteLine($"RNG step {Cursor} {rng.DiagnosticStreamName}#{rng.Counter} {kind}({hi}) <- {string.Join(" <- ", frames)}");
                };
        }
        // debug: SKEW_STEP=n SKEW=k draws k extra numbers from the run's Shuffle RNG at step n of the traced run
        if (TraceSeed == Seed && Environment.GetEnvironmentVariable("SKEW_STEP") is { } skewStep && int.Parse(skewStep) == Cursor)
        {
            int skew = int.Parse(Environment.GetEnvironmentVariable("SKEW") ?? "0");
            var set = _player.RunState.Rng;
            Rng cur = set.Shuffle;
            // rebuild the stream from its seed and replay counter + skew draws (each draw is one generator step)
            var create = set.GetType().GetMethod("CreateRng", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
            var fresh = (Rng)create.Invoke(set, new object[] { RunRngType.Shuffle })!;
            for (int i = 0; i < cur.Counter + skew; i++) fresh.NextInt();
            var rngs = (System.Collections.IDictionary)set.GetType().GetField("_rngs", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(set)!;
            rngs[RunRngType.Shuffle] = fresh;
        }
        if (TraceSeed == Seed && o.TryGetProperty("deck_cards", out var dco))
        {
            Console.Error.WriteLine("DECKORDER game " + string.Join(",", dco.EnumerateArray().Select(c => Str(c, "card"))));
            Console.Error.WriteLine("DECKORDER sim  " + string.Join(",", _player.Deck.Cards.Select(c => c.Id.Entry)));
        }
        // run-level decisions see the finished deck (the sim keeps PlayerCombatState after a fight, so not that)
        if (o.TryGetProperty("deck_cards", out var dc))
        {
            var exp = dc.EnumerateArray().Select(c => Str(c, "card") + (Int(c, "upgrade") > 0 ? "+" + Int(c, "upgrade") : ""))
                        .OrderBy(x => x, StringComparer.Ordinal).ToList();
            var got = DeckKeys(_player.Deck.Cards);
            if (!exp.SequenceEqual(got)) throw new Divergence("run", "deck", Diff(exp, got), "");
            // the order matters too: a fight's first shuffle starts from the deck order
            var expO = dc.EnumerateArray().Select(c => Str(c, "card") + (Int(c, "upgrade") > 0 ? "+" : "")).ToList();
            var gotO = _player.Deck.Cards.Select(c => c.Id.Entry + (c.CurrentUpgradeLevel > 0 ? "+" : "")).ToList();
            if (!expO.SequenceEqual(gotO)) throw new Divergence("run", "deck_order", expO, gotO);
            // enchantments (the probe sends the vocab index of each card's enchantment and its amount)
            var expE = dc.EnumerateArray().Select(c => Int(c, "ench_idx") == 0 ? "" : $"{EnchName(Int(c, "ench_idx"))}:{Int(c, "ench_amount")}").ToList();
            var gotE = _player.Deck.Cards.Select(c => c.Enchantments.Count == 0 ? "" : $"{c.Enchantments[0].Id.Entry}:{(int)c.Enchantments[0].Magnitude}").ToList();
            if (!expE.SequenceEqual(gotE))
            {
                int i = Enumerable.Range(0, expE.Count).First(k => k >= gotE.Count || expE[k] != gotE[k]);
                throw new Divergence("run", "deck_enchant", $"{expO[i]} {expE[i]}", $"{gotO[i]} {(i < gotE.Count ? gotE[i] : "")}");
            }
        }
        if (o.TryGetProperty("relics", out var rl))
        {
            var exp = rl.EnumerateArray().Select(r => Str(r, "relic")).OrderBy(x => x, StringComparer.Ordinal).ToList();
            var got = _player.Relics.Select(r => r.Id.Entry).OrderBy(x => x, StringComparer.Ordinal).ToList();
            if (!exp.SequenceEqual(got)) throw new Divergence("run", "relics", Diff(exp, got), "");
        }
        if (o.TryGetProperty("potions", out var po))
        {
            var exp = po.EnumerateArray().Select(p => Str(p, "potion")).OrderBy(x => x, StringComparer.Ordinal).ToList();
            var got = _player.PotionSlots.Where(p => p != null).Select(p => p!.Id.Entry).OrderBy(x => x, StringComparer.Ordinal).ToList();
            if (!exp.SequenceEqual(got)) throw new Divergence("run", "potions", Diff(exp, got), "");
        }
    }

    void CheckPlayerCore(JsonElement o)
    {
        Eq("run", "hp", Int(o, "hp"), _player.Creature.CurrentHp);
        Eq("run", "max_hp", Int(o, "max_hp"), _player.Creature.MaxHp);
        if (o.TryGetProperty("gold", out _)) Eq("run", "gold", Int(o, "gold"), _player.Gold);
    }

    static object Diff(List<string> exp, List<string> got)
    {
        var e = new List<string>(exp); var g = new List<string>(got);
        foreach (var x in exp) if (g.Remove(x)) e.Remove(x);
        return new { only_game = e, only_sim = g };
    }

    // ---------- rooms ----------

    /// <summary>The probe offers an out-of-combat potion as a non-combat room starts (RunServe.HandleRoomAsync).</summary>
    public async Task OnRoomEnteredAsync(Sts2Sim.Core.Rooms.AbstractRoom room)
    {
        if (room is Sts2Sim.Core.Rooms.CombatRoom || Cursor >= _steps.Length || Kind(Step) != "potion_ooc") return;
        var s = Step;
        if (ObsDiff.On) ObsDiff.Check("potion_ooc", s, _player);
        var c = Chosen(s);
        Cursor++;
        if (Str(c, "kind") != "drink") { LastAction = "potion hold"; return; }
        var potion = PotionState.Held(_player)[Int(c, "index")];
        var target = potion.TargetType is Sts2Sim.Core.Entities.Cards.TargetType.Self or Sts2Sim.Core.Entities.Cards.TargetType.AnyPlayer
            or Sts2Sim.Core.Entities.Cards.TargetType.AnyAlly ? _player.Creature : null;
        LastAction = $"potion drink {potion.Id.Entry}";
        await Sts2Sim.Core.Commands.PotionCmd.Use(potion, _player, target);
    }

    // ---------- map ----------

    public Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> options)
    {
        var s = Next("travel");
        _prompt.Clear();   // the probe clears it as the next room starts
        var exp = s.GetProperty("legal").EnumerateArray().Select(c => $"{Int(c, "col")},{Int(c, "row")}").OrderBy(x => x).ToList();
        var got = options.Select(p => $"{p.coord.col},{p.coord.row}").OrderBy(x => x).ToList();
        if (!exp.SequenceEqual(got)) throw new Divergence("map", "choices", exp, got);
        var c = Chosen(s);
        int col = Int(c, "col"), row = Int(c, "row");
        Done($"travel {col},{row} {Str(c, "point_type")}");
        return Task.FromResult(options.First(p => p.coord.col == col && p.coord.row == row));
    }

    // ---------- combat ----------

    public static string? TraceSeed = Environment.GetEnvironmentVariable("TRACE_SEED");
    public string Seed = "";

    public Task<CombatDecision> ChooseCombatActionAsync(CombatState state)
    {
        var s = Next("combat", check: TraceSeed != Seed);
        var o = s.GetProperty("obs");
        if (TraceSeed == Seed)
        {
            var g = o.GetProperty("enemies").EnumerateArray().Select(e => $"{Str(e, "monster")} {Int(e, "hp")} b{Int(e, "block")} [{string.Join(",", e.GetProperty("powers").EnumerateArray().Select(p => Str(p, "power") + ":" + Int(p, "amount")))}]");
            var c0 = Chosen(s);
            Console.Error.WriteLine($"step {Cursor} r{Int(o, "round")} GAME hp {Int(o.GetProperty("player"), "hp")} b{Int(o.GetProperty("player"), "block")} e{Int(o.GetProperty("player"), "energy")} | {string.Join(" | ", g)}");
            Console.Error.WriteLine("        UPGRADED draw=" + string.Join(",", _player.PlayerCombatState!.DrawPile.Cards.Where(c => c.CurrentUpgradeLevel > 0).Select(c => c.Id.Entry))
                + " | game draw=" + string.Join(",", o.GetProperty("draw_pile").EnumerateArray().Where(c => Int(c, "up") > 0).Select(c => Str(c, "card") + "x" + Int(c, "n"))));
            Console.Error.WriteLine("        HAND " + string.Join(", ", _player.PlayerCombatState!.Hand.Cards.Select(c => c.Id.Entry + $"({c.EnergyCost})" + (c.CurrentUpgradeLevel > 0 ? "+" : "") + (c.Enchantments.Count > 0 ? $"~{c.Enchantments[0].Id.Entry}:{c.Enchantments[0].Magnitude}/{c.Enchantments[0].Status}" : ""))));
            Console.Error.WriteLine($"        SIM  {SimCombatSummary()}  b{_player.Creature.Block} e{_player.PlayerCombatState!.Energy} [{string.Join(",", _player.Creature.Powers.Select(p => p.Id.Entry + ":" + p.Amount))}]  -> {Str(c0, "kind")} {Str(c0, "card")} t{Int(c0, "target", -1)}");
            CheckRun(o);
            CheckCombat(o, state);
        }
        else CheckCombat(o, state);
        var c = Chosen(s);
        var kind = Str(c, "kind");
        var alive = state.Enemies.Where(e => e.IsAlive).ToList();
        if (kind == "end_turn") { Done("end_turn"); return Task.FromResult<CombatDecision>(new CombatDecision.EndTurn()); }
        var pcs = _player.PlayerCombatState!;
        if (kind == "play")
        {
            var card = pcs.Hand.Cards[Int(c, "hand")];
            if (card.Id.Entry != Str(c, "card")) throw new Divergence("combat", "play_card", Str(c, "card"), card.Id.Entry);
            var target = Target(o, Int(c, "target", -1), alive);
            Done($"play {card.Id.Entry}" + (target != null ? $" -> {alive.IndexOf(target)}" : ""));
            return Task.FromResult<CombatDecision>(new CombatDecision.PlayCard(card, target));
        }
        if (kind == "use_potion")
        {
            // "hand" indexes Player.Potions (the filled slots, Potions.cs)
            var potions = _player.PotionSlots.Where(p => p != null).ToList();
            var slot = Int(c, "hand");
            if (slot >= potions.Count) throw new Divergence("combat", "potion_slot", slot, potions.Count);
            var p = potions[slot]!;
            if (p.Id.Entry != Str(c, "potion")) throw new Divergence("combat", "potion", Str(c, "potion"), p.Id.Entry);
            var target = Target(o, Int(c, "target", -1), alive);
            // the probe passes no target for a potion aimed at the player (the game defaults to its owner)
            if (target == null && p.TargetType is Sts2Sim.Core.Entities.Cards.TargetType.Self or Sts2Sim.Core.Entities.Cards.TargetType.AnyPlayer or Sts2Sim.Core.Entities.Cards.TargetType.AnyAlly)
                target = _player.Creature;
            Done($"potion {p.Id.Entry}" + (target != null ? $" -> {alive.IndexOf(target)}" : ""));
            return Task.FromResult<CombatDecision>(new CombatDecision.UsePotion(p, target));
        }
        throw new Divergence("flow", "combat_choice_kind", kind, "play/use_potion/end_turn");
    }

    /// <summary>The probe's target is an index into the game's enemy list (dead ones included); the sim's is a
    /// creature. Mapped through the order of the living.</summary>
    static Creature? Target(JsonElement obs, int t, List<Creature> alive)
    {
        if (t < 0) return null;
        var all = obs.GetProperty("enemies").EnumerateArray().ToList();
        int rank = all.Take(t).Count(e => e.GetProperty("alive").GetBoolean());
        if (rank >= alive.Count) throw new Divergence("combat", "target", t, $"{alive.Count} alive");
        return alive[rank];
    }

    void CheckCombat(JsonElement o, CombatState state)
    {
        var pl = o.GetProperty("player");
        var pcs = _player.PlayerCombatState!;
        Eq("combat", "round", Int(o, "round"), state.RoundNumber);
        Eq("combat", "hp", Int(pl, "hp"), _player.Creature.CurrentHp);
        Eq("combat", "max_hp", Int(pl, "max_hp"), _player.Creature.MaxHp);
        Eq("combat", "block", Int(pl, "block"), _player.Creature.Block);
        Eq("combat", "energy", Int(pl, "energy"), pcs.Energy);
        // with enchantments: the fight's copies must carry the deck's (and any gained in the fight)
        var expHand = o.GetProperty("hand").EnumerateArray().Select(x => Str(x, "card") + (Int(x, "upgrade") > 0 ? "+" : "")
            + (Int(x, "ench_idx") == 0 ? "" : $"~{EnchName(Int(x, "ench_idx"))}:{Int(x, "ench_amount")}")).ToList();
        var gotHand = pcs.Hand.Cards.Select(x => x.Id.Entry + (x.CurrentUpgradeLevel > 0 ? "+" : "")
            + (x.Enchantments.Count == 0 ? "" : $"~{x.Enchantments[0].Id.Entry}:{(int)x.Enchantments[0].Magnitude}")).ToList();
        // pile order (recorded with --probe-pile-order): shuffles sort first, and List.Sort leaves equal cards in an
        // order that depends on the input order, so a draw-order difference starts at the first pile-order difference
        foreach (var (key, pile) in new[] { ("discard_order", pcs.DiscardPile), ("draw_order", pcs.DrawPile) })
        {
            if (!o.TryGetProperty(key, out var order)) continue;
            var exp = order.EnumerateArray().Select(x => x.GetString()!).ToList();
            var got = pile.Cards.Select(x => x.Id.Entry + (x.CurrentUpgradeLevel > 0 ? "+" + x.CurrentUpgradeLevel : "")
                + (x.Enchantments.Count == 0 ? "" : $"~{x.Enchantments[0].Id.Entry}:{(int)x.Enchantments[0].Magnitude}")).ToList();
            if (!exp.SequenceEqual(got)) throw new Divergence("combat", key, exp, got);
        }
        if (!expHand.SequenceEqual(gotHand)) throw new Divergence("combat", "hand", expHand, gotHand);
        // potion belt: which potion sits in which slot (the agent picks potions by slot)
        if (pl.TryGetProperty("potion_slots", out var ps))
        {
            // the probe lists Player.Potions (the filled slots, in slot order)
            var expPot = ps.EnumerateArray().Select(x => Str(x, "potion")).ToList();
            var gotPot = _player.PotionSlots.Where(x => x != null).Select(x => x!.Id.Entry).ToList();
            if (!expPot.SequenceEqual(gotPot)) throw new Divergence("combat", "potions", expPot, gotPot);
        }
        Eq("combat", "draw_pile", Int(o, "draw_count"), pcs.DrawPile.Cards.Count);
        Eq("combat", "discard_pile", Int(o, "discard_count"), pcs.DiscardPile.Cards.Count);
        Eq("combat", "exhaust_pile", Int(o, "exhaust_count"), pcs.ExhaustPile.Cards.Count);
        var expEn = o.GetProperty("enemies").EnumerateArray().Where(e => e.GetProperty("alive").GetBoolean())
            .Select(e => $"{Str(e, "monster")} {Int(e, "hp")}/{Int(e, "max_hp")} b{Int(e, "block")}").ToList();
        var gotEn = state.Enemies.Where(e => e.IsAlive)
            .Select(e => $"{MonsterId(e)} {e.CurrentHp}/{e.MaxHp} b{e.Block}").ToList();
        if (!expEn.SequenceEqual(gotEn)) throw new Divergence("combat", "enemies", expEn, gotEn);
        var expPw = Powers(pl.GetProperty("powers"));
        var gotPw = _player.Creature.Powers.Select(p => $"{p.Id.Entry}:{p.Amount}").OrderBy(x => x, StringComparer.Ordinal).ToList();
        if (!expPw.SequenceEqual(gotPw)) throw new Divergence("combat", "player_powers", Diff(expPw, gotPw), "");
        var enemiesObs = o.GetProperty("enemies").EnumerateArray().Where(e => e.GetProperty("alive").GetBoolean()).ToList();
        var aliveSim = state.Enemies.Where(e => e.IsAlive).ToList();
        for (int i = 0; i < enemiesObs.Count; i++)
        {
            var ep = Powers(enemiesObs[i].GetProperty("powers"));
            var gp = aliveSim[i].Powers.Select(p => $"{p.Id.Entry}:{p.Amount}").OrderBy(x => x, StringComparer.Ordinal).ToList();
            if (!ep.SequenceEqual(gp)) throw new Divergence("combat", $"enemy_powers {Str(enemiesObs[i], "monster")}", Diff(ep, gp), "");
        }
    }

    static List<string> Powers(JsonElement arr) =>
        arr.EnumerateArray().Select(p => $"{Str(p, "power")}:{Int(p, "amount")}").OrderBy(x => x, StringComparer.Ordinal).ToList();

    static string MonsterId(Creature e) => e.Monster?.Id.Entry ?? e.ToString() ?? "";

    // ---------- events ----------

    public Task<EventOption> ChooseEventOptionAsync(IReadOnlyList<EventOption> options)
    {
        if (TraceSeed == Seed && _player.RunState.CurrentRoom is Sts2Sim.Core.Rooms.EventRoom { Event: Sts2Sim.Core.Models.Events.RelicTrader rt })
            Console.Error.WriteLine("TRADER owned=" + string.Join(",", rt.OwnedRelics.Select(r => r.Id.Entry)) + " new=" + string.Join(",", rt.NewRelics.Select(r => r.Id.Entry)));
        var s = Next("event");
        if (_player.RunState.CurrentRoom is Sts2Sim.Core.Rooms.EventRoom { Event: { } shown })
            ObsDiff.CheckLegal("event", s, _ => new EventOptions(ObsDiff.Data).Build(shown, _player));
        var exp = s.GetProperty("legal").EnumerateArray().Select(o => Str(o, "key")).ToList();
        var open = options.Where(o => !o.IsLocked).ToList();
        var got = open.Select(o => o.Key).ToList();
        if (!exp.Select(Tail).SequenceEqual(got.Select(Tail)) && !exp.Select(PageTail).SequenceEqual(got.Select(Tail)))
            throw new Divergence("event", "options " + Str(s.GetProperty("legal")[0], "event"), exp, got);
        int k = s.GetProperty("a").GetInt32();
        _prompt.ChoicePurpose = "event:" + Str(Chosen(s), "key");
        Done($"event {Tail(got[k])}");
        return Task.FromResult(open[k]);
    }

    // "EVENT.pages.X.options.NAME_2" -> "name"; a custom label (Doll Room's "Mr. Struggles") -> "mrstruggles"
    // "TRIAL.pages.NOBLE.options.GUILTY" -> "nobleguilty" (the sim names some later-page options page_option)
    static string PageTail(string key)
    {
        var parts = key.Split('.');
        return parts.Length >= 5 && parts[1] == "pages" ? Tail(parts[2] + "_" + parts[^1]) : Tail(key);
    }

    static string Tail(string key)
    {
        var last = key.Contains(".pages.") ? key.Split('.')[^1] : key;
        last = System.Text.RegularExpressions.Regex.Replace(last, "_[0-9]+$", "");
        return System.Text.RegularExpressions.Regex.Replace(last, "[^A-Za-z0-9]", "").ToLowerInvariant();
    }

    public Task<CustomEventDecision> ChooseCustomEventActionAsync(EventModel @event)
    {
        switch (@event)
        {
            // The probe's crystal sphere (--probe-real-rules) divines the first hidden cell, x then y, with the
            // default (big) tool; no decision is recorded.
            case Sts2Sim.Core.Models.Events.CrystalSphere { Game: { } g }:
                for (int x = 0; x < g.Width; x++)
                    for (int y = 0; y < g.Height; y++)
                        if (g.IsHidden(x, y)) { LastAction = $"sphere {x},{y} (auto)"; return Task.FromResult<CustomEventDecision>(new CustomEventDecision.RevealSphere(x, y, true)); }
                break;
            // The fake merchant has no options headless: the probe leaves without buying or throwing a potion.
            case Sts2Sim.Core.Models.Events.FakeMerchant:
                LastAction = "fake merchant leave (auto)";
                return Task.FromResult<CustomEventDecision>(new CustomEventDecision.Leave());
        }
        throw new Divergence("unsupported", "custom_event " + @event.Id.Entry,
                             Cursor < _steps.Length ? Kind(Step) : "end", "custom event decision");
    }

    // ---------- rest site ----------

    public Task<RestSiteDecision> ChooseRestSiteActionAsync(Player player, IReadOnlyList<RestSiteDecision> candidates)
    {
        var s = Next("rest");
        ObsDiff.CheckLegal("rest", s, _ => LegalActions.Rest(candidates));
        var expOpts = s.GetProperty("legal").EnumerateArray().Select(o => Str(o, "option").ToLowerInvariant()).Where(x => x != "leave").Distinct().OrderBy(x => x).ToList();
        var gotOpts = candidates.Where(c => c.IsEnabled).Select(c => c.OptionId.ToLowerInvariant()).Distinct().OrderBy(x => x).ToList();
        if (!expOpts.SequenceEqual(gotOpts)) throw new Divergence("rest", "options", expOpts, gotOpts);
        var opt = Str(Chosen(s), "option").ToLowerInvariant();
        if (opt == "leave") throw new Divergence("unsupported", "rest_leave", "LEAVE", "sim has no leave");
        _prompt.ChoicePurpose = "rest:" + Str(Chosen(s), "option");
        Done($"rest {opt}");
        if (opt == "smith")
        {
            var card = ReadSelectedCard(_player.Deck.Cards.Where(c => c.IsUpgradable).ToList(), "rest smith", "upgrade");
            var pick = candidates.OfType<RestSiteDecision.Smith>().FirstOrDefault(c => ReferenceEquals(c.Card, card))
                       ?? throw new Divergence("rest", "smith_card", card.Id.Entry, "no Smith candidate");
            return Task.FromResult<RestSiteDecision>(pick);
        }
        var d = candidates.FirstOrDefault(c => c.IsEnabled && c.OptionId.ToLowerInvariant() == opt)
                ?? throw new Divergence("rest", "option", opt, string.Join(",", candidates.Select(c => c.OptionId)));
        return Task.FromResult(d);
    }

    /// <summary>A single-card prompt that the sim folds into the decision raising it (rest SMITH, shop removal):
    /// the next recorded card_select names the card, as an index into <paramref name="pool"/> (the probe's
    /// Remaining, in deck order).</summary>
    CardModel ReadSelectedCard(List<CardModel> pool, string what, string mode)
    {
        var s = Next("card_select");
        _prompt.Note(mode);
        ObsDiff.CheckLegal("card_select", s, l => l.CardSelect(pool, _prompt, canFinish: false));
        _prompt.Clear();
        _enchantPrompt = s.GetProperty("legal").EnumerateArray().Any(x => Str(x, "purpose").StartsWith("enchant"));
        var exp = s.GetProperty("legal").EnumerateArray().Where(x => Str(x, "kind") == "select_card").Select(x => Str(x, "id") + CardTail(x)).ToList();
        var got = pool.Select(c => c.Id.Entry + SimTail(c)).ToList();
        if (!exp.SequenceEqual(got)) throw new Divergence("select", what + " candidates", exp, got);
        var c = Chosen(s);
        if (Str(c, "kind") != "select_card") throw new Divergence("unsupported", what + " cancelled", Str(c, "kind"), "");
        Done($"{what} {Str(c, "id")}");
        return pool[Int(c, "index")];
    }

    // ---------- shop ----------

    public Task<ShopDecision> ChooseShopActionAsync(MerchantInventory inventory, Player player)
    {
        // The probe leaves without asking when nothing is affordable, and after a purchase the game
        // refused (a potion with a full belt): the recorded run has moved on.
        if (PeekKind() is { } pk && pk != "shop")
        {
            LastAction = "shop leave (not asked)";
            return Task.FromResult<ShopDecision>(new ShopDecision.Leave());
        }
        var s = Next("shop");
        ObsDiff.CheckLegal("shop", s, l => l.Shop(inventory, player));
        if (TraceSeed == Seed)
            Console.Error.WriteLine("SHOP " + string.Join(" | ", inventory.Cards.Select(e => $"{e.Card.Id.Entry} ench[{string.Join(",", e.Card.Enchantments.Select(x => x.Id.Entry + ":" + x.Magnitude))}] bought={e.Purchased}")) + $" relics=[{string.Join(",", player.Relics.Select(r => r.Id.Entry))}]");
        // the probe offers only affordable entries, plus leave
        var exp = s.GetProperty("legal").EnumerateArray().Where(o => Str(o, "kind") != "leave")
            .Select(o => $"{Str(o, "kind")}:{Str(o, "id")}:{Int(o, "cost")}").OrderBy(x => x, StringComparer.Ordinal).ToList();
        var got = new List<string>();
        foreach (var e in inventory.Cards.Where(e => !e.Purchased && e.Price <= player.Gold)) got.Add($"card:{e.Card.Id.Entry}:{e.Price}");
        foreach (var e in inventory.Relics.Where(e => !e.Purchased && e.Price <= player.Gold)) got.Add($"relic:{e.Relic.Id.Entry}:{e.Price}");
        foreach (var e in inventory.Potions.Where(e => !e.Purchased && e.Price <= player.Gold)) got.Add($"potion:{e.Potion.Id.Entry}:{e.Price}");
        if (inventory.CardRemoval is { Purchased: false } cr && cr.Price <= player.Gold) got.Add($"remove_card:{RemoveId(s)}:{cr.Price}");
        got.Sort(StringComparer.Ordinal);
        if (!exp.SequenceEqual(got)) throw new Divergence("shop", "offers", Diff(exp, got), "");
        var c = Chosen(s);
        var kind = Str(c, "kind"); var id = Str(c, "id");
        if (kind != "leave") _prompt.ChoicePurpose = "shop:" + kind;
        Done($"shop {kind} {id}");
        switch (kind)
        {
            case "leave": return Task.FromResult<ShopDecision>(new ShopDecision.Leave());
            case "card": return Task.FromResult<ShopDecision>(new ShopDecision.BuyCard(inventory.Cards.First(e => !e.Purchased && e.Card.Id.Entry == id)));
            case "relic": return Task.FromResult<ShopDecision>(new ShopDecision.BuyRelic(inventory.Relics.First(e => !e.Purchased && e.Relic.Id.Entry == id)));
            case "potion": return Task.FromResult<ShopDecision>(new ShopDecision.BuyPotion(inventory.Potions.First(e => !e.Purchased && e.Potion.Id.Entry == id)));
            case "remove_card":
                // the game's removal prompt lists curses first (CardSelectCmd.FromDeckForRemoval)
                var card = ReadSelectedCard(player.Deck.Cards.Where(x => x.IsRemovable)
                    .OrderBy(x => x.Type == Sts2Sim.Core.Entities.Cards.CardType.Curse ? 0 : 1).ToList(), "shop remove", "remove");
                return Task.FromResult<ShopDecision>(new ShopDecision.BuyCardRemoval(card));
        }
        throw new Divergence("shop", "choice_kind", kind, "");
    }

    static string RemoveId(JsonElement s) =>
        s.GetProperty("legal").EnumerateArray().Where(o => Str(o, "kind") == "remove_card").Select(o => Str(o, "id")).FirstOrDefault() ?? "";

    // ---------- rewards ----------

    public Task<RewardDecision> ChooseRewardActionAsync(RewardsSet rewards)
    {
        if (TraceSeed == Seed)
            Console.Error.WriteLine($"REWARDS gold={rewards.Gold.Amount}(resolved={rewards.Gold.IsResolved}) potion={rewards.Potion?.Potion?.Id.Entry} relic={rewards.Relic?.Relic?.Id.Entry} extras=[{string.Join(",", rewards.ExtraRewards.Select(x => x is Sts2Sim.Core.Rewards.GoldReward g ? "gold:" + g.Amount : x is Sts2Sim.Core.Rewards.RelicReward rr ? "relic:" + rr.Relic?.Id.Entry : x.GetType().Name))}]");
        // The probe takes rewards in the game's list order: Reward.RewardsSetIndex (gold 1, potion 2, relic 3,
        // special card 4, card 5, card removal 7), ties in insertion order (room rewards, then extras).
        // an extra already attempted that stayed open (a potion with a full belt, e.g. Cauldron's five) is left
        // behind, as in the game; the probe moves on without a decision
        foreach (var x in rewards.ExtraRewards)
            if (!x.IsResolved && _rewardDone.Contains(x))
                return Task.FromResult<RewardDecision>(new RewardDecision.ResolveExtra(x, Skip: true));
        // The main gold, potion and relic sort with the extras by game index (the game's List.Sort is an insertion sort at
        // this size, so ties keep list order: the room's rewards, then hook-added ones). Taking a relic before an extra
        // gold changed the gold with Bowler Hat (replay seed SIMREF_3817).
        var pending = new List<(int Index, Reward Reward, bool Main)>();
        if (!rewards.Gold.IsResolved) pending.Add((1, rewards.Gold, true));
        if (rewards.Potion is { IsResolved: false } && !_rewardDone.Contains(rewards.Potion)) pending.Add((2, rewards.Potion, true));
        if (rewards.Relic is { IsResolved: false }) pending.Add((3, rewards.Relic, true));
        if (!rewards.Card.IsResolved && rewards.Card.Options.Count > 0 && !_rewardDone.Contains(rewards.Card))
            pending.Add((5, rewards.Card, true));
        foreach (var x in rewards.ExtraRewards)
            if (!x.IsResolved && !_rewardDone.Contains(x)) pending.Add((GameRewardIndex(x), x, false));
        if (pending.Count > 0)
        {
            var next = pending.Select((p, n) => (p, n)).OrderBy(t => t.p.Index).ThenBy(t => t.n).First().p;
            if (next.Main && ReferenceEquals(next.Reward, rewards.Gold)) return Task.FromResult<RewardDecision>(new RewardDecision.TakeGold());
            if (next.Main && ReferenceEquals(next.Reward, rewards.Relic)) return Task.FromResult<RewardDecision>(new RewardDecision.TakeRelic());
            _rewardDone.Add(next.Reward);
            if (next.Main && ReferenceEquals(next.Reward, rewards.Potion)) return Task.FromResult<RewardDecision>(new RewardDecision.TakePotion());
            if (next.Main) return Task.FromResult(CardReward(rewards.Card, extra: null));
            if (next.Reward is CardReward cr && cr.Options.Count > 0) return Task.FromResult(CardReward(cr, next.Reward));
            return Task.FromResult<RewardDecision>(new RewardDecision.ResolveExtra(next.Reward, Skip: false));
        }
        return Task.FromResult<RewardDecision>(new RewardDecision.Done());
    }

    static int GameRewardIndex(Reward r) => r switch
    {
        Sts2Sim.Core.Rewards.GoldReward => 1,
        Sts2Sim.Core.Rewards.PotionReward => 2,
        Sts2Sim.Core.Rewards.RelicReward => 3,
        Sts2Sim.Core.Rewards.SpecialCardReward => 4,
        Sts2Sim.Core.Rewards.CardReward => 5,
        Sts2Sim.Core.Rewards.CardRemovalReward => 7,
        _ => 6,
    };

    readonly HashSet<object> _rerolled = new(ReferenceEqualityComparer.Instance);

    RewardDecision CardReward(CardReward reward, Reward? extra)
    {
        if (_rerolled.Remove(reward))
        {
            LastAction = "reward skip after reroll (probe)";
            return extra != null ? new RewardDecision.ResolveExtra(extra) : new RewardDecision.SkipCard();
        }
        var s = Next("card_reward");
        ObsDiff.CheckLegal("card_reward", s, l => l.CardReward(reward));
        var exp = s.GetProperty("legal").EnumerateArray().Where(x => Str(x, "kind") == "card").Select(x => Str(x, "id") + (Int(x, "upgrade") > 0 ? "+" : "")).ToList();
        var got = reward.Options.Select(c => c.Id.Entry + (c.CurrentUpgradeLevel > 0 ? "+" : "")).ToList();
        if (!exp.SequenceEqual(got)) throw new Divergence("reward", "card_options", exp, got);
        var expAlt = s.GetProperty("legal").EnumerateArray().Where(x => Str(x, "kind") == "alt").Select(x => Str(x, "id").ToLowerInvariant()).OrderBy(x => x).ToList();
        var gotAlt = reward.Alternatives.Select(a => a.OptionId.ToLowerInvariant()).Append("skip").Distinct().OrderBy(x => x).ToList();
        if (!expAlt.Append("skip").Distinct().OrderBy(x => x).SequenceEqual(gotAlt)) throw new Divergence("reward", "card_alternatives", expAlt, gotAlt);
        var c = Chosen(s);
        if (Str(c, "kind") == "card")
        {
            var card = reward.Options[Int(c, "index")];
            Done($"reward take {card.Id.Entry}");
            return extra != null ? new RewardDecision.ResolveExtra(extra, card) : new RewardDecision.TakeCard(card);
        }
        var alt = Str(c, "id");
        Done($"reward {alt}");
        if (alt.Equals("skip", StringComparison.OrdinalIgnoreCase))
            return extra != null ? new RewardDecision.ResolveExtra(extra) : new RewardDecision.SkipCard();   // extra: no card = skip
        var a = reward.Alternatives.First(x => x.OptionId.Equals(alt, StringComparison.OrdinalIgnoreCase));
        // an alternative that leaves the reward open (REROLL) brings the card choice back. The probe cannot
        // ask again there (the game's card selector is synchronous): it skips the rerolled cards.
        _rewardDone.Remove(reward);
        if (extra != null) _rewardDone.Remove(extra);
        _rerolled.Add(reward);
        return new RewardDecision.SelectCardAlternative(reward, a);
    }

    // ---------- card prompts ----------

    Task<IReadOnlyList<CardModel>> ICardSelectionDecisionSource.ChooseCardsAsync(CardSelectionRequest request)
    {
        // "choose a bundle" (Scroll Boxes): the headless game (TestMode) takes the first bundle without asking
        if (request.IsBundleSelection) { LastAction = "bundle 0 (auto)"; return Task.FromResult<IReadOnlyList<CardModel>>(new[] { request.Candidates[0] }); }
        _prompt.Note(request);
        // in combat the prompt arrives as combat decisions whose legal list is select_card/select_done
        bool inCombat = _player.PlayerCombatState != null && request.IsLiveCombatSelection;
        var remaining = request.Candidates.ToList();
        var picked = new List<CardModel>();
        while (picked.Count < request.MaxCount && remaining.Count > 0)
        {
            var s = inCombat ? Next("combat", check: false) : Next("card_select");
            if (inCombat) ObsDiff.CheckLegal("combat_select", s, l => l.CombatSelect(remaining, picked.Count, request.MinCount, request.MaxCount));
            else ObsDiff.CheckLegal("card_select", s, l => l.CardSelect(remaining, _prompt, picked.Count >= request.MinCount));
            var legal = s.GetProperty("legal").EnumerateArray().ToList();
            if (!legal.All(x => Str(x, "kind") is "select_card" or "select_done"))
                throw new Divergence("select", "not_a_prompt", Kind(s), $"select {request.MinCount}-{request.MaxCount} of {request.Candidates.Count}");
            // id, upgrade and enchantment: identical cards (four Defends) must line up one to one, or a pick by
            // index takes a different copy (an enchanted Defend removed instead of a plain one)
            // no enchantment info in the prompt (fight prompts), or an enchant preview: compare ids only
            _enchantPrompt = legal.Any(x => Str(x, "purpose").StartsWith("enchant") || (Str(x, "kind") == "select_card" && !x.TryGetProperty("ench_idx", out _)));
            var exp = legal.Where(x => Str(x, "kind") == "select_card").Select(x => (Str(x, "id") is { Length: > 0 } id ? id : Str(x, "card")) + CardTail(x)).ToList();
            var got = remaining.Select(c => c.Id.Entry + SimTail(c)).ToList();
            if (!exp.SequenceEqual(got)) throw new Divergence("select", "candidates", exp, got);
            var c = Chosen(s);
            if (Str(c, "kind") == "select_done") { Done("select done"); break; }
            int ix = c.TryGetProperty("index", out _) ? Int(c, "index") : Int(c, "hand");   // combat prompts carry it as "hand"
            var card = remaining[ix];
            remaining.RemoveAt(ix);
            picked.Add(card);
            Done($"select {card.Id.Entry}");
        }
        if (!inCombat) _prompt.Clear();   // the probe clears it once a run prompt is answered
        return Task.FromResult<IReadOnlyList<CardModel>>(picked);
    }
}

static class Program
{
    static async Task<int> Main(string[] args)
    {
        ModelDb.Init(ContentRegistry.AllTypes);
        if (Environment.GetEnvironmentVariable("DUMP_CARDS") is { } dumpPath)
        {
            // card metadata for an audit against the decompiled game (sim/tools)
            using var w = new StreamWriter(dumpPath);
            foreach (var c in ModelDb.All<CardModel>())
                w.WriteLine($"{c.GetType().Name}\t{c.Type}\t{c.Rarity}\t{c.TargetType}\t{c.EnergyCost}");
            return 0;
        }
        using var outw = new StreamWriter(args[1]);
        int n = 0, clean = 0;
        foreach (var line in File.ReadLines(args[0]))
        {
            using var doc = JsonDocument.Parse(line);
            var r = doc.RootElement;
            string seed = r.GetProperty("seed").GetString()!, ch = r.GetProperty("character").GetString()!;
            int asc = r.GetProperty("ascension").GetInt32();
            IReadOnlyList<ActDefinition> acts = Environment.GetEnvironmentVariable("RANDOM_ACTS") != null
                ? ActDefinition.GetRandomList(seed)
                : new ActDefinition[] { new Sts2Sim.Core.Content.Acts.Overgrowth(), new Sts2Sim.Core.Content.Acts.Hive(), new Sts2Sim.Core.Content.Acts.Glory() };
            var run = new RunState(seed, acts, ascensionLevel: asc);
            CharacterModel c = ch.ToUpperInvariant() switch
            {
                "IRONCLAD" => ModelDb.Character<Ironclad>(), "SILENT" => ModelDb.Character<Silent>(),
                "DEFECT" => ModelDb.Character<Defect>(), "REGENT" => ModelDb.Character<Regent>(),
                _ => ModelDb.Character<Necrobinder>(),
            };
            var player = Player.CreateForNewRun(c, run);
            run.AddPlayer(player);
            var src = new ProbeReplaySource(r.GetProperty("steps"), player) { Seed = seed };
            if (ProbeReplaySource.TraceSeed != null && ProbeReplaySource.TraceSeed != seed) continue;
            var outc = r.GetProperty("result").GetProperty("outcome").GetString();
            src.RecordedCut = outc is not ("player_dead" or "run_complete");
            var driver = new RunDriver(run, src, useAvailablePotions: false);
            var steps = r.GetProperty("steps");
            int total = steps.GetArrayLength();
            var res0 = r.GetProperty("result");
            string recOutcome = res0.GetProperty("outcome").GetString() ?? "";
            bool recWon = res0.GetProperty("won").GetBoolean();
            string act1 = acts[0].GetType().Name;
            object rec;
            string Ctx() => src.Cursor < total ? CtxOf(steps[src.Cursor]) : "";
            try
            {
                var res = await driver.RunAsync(maxFloors: 300);
                if (src.Cursor < total)
                    rec = new { seed, ch, act1, status = "divergence", kind = "flow", field = "run_ended_early", step = src.Cursor, total, expected = steps[src.Cursor].GetProperty("kind").GetString(), got = $"sim run ended (won={res.Won}, hp={res.FinalPlayerHp})", last = src.LastAction, at = Ctx() };
                else if (recOutcome is not ("player_dead" or "run_complete"))
                    rec = new { seed, ch, act1, status = "probe_cut", outcome = recOutcome, step = src.Cursor, total, got = $"won={res.Won} hp={res.FinalPlayerHp}" };
                else if (res.Won != recWon)
                    rec = new { seed, ch, act1, status = "divergence", kind = "outcome", field = "won", step = src.Cursor, total, expected = recWon.ToString(), got = res.Won.ToString(), last = src.LastAction };
                else { rec = new { seed, ch, act1, status = "match", step = src.Cursor, total }; clean++; }
            }
            catch (Divergence d)
            {
                rec = new { seed, ch, act1, status = d.Kind == "unsupported" ? "unsupported" : d.Kind == "cut" ? "probe_cut" : "divergence", kind = d.Kind, field = d.Field, step = src.Cursor, total, expected = d.Expected, got = d.Got, last = src.LastAction, at = Ctx() };
            }
            catch (Exception e)
            {
                var msg = e.GetType().Name + ": " + e.Message;
                rec = new { seed, ch, act1, status = "sim_exception", step = src.Cursor, total, error = msg.Substring(0, Math.Min(300, msg.Length)), where = e.StackTrace?.Split('\n').FirstOrDefault()?.Trim(), last = src.LastAction, at = Ctx() };
            }
            outw.WriteLine(JsonSerializer.Serialize(rec));
            n++;
        }
        Console.WriteLine($"runs {n}, fully matching {clean}");
        if (ObsDiff.On) ObsDiff.Print();
        return 0;
    }

    /// <summary>Where a recorded decision sits: kind, act, floor (and the encounter in a fight).</summary>
    static string CtxOf(JsonElement s)
    {
        var o = s.GetProperty("obs");
        string k = s.GetProperty("kind").GetString() ?? "";
        if (o.ValueKind != JsonValueKind.Object) return k;
        string Get(string name) => o.TryGetProperty(name, out var v) ? v.ToString() : "";
        return $"{k} act {Get("act")} floor {Get("total_floor")} {Get("encounter")}".Trim();
    }
}
