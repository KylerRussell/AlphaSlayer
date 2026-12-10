using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Runs;

namespace AlphaSlayer.SimObs;

/// <summary>The probe's legal action lists, built from sim state, with the probe's dictionaries (LegalAction.ToDict,
/// RunAction.ToDict, ...), so the policy sees the same actions in the same order.</summary>
public sealed class LegalActions(ObsBuilder b)
{
    private GameData G => b.Data;

    /// <summary>A combat action (the probe's LegalAction) with what applying it needs.</summary>
    public sealed record CombatAction(string Kind, int HandIndex, int TargetIndex, CardModel? Card, PotionModel? Potion,
        Creature? Target, Dictionary<string, object> Dict);

    /// <summary>The probe's Obs.LegalActions outside a card prompt: each hand card at each hittable enemy it can
    /// target, else untargeted when playable (a single-target card with no target is not offered: real rules);
    /// then the potions the gate allows; then end turn.</summary>
    public List<CombatAction> Combat(Player player, CombatState combat, PotionGate gate)
    {
        var actions = new List<CombatAction>();
        PlayerCombatState? pcs = player.PlayerCombatState;
        if (pcs == null) return actions;
        var hand = pcs.Hand.Cards.ToList();
        var enemies = combat.Enemies.ToList();
        for (int h = 0; h < hand.Count; h++)
        {
            CardModel card = hand[h];
            bool targeted = false;
            for (int t = 0; t < enemies.Count; t++)
            {
                if (!enemies[t].IsHittable || !CanPlayTargeting(card, enemies[t])) continue;
                targeted = true;
                actions.Add(Play(h, t, card, enemies[t]));
            }
            if (!targeted && card.CanPlay(out _) && card.TargetType != TargetType.AnyEnemy)
                actions.Add(Play(h, -1, card, null));
        }
        if (gate.Enabled)
        {
            var potions = PotionState.Held(player);
            for (int slot = 0; slot < potions.Count; slot++)
            {
                PotionModel p = potions[slot];
                if (!PotionState.IsUsableNow(p, player, inCombat: true) || gate.IsGated(slot)) continue;
                bool targeted = false;
                for (int t = 0; t < enemies.Count; t++)
                {
                    if (!enemies[t].IsAlive || !PotionState.IsValidTarget(p, enemies[t])) continue;
                    targeted = true;
                    actions.Add(UsePotion(slot, t, p, enemies[t]));
                }
                if (!targeted && (PotionState.IsValidTarget(p, null) || PotionState.IsValidTarget(p, player.Creature)))
                    actions.Add(UsePotion(slot, -1, p, null));
            }
        }
        actions.Add(new CombatAction("end_turn", -1, -1, null, null, null, Dict("end_turn", -1, -1, null, null, null)));
        return actions;
    }

    /// <summary>The game's CardModel.CanPlayTargeting: IsValidTarget, then CanPlay.</summary>
    private static bool CanPlayTargeting(CardModel card, Creature target)
    {
        if (!target.IsAlive) return false;
        Creature owner = card.Owner.Creature;
        bool valid = card.TargetType switch
        {
            TargetType.AnyEnemy => target.Side != owner.Side,
            TargetType.AnyAlly => target.Side == owner.Side,
            _ => false,
        };
        return valid && card.CanPlay(out _);
    }

    private CombatAction Play(int h, int t, CardModel card, Creature? target) =>
        new("play", h, t, card, null, target, Dict("play", h, t, card, null, target));

    private CombatAction UsePotion(int slot, int t, PotionModel p, Creature? target) =>
        new("use_potion", slot, t, null, p, target, Dict("use_potion", slot, t, null, p, target));

    /// <summary>The probe's LegalAction.ToDict.</summary>
    public Dictionary<string, object> Dict(string kind, int hand, int target, CardModel? card, PotionModel? potion, Creature? on)
    {
        string id = kind == "use_potion" ? potion!.Id.Entry : card?.Id.Entry ?? "";
        return new Dictionary<string, object>
        {
            ["kind"] = kind,
            ["kind_idx"] = kind switch { "play" => 0, "end_turn" => 1, "select_card" => 2, "select_done" => 3, "use_potion" => 4, _ => 5 },
            ["hand"] = hand,
            ["target"] = target,
            ["card"] = kind == "use_potion" ? "" : id,
            ["card_idx"] = kind == "use_potion" ? 0 : GameData.Get(G.Cards, id),
            ["potion"] = kind == "use_potion" ? id : "",
            ["potion_idx"] = kind == "use_potion" ? GameData.Get(G.Potions, id) : 0,
            ["vals"] = (kind is "play" or "select_card") && card != null ? b.CardValues(card, on) : Zero(),
            ["kw"] = card != null ? ObsBuilder.Keywords(card) : 0,
            ["upgrade"] = card?.CurrentUpgradeLevel ?? 0,
        };
    }

    /// <summary>The probe's Obs.LegalActions for a parked combat card prompt: the options not yet chosen, then
    /// select_done once enough are chosen (unless the prompt is about to finish itself).</summary>
    public List<Dictionary<string, object>> CombatSelect(IReadOnlyList<CardModel> remaining, int chosen, int min, int max)
    {
        var actions = remaining.Select((c, i) => Dict("select_card", i, -1, c, null, null)).ToList();
        bool canFinish = chosen >= min, mustFinish = chosen >= max || remaining.Count == 0;
        if (canFinish && !mustFinish) actions.Add(Dict("select_done", -1, -1, null, null, null));
        return actions;
    }

    /// <summary>The probe's RunServe.AnswerSelectionAsync options: each card shown as the prompt would leave it
    /// (upgraded, enchanted), with the prompt's purpose; then select_done once enough are chosen.</summary>
    public List<Dictionary<string, object>> CardSelect(IReadOnlyList<CardModel> remaining, CardPrompt prompt, bool canFinish)
    {
        string purpose = prompt.Purpose;
        bool upgrading = prompt.Mode == "upgrade" ||
                         (prompt.Mode == null && purpose.Contains("SMITH", StringComparison.OrdinalIgnoreCase));
        var actions = new List<Dictionary<string, object>>();
        for (int i = 0; i < remaining.Count; i++)
        {
            CardModel c = remaining[i];
            CardModel shown = upgrading ? UpgradedPreview(c)
                : prompt.Enchantment != null ? EnchantedPreview(c, prompt.Enchantment, prompt.EnchantAmount) : c;
            var d = b.CardInfo(shown);
            d["kind"] = "select_card";
            d["index"] = i;
            d["id"] = c.Id.Entry;
            d["card_idx"] = GameData.Get(G.Cards, c.Id.Entry);
            d["upgrade"] = shown.CurrentUpgradeLevel;
            d["purpose"] = purpose;
            actions.Add(d);
        }
        if (canFinish)
            actions.Add(new Dictionary<string, object> { ["kind"] = "select_done", ["index"] = -1, ["id"] = "", ["purpose"] = purpose });
        return actions;
    }

    /// <summary>The probe's UpgradedPreview: an unregistered clone upgraded once (the card if it cannot be).</summary>
    private static CardModel UpgradedPreview(CardModel c)
    {
        if (!c.IsUpgradable) return c;
        var u = (CardModel)c.MutableClone();
        u.Upgrade();
        return u;
    }

    /// <summary>The probe's EnchantedPreview: an unregistered clone with the enchantment, or with the amount added
    /// to the same enchantment it already has.</summary>
    private static CardModel EnchantedPreview(CardModel c, EnchantmentModel enchantment, int amount)
    {
        if (!enchantment.CanEnchant(c)) return c;
        var u = (CardModel)c.MutableClone();
        EnchantmentModel? existing = u.Enchantments.Count > 0 ? u.Enchantments[0] : null;
        if (existing == null)
            Sts2Sim.Core.Commands.CardCmd.Enchant((EnchantmentModel)enchantment.MutableClone(), u, amount).GetAwaiter().GetResult();
        else if (existing.GetType() == enchantment.GetType())
            existing.AssignMagnitude(existing.Magnitude + amount);
        return u;
    }

    private static Dictionary<string, object> Zero() => GameData.NoVals().ToDictionary(kv => kv.Key, kv => (object)kv.Value);

    /// <summary>The probe's RunHarness.LegalRunActions (RunAction.ToDict) for travel.</summary>
    public List<Dictionary<string, object>> Travel(RunState run)
    {
        var pts = ObsBuilder.AllPoints(run);
        var index = new Dictionary<Sts2Sim.Core.Map.MapCoord, int>();
        for (int i = 0; i < pts.Count; i++) index[pts[i].coord] = i;
        return ObsBuilder.TravelablePoints(run).Select(p => new Dictionary<string, object>
        {
            ["kind"] = "travel",
            ["kind_idx"] = 0,
            ["point"] = index.TryGetValue(p.coord, out int i) ? i : -1,
            ["col"] = p.coord.col,
            ["row"] = p.coord.row,
            ["point_type"] = p.PointType.ToString(),
            ["point_type_idx"] = (int)p.PointType,
        }).ToList();
    }

    /// <summary>The probe's RunRewards card options (CardRewardOption.ToDict): the cards, then the game's alternatives
    /// (Skip, REROLL, then hook-added ones such as Pael's Wing's SACRIFICE).</summary>
    public List<Dictionary<string, object>> CardReward(Sts2Sim.Core.Rewards.CardReward reward)
    {
        var list = new List<Dictionary<string, object>>();
        for (int i = 0; i < reward.Options.Count; i++)
        {
            CardModel c = reward.Options[i];
            var info = b.CardInfo(c);
            list.Add(new Dictionary<string, object>
            {
                ["kind"] = "card", ["index"] = i, ["id"] = c.Id.Entry,
                ["card_idx"] = GameData.Get(G.Cards, c.Id.Entry),
                ["upgrade"] = c.CurrentUpgradeLevel,
                ["rarity"] = (int)c.Rarity,
                ["cost"] = info["cost"],
                ["type"] = (int)c.Type,
                ["kw"] = info["kw"],
                ["vals"] = info["vals"],
            });
        }
        var alts = new List<string> { "Skip" };
        var hooked = reward.Alternatives.Select(a => a.OptionId).ToList();
        alts.AddRange(hooked.Where(id => id == "REROLL"));
        alts.AddRange(hooked.Where(id => id is not ("REROLL" or "Skip")));
        for (int i = 0; i < alts.Count; i++)
            list.Add(new Dictionary<string, object>
            {
                ["kind"] = "alt", ["index"] = i, ["id"] = alts[i], ["card_idx"] = 0, ["upgrade"] = 0, ["rarity"] = 0,
                ["cost"] = -1, ["type"] = 0, ["kw"] = 0, ["vals"] = Zero(),
            });
        return list;
    }

    /// <summary>The probe's RestChooser: the enabled options (index into the room's option list) and LEAVE.</summary>
    public static List<Dictionary<string, object>> Rest(IReadOnlyList<Sts2Sim.Core.Runs.RestSiteDecision> candidates)
    {
        // the sim lists Smith once per upgradable card; the game has one SMITH option
        var options = new List<(string Id, bool Enabled)>();
        foreach (var c in candidates)
        {
            string id = c.OptionId.ToUpperInvariant();
            int at = options.FindIndex(o => o.Id == id);
            if (at < 0) options.Add((id, c.IsEnabled));
            else if (c.IsEnabled) options[at] = (id, true);
        }
        var acts = options.Select((o, i) => (o, i)).Where(t => t.o.Enabled)
            .Select(t => new Dictionary<string, object> { ["index"] = t.i, ["option"] = t.o.Id, ["enabled"] = true }).ToList();
        acts.Add(new Dictionary<string, object> { ["index"] = -1, ["option"] = "LEAVE", ["enabled"] = true });
        return acts;
    }

    /// <summary>The probe's ShopChooser over RunRooms' shop list: cards, relics, potions, removal (sold entries keep
    /// their index but are not offered), the affordable ones, then leave.</summary>
    public List<Dictionary<string, object>> Shop(Sts2Sim.Core.Entities.Merchant.MerchantInventory inv, Player player)
    {
        var all = new List<Dictionary<string, object>>();
        int i = 0;
        foreach (var e in inv.Cards)
        {
            if (e.Purchased) { i++; continue; }
            all.Add(ShopEntry(i++, "card", e.Card.Id.Entry, GameData.Get(G.Cards, e.Card.Id.Entry), e.Price, player,
                e.IsOnSale, (int)e.Card.Rarity, e.Card.CurrentUpgradeLevel, ObsBuilder.Keywords(e.Card), b.CardValues(e.Card, null)));
        }
        foreach (var e in inv.Relics)
        {
            if (e.Purchased) { i++; continue; }
            all.Add(ShopEntry(i++, "relic", e.Relic.Id.Entry, GameData.Get(G.Relics, e.Relic.Id.Entry), e.Price, player,
                false, -1, 0, 0, b.RelicVals(e.Relic)));
        }
        foreach (var e in inv.Potions)
        {
            if (e.Purchased) { i++; continue; }
            all.Add(ShopEntry(i++, "potion", e.Potion.Id.Entry, GameData.Get(G.Potions, e.Potion.Id.Entry), e.Price, player,
                false, -1, 0, 0, b.PotionVals(e.Potion)));
        }
        if (inv.CardRemoval is { Purchased: false } removal)
            all.Add(ShopEntry(i, "remove_card", "REMOVE_CARD", 0, removal.Price, player, false, -1, 0, 0, Zero()));
        var acts = all.Where(d => (bool)d["affordable"]).ToList();
        acts.Add(new Dictionary<string, object> { ["index"] = -1, ["kind"] = "leave", ["id"] = "LEAVE", ["cost"] = 0 });
        return acts;
    }

    private static Dictionary<string, object> ShopEntry(int index, string kind, string id, int modelIdx, int cost,
        Player player, bool onSale, int rarity, int upgrade, int kw, Dictionary<string, object> vals) => new()
    {
        ["index"] = index, ["kind"] = kind, ["id"] = id, ["model_idx"] = modelIdx, ["cost"] = cost,
        ["affordable"] = cost <= player.Gold, ["on_sale"] = onSale, ["rarity"] = rarity, ["upgrade"] = upgrade,
        ["kw"] = kw, ["vals"] = vals,
    };

    /// <summary>The probe's potion_gate choices.</summary>
    public static List<Dictionary<string, object>> Gate() =>
    [
        new() { ["kind"] = "deny", ["index"] = 0 },
        new() { ["kind"] = "allow", ["index"] = 1 },
    ];

    /// <summary>The probe's OfferOutOfCombatPotionAsync choices (offered only when one is drinkable).</summary>
    public List<Dictionary<string, object>> PotionOoc(Player player)
    {
        var potions = PotionState.Held(player);
        var acts = new List<Dictionary<string, object>>();
        for (int s = 0; s < potions.Count; s++)
            if (PotionState.IsUsableNow(potions[s], player, inCombat: false))
                acts.Add(new Dictionary<string, object>
                {
                    ["kind"] = "drink", ["index"] = s, ["id"] = potions[s].Id.Entry,
                    ["potion_idx"] = GameData.Get(G.Potions, potions[s].Id.Entry),
                    ["vals"] = b.PotionVals(potions[s]),
                });
        if (acts.Count > 0) acts.Add(new Dictionary<string, object> { ["kind"] = "hold", ["index"] = -1, ["id"] = "" });
        return acts;
    }
}
