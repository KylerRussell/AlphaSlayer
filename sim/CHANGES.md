# Local changes to sts2-sim

Each change makes the sim match the real game (sts2.dll v0.111, read from the decompiled game) on a
case found by the differential replay against the Godot probe (`sim/replay`, `python/simref_record.py`).

| # | Where | Change | Replay evidence |
|---|---|---|---|
| 1 | Models/Events/WoodCarvings.cs | BIRD / SNAKE / TORUS: the card is the player's choice (game: FromDeckGeneric / FromDeckForEnchantment, 1 card, deck order); upstream took the first eligible card (upstream deviation #92) | 13 of 400 random runs diverged here (rand_c) |
| 2 | Models/Events/SapphireSeed.cs | PLANT: the card to enchant with Sown is the player's choice (upstream #96) | 9 of 400 (rand_c) |
| 3 | Models/Cards/NeowsFury.cs | Choose 0..n cards from the discard pile (game: FromCombatPile, prefs 0..n); upstream took the first n (#155) | 20 of 400 (rand_c) |
| 4 | Models/Cards/SovereignBlade.cs | Target type follows Seeking Edge (AllEnemies with it, else AnyEnemy), as in the game; upstream always AnyEnemy, so a Seeking Edge play had no legal target | 2 of 400 (rand_d) |
| 5 | Models/Events/DoorsOfLightAndDark.cs, Models/Relics/EmptyCage.cs, PreciseScissors.cs, PreservedFog.cs | Removal prompts use FromDeckForRemoval (curses listed first), as the game does | 5 of 400 (rand_d, model_b) |
| 6 | Content/Acts/*Encounters*.cs, Overgrowth.cs | The game's Encounter.Slots for 13 encounters (Ovicopter, Obscura, Mytes, Queen, Decimillipede, Phantasmal Gardeners, Kaiser Crab, Fabricator, Exoskeletons x2, Nibbits, The Kin, Phrog Parasite): summons are sorted into the game's enemy order | 55 of 400 (model_c) |
| 7 | Combat/CombatEngine.cs, Entities/Players/PlayerCombatState.cs, Models/Relics/PaelsFlesh.cs | Pael's Flesh: +1 energy from turn 3 counts the turn the way the game does at the energy reset (TurnPending / GameTurnNumber); upstream's turn counter increments after the reset, so turn 3 got no bonus. (Moving the increment globally broke Bound Phylactery and others calibrated to upstream's timing, so it is local.) | 29 of 400 (model_c) |
| 8 | Models/Events/Amalgamator.cs, FieldOfManSizedHoles.cs | Card choices go to the player (game: FromDeckForRemoval 2 / FromDeckForEnchantment 1); upstream took the first eligible | 53 of 400 (model_d) |
| 9 | Models/Cards/Guards.cs | Implemented: choose 0..any hand cards, each becomes Minion Sacrifice (upgraded with Guards+); upstream did nothing (#158) | 2-3 of 400 |
| 10 | Models/Cards/Abundance.cs | Choose 1 of the 3 generated powers; upstream took the first | (sweep) |
| 11 | Models/Cards/Bombardment.cs | One hit when played, then autoplays itself from the exhaust pile at the start of each owner turn (AfterAutoPrePlayPhaseEnteredEarly); upstream hit twice at once (#103) | 27 of 400 (model_d) |
| 12 | Models/Powers/SandpitPower.cs | Expiry kills the player and their pets unpreventably (game: Kill(force: true)); upstream killed the target preventably | 2 of 400 (model_e) |
| 13 | Models/Powers/{Blur,Burst,Clarity,Colossus,Conqueror,Duplication,Gigantification,Intangible,NoBlock,OneTwoPunch,Radiance,Reflect,Regen,RetainHand,Shrink}Power.cs | Plain decrement as in the game (PowerCmd.Decrement); upstream used TickDownDuration, which skips a player debuff's first tick (No Block lasted a turn too long) | 7-9 of 400 |
| 14 | Models/Relics/LuckyFysh.cs, BookOfFiveRings.cs | Trigger on every card that lands in the deck, transforms included (the game has no old-pile check) | 5 of 400 (model_g) |
| 15 | Models/Cards/Begone.cs | Minion Strike upgraded before the transform (as the game); upgrading afterwards left Begone+'s Minion Strike at 6 damage | (trace of model_g SIMREF_1021) |
| 16 | Models/Cards/{ShiningStrike,SeekerStrike,MinionStrike,MinionSacrifice,MinionDiveBomb}.cs | The game's card tags (Strike / Minion): Strike-tag effects (Strike Dummy) were missing | 1-2 of 400 |
| 17 | Models/Cards/{Bulwark,CloakOfStars,Constellation,DefendSilent,Finesse,Fisticuffs,GatherLight,Intercept,Lift,Mimic,Patter,Rally,Reflect,TheGambit,UltimateDefend}.cs | GainsBlock true as in the game (spec-generated cards derived it from a base block value; these compute their block), so Nimble / Fresnel Lens can enchant them | 1-2 of 400 |
| 18 | Models/Relics/PaelsTooth.cs | Removal by value (the game's SameSerialized match, then swap-and-remove); upstream removed by reference and could drop a different, enchanted copy | (trace) |
| 19 | Models/Relics/Pendulum.cs | As the game: a run-wide turn count advanced in BeforeHandDraw, +1 to the hand draw every third turn (ModifyHandDraw); upstream drew a separate card after the hand (#114), after turn-start effects | 1-2 of 400 |
| 20 | Models/Enchantments/Glam.cs | Reading the play count has no side effect; the extra play is spent in AfterCardPlayed. Upstream spent it on any read (Drum of Battle's exhaust count) | (enchantment audit) |
| 21 | Models/EnchantmentModel.cs, Models/Enchantments/SoulsPower.cs | CanEnchant refuses Unplayable cards (game base rule); Souls Power checks the Exhaust keyword the way the game does | (enchantment audit) |
| 22 | Models/Cards/HiddenGem.cs, Models/CardModel.cs | Candidates as the game: Unplayable, Curse and Quest excluded (Status allowed), and the enchanted replay count (GetEnchantedReplayCount, Glam) must be < 1; upstream also dropped Status and read the bare BaseReplayCount (#105) | (deviation audit) |
| 23 | Models/Cards/IAmInvincible.cs | Autoplays from the top of the draw pile when the owner's turn enters AutoPostPlay (turn end), as the game; upstream checked after every card played (#103) | (deviation audit) |
| 24 | Models/Relics/{Bellows,BoneTea,ChoicesParadox,FestivePopper,GamblingChip,MrStruggles,ToastyMittens,VexingPuzzlebox}.cs | AfterPlayerTurnStart as in the game; upstream used AfterSideTurnStart, which runs after it (and after other models' AfterPlayerTurnStart) | (hook audit: every model's overridden hooks compared with the game's) |
| 25 | Models/Relics/{PaelsTears,SealOfGold}.cs | Energy in AfterSideTurnStart (after the hand draw), as the game; upstream AfterEnergyReset | (hook audit) |
| 26 | Models/Relics/Orichalcum.cs | Block check in BeforeSideTurnEndVeryEarly (before Plating), as the game; upstream Early | (hook audit) |
| 27 | Hooks/Hook.cs, Models/AbstractModel.cs, Models/Powers/DisintegrationPower.cs | AfterSideTurnEndLate (the game's second pass); Disintegration uses it, with its owner as the dealer | (hook audit) |
| 28 | Models/Powers/PanachePower.cs | Hits HittableEnemies with no card play and resets after the turn ends (AfterSideTurnEnd), as the game | (hook audit) |
| 29 | Models/Relics/Vambrace.cs | As the game: the first card it doubles becomes the triggering card and all of that card's Move block is doubled until its play finishes; upstream doubled one block gain (#122) | (hook audit) |
| 30 | Models/Relics/GhostSeed.cs | Also marks Basic Strikes/Defends that enter combat later (AfterCardEnteredCombat) | (hook audit) |
| 31 | Models/Cards/{Catastrophe,DecisionsDecisions}.cs | Autoplay through the shared CardCmd.AutoPlay port (AutoPlayCmd): only AnyEnemy/AnyAlly cards draw a target, a card with no legal target goes to its result pile, later repeats still run. Upstream drew targets for AnyPlayer/RandomEnemy too and left or stopped on a missing target (#104) | (deviation audit) |
| 32 | Models/Relics/UnsettlingLamp.cs | As the game: debuff by GetTypeForAmount, a temporary power's inner power is not doubled again, and every debuff from the triggering card doubles (no giver/target check) (#130) | (deviation audit) |
| 33 | Models/Powers/{Tracking,DoubleDamage,Suck}Power.cs | Pets (Osty) handled as the game: their attacks count for Tracking and Double Damage; Suck ignores the owner's result in a hit a pet took (#38) | (deviation audit) |
| 34 | Events/CrystalSphereMinigame.cs | Revealed gold populates from the sphere RNG (the game sets it on the reward and GoldReward.Populate draws NextInt(a, a + 1) even for a fixed amount); upstream drew nothing, so every revealed gold put later sphere card/relic draws behind | 8 of 400 (model_g; all 8 sphere runs now exact) |
| 35 | Entities/Players/Player.cs, Combat/CombatEngine.cs | Innate cards to the top and enchantment bottom-cards to the bottom on the first turn's setup (after BeforeHandDraw and ModifyHandDraw), with the hand draw raised to the Innate count (max 10), as the game; upstream moved them while building the draw pile, so room-entry effects (Stone Cracker) saw a different order and upgraded a different copy (#87) | 2 of 400 (model_g, The Obscura with Stone Cracker) |
| 36 | Hooks/Hook.cs, Combat/CombatState.cs | Combat hooks iterate the game's listener snapshot (CombatState.IterateHookListeners): built before any listener runs, per creature powers then a player's relics, potions, orbs and pile cards (affliction before enchantment), monsters after their powers. Upstream yielded relics and potions first and built the combat part after they ran (#31), so a power a relic added in a hook (Diamond Diadem's Blur) also ran that hook, and player powers ran after relics | 2 of 400 (model_g) |
| 37 | Hooks/Hook.cs, Models/EnchantmentModel.cs, Models/Enchantments/Instinct.cs | The card's own enchantment damage applies first in Hook.ModifyDamage (additive, then multiplicative), before every other listener, as the game; upstream ran it as an ordinary listener after the player's powers, so Corrupted/Instinct scaled after Strength. Instinct now uses EnchantDamageMultiplicative like the game. Block likewise (EnchantBlockAdditive first in Hook.ModifyBlock); neither is reported as a modifier, as in the game | 1 of 400 (model_g SIMREF_1088: Corrupted Shining Strike at -1 Strength, 11 not 10) |
| 38 | Models/Relics/MiniatureCannon.cs | +3 when the dealer OR the card's owner is the relic's owner (the game's check), so Osty's attacks from the owner's upgraded cards count; upstream required both | 1 of 400 (model_g SIMREF_1179: Unleash+ 13 not 10) |
| 39 | Models/Relics/AlchemicalCoffer.cs, Commands/PotionCmd.cs, Entities/Players/Player.cs | Coffer's potions go into the four new slots (original slot count + i, the game's TryToProcure slotIndex overload); upstream filled the first empty slots, so a potion found later took a different slot (the agent picks potions by slot) | 1 of 400 (model_g SIMREF_1312) |
| 40 | Rewards/CardReward.cs, Factories/CardFactory.cs, Runs/RunDriver.cs | The game's CardReward.OnRelicObtained: a relic taken from the same reward screen runs its reward-option modifiers on the open card reward (Molten/Frozen/Toxic Egg upgrade the shown options, Lava Lamp etc.); upstream only applied relics held when the options were rolled | 2 of 400 (model_g SIMREF_1092 Frozen Egg, SIMREF_1357 Molten Egg) |
| 41 | Rewards/CardReward.cs | Combat card rewards roll through the general CardFactory.CreateForReward with one options object, as the game: Prismatic Gem widens that object's pools in place (CardCreationOptions.WithCardPools mutates), so Lasting Candy's extra Power draws from every character's pool; the reward-option hooks run once. Upstream used an odds-type overload with its own options (no rarity fallback) and then ran the option hooks a second time | 1 of 400 (model_g SIMREF_1322: Smokestack+ not Thunder+) |
| 42 | Models/Powers/NightmarePower.cs | As the game: keeps a CreateClone of the chosen card (affliction cleared) and adds clones of it before the hand draw, so enchantments and card state carry over; upstream rebuilt the copies from the canonical card plus upgrades | 1 of 1000 (model_h SIMREF_2456: Slither Survivors) |
| 43 | Models/Cards/HeirloomHammer.cs, Models/Relics/{MusicBox,BurningSticks}.cs | Copies use CreateClone like the game (no deck link, exhaust-next-play cleared); upstream used a plain memberwise copy | (clone audit: every game CreateClone site compared) |
| 44 | Models/Powers/RoyaltiesPower.cs | Gold added as an extra reward at combat end (CombatRoom.AddExtraReward), as the game; upstream used ModifyRewards, which runs after the fight's powers are gone, so the gold never came | 2 of 1000 (model_h SIMREF_2358, SIMREF_2643) |
| 45 | Rooms/MerchantRoom.cs | Shop relic: pay, then obtain (MerchantRelicEntry.OnTryPurchase); card removal: pay, remove, count (OneOffSynchronizer.DoMerchantCardRemoval). Upstream paid after, so a pickup effect (Kifuda's choice) saw unspent gold | 1 of 1000 (model_h SIMREF_2968) |
| 46 | Models/CardModel.cs | MakeTemporaryFreeThisTurn (Abundance, Bullet Time, Mad Science, card potions, Liquid Memories, Crossbow, Vexing Puzzlebox) is the game's SetToFreeThisTurn: energy and stars free until the turn ends or the card is played (stars: #62); upstream kept the energy free all turn | 1 of 1000 (model_h SIMREF_2694: a free Squeeze played, drawn again, free again) |
| 47 | Models/Relics/UnceasingTop.cs | Draws only in AutoPrePlay, Play or AutoPostPlay, as the game; upstream also drew at turn start, when the hand is empty before the hand draw | 2 of 1000 (model_h) |
| 48 | Models/Powers/GigantificationPower.cs | As the game: the attack is claimed when the card's owner is this power's owner (Osty's attacks from the owner's cards count), and the x3 has no dealer check; upstream required the owner to be the attacker | 1 of 1000 (model_h SIMREF_2909) |
| 49 | Models/Powers/ArsenalPower.cs | Listens to AfterCardGeneratedForCombat as the game, which transforms in combat also raise (Entropy); upstream used a sim-only hook that transforms do not raise | 1 of 1000 (model_h SIMREF_2658) |
| 50 | Models/CardModel.cs | Energy cost: combat-wide hooks get the unclamped local cost and only the final cost is clamped at 0 (CardEnergyCost.GetWithModifiers); upstream clamped the local cost first (Melancholy at -1 plus Borrowed Time's +1 cost 1, not 0) | 1 of 1000 (model_h SIMREF_2994) |
| 51 | Models/Relics/LordsParasol.cs, Rooms/MerchantRoom.cs | Lord's Parasol buys with ignoreCost (no gold check, no gold loss, 0 reported spent; its removal still loses 0 gold and counts as a shop removal) and offers the removal only while it is stocked, as the game (MerchantEntry.OnTryPurchaseWrapper). Upstream made every price 0 for the owner through ModifyMerchantPrice, so a shelf restocked by The Courier was free, and asked for the removal before checking stock | 2 of 1000 (model_h SIMREF_2112, SIMREF_2342; with the probe fix below) |
| 52 | Runs/CardCreationOptions.cs, Models/Relics/{PrayerWheel,WhiteStar,DreamCatcher}.cs, Models/Cards/TheHunt.cs, Models/Events/Trial.cs | The game's CardCreationOptions.ForRoom for relic/card extra rewards and ForNonCombatWithDefaultOdds for Trial (source Other, no upgrade roll). Only RewardsSet's own combat card reward is IsFromCombat; upstream built these with the combat-reward constructor, so Lasting Candy also added its Power to Prayer Wheel's reward | 2 of 1000 (model_h SIMREF_2051, SIMREF_2917) |
| 53 | Models/Cards/GeneratedCardModel.cs, Models/Powers/VigorPower.cs | An X attack runs its attack command at X = 0 (the game's cards call DamageCmd.Attack(...).WithHitCount(X) unconditionally), so BeforeAttack/AfterAttack fire and Vigor is spent; upstream's generated X attacks skipped the command. Vigor also takes the game's checks: no claim for a non-card model source, and while an attack is claimed other cards and dealers get no bonus | 2 of 1000 (model_h SIMREF_2673, SIMREF_2788: 0-star Stardust after Patter) |
| 54 | Models/Cards/{ThrummingHatchet,Bolas}.cs | "Played last turn" is per instance, as the game's CardPlaysFinished check: a CreateClone/CreateDupe copy (Music Box) starts with none (AfterCloned), combat-state clones copy it (as Fetch already did); upstream's copy inherited the field, so a Music Box copy also returned to hand | 1 of 1000 (model_h SIMREF_2133) |
| 55 | Models/Powers/ConfusedPower.cs | X-cost cards roll a Snecko cost too: the game reads EnergyCost.Canonical, which is 0 for X cards; the sim's Cascade declares -1, so its draw skipped the roll and shifted every later cost | 1 of 1000 (model_h SIMREF_2625) |
| 56 | Models/CardModel.cs, Models/Enchantments/TezcatarasEmber.cs | An upgrade that lowers the base cost lowers every absolute local cost above the new base (the game's CardEnergyCost.UpgradeBy); Tezcatara's Ember reduces by the base cost (GetWithModifiers(None)), not the local cost | 1 of 1000 (model_h3 SIMREF_2347: Zap/Dualcast under Snecko Oil, then an in-hand upgrade) |
| 57 | Models/Enchantments/Imbued.cs | No ModifyShuffleOrder (the game has none; ShouldStartAtBottomOfDrawPile acts at the first turn's setup, #35). Moving it at the initial shuffle changed the draw pile that room-entry effects sort (Stone Cracker's StableShuffle: List.Sort leaves equal cards in an input-dependent order) | the open "draw-instance ties" SIMREF_2172/2306/2999 and model_h3 SIMREF_2807, all exact with pile order checked |
| 58 | Commands/CreatureCmd.cs | Heal does nothing for a non-player while the combat is ending (the game's CreatureCmd.Heal checks CombatManager.IsEnding): a monster killed mid-move is not healed back. Upstream healed it, so Knowledge Demon killed by Thorns during Ponder came back with 30 hp | 1 of 1000 (model_h3 SIMREF_2837) |
| 59 | Commands/AutoPlayCmd.cs, Models/Cards/KnifeTrap.cs | An explicit AnyEnemy/AnyAlly autoplay target is used as given even once dead, as the game's CardCmd.AutoPlay (the play then hits nothing); upstream retargeted at random. Knife Trap upgrades each Shiv just before playing it | 1 of 1000 (model_i SIMREF_3966) |
| 60 | Commands/CreatureCmd.cs | Damage from a dead dealer does nothing (the game's CreatureCmd.Damage returns empty results): Necro Mastery's owner, killed by the hit that also killed Osty and not yet revived, dealt 1 | 1 of 1000 (model_i SIMREF_3629) |
| 61 | Models/Relics/RoyalStamp.cs | The Niche shuffle still draws, but the prompt lists the cards in deck order (the game's CardSelectCmd.FromDeckForEnchantment(cards) sorts by deck index) and there is no prompt for a single card; upstream showed the shuffled order | 1 of 2000 (model_k SIMREF_7064) |
| 62 | Models/CardModel.cs | A "this turn" star cost (TemporaryCardCost.ThisTurn, from SetToFreeThisTurn) also clears when the card is played (CardModel.AfterCardPlayedCleanup); upstream kept it all turn, so Particle Wall returned to hand stayed free and Black Hole missed the star spend | 1 of 2000 (model_k SIMREF_7243) |
| 63 | Models/Relics/PenNib.cs | Ported literally (the game's PenNib): while no attack is being doubled, a powered attack from a card outside the Play pile doubles when 9 attacks are counted, so the card preview shows the tenth hit doubled (Osty's too); the count is kept modulo 10 and the doubled attack is tracked by card, not by play. Upstream doubled only inside the play | obs diff (model_k: Strike 12 vs 6 at Pen Nib 9) |
| 64 | Models/Powers/ChainsOfBindingPower.cs, Combat/CombatSemanticHistory.cs | Bound afflictions are counted per turn from history (ActorEvent.BoundAfflicted, the game's CardAfflictedEntry with HappenedThisTurn), so a card drawn during the owner's turn end after BeforeSideTurnEnd (Joss Paper on an end-of-turn exhaust) still sees that turn's count. Upstream reset a counter in BeforeSideTurnEnd and bound that card, then one fewer next turn | obs diff (model_k SIMREF_7651) |
| 65 | Models/Monsters/BattleFriendV{1,2,3}.cs | The game's move: NOTHING_MOVE with no intents; upstream used IDLE with a Stun intent | obs diff (model_k) |
| 66 | Models/Cards/GeneratedCardModel.cs, Models/CardModel.cs | A cost-X-stars card keeps CanonicalStarCost -1 as the game (Stardust; HasStarCostX carries the X); upstream used 0. New BaseStarCost accessor (the game's CardModel.BaseStarCost) | obs diff (model_k: Stardust star cost) |
| 67 | Models/EventModel.cs, Rooms/{EventRoom,CombatRoom}.cs, Models/Events/{BattlewornDummy,DenseVegetation,FakeMerchant,PunchOff,TheLanternKey}.cs | A forced event combat carries the game's encounter id (ForcedCombatEncounterId -> CombatRoom.ForcedEncounterId: BATTLEWORN_DUMMY_EVENT_V1..3_ENCOUNTER, DENSE_VEGETATION_EVENT_ENCOUNTER, ...). Metadata only: the sim still builds these combats from monster factories | obs diff (model_k) |
| 68 | Models/RelicModel.cs, Entities/Relics/RelicStatus.cs, Commands/RelicCmd.cs, Models/Relics/* (58 relics) | The game's relic display state, for the observation: RelicModel.Status (Normal/Active/Disabled), ShowCounter and DisplayAmount, set at the game's own points per relic (counter relics through their UpdateDisplay, event relics at their hooks, used-up relics Disabled, Melt sets Disabled and a hook still running in that pass may overwrite it, as the game). The ~1 s activation visual (IsActivating) is left out on both sides (the probe reads the counter with it off). Display only, no rule reads it | obs diff (model_l: 343468/343468 steps with counter and status) |
| 69 | Models/CardModel.cs | A card's plays stop once the combat is over or ending (the game's OnPlayWrapper checks before every play): a replay (Echo Form) of a card whose first play won the fight no longer runs. Upstream replayed it, so Uproar shuffled its candidates again with the run's Shuffle RNG and the next combat opened with a different draw pile | 2 of 1000 (model_l SIMREF_8362, SIMREF_8492) |
| 70 | Models/Cards/{Greed,PoorSleep,SporeMind,BrightestFlame,Luminesce,MadScience,Relax}.cs | CanBeGeneratedInCombat as the game (true; the game excludes these from modifiers only). An in-combat curse transform (Entropy) drew from 13 instead of 16 curses | 1 of 1000 (model_l SIMREF_8522) |
| 71 | Entities/Merchant/{MerchantCardEntry,MerchantInventory}.cs, Entities/Ascension/AscensionManager.cs | Display metadata for the observation: MerchantCardEntry.IsOnSale (the game's flag on the discounted card) and AscensionManager.Level | legal-action diff (shop on_sale), map obs (ascension) |
| 72 | Commands/CardSelectCmd.cs, Combat/CardSelectionRequest.cs; 30 deck-prompt call sites (events, relics, rest site Cook) | Deck prompts go through the game's commands (FromDeckForEnchantment incl. the cards overload in deck order, FromDeckGeneric with filter and sort, FromDeckForTransformation min..max, FromDeckForRemoval with filter); the request carries the command's Mode, Enchantment and EnchantAmount for the observation (each option shown upgraded/enchanted). Transform prompts now exclude Quest cards (Symbiote offered Lantern Key) and Cook lists curses first | card_select legal-list diff, model_n 35014/35015 (the other is a probe bug) |
| 73 | simobs/CardPreview.cs (obs only) | Disintegration's power value is the amount Knowledge Demon set on the card | combat_select legal diff (53 in 200 model_m runs) |
| 74 | Models/Relics/Pocketwatch.cs | Ported literally: the count moves to "last turn" in BeforeSideTurnStart (reads 0 during turn-start prompts such as Tyranny's exhaust), the extra draw reads last turn's count in ModifyHandDraw; upstream reset after the turn start | relic counter diff, model_n (4) |
| 75 | Models/Relics/OrnamentalFan.cs | Combat end keeps the attack count (the game clears only its activation flag): a melted (wax) fan gets no turn-start reset and shows the old count in later fights | relic counter diff, model_n (55) |
| 76 | Entities/Players/PlayerCombatState.cs, Combat/{CombatEngine,CombatSemanticHistory,CombatDamageHistoryEntry}.cs | The game counts a player's turn at the side switch (CombatManager.SwitchSides; TurnNumber starts at 1). TurnPending now runs from the switch (and from combat start) until the engine's later increment, and turn-keyed history reads GameTurnNumber: a Bound applied by a draw at the energy reset (Gremlin Horn on a Lightning Rod kill) counted for the previous turn, so Chains of Binding bound a fourth card. The engine increment itself stays (139 TurnNumber readers are calibrated to it) | hand affliction diff, model_n SIMREF_10177 |
| 77 | Events/EventOption.cs, Models/{EventModel,AncientEventModel}.cs, ~45 event models (display only) | Event options carry what the game's EventOption shows: TextKey where the sim's key is ambiguous or page-specific (Colossal Flower digs, Tablet of Truth, Trial, Doll Room dolls by relic title), HoverTips as HoverTipSource (the HoverTipFactory call; expanded by sim/simobs from the probe's eventmeta.json dump), Relic (Ancient options: EVENT.pages.INITIAL.options.RELIC; Hungry for Mushrooms), WillKillPlayer (ThatDoesDamage / ThatDecreasesMaxHp / ThatWillKillPlayerIf), IsProceed, WasChosen; EventModel.DisplayVars for game vars the visible state does not name. Punch Off rolls its display-only Gold var (the game's CalculateVars draw on the event's own Rng) | event legal-list diff, model_n 41889/41890 (the other is the probe race) |
| 78 | Runs/{IRunDecisionSource,RunDriver,RestSiteDecision}.cs | Decision-source hooks for the probe's decision points: OnRoomEnteredAsync (after a room's entry, before its content; before the entry for a treasure room, whose chest the sim opens on entry while the game opens it after) and OnAncientTravelAsync (an act-start Ancient point, before it is visited: the game's one-option map choice). RestSiteDecision.Leave ends a rest-site visit without an option (the game's proceed button). Default no-ops: behaviour unchanged for other sources | SimServe (sim/simserve) vs model_o: 998/1000 runs, 354143/354143 decisions identical |
| 79 | Models/Potions/FoulPotion.cs | In combat means the game's CombatManager.IsInProgress: an event room with a combat layout (The Lantern Key) holds a combat state before its fight, where the sim treated the potion as in combat (usable, aimed at enemies; drinking it crashed) | model_o SIMREF_11209 |
| 80 | Models/RelicModel.cs | CombatInProgress is also true in a combat clone (a projection): a fight-search rollout runs on CombatState.Clone, and the relics that read it (Meat on the Bone, Pael's Eye, Stone Calendar) must act there as in the live fight | SimServe fight search vs the probe (below) |
| 81 | Runs/{IRunDecisionSource,RunDriver,RunState.RunSearch}.cs, Rooms/CombatRoom.cs, Combat/CombatEngine.cs, Random/PlayerRngSet.cs | Hooks for sim/simserve's run search, no-ops otherwise: IRunTeleportSource (a decision source may send the run to the act boss, the probe's teleport; RunOneCombatFromTransplantAsync takes teleport too), CombatEngine.BeforeFirstTurn with CombatRoom.ConfigureCombatStartedDiagnostic and ICombatStartObserver (the combat has started and its first turn has not: where the game's StartCombatInternal waits and the probe observes a fight's entry and samples a boss playout), PlayerRngSet.MockRng, and read access to each act's encounter/event queues and the current act's visited counts (the probe's RewriteFuture) | runsearch_check vs the probe: 48/48 rollouts identical |
| 82 | simobs/ObsBuilder.cs (obs only) | act_floor is the game's RunState.ActFloor: the row of the point last entered plus one (RunManager.EnterMapPoint). The count of visited points is the same except after a teleport | runsearch_check (teleport rollouts) |

## Probe-side fixes (the reference itself was not the real game)

Found while comparing; in `probe/src/RealGame.cs`, opt-in `--probe-real-rules` (the recorder sets it):
- Shop potion prices: the real game scales them by Shops.NextFloat(0.95, 1.05); TestMode skipped it.
- Calling Bell / Cauldron: TestMode gave fixed rewards.
- Shops kept offering bought (empty) slots.
- A shop's card removal stayed for sale after use (the game marks it used from its UI).
- After a card prompt in a fight, the next observation was taken before the card finished resolving.
- Unskippable choose-a-card prompts (Knowledge Demon's curse) could be skipped through the probe's selector.
- A fight counted as won when no enemy was hittable: the Test Subject (revives twice) was "beaten" at its first form,
  ~93% of reported run wins. Now waits for the game's own combat end.
- Single-target cards were offered untargeted when no target was legal (a reviving Test Subject); the game rejected the
  play and the agent could loop on it. A fight that stops without a winner now ends the run as "fight_unfinished".
- Trial's Double Down opens an abandon-run confirmation that TestMode never creates, so the option did nothing and
  could be chosen forever; it now ends the run as a death (the real game's confirmed choice; the sim does the same).
- Nested prompt drivers (Neow's Bones offers its relics from inside the Neow event) both answered the same card
  prompt from their own copy of the options: three recorded picks for a two-card Precarious Shears prompt (model_n
  SIMREF_10308). A prompt is now answered by the driver that claimed it (RunRooms.DriveWithSelections).
- A deck command's selection mode (SelectMode) leaked into a later prompt when the prompt that should have cleared it
  finished itself (Punch Dagger's Momentum previewed on a shop removal, model_m). Cleared after every answered prompt.
- Foul Potion at a merchant: the game requires the merchant's UI button (GetFoulPotionMerchantTarget), which the
  headless game never has, so the probe can never throw it; the real game can (100 gold). The sim follows the real
  game; SimServe offers the drink where the probe does not (model_o: 2 of 1000 runs).
- The headless game was not vanilla from 2026-10-26 03:55 to 2026-10-28: a Steam Workshop mod, EnchantLib (nested in
  MultiEnchantmentMod, missing from the headless settings so loaded by default), Harmony-patched ~30 hooks and replaced
  Claws' Maul creation (its copy dropped the card's enchantment: SIMREF_1337, 4267, 4621 showed plain Mauls; the vanilla
  game, checked with --probe=clawsdebug, keeps it, as the sim does). headless_home.sh now disables every Workshop
  manifest on disk and the probe refuses to run with any other mod loaded. Recordings model_g..model_j were modded;
  model_k onward are vanilla.
- Crystal Sphere cells: the first hidden cell (x, then y) instead of a process-wide RNG, so the replay can follow.
- Lord's Parasol buys the shop from a fire-and-forget task (the game blocks shop input meanwhile); headless the shop
  was offered while it ran. The shop now waits for the Parasol's forced removal (RunRooms.ResolveShopAsync).
- An event option that killed the player (Abyssal Baths' Linger) left the event offering options at 0 hp; the event
  loop now stops on death and the run ends.
- Relic counters in the observation were static (each relic's first DynamicVar). The obs now carries the live counter
  (DisplayAmount where ShowCounter, read with the ~1 s activation visual off, since whether a decision lands in that
  window depends on frame timing) and RelicStatus ("status"); the policy features gained two status inputs (older
  checkpoints load with zero weights on them). Recordings from model_l onward carry both.
- The potion_gate observation was taken as soon as the combat room appeared, while combat-start effects were still
  resolving (Petrified Toad's potion arrives mid-animation), so it depended on timing. The gate is now asked at the
  fight's first decision (both FightAsync and the boss playouts), the point the sim reaches deterministically.
- An enchant prompt's preview mode (SelectMode) leaked into the next card prompt when the first one finished itself
  (one-card pick: Punch Dagger, Hidden Gem): a shop removal then showed every attack previewed with Momentum
  (model_m SIMREF_9105, SIMREF_9159). The mode is now cleared in a finally.
And `--probe-acts=random`: the real act roll (act 1 Overgrowth or Underdocks); the probe used the default list.
Replay harness (sim/replay): checks the potion belt in slot order at run and combat steps, and takes rewards in the
game's order (Reward.RewardsSetIndex: gold, potion, relic, special card, card, card removal), as the probe does; the
room's own gold/potion/relic sort together with hook-added rewards (an Aubergine gold before an elite's relic: Bowler Hat).
Obs diff (`OBS_DIFF=1`, sim/simobs): rebuilds the probe's observation from sim state at every recorded decision
and compares it field by field (`OBS_DIFF_SHOW=text` prints context, `OBS_DIFF_SKIP=a,b` skips keys, e.g.
counter,status for recordings before model_l). Debug hooks for one traced run: `RNGLOG=a-b` (RNGLOG_ALL=1) logs RNG
draws with their callers, `SKEW_STEP=n SKEW=k` moves the run's Shuffle stream by k draws at step n.
`--probe-pile-order` (recorder only, never training) records the draw and discard piles in order; the replay checks
them before the hand. The replay leaves behind an extra reward still open after its attempt (Cauldron's potions with a
full belt), as the game does.
The replay skips a recorded card prompt that repeats the previous one exactly after the sim moved on: the probe
surfaced Hefty Tablet's choose-a-card twice and the game kept the first pick.
Probe gaps mirrored by the replay (the agent is not asked; the real game asks): Scroll Boxes' bundle (first bundle),
Fake Merchant (left without buying), a card-reward REROLL (the rerolled cards are skipped: the game's card selector is
synchronous, so the probe cannot ask again).

## Tests changed to the game's behaviour (AGENTS rule 4)

- "Made free this turn" assertions (potions, Abundance, Mad Science, Vexing Puzzlebox, clone tests) read the game's
  mechanism, a this-turn-or-until-played energy cost of 0 (#46), instead of the old TemporaryFreeThisTurn flag; an X card
  keeps its X cost.
- Gigantification: an owner's Skill-sourced powered attack is tripled while no attack is claimed (#48).
- The Illusion revive clone test adds a living enemy: the game does not heal a monster once the combat is ending (#58).
- Symbiote's Kill With Fire test: a Quest card (Lantern Key) is not offered for transformation and stays (#72).
- Greed/SporeMind/PoorSleep metadata tests assert CanBeGeneratedInCombat true (#70). Hand of Greed's minion-kill
  test adds a second, non-minion enemy: with only minions left the game's combat is already ending (#69).
- ChainsOfBindingPower._cardsAfflictedThisTurn left the combat private-state registry (#64); the new
  CombatRoom/EventModel encounter-id fields are classified Visible in the imagination registry (#67).
- Imbued: the initial shuffle moves nothing (#57). MerchantRoom keeps its baseline Buy/BuyCardRemoval overloads and adds
  ignoreCost overloads (#51).

## Audits

- Enchantments (2026-10-27): all 21 enchantment models compared hook by hook with the game; the replay checks
  enchantments on deck cards, hand cards and select candidates, and no enchantment mismatch remains (1,600 recorded runs:
  Nimble 228, Sharp 125, Perfect Fit 77, Tezcatara's Ember 76, Steady 75, Spiral 23, Vigorous 21, Imbued 20, Swift 17, others < 10).
- Hooks (2026-10-27): every Cards/Relics/Powers/Potions/Enchantments model's set of overridden hooks compared with the
  game's. Remaining differences are renames (TryModifyRewards -> ModifyRewards, rest-site options, card reward options),
  presentation (Flash, VFX, status icons, ApplierName strings), AfterDowngraded (the sim's Downgrade subtracts only the upgrade delta, so damage gained in play survives, which
  is what the game's AfterDowngraded restores), or equivalent
  bookkeeping in place of CombatManager.History (HistoryCourse, RippleBasin, Smoggy, Pale Blue Dot).

## Open (model_g)

Not explained by the decompiled code; the sim follows the code. Possibly probe artifacts.
- SIMREF_2982 (model_h, probe gap): Lord's Parasol did not buy the shop or ask for the removal in the headless game
  (the shop was offered at full price); the sim follows the game code. Re-check with the Parasol probe fix.
- Known sim deviation kept: Vigor clears its claimed attack after spending it; the game never clears it (only matters
  when Vigor is gained during the claimed attack, so the power outlives it).

## SimServe search (fight and run) vs the probe

- Fight search (sim/simserve/FightSearch.cs, turn mode): candidates, sampled worlds (draw pile shuffle, mocked combat
  RNGs) and rollouts run on CombatState.Clone; a card prompt in a fight is searched from a clone of the fight before
  the choice that raised it, replaying that choice and the picks (the probe restores and replays). sim/tools/
  search_compare.py, 8 model_o runs, search in every fight: 21141/21144 messages identical (1783 searches, 22416
  rollout choices). The 3 runs that part do so on a won leaf's hp: the probe reads it before or after the victory hooks
  (Burning Blood's heal), a timing race in the game (18 leaves before, 5 after); the sim runs the hooks (the hp the
  player keeps).
- Run search (sim/simserve/RunSearch.cs): a sim save is the run's seed and every answer from the run's start (the sim
  is deterministic); rollouts replay it silently. sim/tools/runsearch_check.py, 2 model_o runs, 3 searched decisions
  each: verify 6/6 land on the live decision (5/5 one-answer-short controls do not), 48 rollouts (walk, teleport,
  floors + path, reseed; boss playouts) identical message by message, reports included (path encodings, entry, leaf
  and death observations).
- Probe fix found there (probe/src/RunSearch.cs SeedRngs): the probe's world re-roll replaced the RNG streams but the
  game hands some to objects that keep them (card rarity and potion drop odds: Rewards; ? room odds: UnknownMapPoint;
  the treasure relic synchronizer: TreasureRoomRelics), so those rolls in a rollout followed the real run's streams
  (rollouts saw the real treasure relics). The sim's call sites pass the current stream (the same object in a real run),
  so it re-rolled them; the probe now points those objects at the new streams too.

- SimServe only (2026-10-28, stall synthesis Stage 1b): a searched decision also carries `q_s`, each valued choice's
  leaf values per world (null for the rest) next to `q` (their means). The worlds are shared by the candidates, so
  the trainer's gated target (python search.SearchTarget, `--search-target cq-gate`) tests paired differences on
  worlds it did not select on. The probe does not send it; the gate needs the sim.

- SimServe only (2026-10-28, throughput): with `--probe-encode`/enc-only, RoundTrip (Program.EncodeSearch) also encodes a
  fight search's prior, roll and eval leaves in C#, so Python never builds them. `--probe-light-legal` (needs enc-only):
  those leaves carry a light obs (`__light__`, act, player hp/max_hp: all the projected leaf reads) and no `legal`, and
  rolls carry placeholder legal lists (empty dicts, count only). Encodings are unchanged; only the JSON Python decodes
  shrinks. Game-side behaviour is unchanged.
- SimServe only (2026-10-28, Stage 1c): `--probe-boss-saves` attaches `{save, log, boss_entry: true}` to the first live
  decision of a boss fight that has more than one legal action (ServeSource.BossSaves), so the trainer can restart
  groups of runs from boss entry (`--boss-restarts`). Off by default; it only adds ctx to messages.
- SimServe only (2026-10-30, sweep): `--probe-fight-saves` attaches `{save, log, fight_entry: true}` to the first live
  decision with more than one legal action of EVERY fight (plus `boss_entry: true` at a boss when `--probe-boss-saves`
  is also on), so the trainer can restart groups of runs from hard fights of any room (`--boss-restart-source hard`:
  Python holds each entry until the fight's `fight_end` and keeps lost or costly fights). Off by default; it only adds
  ctx to messages, and restart jobs (`search: false`) never send it.
- SimServe only (2026-12-01, deep-research #1): a job's `"fight_search"` (bool) sets fight search on or off on its own
  (ServeSource.JobFightSearch); without it fight search follows `"search"` as before. Restart jobs keep `search: false`
  (no run search, no boss/fight saves) and add `fight_search: true` under python `--boss-restart-search`, so boss
  restarts get fresh fight-search targets from the current network. Bite test (scratchpad saf/frs.py, frs2.py, seed
  FRS_7): q on 47/67 decisions with search or fight_search true, 0 with fight_search false or search false alone; a
  restart restored from a fight-entry save with a re-rolled world searched 10/12 decisions vs 0. Live play is unchanged
  (same 67 decisions with and without search). Previous DLL: logs/.simserve_pre_frs.dll.

## 2026-12-02 SimServe: rollout plants (planted-improvement benchmark)
- RunSearch.Spec.Plant (job "plant", e.g. "max_hp:3,gold:20,upgrade:1,remove_strike:1,hp:6"): applied by
  RunSearch.ApplyPlant right after StartWorld (the moment a rollout's last forced answer is given). max_hp raises
  max and current hp; hp heals up to max; gold adds; upgrade = first upgradable non-basic card (else any), same card
  every world; remove_strike = first removable basic Strike. The report's "planted" says what was applied.
- Absent/empty plant: no change (the training build bin/Release was NOT rebuilt; the benchmark uses bin/plant via
  ALPHASLAYER_SIMSERVE).
- Bite test (scratchpad plant_bite.py, first-legal policy, teleport, 2 runs x 7 searched decisions x 2 worlds):
  max_hp:3 -> +3 max hp and remove_strike -> -1 deck in 14/14 worlds, every plant delivered; old build: 0 delivered,
  28 mismatches.
