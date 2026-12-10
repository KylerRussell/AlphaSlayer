using Sts2Sim.Core.Runs;

namespace Sts2Sim.Core.Events;

/// <summary>A selectable event option identified by its event-local key. 偏离 #82：省略真实游戏里
/// UI/本地化/多人相关部分（<c>Title</c>/<c>HoverTips</c>/<c>Description</c>/<c>DialogueSet</c>/
/// <c>IsShared</c>），只保留状态机骨架——无头模拟器没有渲染/本地化层，<see cref="Key"/> 字段够决策层
/// 引用即可。</summary>
public sealed class EventOption
{
    private readonly Func<Task>? _onChosen;

    public string Key { get; }

    public VisibleContent? OfferedContent { get; }

    public bool IsLocked => _onChosen is null;

    public bool IsEnabled => _onChosen is not null;

    public EventOption(string key, Func<Task>? onChosen, VisibleContent? offeredContent = null)
    {
        Key = key ?? throw new ArgumentNullException(nameof(key));
        _onChosen = onChosen;
        OfferedContent = offeredContent;
    }

    // AlphaSlayer: what the game's EventOption shows (the observation's event options). Display only.

    /// <summary>The game's TextKey ("EVENT.pages.PAGE.options.OPTION"); null resolves it from <see cref="Key"/>.</summary>
    public string? TextKey { get; private set; }

    /// <summary>The game's HoverTips, as their sources (expanded to tip ids by the observation).</summary>
    public IReadOnlyList<HoverTipSource> HoverTips { get; private set; } = [];

    /// <summary>The relic the option gives (the game's EventOption.Relic: Ancient options).</summary>
    public Models.RelicModel? Relic { get; private set; }

    /// <summary>The game's WillKillPlayer (ThatDoesDamage / ThatDecreasesMaxHp / ThatWillKillPlayerIf).</summary>
    public Func<Entities.Players.Player, bool>? WillKillPlayer { get; private set; }

    public bool IsProceed { get; private set; }

    /// <summary>Set when chosen (the game's EventOption.WasChosen).</summary>
    public bool WasChosen { get; internal set; }

    public EventOption WithTextKey(string textKey) { TextKey = textKey; return this; }

    public EventOption WithHoverTips(params HoverTipSource[] tips) { HoverTips = tips; return this; }

    public EventOption WithHoverTips(IEnumerable<HoverTipSource> tips) { HoverTips = tips.ToArray(); return this; }

    public EventOption WithRelic(Models.RelicModel relic) { Relic = relic; return this; }

    public EventOption AsProceed() { IsProceed = true; return this; }

    public EventOption ThatDoesDamage(decimal damage) =>
        ThatWillKillPlayerIf(player => player.Creature.CurrentHp <= damage);

    public EventOption ThatDecreasesMaxHp(decimal value) =>
        ThatWillKillPlayerIf(player => player.Creature.MaxHp <= value);

    public EventOption ThatWillKillPlayerIf(Func<Entities.Players.Player, bool> willKillPlayer)
    {
        WillKillPlayer = willKillPlayer;
        return this;
    }

    internal EventOption RebindForRun(Func<Delegate, Delegate> mapCallback)
    {
        // One graph mapper owns all Method/Target and invocation-list reconstruction.
        Func<Task>? rebound = _onChosen is null
            ? null : (Func<Task>)mapCallback(_onChosen);
        return new EventOption(Key, rebound, OfferedContent)
        {
            TextKey = TextKey, HoverTips = HoverTips, Relic = Relic, IsProceed = IsProceed, WasChosen = WasChosen,
            WillKillPlayer = WillKillPlayer is null ? null : (Func<Entities.Players.Player, bool>)mapCallback(WillKillPlayer),
        };
    }

    public Task Invoke() => _onChosen?.Invoke()
        ?? throw new InvalidOperationException("Locked event options cannot be chosen.");
}

/// <summary>AlphaSlayer: one of the game's HoverTipFactory calls on an event option (FromCardWithCardHoverTips,
/// FromRelic, FromPotion, FromEnchantment, Static, FromKeyword, ...): Kind names the factory, Id the model or tip.</summary>
public sealed record HoverTipSource(string Kind, string Id)
{
    public static HoverTipSource Card<T>(bool upgrade = false) where T : Models.CardModel =>
        new(upgrade ? "card_upgraded" : "card", Models.ModelDb.GetId<T>().Entry);
    /// <summary>FromCard alone (no card hover tips).</summary>
    public static HoverTipSource CardOnly<T>(bool upgrade = false) where T : Models.CardModel =>
        new(upgrade ? "card_only_upgraded" : "card_only", Models.ModelDb.GetId<T>().Entry);
    /// <summary>FromCard(card): that card instance alone ("CARD.X", "+" when upgraded).</summary>
    public static HoverTipSource CardOnly(Models.CardModel card) =>
        new(card.IsUpgraded ? "card_only_upgraded" : "card_only", card.Id.Entry);
    public static HoverTipSource Relic<T>() where T : Models.RelicModel => new("relic", Models.ModelDb.GetId<T>().Entry);
    /// <summary>RelicModel.HoverTips of a held relic: a wax relic's title reads through Toy Box's wax prefix.</summary>
    public static HoverTipSource RelicInstance(Models.RelicModel relic) =>
        new(relic.IsWax ? "relic_wax" : "relic", relic.Id.Entry);
    public static HoverTipSource RelicExcludingItself<T>() where T : Models.RelicModel =>
        new("relic_excluding_itself", Models.ModelDb.GetId<T>().Entry);
    public static HoverTipSource Potion<T>() where T : Models.PotionModel => new("potion", Models.ModelDb.GetId<T>().Entry);
    public static HoverTipSource Enchantment<T>() where T : Models.EnchantmentModel =>
        new("enchantment", Models.ModelDb.GetId<T>().Entry);
    public static HoverTipSource Power<T>() where T : Models.PowerModel => new("power", Models.ModelDb.GetId<T>().Entry);
    public static HoverTipSource Static(string tip) => new("static", tip);
    public static HoverTipSource Keyword(Entities.Cards.CardKeyword keyword) => new("keyword", keyword.ToString());
}
