// What the probe's Encoder.cs (linked into SimServe) uses from the probe and the game.

namespace AlphaSlayer.Probe
{
    static class Probe
    {
        /// <summary>The SimServe command line, set before the encoder is first used.</summary>
        public static string[] Args = [];

        public static bool HasFlag(string name) => Args.Contains("--" + name);
    }
}

namespace MegaCrit.Sts2.Core.Rooms
{
    /// <summary>The game's RoomType, whose names the encoder indexes (identical to the sim's).</summary>
    public enum RoomType { Unassigned, Monster, Elite, Boss, Treasure, Shop, Event, RestSite, Map }
}
