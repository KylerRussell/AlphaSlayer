using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Models;

namespace Sts2Sim.Core.Tests.AlphaSlayer;

/// <summary>AlphaSlayer: a player decision for tests of choices that upstream auto-picked (sim/CHANGES.md):
/// takes the first <c>count</c> candidates, clamped to the request's min..max.</summary>
internal sealed class FirstCardsSelection(int count = int.MaxValue) : ICardSelectionDecisionSource
{
    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
    {
        int n = Math.Clamp(count, request.MinCount, request.MaxCount);
        if (request.IsBundleSelection) n = 1;
        return Task.FromResult<IReadOnlyList<CardModel>>(request.Candidates.Take(n).ToArray());
    }
}
