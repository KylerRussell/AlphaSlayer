# Vendored sts2-sim

Upstream: https://github.com/iRyougi/sts2-sim (MIT, see LICENSE), commit 1854baa9227aac9d3042e4696568f7d911e62296 (2026-10-24).

AlphaSlayer trains in this sim and corrects it to match the real game. The reference is the
Godot probe (probe/, `--probe=runserve`): `python/simref_record.py` records real-game runs and
`sim/replay` replays them here, reporting the first state mismatch per run. Every local change
to the sim is listed in sim/CHANGES.md with the replay case that motivated it.
