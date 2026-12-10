"""ppo.RunBuffer fight_hp_label: 'total' labels every decision of a fight with the fight's hp loss;
'remaining' with the hp still to lose from that decision."""
from alphaslayer.unified import ppo as P


def _fight(label):
    buf = P.RunBuffer(fight_hp_label=label)
    for hp in (50, 45, 40):
        buf.add(0, "combat", {"player": {"hp": hp, "max_hp": 100}, "total_floor": 3}, [{}, {}], 0, -0.7, 0.1, 1,
                p_fight=0.9)
    buf.end_fight(0, True, 50, 30, 100, "Monster")
    buf.end_run(0, False, 0, 3)
    return [round(s.fight_hp, 6) for s in buf.done]


def test_labels():
    assert _fight("total") == [0.2, 0.2, 0.2]
    assert _fight("remaining") == [0.2, 0.15, 0.1]


if __name__ == "__main__":
    test_labels()
    print("ok test_labels")
