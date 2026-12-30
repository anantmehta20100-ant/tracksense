import pytest

from tracksense.graph import HANDS, ContaminationGraph, Level

NONE, POSSIBLE, CONTAMINATED = Level.NONE, Level.POSSIBLE, Level.CONTAMINATED


def touch(g, start, a, b, length=0.5):
    g.contact_start(start, a, b)
    g.contact_end(start + length, a, b)


def levels(g, *ids):
    return [g.level(i) for i in ids]


def test_nothing_without_a_source():
    g = ContaminationGraph()
    touch(g, 1, "fork", "plate")
    assert levels(g, "fork", "plate") == [NONE, NONE]


def test_flagship_chain_and_bystanders():
    g = ContaminationGraph()
    g.mark_source(0, "plate_a")
    touch(g, 1, "fork", "plate_a")
    touch(g, 3, "fork", "bowl")
    touch(g, 5, "fork", "plate_b")
    assert levels(g, "plate_a", "fork", "bowl", "plate_b") == [CONTAMINATED] * 4
    assert levels(g, "spoon", "cup") == [NONE, NONE]
    assert [s["id"] for s in g.chain("plate_b")] == ["plate_a", "fork", "plate_b"]
    assert [s["time"] for s in g.chain("plate_b")] == [0, 1, 5]


def test_wrong_order_does_not_spread_backwards():
    g = ContaminationGraph()
    g.mark_source(0, "plate_a")
    touch(g, 1, "fork", "plate_b")
    touch(g, 3, "fork", "plate_a")
    assert g.level("fork") == CONTAMINATED
    assert g.level("plate_b") == NONE


def test_contact_that_ended_before_marking_does_not_spread():
    g = ContaminationGraph()
    touch(g, 1, "fork", "plate")
    g.mark_source(2, "plate")
    assert g.level("fork") == NONE


def test_contact_still_active_when_marked_spreads():
    g = ContaminationGraph()
    g.contact_start(1, "fork", "plate")
    g.mark_source(2, "plate")
    assert g.level("fork") == CONTAMINATED
    assert g.chain("fork")[-1]["time"] == 2


def test_overlapping_contacts_spread_when_the_middle_object_changes():
    g = ContaminationGraph()
    g.mark_source(0, "a")
    g.contact_start(1, "b", "c")
    g.contact_start(2, "a", "b")
    assert levels(g, "b", "c") == [CONTAMINATED, CONTAMINATED]
    assert g.chain("c")[-1]["time"] == 2


def test_long_chain():
    g = ContaminationGraph()
    g.mark_source(0, "o0")
    for i in range(200):
        touch(g, i + 1, f"o{i}", f"o{i + 1}")
    assert g.level("o200") == CONTAMINATED
    assert [s["id"] for s in g.chain("o200")] == [f"o{i}" for i in range(201)]


def test_long_chain_in_reverse_order_spreads_one_step():
    g = ContaminationGraph()
    g.mark_source(0, "o0")
    for i in range(50):
        touch(g, 100 - i, f"o{i}", f"o{i + 1}")
    assert g.level("o1") == CONTAMINATED
    assert g.level("o2") == NONE


def test_events_added_late_are_replayed_in_time_order():
    g = ContaminationGraph()
    g.mark_source(0, "a")
    touch(g, 5, "b", "c")
    assert g.level("c") == NONE
    touch(g, 2, "a", "b")
    assert g.level("c") == CONTAMINATED


def test_two_sources():
    g = ContaminationGraph()
    g.mark_source(0, "a")
    g.mark_source(0, "x")
    touch(g, 1, "a", "b")
    touch(g, 1, "x", "y")
    assert levels(g, "b", "y") == [CONTAMINATED, CONTAMINATED]
    assert g.chain("y")[0]["id"] == "x"


def test_first_cause_is_kept():
    g = ContaminationGraph()
    g.mark_source(0, "a")
    touch(g, 1, "a", "b")
    touch(g, 4, "a", "b")
    assert g.chain("b")[-1]["time"] == 1


def test_reset_clears_state_but_keeps_ongoing_contact():
    g = ContaminationGraph()
    g.mark_source(0, "plate")
    g.contact_start(1, "fork", "plate")
    touch(g, 2, "fork", "bowl")
    g.reset(5)
    assert levels(g, "plate", "fork", "bowl") == [NONE, NONE, NONE]
    assert g.chain("fork") == []
    g.mark_source(6, "fork")
    assert g.level("plate") == CONTAMINATED
    assert g.level("bowl") == NONE


def test_uncertain_identity_makes_both_possible():
    g = ContaminationGraph()
    g.mark_source(0, "fork_1")
    g.identity_lost(2, ["fork_1", "fork_2"])
    assert levels(g, "fork_1", "fork_2") == [POSSIBLE, POSSIBLE]
    assert g.is_uncertain("fork_1") and g.is_uncertain("fork_2")
    touch(g, 3, "fork_2", "bowl")
    assert g.level("bowl") == POSSIBLE
    assert [s["id"] for s in g.chain("bowl")] == ["fork_1", "fork_2", "bowl"]


def test_spread_before_the_identity_was_lost_stays_certain():
    g = ContaminationGraph()
    g.mark_source(0, "fork_1")
    touch(g, 1, "fork_1", "plate")
    g.identity_lost(2, ["fork_1", "fork_2"])
    assert g.level("plate") == CONTAMINATED


def test_uncertain_between_equal_states_changes_no_level():
    g = ContaminationGraph()
    g.identity_lost(1, ["fork_1", "fork_2"])
    assert levels(g, "fork_1", "fork_2") == [NONE, NONE]
    assert g.is_uncertain("fork_1")
    h = ContaminationGraph()
    h.mark_source(0, "fork_1")
    h.mark_source(0, "fork_2")
    h.identity_lost(1, ["fork_1", "fork_2"])
    assert levels(h, "fork_1", "fork_2") == [CONTAMINATED, CONTAMINATED]


def test_possible_is_upgraded_by_a_certain_contact_and_by_marking():
    g = ContaminationGraph()
    g.mark_source(0, "plate")
    g.mark_source(0, "fork_1")
    g.identity_lost(1, ["fork_1", "fork_2"])
    touch(g, 2, "fork_2", "plate")
    assert levels(g, "fork_1", "fork_2") == [POSSIBLE, CONTAMINATED]
    g.mark_source(3, "fork_1")
    assert g.level("fork_1") == CONTAMINATED
    assert not g.is_uncertain("fork_1")


@pytest.mark.parametrize("carry,expected", [(False, NONE), (True, CONTAMINATED)])
def test_hands_toggle(carry, expected):
    g = ContaminationGraph(hands_carry=carry)
    g.mark_source(0, "plate")
    touch(g, 1, HANDS, "plate")
    touch(g, 3, HANDS, "cup")
    assert g.level("cup") == expected


def test_hands_toggle_replays_history_both_ways():
    g = ContaminationGraph()
    g.mark_source(0, "plate")
    touch(g, 1, HANDS, "plate")
    touch(g, 3, HANDS, "cup")
    g.set_hands(True)
    assert [s["id"] for s in g.chain("cup")] == ["plate", HANDS, "cup"]
    g.set_hands(False)
    assert g.level("cup") == NONE
    assert all(HANDS not in e["ids"] for e in g.state.log)


def test_ongoing_contact_restores_certainty_after_identity_loss():
    g = ContaminationGraph()
    g.mark_source(0, "plate")
    g.contact_start(1, "fork_1", "plate")
    g.identity_lost(2, ["fork_1", "fork_2"])
    assert levels(g, "fork_1", "fork_2") == [CONTAMINATED, POSSIBLE]


def test_an_object_is_not_contaminated_again_by_what_it_contaminated():
    g = ContaminationGraph()
    g.contact_start(0, "fork_1", "plate")
    g.mark_source(1, "fork_1")
    g.identity_lost(2, ["fork_1", "fork_2"])
    assert levels(g, "fork_1", "fork_2", "plate") == [POSSIBLE, POSSIBLE, CONTAMINATED]
    assert g.chain("plate")[0]["how"] == "source"
