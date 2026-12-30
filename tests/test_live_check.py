"""live_check.py against a scripted app: the numbers it saves must follow what the app reports."""
import pytest

import live_check


def obj(id, x, state="none"):
    return {"id": id, "cls": id.split("-")[0], "visible": True, "state": state, "polygon": [[x, 0.1], [x + 0.1, 0.1], [x, 0.3]]}


class ScriptedApp:
    def __init__(self, switch_on=(), brush=False):
        self.ids = {"plate-1": 0.7, "plate-2": 0.1, "bowl-1": 0.4, "cup-1": 0.9, "spoon-1": 0.3, "fork-1": 0.5}
        self.levels, self.events, self.switch_on, self.brush = {}, [], switch_on, brush
        self.empty, self.opened, self.covers = True, 0, 0

    def state(self):
        objects = [] if self.empty else [obj(i, x, self.levels.get(i, "none")) for i, x in self.ids.items()]
        return {"status": "running", "source": {"type": "camera", "id": "0"}, "device": "Test", "fps": 30, "objects": objects, "events": self.events}

    def post(self, path, **body):
        if path == "source":
            self.levels[body["id"]] = "source"
        if path == "input":
            self.opened += 1

    def ask(self, text):
        self.empty = text.startswith("1/5")
        if text.startswith("3/5"):
            self.covers += 1
            if self.covers in self.switch_on:
                self.ids[f"fork-{self.covers + 1}"] = self.ids.pop(next(i for i in self.ids if i.startswith("fork")))
        if text.startswith("4/5") and self.brush:
            self.events.append({"seq": 0, "kind": "contact", "ids": ["fork-1", "plate-2"], "text": "Fork 1 touched Plate 2"})
        if text.startswith("5/5"):
            self.levels.update({"bowl-1": "contaminated", "plate-1": "contaminated", next(i for i in self.ids if i.startswith("fork")): "contaminated"})


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(live_check.time, "sleep", lambda s: None)
    monkeypatch.setattr(live_check, "watch", lambda app, seconds: [app.state()])


def test_good_run():
    app = ScriptedApp()
    r = live_check.check(app, app.ask, lambda t: None)
    assert app.levels["plate-2"] == "source", "the left plate must be the source"
    assert r["occlusions"] == {"total": 5, "id_kept": 5, "marked_uncertain": 0, "id_switches": 0, "lost": 0, "not_measured": 0}
    assert r["false_contacts_in_near_miss"] == 0 and r["objects_seen_on_empty_counter"] == 0
    assert all(r["chain"][k] for k in ("fork_contaminated", "bowl_contaminated", "right_plate_contaminated", "cup_and_spoon_untouched"))


def test_switches_and_false_contacts_are_counted():
    app = ScriptedApp(switch_on=(2, 4), brush=True)
    r = live_check.check(app, app.ask, lambda t: None)
    assert r["occlusions"]["id_switches"] == 2 and r["false_contacts_in_near_miss"] == 1


def test_missing_objects_stop_the_test_with_a_reason():
    app = ScriptedApp()
    del app.ids["bowl-1"]
    assert "stopped" in live_check.check(app, app.ask, lambda t: None)


def test_undetected_items_are_not_counted_as_good():
    app = ScriptedApp()
    del app.ids["cup-1"]
    ask = app.ask

    def lose_fork(text):
        ask(text)
        if text.startswith("3/5"):
            app.ids.pop("fork-1", None)
        if text.startswith("4/5"):
            app.ids["fork-1"] = 0.5
    r = live_check.check(app, lose_fork, lambda t: None)
    assert r["occlusions"]["id_kept"] == 0 and r["occlusions"]["lost"] == 1 and r["occlusions"]["not_measured"] == 4
    assert r["chain"]["cup_and_spoon_untouched"] is not True
