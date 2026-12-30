"""Contamination graph. State is always recomputed by replaying the event history in time order.

Levels: NONE (no contact seen), POSSIBLE (an identity was lost, so it may be contaminated), CONTAMINATED.
"""
from dataclasses import dataclass, field
from enum import IntEnum

HANDS = "hands"


def unnamed(obj):
    """Something that was seen but has no ID yet."""
    return obj[0] == "?"


class Level(IntEnum):
    NONE = 0
    POSSIBLE = 1
    CONTAMINATED = 2


START, SOURCE, LOST, END = range(4)


@dataclass
class Event:
    time: float
    kind: int
    ids: tuple
    confidence: float = 1.0


@dataclass
class State:
    level: dict = field(default_factory=dict)
    cause: dict = field(default_factory=dict)
    sources: set = field(default_factory=set)
    uncertain: set = field(default_factory=set)
    log: list = field(default_factory=list)


class ContaminationGraph:
    def __init__(self, hands_carry=False):
        self.hands_carry = hands_carry
        self.events = []
        self._state = None

    def _add(self, *event):
        self.events.append(Event(*event))
        self._state = None

    def contact_start(self, time, a, b, confidence=1.0):
        self._add(time, START, (a, b), confidence)

    def contact_end(self, time, a, b):
        """An end is confirmed late and dated back. It never goes before the latest start of the same contact."""
        starts = [e.time for e in self.events if e.kind == START and set(e.ids) == {a, b}]
        self._add(max([time, *starts]), END, (a, b))

    def mark_source(self, time, obj):
        self._add(time, SOURCE, (obj,))

    def identity_lost(self, time, ids, since=None, moved=False):
        """since = when the doubt began. moved = they may have been swapped at any moment from then until now."""
        since = time if since is None else min(since, time)
        self._add(since, LOST, tuple(ids))
        if moved and any(e.kind == SOURCE and e.time > since and e.ids[0] in ids for e in self.events):
            self._add(time, LOST, tuple(ids))

    def rename(self, old, new, since):
        """What was recorded for one name from that moment on happened to the other."""
        events = []
        for e in self.events:
            if old in e.ids and e.time >= since:
                ids = tuple(dict.fromkeys(new if i == old else i for i in e.ids))
                if len(ids) < len(e.ids) and len(ids) < 2:
                    continue
                if e.kind == LOST and not unnamed(old):
                    ids = (*e.ids, new)         # the owner of the old ID may still be one of those in doubt
                e = Event(e.time, e.kind, ids, e.confidence)
            events.append(e)
        self.events, self._state = events, None

    def touched(self, obj, since):
        return any(e.kind == START and e.time >= since and obj in e.ids and HANDS not in e.ids for e in self.events)

    def first(self, obj):
        """When something was first recorded for this name."""
        return min((e.time for e in self.events if obj in e.ids), default=None)

    def set_hands(self, carry):
        self.hands_carry = carry
        self._state = None

    def reset(self, time):
        """Forget sources and history, but keep contacts that are still happening."""
        active = {}
        for e in self._ordered():
            if e.kind == START:
                active[frozenset(e.ids)] = e
            elif e.kind == END:
                active.pop(frozenset(e.ids), None)
        self.events = [Event(time, START, e.ids, e.confidence) for e in active.values()]
        self._state = None

    def _ordered(self):
        """By time. At the same moment: starts first, ends last, marks and losses in the order they came in."""
        return sorted(self.events, key=lambda e: (e.time, {START: 0, END: 2}.get(e.kind, 1)))

    @property
    def state(self):
        if self._state is None:
            self._state = self._replay()
        return self._state

    def level(self, obj):
        return self.state.level.get(obj, Level.NONE)

    def is_uncertain(self, obj):
        return obj in self.state.uncertain

    def _replay(self):
        s = State()
        active = {}

        def raise_to(obj, level, cause):
            s.level[obj] = level
            s.cause[obj] = cause
            kind = "contaminated" if level == Level.CONTAMINATED else "possible"
            s.log.append({"time": cause["time"], "kind": kind, "ids": [obj, cause["via"]],
                          "how": cause["how"], "confidence": cause["confidence"]})

        def came_from(x, y):
            """An object never gets contamination back from something it passed it on to."""
            seen = set()
            while x is not None and x in s.cause and x not in seen:
                seen.add(x)
                x = s.cause[x]["via"]
                if x == y:
                    return True
            return False

        def spread(start, time):
            queue = [start]
            while queue:
                x = queue.pop(0)
                for pair, confidence in active.items():
                    if x not in pair:
                        continue
                    y = next(i for i in pair if i != x)
                    if s.level.get(y, Level.NONE) < s.level.get(x, Level.NONE) and not came_from(x, y):
                        raise_to(y, s.level[x], {"time": time, "via": x, "how": "contact", "confidence": confidence})
                        queue.append(y)

        for e in self._ordered():
            if HANDS in e.ids and not self.hands_carry:
                continue
            if e.kind == START:
                active[frozenset(e.ids)] = e.confidence
                s.log.append({"time": e.time, "kind": "contact", "ids": list(e.ids), "confidence": e.confidence})
                for obj in e.ids:
                    spread(obj, e.time)
            elif e.kind == END:
                active.pop(frozenset(e.ids), None)
            elif e.kind == SOURCE:
                obj = e.ids[0]
                s.sources.add(obj)
                s.uncertain.discard(obj)
                s.level[obj] = Level.CONTAMINATED
                s.cause[obj] = {"time": e.time, "via": None, "how": "source", "confidence": 1.0}
                s.log.append({"time": e.time, "kind": "source", "ids": [obj]})
                spread(obj, e.time)
            elif e.kind == LOST:
                # Something without an ID matters here only if it carries contamination.
                ids = [i for i in e.ids if not unnamed(i) or s.level.get(i, Level.NONE)]
                if len(ids) < 2:
                    continue
                if not s.uncertain.issuperset(ids):
                    s.log.append({"time": e.time, "kind": "uncertain", "ids": ids})
                s.uncertain.update(ids)
                levels = [s.level.get(i, Level.NONE) for i in ids]
                worst = ids[levels.index(max(levels))]
                if max(levels) == Level.NONE or min(levels) == Level.CONTAMINATED:
                    continue
                for obj in ids:
                    if s.level.get(obj, Level.NONE) == Level.NONE:
                        raise_to(obj, Level.POSSIBLE, {"time": e.time, "via": worst, "how": "identity", "confidence": 0.5})
                    else:
                        s.level[obj] = Level.POSSIBLE
                        s.sources.discard(obj)
                for obj in {*ids, *(i for pair in active for i in pair)}:
                    spread(obj, e.time)
        return s

    def chain(self, obj):
        """Steps from the source to this object, oldest first."""
        steps, seen = [], set()
        while obj is not None and obj in self.state.cause and obj not in seen:
            seen.add(obj)
            cause = self.state.cause[obj]
            steps.append({"id": obj, **cause})
            obj = cause["via"]
        return steps[::-1]
