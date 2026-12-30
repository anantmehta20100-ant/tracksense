"""Frame by frame pipeline: detections, identities, contacts, contamination."""
import numpy as np

from .contact import ContactDetector
from .detect import GROUP, inside, raster
from .graph import HANDS, ContaminationGraph, Level
from .identity import IdentityTracker, classes, provisional

CLEARANCE = 0.025      # room around a dish, as a share of the frame width, for its outline to count as unobstructed
LABELS = {Level.NONE: "No contact seen", Level.POSSIBLE: "Possibly contaminated", Level.CONTAMINATED: "Contaminated"}
NAMES = {Level.NONE: "none", Level.POSSIBLE: "possible", Level.CONTAMINATED: "contaminated"}


def display_name(obj):
    if obj == HANDS:
        return "Hands"
    cls, number = obj.rsplit("-", 1)
    return f"{cls.capitalize()} {number}"


class Pipeline:
    def __init__(self, size, hands_carry=False, identity=None, contact=None):
        self.size = size
        self.identity = IdentityTracker(size, identity)
        self.contact = ContactDetector(size, contact)
        self.graph = ContaminationGraph(hands_carry)
        self.time, self.whole = 0.0, {}
        self.early, self.gaps = [], []

    def step(self, time, detections):
        self.connect(time, *self.observe(time, detections))

    def observe(self, time, detections):
        """Who is where. Does not depend on contacts."""
        lost = self.identity.step(time, detections)
        shapes = {t.id: (self._outlines(t, detections), t.det.confidence) for t in self.identity.visible() if t.time == time}
        # Things without an ID are watched too, so that nothing they touched is lost when they get one.
        shapes.update({name: ([d.polygon], d.confidence) for name, d in self.identity.candidates().items()})
        hands = [d for d in detections if GROUP[d.cls] == 2 and d.confidence >= 0.35]
        assumed = self._stacked(time)
        if hands:
            shapes[HANDS] = ([h.polygon for h in hands], max(h.confidence for h in hands))
            assumed += [(HANDS, t.id) for t in self.identity.under_hand()]
        return lost, shapes, assumed, [t.id for t in self.identity.veiled()], list(self.identity.named), [provisional(k) for k in self.identity.expired]

    def _outlines(self, track, detections):
        """The outline of a dish shrinks where something covers its edge, which looks like a gap at the moment of contact.
        While the dish stays where it was, its last unobstructed outline counts too."""
        det = track.det
        if GROUP[det.cls] != 1:
            return [det.polygon]
        room = det.box + np.array([-1, -1, 1, 1]) * CLEARANCE * self.size[0]
        if not any(GROUP[d.cls] != 1 and (d.box[:2] < room[2:]).all() and (d.box[2:] > room[:2]).all() for d in detections):
            self.whole[track.id] = det.polygon
            return [det.polygon]
        whole = self.whole.get(track.id)
        if whole is None:
            return [det.polygon]
        if not inside(det.polygon, whole, self.size):
            del self.whole[track.id]
            return [det.polygon]
        return [det.polygon, whole]

    def connect(self, time, lost, shapes, assumed, veiled, named=(), expired=()):
        """Who touches whom, and what that spreads."""
        self.time = time
        for ids in lost:
            # Nobody knows any more which of them was touching what. Contacts that go on are found again at once.
            for a, b in self.contact.forget(ids):
                self.graph.contact_end(time - 1e-6, a, b)
            self.graph.identity_lost(time, ids)
        for old, new in named:
            self._name(time, old, new)
        if expired:
            self.contact.forget(expired)
            self.early = [e for e in self.early if not set(e[2:4]) & set(expired)]
        started, ended = self.contact.step(time, shapes, assumed, veiled)
        self._record([(True, t, a, b, sure) for a, b, t, sure in started] + [(False, t, a, b, 0.0) for a, b, t in ended])

    def _record(self, events):
        for e in events:
            start, t, a, b, sure = e
            if "?" in a[0] + b[0]:
                self.early.append(e)
            elif start:
                self.graph.contact_start(t, a, b, sure)
            else:
                self.graph.contact_end(t, a, b)

    def _name(self, time, old, new):
        """An ID was assigned. Its earlier contacts now count from the moment they happened."""
        swap = lambda x: new if x == old else x
        events = [(s, t, swap(a), swap(b), c) for s, t, a, b, c in self.early if old in (a, b)]
        self.early = [e for e in self.early if old not in e[2:4]]
        first = min((e[1] for e in events), default=time) - 1e-6
        for pair in self.contact.rename(old, new):
            self.graph.contact_end(first, *pair)
        self._record([e for e in events if e[2] != e[3]])

    def _stacked(self, time):
        """Pairs where a dish now stands on top of the last place of an object that vanished without a hand on it."""
        out = []
        dishes = [t for t in self.identity.visible() if t.time == time and GROUP[t.cls] == 1]
        for under in self.identity.missing():
            if under.covered >= 0.3:
                continue
            below = raster([under.det.polygon], self.size, 1 / 8)
            for top in dishes:
                above = raster([top.det.polygon], self.size, 1 / 8)
                both = (below & above).sum()
                if both >= 0.4 * below.sum() or (GROUP[under.cls] == 1 and both >= 0.6 * above.sum()):
                    out.append((under.id, top.id))
        return out

    def mark_source(self, obj):
        if obj not in self.identity.tracks:
            raise KeyError(obj)
        self.graph.mark_source(self.time, obj)

    def view_interrupted(self, now=None):
        """The camera was away, so look alike objects may have been moved without us seeing it."""
        self.gaps.append((self.time, self.time if now is None else now))
        tracks = self.identity.tracks.values()
        for cls in {c for t in tracks for c in classes(t.votes)}:
            ids = sorted(t.id for t in tracks if cls in classes(t.votes))
            if len(ids) > 1:
                self.graph.identity_lost(self.time, ids)
        self.identity.interrupted()
        self.whole.clear()

    def objects(self):
        out = []
        for t in self.identity.tracks.values():
            level = self.graph.level(t.id)
            source = t.id in self.graph.state.sources
            out.append({
                "id": t.id, "label": display_name(t.id), "cls": t.cls, "visible": t.visible,
                "state": "source" if source else NAMES[level],
                "state_label": "Allergen source" if source else LABELS[level],
                "uncertain": self.graph.is_uncertain(t.id),
                "polygon": [[round(float(x) / self.size[0], 4), round(float(y) / self.size[1], 4)] for x, y in t.det.polygon],
                "chain": [{"id": s["id"], "label": display_name(s["id"]), "time": round(max(0, s["time"]), 2), "how": s["how"],
                           "confidence": s["confidence"]} for s in self.graph.chain(t.id)],
            })
        return out

    def reset(self):
        self.graph.reset(self.time)
        self.early, self.gaps = [], []

    def log(self):
        gaps = [{"time": a, "kind": "gap", "ids": [], "length": b - a} for a, b in self.gaps]
        out = []
        for i, e in enumerate(sorted(self.graph.state.log + gaps, key=lambda e: e["time"])):
            who = [display_name(x) for x in e["ids"] if x]
            text = {
                "contact": lambda: f"{who[0]} touched {who[1]}",
                "source": lambda: f"{who[0]} marked as allergen source",
                "contaminated": lambda: f"{who[0]} contaminated by {who[-1]}",
                "possible": lambda: (f"{who[0]} possibly contaminated by {who[-1]}" if e.get("how") == "contact"
                                     else f"{who[0]} possibly contaminated: it may have been mixed up with {who[-1]}"),
                "gap": lambda: f"No picture for {e['length']:.1f} s. Contacts in that time were not seen",
                "uncertain": lambda: f"Cannot tell {' and '.join(who)} apart. Both marked uncertain",
            }[e["kind"]]()
            out.append({"seq": i, "time": round(max(0, e["time"]), 2), "kind": e["kind"], "text": text,
                        "ids": [x for x in e["ids"] if x], "confidence": e.get("confidence")})
        return out
