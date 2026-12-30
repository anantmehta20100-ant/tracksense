"""Frame by frame pipeline: detections, identities, contacts, contamination."""
import numpy as np

from .contact import ContactDetector
from .detect import GROUP, inside, raster
from .graph import HANDS, ContaminationGraph, Level, unnamed
from .identity import IdentityTracker, classes

BLIND = 1.0            # seconds without a single detection after which things may have been moved unseen
CLEARANCE = 0.025      # room around a dish, as a share of the frame width, for its outline to count as unobstructed
LABELS = {Level.NONE: "No contact seen", Level.POSSIBLE: "Possibly contaminated", Level.CONTAMINATED: "Contaminated"}
NAMES = {Level.NONE: "none", Level.POSSIBLE: "possible", Level.CONTAMINATED: "contaminated"}


def display_name(obj):
    if obj == HANDS:
        return "Hands"
    if unnamed(obj):
        return "An item without an ID"
    cls, number = obj.rsplit("-", 1)
    return f"{cls.capitalize()} {number}"


class Pipeline:
    def __init__(self, size, hands_carry=False, identity=None, contact=None):
        self.size = size
        self.identity = IdentityTracker(size, identity, lambda name: self.graph.level(name) > Level.NONE)
        self.contact = ContactDetector(size, contact)
        self.graph = ContaminationGraph(hands_carry)
        self.time, self.whole = 0.0, {}
        self.gaps = []
        self.seen, self.dark = 0.0, False       # time of the last detection, and whether everything vanished at once after it

    def step(self, time, detections):
        if detections:
            if self.blind:
                self.view_interrupted(time, self.seen)
            self.seen, self.dark = time, False
        elif not self.dark:
            lately = [t for t in self.identity.tracks.values() if time - t.time < 1.5 and t.covered < 0.3 and not t.outside]
            self.dark = len(lately) > 1
        self.connect(time, *self.observe(time, detections))

    @property
    def blind(self):
        """Several items vanished at the same moment with no hand near them. The light went out or the lens is covered."""
        return self.dark and self.time - self.seen > BLIND

    def observe(self, time, detections):
        """Who is where. Does not depend on contacts."""
        self.identity.step(time, detections)
        shapes = {t.id: (self._outlines(t, detections), t.det.confidence) for t in self.identity.visible() if t.time == time}
        # Things without an ID are watched too, so that nothing they touched is lost when they get one.
        shapes.update({name: ([d.polygon], d.confidence) for name, d in self.identity.candidates().items()})
        # A dish that a hand or another dish covers is still there, until its place is seen empty or it turns up elsewhere.
        for t in self.identity.missing():
            if t.id in self.whole and not t.gone and (t.covered or t.buried):
                shapes[t.id] = [self.whole[t.id]], t.det.confidence
        hands = [d for d in detections if GROUP[d.cls] == 2 and d.confidence >= 0.35]
        assumed = self._stacked(time)
        if hands:
            shapes[HANDS] = ([h.polygon for h in hands], max(h.confidence for h in hands))
            assumed += [(HANDS, t.id) for t in self.identity.under_hand()]
        return self.identity.losses, shapes, assumed, [t.id for t in self.identity.veiled()], self.identity.named, self.identity.expired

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
        for loss in lost:
            if loss.touched and not self.graph.touched(loss.touched, loss.since):
                continue
            known = [i for i in loss.ids if not unnamed(i) or self.graph.level(i)]
            if len(known) > 1:
                # Nobody knows any more which of them was touching what. Contacts that go on are found again at once.
                for a, b in self.contact.forget(known):
                    self.graph.contact_end(loss.since - 1e-6, a, b)
            self.graph.identity_lost(time, loss.ids, loss.since, loss.moved)
        for old, new, since in named:
            first = min(self.graph.first(old) or time, time) if unnamed(old) else since
            for a, b, again in self.contact.rename(old, new):
                self.graph.contact_end(min(first, again) - 1e-6, a, b)
            self.graph.rename(old, new, since)
        self._end(expired)
        started, ended = self.contact.step(time, shapes, assumed, veiled)
        for a, b, t, sure in started:
            self.graph.contact_start(t, a, b, sure)
        for a, b, t in ended:
            self.graph.contact_end(t, a, b)

    def _end(self, expired):
        """Things without an ID that stayed away. What they touched still counts, but they touch nothing any more."""
        for name, seen in expired:
            for pair in self.contact.forget([name]):
                self.graph.contact_end(seen, *pair)

    def _stacked(self, time):
        """Pairs where a dish stands on top of the last place of an object that vanished, unless the object may be in a hand."""
        out = []
        dishes = [(t.id, t.det.polygon, t.rest) for t in self.identity.visible() if t.time == time and GROUP[t.cls] == 1]
        dishes += [(name, d.polygon, 0) for name, d in self.identity.candidates().items() if GROUP[d.cls] == 1]
        for under in self.identity.missing():
            if under.gone:
                continue
            below = raster([under.det.polygon], self.size, 1 / 8)
            held = not under.buried and under.covered >= 0.3 and (below & self.identity.hands).any()
            for top, polygon, rest in dishes:
                if held and rest < self.identity.frames(15):
                    continue
                above = raster([polygon], self.size, 1 / 8)
                both = (below & above).sum()
                if both >= 0.4 * below.sum() or (GROUP[under.cls] == 1 and both >= 0.6 * above.sum()):
                    out.append((under.id, top))
        return out

    def mark_source(self, obj):
        if obj not in self.identity.tracks:
            raise KeyError(obj)
        self.identity.settle(obj)
        self.graph.mark_source(self.time, obj)

    def view_interrupted(self, now=None, since=None):
        """The camera was away, so look alike objects may have been moved without us seeing it."""
        since = self.time if since is None else since
        joined = self.gaps and since - self.gaps[-1][1] < 5      # a camera that fails again and again is one gap
        self.gaps.append((self.gaps.pop()[0] if joined else since, self.time if now is None else now))
        tracks = self.identity.tracks.values()
        for cls in {c for t in tracks for c in classes(t.votes)}:
            ids = sorted(t.id for t in tracks if cls in classes(t.votes))
            if len(ids) > 1:
                self.graph.identity_lost(since, ids)
        self.identity.interrupted()
        self._end(self.identity.expired)
        self.whole.clear()

    def objects(self):
        out = []
        for t in self.identity.tracks.values():
            level = self.graph.level(t.id)
            source = t.id in self.graph.state.sources
            out.append({
                "id": t.id, "label": display_name(t.id), "cls": t.cls, "visible": t.visible, "away": round(self.time - t.time, 1),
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
        self.gaps = []

    def log(self):
        gaps = [{"time": a, "kind": "gap", "ids": [], "length": b - a} for a, b in self.gaps]
        out = []
        # A harmless contact of something that never got an ID is most likely a misread hand.
        told = [e for e in self.graph.state.log if e["kind"] != "contact" or all(not unnamed(i) or self.graph.level(i) for i in e["ids"])]
        for i, e in enumerate(sorted(told + gaps, key=lambda e: e["time"])):
            who = [display_name(x) for x in sorted((x for x in e["ids"] if x), key=unnamed)] if e["kind"] == "uncertain" else [display_name(x) for x in e["ids"] if x]
            who = [who[0], *(w.replace("An item", "an item") for w in who[1:])] if who else who
            text = {
                "contact": lambda: f"{who[0]} touched {who[1]}",
                "source": lambda: f"{who[0]} marked as allergen source",
                "contaminated": lambda: f"{who[0]} contaminated by {who[-1]}",
                "possible": lambda: (f"{who[0]} possibly contaminated by {who[-1]}" if e.get("how") == "contact"
                                     else f"{who[0]} possibly contaminated: it may have been mixed up with {who[-1]}"),
                "gap": lambda: f"No picture for {e['length']:.1f} s. Contacts in that time were not seen",
                "uncertain": lambda: f"Cannot tell {', '.join(who[:-1])} and {who[-1]} apart. {'Both' if len(who) == 2 else 'All'} marked uncertain",
            }[e["kind"]]()
            out.append({"seq": i, "time": round(max(0, e["time"]), 2), "kind": e["kind"], "text": text,
                        "ids": [x for x in e["ids"] if x], "confidence": e.get("confidence")})
        return out
