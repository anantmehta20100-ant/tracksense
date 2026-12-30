"""Frame by frame pipeline: detections, identities, contacts, contamination."""
from .contact import ContactDetector
from .detect import GROUP
from .graph import HANDS, ContaminationGraph, Level
from .identity import IdentityTracker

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
        self.time = 0.0

    def step(self, time, detections):
        self.time = time
        for ids in self.identity.step(time, detections):
            self.graph.identity_lost(time, ids)
        shapes = {t.id: ([t.det.polygon], t.det.confidence) for t in self.identity.visible() if t.time == time}
        hands = [d for d in detections if GROUP[d.cls] == 2 and d.confidence >= 0.35]
        if hands:
            shapes[HANDS] = ([h.polygon for h in hands], max(h.confidence for h in hands))
        started, ended = self.contact.step(time, shapes)
        for a, b, start, confidence in started:
            self.graph.contact_start(start, a, b, confidence)
        for a, b, end in ended:
            self.graph.contact_end(end, a, b)

    def mark_source(self, obj):
        if obj not in self.identity.tracks:
            raise KeyError(obj)
        self.graph.mark_source(self.time, obj)

    def view_interrupted(self):
        """The camera was away, so look alike objects may have been moved without us seeing it."""
        for cls in {t.cls for t in self.identity.tracks.values()}:
            ids = sorted(t.id for t in self.identity.tracks.values() if t.cls == cls)
            if len(ids) > 1:
                self.graph.identity_lost(self.time, ids)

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
                "chain": [{"id": s["id"], "label": display_name(s["id"]), "time": round(s["time"], 2), "how": s["how"],
                           "confidence": s["confidence"]} for s in self.graph.chain(t.id)],
            })
        return out

    def log(self):
        out = []
        for i, e in enumerate(self.graph.state.log):
            who = [display_name(x) for x in e["ids"] if x]
            text = {
                "contact": lambda: f"{who[0]} touched {who[1]}",
                "source": lambda: f"{who[0]} marked as allergen source",
                "contaminated": lambda: f"{who[0]} contaminated by {who[-1]}",
                "possible": lambda: (f"{who[0]} possibly contaminated by {who[-1]}" if e.get("how") == "contact"
                                     else f"{who[0]} possibly contaminated: it may have been mixed up with {who[-1]}"),
                "uncertain": lambda: f"Cannot tell {' and '.join(who)} apart. Both marked uncertain",
            }[e["kind"]]()
            out.append({"seq": i, "time": round(e["time"], 2), "kind": e["kind"], "text": text,
                        "ids": [x for x in e["ids"] if x], "confidence": e.get("confidence")})
        return out
