"""Input model, JSON persistence, and an independent H1–H8/S1–S4 evaluator."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path


@dataclass
class Slot:
    id: str
    day: str
    period: int
    label: str


@dataclass
class Room:
    name: str
    capacity: int
    kind: str
    unavailable: list[str] = field(default_factory=list)


@dataclass
class Course:
    name: str
    room_types: list[str] = field(default_factory=list)


@dataclass
class Teacher:
    name: str
    courses: list[str]
    unavailable: list[str] = field(default_factory=list)
    penalties: dict[str, float] = field(default_factory=dict)


@dataclass
class Group:
    name: str
    size: int


@dataclass
class Requirement:
    group: str
    course: str
    periods: int
    penalties: dict[str, float] = field(default_factory=dict)


@dataclass
class Problem:
    rooms: list[Room] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    courses: list[Course] = field(default_factory=list)
    teachers: list[Teacher] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    requirements: list[Requirement] = field(default_factory=list)
    weights: list[float] = field(default_factory=lambda: [1, 1, 3, 1])

    def ordered_slots(self) -> list[Slot]:
        days = list(dict.fromkeys(s.day for s in self.slots))
        return sorted(self.slots, key=lambda s: (days.index(s.day), s.period))

    def validate(self) -> list[str]:
        errors = []
        for title, items, key in [
            ("room", self.rooms, lambda x: x.name),
            ("slot", self.slots, lambda x: x.id),
            ("course", self.courses, lambda x: x.name),
            ("teacher", self.teachers, lambda x: x.name),
            ("group", self.groups, lambda x: x.name),
            ("requirement", self.requirements, lambda x: (x.group, x.course)),
        ]:
            if not items:
                errors.append(f"Add at least one {title}.")
            keys = [key(x) for x in items]
            if len(set(keys)) != len(keys):
                errors.append(f"Duplicate {title} identifiers.")
            if any(isinstance(k, str) and not k.strip() for k in keys):
                errors.append(f"Empty {title} identifier.")
        slots = {s.id for s in self.slots}
        courses = {c.name for c in self.courses}
        groups = {g.name: g for g in self.groups}
        if len({(s.day, s.period) for s in self.slots}) != len(self.slots):
            errors.append("Each day/period pair must be unique.")
        for s in self.slots:
            if not s.day.strip() or not s.label.strip() or type(s.period) is not int or s.period < 1:
                errors.append(f"Slot {s.id}: day, label, and positive integer period required.")
        # Period indices describe consecutive periods within each day.
        for day in dict.fromkeys(s.day for s in self.slots):
            periods = sorted(s.period for s in self.slots if s.day == day)
            if periods != list(range(1, len(periods) + 1)):
                errors.append(f"{day}: period numbers must be contiguous, starting at 1.")
        for r in self.rooms:
            if type(r.capacity) is not int or r.capacity < 1 or not r.kind.strip():
                errors.append(f"Room {r.name}: positive capacity and room type required.")
        for g in self.groups:
            if type(g.size) is not int or g.size < 1:
                errors.append(f"Group {g.name}: size must be a positive integer.")
        for t in self.teachers:
            if not set(t.courses) <= courses:
                errors.append(f"Teacher {t.name}: unknown qualified course.")
        for entity in [*self.rooms, *self.teachers]:
            if not set(entity.unavailable) <= slots:
                errors.append(f"{entity.name}: unknown unavailable slot.")
        for entity in [*self.teachers, *self.requirements]:
            if not set(entity.penalties) <= slots:
                errors.append("Preference refers to an unknown slot.")
            if any(not number(v) for v in entity.penalties.values()):
                errors.append("Penalties must be finite nonnegative numbers.")
        if len(self.weights) != 4 or any(not number(w) for w in self.weights):
            errors.append("Provide four finite nonnegative objective weights.")
        for req in self.requirements:
            if req.group not in groups or req.course not in courses:
                errors.append(f"{req.group}/{req.course}: unknown group or course.")
            if type(req.periods) is not int or req.periods < 1:
                errors.append(f"{req.group}/{req.course}: periods must be a positive integer.")
        return list(dict.fromkeys(errors))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, allow_incomplete: bool = False) -> Problem:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("The JSON document must be an object.")
        types = {"rooms": Room, "slots": Slot, "courses": Course, "teachers": Teacher,
                 "groups": Group, "requirements": Requirement}
        if set(data) - {*types, "weights"}:
            raise ValueError("Unknown fields in input document.")
        try:
            for key, kind in types.items():
                records = data.get(key, [])
                if not isinstance(records, list):
                    raise ValueError(f"{key} must be a list.")
                for record in records:
                    if not isinstance(record, dict) or set(record) - {f.name for f in fields(kind)}:
                        raise ValueError(f"Invalid fields in {key}.")
                    for name, value in record.items():
                        if name in ("capacity", "period", "periods", "size"):
                            valid = type(value) is int
                        elif name in ("unavailable", "room_types", "courses"):
                            valid = isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)
                        elif name == "penalties":
                            valid = isinstance(value, dict) and all(isinstance(k, str) and number(v) for k, v in value.items())
                        else:
                            valid = isinstance(value, str)
                        if not valid:
                            raise ValueError(f"Invalid value type for {key}.{name}.")
            if "weights" in data and not isinstance(data["weights"], list):
                raise ValueError("weights must be a list.")
            result = cls(**{key: [kind(**v) for v in data.get(key, [])] for key, kind in types.items()},
                         weights=data.get("weights", [1, 1, 3, 1]))
            errors = result.validate()
            if allow_incomplete:
                errors = [e for e in errors if not e.startswith("Add at least one ")]
        except (TypeError, AttributeError, KeyError) as exc:
            raise ValueError(f"Invalid input structure: {exc}") from exc
        if errors:
            raise ValueError("\n".join(errors))
        return result


def number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class Assignment:
    requirement: int
    teacher: str
    room: str
    slot: str


@dataclass
class Evaluation:
    hard: int
    components: tuple[float, float, int, int]
    soft: float
    violations: list[str]

    @property
    def key(self):
        return self.hard, self.soft


def evaluate(problem: Problem, schedule: list[Assignment], details: bool = True) -> Evaluation:
    """Check assignments independently of the solver; count resource excess per slot.

    Gap and adjacent-room-change counts use ordered periods, exactly as in S3/S4.
    Soft scores on infeasible candidates are diagnostic only.
    """
    teachers = {t.name: t for t in problem.teachers}
    rooms = {r.name: r for r in problem.rooms}
    courses = {c.name: c for c in problem.courses}
    groups = {g.name: g for g in problem.groups}
    slots = {s.id: s for s in problem.slots}
    counts = Counter()
    assigned_teachers = defaultdict(set)
    resources = Counter()
    occupancy = defaultdict(dict)
    hard, f1, f2 = 0, 0.0, 0.0
    violations = []

    def issue(message, amount=1):
        nonlocal hard
        hard += amount
        if details:
            violations.append(message)

    for a in schedule:
        if type(a.requirement) is not int or not 0 <= a.requirement < len(problem.requirements):
            issue("H1: assignment refers to an unknown requirement.")
            continue
        req = problem.requirements[a.requirement]
        counts[a.requirement] += 1
        assigned_teachers[a.requirement].add(a.teacher)
        t, r, s = teachers.get(a.teacher), rooms.get(a.room), slots.get(a.slot)
        if t is None or req.course not in t.courses:
            issue(f"H7: {a.teacher} is not qualified for {req.course}.")
        if r is None or r.capacity < groups[req.group].size or (courses[req.course].room_types and r.kind not in courses[req.course].room_types):
            issue(f"H8: {a.room} is unsuitable for {req.group}/{req.course}.")
        if s is None:
            issue(f"H4–H6: unknown time slot {a.slot}.")
            continue
        if t:
            if a.slot in t.unavailable:
                issue(f"H4: {t.name} unavailable at {a.slot}.")
            f1 += t.penalties.get(a.slot, 0)
        if r and a.slot in r.unavailable:
            issue(f"H5: {r.name} unavailable at {a.slot}.")
        f2 += req.penalties.get(a.slot, 0)
        for kind, name in [("H4 teacher", a.teacher), ("H5 room", a.room), ("H6 group", req.group)]:
            resources[kind, name, a.slot] += 1
        occupancy[req.group, s.day][s.period] = a.room
    for i, req in enumerate(problem.requirements):
        missing = abs(req.periods - counts[i])
        if missing:
            issue(f"H1: {req.group}/{req.course} needs {req.periods} periods; assigned {counts[i]}.", missing)
        if len(assigned_teachers[i]) > 1:
            issue(f"H2/H3: multiple teachers for {req.group}/{req.course}.", len(assigned_teachers[i]) - 1)
    for (kind, name, slot), count in resources.items():
        if count > 1:
            issue(f"{kind}: {name} has {count} simultaneous classes at {slot}.", count - 1)
    f3 = f4 = 0
    for periods in occupancy.values():
        f3 += max(periods) - min(periods) + 1 - len(periods)
        f4 += sum(periods[k] != periods[k + 1] for k in periods if k + 1 in periods)
    components = (f1, f2, f3, f4)
    return Evaluation(hard, components, sum(w * f for w, f in zip(problem.weights, components)), violations)
