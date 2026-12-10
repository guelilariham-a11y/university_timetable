"""Three separate algorithms sharing only the model, evaluator, and valid domains.

CSP returns its first feasible solution. GA uses no backtracking. Hybrid starts
with CSP and evolves only feasible individuals, retaining its best timetable.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import random
import threading
import time
from typing import Callable

from .model import Assignment, Evaluation, Problem, evaluate


@dataclass
class Settings:
    seconds: float = 8.0
    population: int = 50
    generations: int = 150
    mutation_rate: float = 0.4
    seed: int = 42

    def validate(self):
        import math
        if not math.isfinite(self.seconds) or not 0 < self.seconds <= 3600:
            raise ValueError("Time limit must be between 0 and 3600 seconds.")
        if type(self.population) is not int or not 4 <= self.population <= 1000:
            raise ValueError("Population must be an integer between 4 and 1000.")
        if type(self.generations) is not int or not 1 <= self.generations <= 100000:
            raise ValueError("Generations must be an integer between 1 and 100000.")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("Mutation probability must be between 0 and 1.")
        if type(self.seed) is not int:
            raise ValueError("Random seed must be an integer.")


@dataclass
class Result:
    method: str
    status: str
    schedule: list[Assignment]
    evaluation: Evaluation | None
    elapsed: float
    nodes: int = 0
    generations: int = 0
    initial_soft: float | None = None
    history: list[tuple[int, int, float]] = field(default_factory=list)
    message: str = ""


class Stopped(Exception):
    pass


class Context:
    def __init__(self, problem, settings, cancel, progress):
        self.problem = problem
        self.settings = settings
        self.cancel = cancel
        self.progress = progress
        self.start = time.monotonic()
        self.deadline = self.start + settings.seconds
        self.last_report = 0
        self.nodes = 0
        self.rng = random.Random(settings.seed)
        self.slot_order = {s.id: i for i, s in enumerate(problem.ordered_slots())}
        groups = {g.name: g for g in problem.groups}
        courses = {c.name: c for c in problem.courses}
        self.domains = []
        for i, req in enumerate(problem.requirements):
            self.check()
            by_teacher = {}
            for t in problem.teachers:
                if req.course not in t.courses:
                    continue
                assignments = [Assignment(i, t.name, r.name, s.id)
                               for s in problem.ordered_slots() if s.id not in t.unavailable
                               for r in problem.rooms if s.id not in r.unavailable
                               and r.capacity >= groups[req.group].size
                               and (not courses[req.course].room_types or r.kind in courses[req.course].room_types)]
                if len({a.slot for a in assignments}) >= req.periods:
                    by_teacher[t.name] = assignments
            self.domains.append(by_teacher)
        self.teacher_penalties = {t.name: t.penalties for t in problem.teachers}

    def check(self):
        if self.cancel.is_set():
            raise Stopped("cancelled")
        if time.monotonic() >= self.deadline:
            raise Stopped("time_limit")

    def report(self, message, force=False):
        now = time.monotonic()
        if force or now - self.last_report >= 0.2:
            self.progress(message)
            self.last_report = now

    def cost(self, a):
        p = self.problem
        return (p.weights[0] * self.teacher_penalties[a.teacher].get(a.slot, 0)
                + p.weights[1] * p.requirements[a.requirement].penalties.get(a.slot, 0))


def _csp(ctx: Context) -> list[Assignment] | None:
    """MRV backtracking with forward checking and interchangeable-session symmetry.

    A requirement's next session must be later than its previous session. Every
    set of sessions has such an ordering, so this removes no feasible timetable.
    Forward checking requires enough distinct free slots for one consistent teacher.
    """
    p = ctx.problem
    partial = []
    remaining = [r.periods for r in p.requirements]
    chosen = {}
    last = defaultdict(lambda: -1)
    busy_t, busy_r, busy_g = set(), set(), set()

    def search():
        ctx.check()
        ctx.nodes += 1
        ctx.report(f"CSP: {ctx.nodes:,} search nodes; {len(partial)} sessions placed")
        if not any(remaining):
            return list(partial)
        best_index, best_options, best_key = None, None, None
        for i, req in enumerate(p.requirements):
            if not remaining[i]:
                continue
            ctx.check()
            options = []
            for teacher, domain in ctx.domains[i].items():
                if i in chosen and chosen[i] != teacher:
                    continue
                free = [a for a in domain
                        if ctx.slot_order[a.slot] > last[i]
                        and (a.teacher, a.slot) not in busy_t
                        and (a.room, a.slot) not in busy_r
                        and (req.group, a.slot) not in busy_g]
                if len({a.slot for a in free}) >= remaining[i]:
                    options.extend(free)
            if not options:
                return None
            key = (len(options) / remaining[i], -remaining[i])
            if best_key is None or key < best_key:
                best_index, best_options, best_key = i, options, key
        i = best_index
        req = p.requirements[i]
        # Cheap preference ordering helps the first feasible schedule; this is
        # deliberately not an exact soft-objective optimization algorithm.
        best_options.sort(key=lambda a: (ctx.cost(a), ctx.slot_order[a.slot], a.room))
        for a in best_options:
            ctx.check()
            previous_teacher, previous_slot = chosen.get(i), last[i]
            chosen[i], last[i] = a.teacher, ctx.slot_order[a.slot]
            remaining[i] -= 1
            partial.append(a)
            busy_t.add((a.teacher, a.slot))
            busy_r.add((a.room, a.slot))
            busy_g.add((req.group, a.slot))
            result = search()
            if result is not None:
                return result
            busy_t.remove((a.teacher, a.slot))
            busy_r.remove((a.room, a.slot))
            busy_g.remove((req.group, a.slot))
            partial.pop()
            remaining[i] += 1
            last[i] = previous_slot
            if previous_teacher is None:
                del chosen[i]
            else:
                chosen[i] = previous_teacher
        return None

    return search()


def _random_individual(ctx):
    """Randomized greedy initialization, without CSP or recursive repair."""
    blocks = [[] for _ in ctx.domains]
    order = list(range(len(blocks)))
    ctx.rng.shuffle(order)
    busy_t, busy_r, busy_g = set(), set(), set()
    for i in order:
        ctx.check()
        req = ctx.problem.requirements[i]
        teacher = ctx.rng.choice(list(ctx.domains[i]))
        domain = list(ctx.domains[i][teacher])
        ctx.rng.shuffle(domain)
        used = set()
        for _ in range(req.periods):
            candidates = [a for a in domain if a.slot not in used]
            a = min(candidates, key=lambda a: (
                int((a.teacher, a.slot) in busy_t) + int((a.room, a.slot) in busy_r)
                + int((req.group, a.slot) in busy_g), ctx.rng.random()))
            blocks[i].append(a)
            used.add(a.slot)
            busy_t.add((a.teacher, a.slot))
            busy_r.add((a.room, a.slot))
            busy_g.add((req.group, a.slot))
    return [a for block in blocks for a in block]


def _conflicting_indices(ctx, chromosome):
    uses = defaultdict(list)
    for j, a in enumerate(chromosome):
        group = ctx.problem.requirements[a.requirement].group
        for key in [("t", a.teacher, a.slot), ("r", a.room, a.slot), ("g", group, a.slot)]:
            uses[key].append(j)
    return list({j for indices in uses.values() if len(indices) > 1 for j in indices})


def _mutate(ctx, original, feasible_only=False):
    """Moves, compatible slot swaps, and whole-requirement teacher changes.

    Teacher mutations change the complete block, preserving H2/H3 by construction.
    In hybrid mode infeasible mutations are rejected, retaining the feasible parent.
    """
    conflicts = _conflicting_indices(ctx, original)
    for _ in range(12 if feasible_only else 1):
        ctx.check()
        child = list(original)
        j = ctx.rng.choice(conflicts) if conflicts and ctx.rng.random() < 0.85 else ctx.rng.randrange(len(child))
        a = child[j]
        mode = ctx.rng.random()
        if mode < 0.18:
            positions = [k for k, gene in enumerate(child) if gene.requirement == a.requirement]
            teacher = ctx.rng.choice(list(ctx.domains[a.requirement]))
            by_slot = defaultdict(list)
            for gene in ctx.domains[a.requirement][teacher]:
                by_slot[gene.slot].append(gene)
            picked = ctx.rng.sample(list(by_slot), len(positions))
            for k, slot in zip(positions, picked):
                child[k] = ctx.rng.choice(by_slot[slot])
        elif mode < 0.40 and len(child) > 1:
            k = ctx.rng.randrange(len(child))
            b = child[k]
            first = Assignment(a.requirement, a.teacher, a.room, b.slot)
            second = Assignment(b.requirement, b.teacher, b.room, a.slot)
            if first in ctx.domains[a.requirement][a.teacher] and second in ctx.domains[b.requirement][b.teacher]:
                child[j], child[k] = first, second
        else:
            domain = ctx.domains[a.requirement][a.teacher]
            candidates = ctx.rng.sample(domain, min(6, len(domain)))
            if conflicts:
                # Use the hard/soft ranking to guide mutation of a conflicting gene.
                trials = []
                for candidate in candidates:
                    trial = list(child)
                    trial[j] = candidate
                    trials.append((evaluate(ctx.problem, trial, False).key, trial))
                child = min(trials, key=lambda x: x[0])[1]
            else:
                child[j] = ctx.rng.choice(candidates)
        if not feasible_only or evaluate(ctx.problem, child, False).hard == 0:
            return child
    return list(original)


def _genetic(ctx, result, seed=None):
    p, rng, settings = ctx.problem, ctx.rng, ctx.settings
    feasible_only = seed is not None
    population = []
    if seed is not None:
        population.append(list(seed))
    # Build a diverse feasible population around the CSP seed in hybrid mode.
    while len(population) < settings.population:
        ctx.check()
        if seed is None:
            individual = _random_individual(ctx)
        else:
            individual = _mutate(ctx, rng.choice(population), True)
        population.append(individual)
        score = evaluate(p, individual, False)
        if result.evaluation is None or score.key < result.evaluation.key:
            result.schedule, result.evaluation = list(individual), score

    for generation in range(settings.generations + 1):
        ctx.check()
        ranked = sorted([(evaluate(p, c, False), c) for c in population], key=lambda item: item[0].key)
        score, best = ranked[0]
        if result.evaluation is None or score.key < result.evaluation.key:
            result.schedule, result.evaluation = list(best), score
        result.generations = generation
        result.history.append((generation, result.evaluation.hard, result.evaluation.soft))
        ctx.report(f"GA generation {generation}/{settings.generations}: "
                   f"hard violations {result.evaluation.hard}; soft cost {result.evaluation.soft:g}")
        if generation == settings.generations:
            break

        def select():
            return min(rng.sample(ranked, min(3, len(ranked))), key=lambda item: item[0].key)[1]

        next_population = [list(c) for _, c in ranked[:max(1, settings.population // 10)]]
        while len(next_population) < settings.population:
            ctx.check()
            parent_a, parent_b = select(), select()
            # Uniform crossover of complete group/course blocks preserves teacher consistency.
            inherit_a = {i for i in range(len(p.requirements)) if rng.random() < 0.5}
            child = [a if a.requirement in inherit_a else b for a, b in zip(parent_a, parent_b)]
            if feasible_only and evaluate(p, child, False).hard:
                child = list(parent_a)
            if rng.random() < settings.mutation_rate:
                child = _mutate(ctx, child, feasible_only)
            score = evaluate(p, child, False)
            # Save improvements immediately, even if a time limit interrupts this generation.
            if result.evaluation is None or score.key < result.evaluation.key:
                result.schedule, result.evaluation = list(child), score
            next_population.append(child)
        population = next_population


METHODS = ("Backtracking + CSP", "Genetic algorithm", "Hybrid CSP → GA")


def solve(problem: Problem, method: str, settings: Settings | None = None,
          cancel: threading.Event | None = None, progress: Callable[[str], None] | None = None) -> Result:
    errors = problem.validate()
    if errors:
        raise ValueError("\n".join(errors))
    settings = settings or Settings()
    settings.validate()
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if sum(r.periods for r in problem.requirements) > 400:
        raise ValueError("This teaching demo supports at most 400 required sessions per run.")
    start = time.monotonic()
    result = Result(method, "searching", [], None, 0)
    ctx = None
    try:
        ctx = Context(problem, settings, cancel if cancel is not None else threading.Event(), progress or (lambda _: None))
        impossible = [f"{r.group}/{r.course}" for r, domain in zip(problem.requirements, ctx.domains) if not domain]
        if impossible:
            result.status = "infeasible"
            result.message = "No qualified teacher has enough available, suitable room/slot choices for: " + ", ".join(impossible)
        elif method == METHODS[0]:
            schedule = _csp(ctx)
            if schedule is None:
                result.status, result.message = "infeasible", "CSP exhausted the search: no feasible timetable exists."
            else:
                result.schedule = schedule
                result.status = "feasible"
                result.message = "First feasible CSP timetable; soft optimality is not guaranteed."
        elif method == METHODS[1]:
            _genetic(ctx, result)
            result.status = "finished"
        else:
            ctx.report("Hybrid phase 1: CSP feasibility search", True)
            seed = _csp(ctx)
            if seed is None:
                result.status, result.message = "infeasible", "CSP exhausted the search: no feasible timetable exists."
            else:
                # Normalize gene order for block crossover, regardless of CSP variable order.
                seed.sort(key=lambda a: (a.requirement, ctx.slot_order[a.slot]))
                result.schedule, result.evaluation = seed, evaluate(problem, seed)
                result.initial_soft = result.evaluation.soft
                ctx.report(f"Hybrid phase 2: GA optimization (CSP soft cost {result.initial_soft:g})", True)
                _genetic(ctx, result, seed)
                result.status = "finished"
    except Stopped as exc:
        result.status = str(exc)
    result.elapsed = time.monotonic() - start
    result.nodes = ctx.nodes if ctx else 0
    if result.schedule:
        result.evaluation = evaluate(problem, result.schedule)
    if result.status == "finished":
        if result.evaluation is not None and result.evaluation.hard == 0:
            result.status = "feasible"
            result.message = "Feasible timetable found; heuristic optimization does not prove soft optimality."
        else:
            result.status = "no_feasible_found"
            result.message = "GA did not find a feasible timetable. This does not prove infeasibility."
    elif result.status in ("time_limit", "cancelled"):
        outcome = "A feasible timetable was retained." if result.evaluation and result.evaluation.hard == 0 else "No feasible timetable was found; infeasibility is not proven."
        result.message = ("Time limit reached. " if result.status == "time_limit" else "Search cancelled. ") + outcome
    return result
