"""Headless command-line runner, also useful for reproducing GUI experiments."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from .demo import demo_problem
from .model import Problem
from .solvers import METHODS, Settings, solve


def main():
    parser = argparse.ArgumentParser(description="University timetabling: CSP, GA, hybrid.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Problem JSON; defaults to built-in demo")
    source.add_argument("--demo", action="store_true", help="Use built-in demo (default)")
    parser.add_argument("--method", choices=("csp", "ga", "hybrid", "all"), default="all")
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--generations", type=int, default=150)
    parser.add_argument("--mutation-rate", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, help="Write full problem/settings/results JSON")
    parser.add_argument("--csv", type=Path, help="Write feasible timetable CSV (one method only)")
    parser.add_argument("--write-demo", type=Path, help="Save editable demo input JSON and exit")
    args = parser.parse_args()
    try:
        if args.write_demo:
            demo_problem().save(args.write_demo)
            print(f"Wrote {args.write_demo}")
            return 0
        if args.csv and args.method == "all":
            parser.error("--csv requires a single --method (csp, ga, or hybrid)")
        problem = Problem.load(args.input) if args.input else demo_problem()
        settings = Settings(args.seconds, args.population, args.generations, args.mutation_rate, args.seed)
        settings.validate()
        methods = METHODS if args.method == "all" else (dict(zip(("csp", "ga", "hybrid"), METHODS))[args.method],)
        results = []
        print(f"{'Method':<24} {'Status':<20} {'Hard':>5} {'Soft':>9} {'Seconds':>9}")
        for method in methods:
            result = solve(problem, method, settings)
            results.append(result)
            e = result.evaluation
            hard, soft = (str(e.hard), f"{e.soft:g}") if e else ("—", "—")
            print(f"{method:<24} {result.status:<20} {hard:>5} {soft:>9} {result.elapsed:>9.3f}")
            print(f"  {result.message}")
            if result.initial_soft is not None:
                print(f"  CSP seed: {result.initial_soft:g}; final: {e.soft:g}")
        if args.report:
            args.report.write_text(json.dumps({"problem": asdict(problem), "settings": asdict(settings),
                                              "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.csv:
            result = results[0]
            if not result.evaluation or result.evaluation.hard:
                print("CSV was not written: no feasible timetable found.")
            else:
                slots = {s.id: s for s in problem.slots}
                order = {s.id: i for i, s in enumerate(problem.ordered_slots())}
                with args.csv.open("w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.writer(file)
                    writer.writerow(["Group", "Course", "Teacher", "Room", "Day", "Period", "Time"])
                    for a in sorted(result.schedule, key=lambda a: (order[a.slot], a.requirement)):
                        req, slot = problem.requirements[a.requirement], slots[a.slot]
                        writer.writerow([req.group, req.course, a.teacher, a.room, slot.day, slot.period, slot.label])
        return 0 if all(r.evaluation and r.evaluation.hard == 0 for r in results) else 2
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
