"""Streamlit interface for the timetabling package (replaces the Tkinter GUI).

Place this file inside the package folder (next to __init__.py, model.py,
solvers.py, demo.py) and run:   streamlit run app.py
"""
from __future__ import annotations

import copy
import csv
from dataclasses import asdict
import io
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd
import streamlit as st

# The solver modules use relative imports, so import them through their package.
PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR.parent))
model = import_module(f"{PKG_DIR.name}.model")
solvers = import_module(f"{PKG_DIR.name}.solvers")
demo = import_module(f"{PKG_DIR.name}.demo")

Problem, Room, Slot, Course, Teacher, Group, Requirement = (
    model.Problem, model.Room, model.Slot, model.Course, model.Teacher, model.Group, model.Requirement)
METHODS, Settings, solve = solvers.METHODS, solvers.Settings, solvers.solve
demo_problem = demo.demo_problem

st.set_page_config(page_title="Intelligent Scheduling System", page_icon="📅", layout="wide")


# ---------------------------------------------------------------- conversions
def text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def whole(value, label) -> int:
    if value is None or pd.isna(value):
        raise ValueError(f"{label}: a whole number is required.")
    if float(value) != int(value):
        raise ValueError(f"{label}: must be a whole number.")
    return int(value)


def split_list(value) -> list[str]:
    return [x.strip() for x in text(value).split(",") if x.strip()]


def penalties_to_text(penalties: dict) -> str:
    return ", ".join(f"{k}:{v:g}" for k, v in penalties.items())


def text_to_penalties(value) -> dict:
    result = {}
    for part in split_list(value):
        slot, sep, number = part.rpartition(":")
        if not sep or not slot.strip():
            raise ValueError(f"Penalty '{part}' must look like Mon-1:4")
        try:
            result[slot.strip()] = float(number)
        except ValueError:
            raise ValueError(f"Penalty '{part}': '{number}' is not a number") from None
    return result


# name -> (columns, problem field, to row, from row)
TABLES = {
    "Rooms": (["name", "capacity", "kind", "unavailable"], "rooms",
              lambda r: [r.name, r.capacity, r.kind, ", ".join(r.unavailable)],
              lambda x: Room(text(x["name"]), whole(x["capacity"], "Room capacity"), text(x["kind"]), split_list(x["unavailable"]))),
    "Slots": (["id", "day", "period", "label"], "slots",
              lambda s: [s.id, s.day, s.period, s.label],
              lambda x: Slot(text(x["id"]), text(x["day"]), whole(x["period"], "Slot period"), text(x["label"]))),
    "Courses": (["name", "room_types"], "courses",
                lambda c: [c.name, ", ".join(c.room_types)],
                lambda x: Course(text(x["name"]), split_list(x["room_types"]))),
    "Teachers": (["name", "courses", "unavailable", "penalties"], "teachers",
                 lambda t: [t.name, ", ".join(t.courses), ", ".join(t.unavailable), penalties_to_text(t.penalties)],
                 lambda x: Teacher(text(x["name"]), split_list(x["courses"]), split_list(x["unavailable"]), text_to_penalties(x["penalties"]))),
    "Groups": (["name", "size"], "groups",
               lambda g: [g.name, g.size],
               lambda x: Group(text(x["name"]), whole(x["size"], "Group size"))),
    "Demand": (["group", "course", "periods", "penalties"], "requirements",
               lambda q: [q.group, q.course, q.periods, penalties_to_text(q.penalties)],
               lambda x: Requirement(text(x["group"]), text(x["course"]), whole(x["periods"], "Weekly periods"), text_to_penalties(x["penalties"]))),
}

HELP = {
    "Rooms": "Room types are case-sensitive. 'unavailable' = comma-separated slot ids (e.g. Mon-1, Tue-2).",
    "Slots": "Each day/period pair is unique; periods must be 1, 2, 3… within each day.",
    "Courses": "room_types = allowed room kinds (empty = any room).",
    "Teachers": "courses = qualified courses. penalties = slot:value pairs, e.g. Mon-1:4, Wed-4:3.",
    "Groups": "Number of students per group.",
    "Demand": "Weekly periods per (group, course). penalties = undesirable slots for that demand, e.g. Mon-4:3.",
}


def problem_to_tables(problem: Problem) -> dict[str, pd.DataFrame]:
    return {title: pd.DataFrame([to_row(i) for i in getattr(problem, field)], columns=columns)
            for title, (columns, field, to_row, _) in TABLES.items()}


def load_problem(problem: Problem) -> None:
    st.session_state.tables = problem_to_tables(problem)
    st.session_state.weights = list(problem.weights)
    st.session_state.version = st.session_state.get("version", 0) + 1
    st.session_state.results = []


def build_problem(edited: dict[str, pd.DataFrame], weights: list[float]) -> Problem:
    fields = {}
    for title, (columns, field, _, from_row) in TABLES.items():
        rows = [r for r in edited[title].to_dict("records") if any(text(r.get(c)) for c in columns)]
        fields[field] = [from_row(r) for r in rows]
    return Problem(**fields, weights=weights)


if "tables" not in st.session_state:
    load_problem(demo_problem())


# -------------------------------------------------------------------- helpers
def sorted_assignments(result, problem):
    order = {s.id: i for i, s in enumerate(problem.ordered_slots())}
    return sorted(result.schedule, key=lambda a: (order[a.slot], a.requirement))


def assignments_frame(result, problem) -> pd.DataFrame:
    slots = {s.id: s for s in problem.slots}
    rows = []
    for a in sorted_assignments(result, problem):
        req, s = problem.requirements[a.requirement], slots[a.slot]
        rows.append({"Group": req.group, "Course": req.course, "Teacher": a.teacher, "Room": a.room,
                     "Day": s.day, "Period": s.period, "Time": s.label})
    return pd.DataFrame(rows, columns=["Group", "Course", "Teacher", "Room", "Day", "Period", "Time"])


def timetable_grid(result, problem, group: str) -> pd.DataFrame:
    days = list(dict.fromkeys(s.day for s in problem.slots))
    slots = {s.id: s for s in problem.slots}
    cells = {}
    for a in result.schedule:
        req, s = problem.requirements[a.requirement], slots[a.slot]
        if req.group == group:
            cells.setdefault((s.day, s.period), []).append(f"{req.course} — {a.teacher} / {a.room}")
    periods = range(1, max(s.period for s in problem.slots) + 1)
    labels = {}
    for s in problem.slots:
        labels.setdefault(s.period, s.label)
    rows = []
    for period in periods:
        row = {"Period": f"{period}  ({labels.get(period, '')})"}
        for day in days:
            entries = cells.get((day, period), [])
            row[day] = ("CONFLICT: " + " | ".join(entries)) if len(entries) > 1 else (entries[0] if entries else "—")
        rows.append(row)
    return pd.DataFrame(rows)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(frame.columns)
    writer.writerows(frame.itertuples(index=False))
    return buffer.getvalue().encode("utf-8-sig")


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Problem data")
    if st.button("Load demo instance", width="stretch"):
        load_problem(demo_problem())
        st.rerun()
    uploaded = st.file_uploader("Open a problem JSON", type="json")
    if uploaded is not None and st.session_state.get("last_upload") != (uploaded.name, uploaded.size):
        st.session_state.last_upload = (uploaded.name, uploaded.size)
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as tmp:
            tmp.write(uploaded.getvalue())
        try:
            load_problem(Problem.load(tmp.name, allow_incomplete=True))
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(f"Cannot open file:\n\n{exc}")
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    st.header("Soft weights")
    version = st.session_state.version
    labels = ["λ1 Teacher preferences", "λ2 Course/group preferences", "λ3 Group idle periods", "λ4 Room changes"]
    weights = [st.number_input(label, min_value=0.0, value=float(w), step=0.5, key=f"w{i}_{version}")
               for i, (label, w) in enumerate(zip(labels, st.session_state.weights))]

    st.header("Solver settings")
    seconds = st.number_input("Time limit per method (s)", 1.0, 3600.0, 8.0, step=1.0)
    population = st.number_input("GA population", 4, 1000, 50, step=1)
    generations = st.number_input("GA generations", 1, 100000, 150, step=10)
    mutation = st.slider("Mutation probability", 0.0, 1.0, 0.4, 0.05)
    seed = st.number_input("Random seed", value=42, step=1)

st.title("📅 Intelligent Scheduling System")
st.caption("University timetabling — Backtracking + CSP, Genetic Algorithm, and Hybrid CSP → GA. "
           "Pure algorithms: no LLM involved.")

data_tab, run_tab = st.tabs(["1 · Input data", "2 · Run & results"])

# ----------------------------------------------------------------- data tab
with data_tab:
    st.write("Edit the tables below (add rows with the empty last row, delete with the checkbox + Delete key). "
             "All slots are available with zero penalty unless listed.")
    edited = {}
    subtabs = st.tabs(list(TABLES))
    for sub, title in zip(subtabs, TABLES):
        with sub:
            st.caption(HELP[title])
            edited[title] = st.data_editor(st.session_state.tables[title], num_rows="dynamic",
                                           width="stretch", hide_index=True,
                                           key=f"editor_{title}_{version}")

    problem, errors = None, []
    try:
        problem = build_problem(edited, weights)
        errors = problem.validate()
    except ValueError as exc:
        errors = [str(exc)]

    if errors:
        st.warning("Fix these input problems before running:\n\n" + "\n".join(f"- {e}" for e in errors))
    else:
        st.success(f"Input is valid — {sum(r.periods for r in problem.requirements)} sessions to schedule.")
    if problem is not None:
        st.download_button("Download problem JSON", json.dumps(asdict(problem), indent=2, ensure_ascii=False),
                           file_name="problem.json", mime="application/json")

# -------------------------------------------------------------------- run tab
with run_tab:
    choice = st.selectbox("Method", [*METHODS, "Compare all 3"])
    if st.button("▶ Run", type="primary", disabled=bool(errors)):
        try:
            settings = Settings(float(seconds), int(population), int(generations), float(mutation), int(seed))
            settings.validate()
            snapshot = copy.deepcopy(problem)
            progress = st.empty()
            results = []
            for method in (METHODS if choice == "Compare all 3" else (choice,)):
                with st.spinner(f"Running {method}…"):
                    results.append(solve(snapshot, method, settings, progress=lambda m: progress.text(m)))
            progress.empty()
            st.session_state.results = results
            st.session_state.result_problem = snapshot
            st.session_state.run_settings = asdict(settings)
        except ValueError as exc:
            st.error(str(exc))

    results = st.session_state.get("results", [])
    if results:
        rp = st.session_state.result_problem
        summary = []
        for r in results:
            e = r.evaluation
            summary.append({"Method": r.method, "Status": r.status,
                            "Hard violations": e.hard if e else None,
                            "Soft objective Z": e.soft if e else None,
                            "F1": e.components[0] if e else None, "F2": e.components[1] if e else None,
                            "F3 gaps": e.components[2] if e else None, "F4 room changes": e.components[3] if e else None,
                            "Seconds": round(r.elapsed, 3), "CSP nodes": r.nodes, "GA generations": r.generations})
        st.subheader("Comparison")
        st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
        feasible = [s for s in summary if s["Hard violations"] == 0]
        if len(feasible) > 1:
            st.bar_chart(pd.DataFrame(feasible).set_index("Method")["Soft objective Z"])
            st.caption("Soft scores are comparable only between feasible solutions of the same input and weights.")

        st.subheader("Selected result")
        result = results[[r.method for r in results].index(st.selectbox("Result", [r.method for r in results]))]
        e = result.evaluation
        st.info(f"**{result.status}** — {result.message}")
        if e is None:
            st.write("No complete candidate available.")
        else:
            (st.success if e.hard == 0 else st.error)(
                "FEASIBLE — all hard checks passed." if e.hard == 0
                else "INFEASIBLE CANDIDATE — do not use this as a timetable.")
            if result.initial_soft is not None:
                st.write(f"CSP seed cost {result.initial_soft:g} → final {e.soft:g} "
                         f"(improvement {result.initial_soft - e.soft:g})")

            group = st.selectbox("Group", [g.name for g in rp.groups])
            t_grid, t_day, t_all, t_checks, t_hist = st.tabs(
                ["Group timetable", "Daily view", "All assignments", "Validation", "GA history"])
            with t_grid:
                st.dataframe(timetable_grid(result, rp, group), width="stretch", hide_index=True)
            with t_day:
                slots = {s.id: s for s in rp.slots}
                for day in dict.fromkeys(s.day for s in rp.slots):
                    st.markdown(f"**{day}**")
                    lines = []
                    for a in sorted_assignments(result, rp):
                        req, s = rp.requirements[a.requirement], slots[a.slot]
                        if req.group == group and s.day == day:
                            lines.append(f"- `{s.label}` {req.course} — {a.teacher}, {a.room}")
                    st.markdown("\n".join(lines) if lines else "- no classes")
            with t_all:
                frame = assignments_frame(result, rp)
                st.dataframe(frame, width="stretch", hide_index=True)
                if e.hard == 0:
                    st.download_button("Export timetable CSV", csv_bytes(frame), file_name="timetable.csv", mime="text/csv")
                else:
                    st.caption("CSV export is available only for feasible timetables.")
            with t_checks:
                st.write(f"Hard violations: **{e.hard}**  |  Weighted soft objective Z = **{e.soft:g}**")
                st.write(f"F1 teacher preferences: {e.components[0]:g}  ·  F2 course/group preferences: {e.components[1]:g}  ·  "
                         f"F3 idle periods: {e.components[2]}  ·  F4 room changes: {e.components[3]}  ·  weights: {rp.weights}")
                if e.violations:
                    st.code("\n".join(e.violations))
                st.caption("CSP proves infeasibility only after an exhaustive search. A GA failure or a time limit does not.")
            with t_hist:
                if result.history:
                    hist = pd.DataFrame(result.history, columns=["generation", "hard", "soft"]).set_index("generation")
                    st.line_chart(hist["soft"])
                    st.dataframe(hist, width="stretch")
                else:
                    st.caption("No generation history for this method.")

        report = {"problem": asdict(rp), "settings": st.session_state.run_settings, "results": [asdict(r) for r in results]}
        st.download_button("Export run JSON", json.dumps(report, indent=2, ensure_ascii=False),
                           file_name="run_report.json", mime="application/json")
