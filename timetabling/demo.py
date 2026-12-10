"""Small, editable demonstration instance."""
from .model import Course, Group, Problem, Requirement, Room, Slot, Teacher


def demo_problem():
    slots = [Slot(f"{day[:3]}-{k}", day, k, label)
             for day in ("Monday", "Tuesday", "Wednesday")
             for k, label in enumerate(("08:00–09:00", "09:00–10:00", "10:00–11:00", "11:00–12:00"), 1)]
    return Problem(
        rooms=[Room("R101", 40, "Lecture"), Room("R102", 30, "Lecture", ["Mon-1"]),
               Room("Lab1", 28, "Lab")],
        slots=slots,
        courses=[Course("Mathematics", ["Lecture"]), Course("Physics", ["Lecture"]), Course("Programming", ["Lab"])],
        teachers=[Teacher("Dr. Amine", ["Mathematics", "Physics"], ["Tue-1"], {"Mon-1": 4, "Wed-4": 3}),
                  Teacher("Dr. Sara", ["Mathematics", "Programming"], [], {"Mon-1": 6, "Tue-4": 5}),
                  Teacher("Dr. Yacine", ["Physics", "Programming"], ["Wed-1"], {"Mon-4": 4})],
        groups=[Group("G1", 25), Group("G2", 28)],
        requirements=[Requirement(g, c, q, {"Mon-4": 3, "Tue-4": 3, "Wed-4": 3})
                      for g in ("G1", "G2")
                      for c, q in (("Mathematics", 3), ("Physics", 2), ("Programming", 2))],
        weights=[1, 1, 3, 1],
    )
