# University Timetable: Intelligent Scheduling System (Project 7)

Generates a university timetable with three methods, without any LLM:
Backtracking + CSP, Genetic Algorithm, and the Hybrid CSP -> GA.

## Requirements
- Python 3.13
- `pip install -r requirements.txt` (Streamlit, for the interface only; the solvers use the standard library)

## Run the Streamlit interface
```
cd timetabling
streamlit run app.py
```

## Run from the command line
From the project root (the folder containing `timetabling/`):
```
python -m timetabling --method all
python -m timetabling --method hybrid --csv timetable.csv
python -m timetabling --help
```

## Files
- `timetabling/model.py`: input model, JSON loading, hard/soft constraint evaluator
- `timetabling/solvers.py`: Backtracking + CSP, Genetic Algorithm, Hybrid
- `timetabling/demo.py`: small demo instance
- `timetabling/app.py`: Streamlit interface
- `timetabling/__main__.py`: command-line runner
