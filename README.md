# Identifying At-Risk Students & Proactive Intervention System

Agentic AI Early Warning System that ingests student performance data, predicts at-risk students, generates alerts, and recommends personalized interventions. Built with Python, scikit-learn, and LangGraph; includes a Streamlit dashboard.

## Setup (Windows PowerShell)
1. Create and activate venv
```
python -m venv .venv
. .venv\Scripts\Activate.ps1
```
2. Install dependencies
```
pip install -r requirements.txt
```

## Project Structure
```
src/
  data_preprocessing.py
  model_training.py
  alert_system.py
  interventions.py
  agent_graph.py

dashboard/
  app.py

data/
  sample_students.csv

outputs/
  risk_model.pkl        # created after training
  alerts.csv            # created when alerts fire

main.py
requirements.txt
README.md
```

## Usage
Run end-to-end pipeline:
```
python main.py --data data/sample_students.csv
```
Launch Streamlit dashboard:
```
streamlit run dashboard/app.py
```

## Data Format
CSV columns expected: `student_id,name,attendance_rate,avg_grade,assignments_completed,behavioral_score,participation_score,at_risk`.

## Features
- Cleaning, normalization, encoding
- Model selection (LogReg vs RandomForest) with evaluation (accuracy, precision, recall, F1)
- LangGraph pipeline: analyze → train → evaluate risk → alert → recommend interventions
- Alerts saved to `outputs/alerts.csv`
- Dashboard with uploads, risk table, and charts

## Notes
- Requires Python 3.11+
- Install dependencies from `requirements.txt` before running
