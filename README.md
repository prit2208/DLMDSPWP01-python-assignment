# DLMDSPWP01 – Programming with Python

A Python program that selects the four best-fitting "ideal" functions for a set
of training data using least-squares regression, then maps test-data points to
those functions using a deviation threshold of factor √2. Results are stored in
an SQLite database and visualised with Bokeh.

## Features
- Object-oriented design with an inheritance hierarchy for data loading
- Standard and user-defined exception handling
- SQLite persistence via SQLAlchemy
- Least-squares selection and √2 threshold mapping
- Interactive Bokeh visualisation
- Unit tests (unittest)

## Project structure
| File | Purpose |
|------|---------|
| `exceptions.py` | Custom exception hierarchy |
| `data_handler.py` | CSV loading and validation (base class + subclasses) |
| `database.py` | SQLAlchemy persistence |
| `analysis.py` | Least-squares selection and test-data mapping |
| `visualization.py` | Bokeh visualisations |
| `main.py` | Orchestrates the full pipeline |
| `test_assignment.py` | Unit tests |

## Requirements
- Python 3.10+
- pandas, numpy, sqlalchemy, bokeh

Install dependencies:
\`\`\`bash
pip install pandas numpy sqlalchemy bokeh
\`\`\`

## How to run
Place `train.csv`, `ideal.csv` and `test.csv` in a `datasets/` folder, then run:
\`\`\`bash
python main.py
\`\`\`

Run the tests with:
\`\`\`bash
python -m unittest test_assignment.py
\`\`\`

## Output
- `assignment.db` – SQLite database with training data, ideal functions and the test mapping
- `visualization.html` – interactive plots of the fits and the mapping
