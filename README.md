# CS 224W Final Project

## Directory Overview
```
final_project
├───data
├───data_processing
├───loss_functions
├───models
├───raw_data
└───trained_models
```

## Installation

Install the project and its Python dependencies with:

```powershell
python -m pip install -e .
```

## End-to-end Google Colab

Open [CS224W_FINAL_DELIVERABLE_COLAB.ipynb](./CS224W_FINAL_DELIVERABLE_COLAB.ipynb) in Google Colab for
the end-to-end workflow. It runs with the bundled real-data demo splits without
Drive or manual uploads, then trains the baseline, evaluates held-out demo events,
and visualizes a reconstruction.
[Launch the notebook in Colab](https://colab.research.google.com/github/NDC227/CS224W/blob/main/CS224W_FINAL_DELIVERABLE_COLAB.ipynb).
The bundled demo is intentionally small; the full processed splits remain excluded
from Git. The committed checkpoints in `trained_models/` run directly against the
bundled test graphs. Use the full splits for final experiments.
