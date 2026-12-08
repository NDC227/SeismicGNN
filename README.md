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

# Data Processing

First, download the raw data from STEAD's GitHub page and place the files in the ./raw_data folder.
Then run:

python data_processing/data_processing.py
python data_processing/convert_to_velocity.py --output-tag velocity
