# CS 224W Final Project

## Directory Overview
```
final_project
├───data                data splits used for training/eval
├───data_processing     scripts used to process raw data
├───loss_functions      loss functions used for training
├───models              implementations of encoder and decoder models
├───raw_data            raw data from STEAD in csv at hdf5 format
├───src                 train/eval scripts and util functions
├───tests               unit tests for a few key functions
└───trained_models      output for trained models
```

## Installation

Install the project and its Python dependencies with:

```powershell
python -m pip install -e .
```

# Data Processing

First, download the raw data from STEAD's GitHub page and place the files in the ./raw_data folder.
Then run:

```powershell
python data_processing/data_processing.py
python data_processing/convert_to_velocity.py --output-tag velocity
```

# Training

To train: 

The baseline model:

```powershell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --checkpoint_path trained_models/baseline_model.pth --epochs 5 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

The STAR + baseline decoder model:

```powershell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --checkpoint_path trained_models/star_only_model.pth --model_type star_only --epochs 200 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

The STAR + GNO model:

```powershell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --model_type star_gno --checkpoint_path trained_models/star_gno_model.pth --epochs 200 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

The full experimental model (STAR + GNO + Auxiliary Heads):

```powershell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --model_type star_gno --checkpoint_path trained_models/star_gno_aux_model.pth --use_aux --epochs 200 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

# Evaluation

To visualize a single waveform:

```powershell
python src/visualize_reconstruction.py --model_type baseline --model_path trained_models/baseline_model.pth --sample_idx 0

python src/visualize_reconstruction.py --model_type star_only --model_path trained_models/star_only_model.pth --sample_idx 0

python src/visualize_reconstruction.py --model_type star_gno --model_path trained_models/star_gno_model.pth --sample_idx 0

python src/visualize_reconstruction.py --model_type star_gno --model_path trained_models/star_gno_aux_model.pth --sample_idx 0 --use_aux
```

To run eval metrics:

```powershell
python src/eval.py --model_type baseline --model_path trained_models/baseline_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt

python src/eval.py --model_type star_only --model_path trained_models/star_only_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt

python src/eval.py --model_type star_gno --model_path trained_models/star_gno_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt

python src/eval.py --model_type star_gno --model_path trained_models/star_gno_aux_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt --use_aux
```