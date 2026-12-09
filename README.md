# CS 224W Final Project

## Directory Overview
First, clone/download this repository. You should see the following project tree:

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

Go to the root of the project. Install the project as a package and its Python dependencies with:

```shell
pip install -e .
```

## Data Processing

First, download the raw data from STEAD's GitHub page (https://github.com/smousavi05/STEAD, under "You can get the waveforms from here") and place the files in the ./raw_data folder, e.g.:

```
final_project
...
├───raw_data
├───├───chunk2.csv
├───├───chunk2.hdf5
...
```

Then run:

```shell
python data_processing/data_processing.py
python data_processing/convert_to_velocity.py --output-tag velocity
```

Once complete, you should see three sets of data splits under the ./data folder: 
- [train/val/test]_seismic_graphs.pt: the STEAD data packaged into graph format
- [train/val/test]_seismic_graphs_processed.pt: the above graphs normalized and with one node masked
- [train/val/test]_seismic_graphs_velocity_processed.pt: the above graphs calibrated by the sensor's physical attributes. These are the splits used for training.

## Training

To train the models, use the src/train.py script, with customizable models. You can train the baseline convolutional model (--model_type baseline), the STAR encoder + baseline decoder (--model_type star_only), and the STAR + GNO model (--model_type star_gno), all with or without auxiliary heads (with the --use_aux flag). 
You can set the number of epochs (--epochs), the dimensionality of the embeddings (--hidden_dim), batch size (--batch_size), learning rate (--lr), and Adam weight decay (--weight_decay). 

The trained models and train/val loss plots will output to ./trained_models. See below for the commands we used for training.


The baseline model:

```shell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --checkpoint_path trained_models/baseline_model.pth --epochs 5 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

The STAR + baseline decoder model:

```shell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --checkpoint_path trained_models/star_only_model.pth --model_type star_only --epochs 200 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

The STAR + GNO model:

```shell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --model_type star_gno --checkpoint_path trained_models/star_gno_model.pth --epochs 200 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

The full experimental model (STAR + GNO + Auxiliary Heads):

```shell
python src/train.py --train_data_path data/train_seismic_graphs_velocity_processed.pt --val_data_path data/val_seismic_graphs_velocity_processed.pt --model_type star_gno --checkpoint_path trained_models/star_gno_aux_model.pth --use_aux --epochs 200 --batch_size 8 --lr 1e-4 --weight_decay 1e-5
```

## Evaluation

To visualize a single waveform using a trained model, use src/visualize_reconstruction.py. In addition to inputting the model path, be sure to specify the model type (baseline, star_only, star_gno) and whether or not auxiliary heads were used (--use_aux). You can also specify which of the test graphs to visualize (--sample_idx). Below is an example visualization:

<img width="3600" height="2700" alt="image" src="https://github.com/user-attachments/assets/128ed74d-18da-4bb9-b384-2fc152268e22" />

For a set of commands to use with the models trained above:

```shell
python src/visualize_reconstruction.py --model_type baseline --model_path trained_models/baseline_model.pth --sample_idx 0

python src/visualize_reconstruction.py --model_type star_only --model_path trained_models/star_only_model.pth --sample_idx 0

python src/visualize_reconstruction.py --model_type star_gno --model_path trained_models/star_gno_model.pth --sample_idx 0

python src/visualize_reconstruction.py --model_type star_gno --model_path trained_models/star_gno_aux_model.pth --sample_idx 0 --use_aux
```

To obtain eval metrics for each model, use src/eval.py. The inputs are the same as for visualize_reconstruction.py. When complete, the four eval metrics (average time loss, average frequency loss, average envelope loss, and average envelope correlation) will be printed out to console. Below is an example of what this looks like:

```
Average time loss: 0.1991 ± 0.1279
Average spectral loss: 1.5912 ± 0.6919
Average envelope loss: 0.2782 ± 0.1555
Average envelope loss: 0.3907 ± 0.3263
```

For a set of commands to use with the models trained above:

```shell
python src/eval.py --model_type baseline --model_path trained_models/baseline_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt

python src/eval.py --model_type star_only --model_path trained_models/star_only_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt

python src/eval.py --model_type star_gno --model_path trained_models/star_gno_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt

python src/eval.py --model_type star_gno --model_path trained_models/star_gno_aux_model.pth --test_data_path data/test_seismic_graphs_velocity_processed.pt --use_aux
```
