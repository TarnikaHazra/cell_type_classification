# TissueMNIST: CNN vs. Vision Transformer

Code for the CAP 5610 (Machine Learning, UCF, Fall 2026) final project of Tarnika Hazra.

The project classifies kidney-cortex cells into eight types from 28 x 28 grayscale images of
DAPI-stained nuclei (TissueMNIST, MedMNIST v2). It trains a convolutional neural network
(Model 1) and a Vision Transformer (Model 2) from scratch, with one shared pipeline and one
tuning protocol, and compares them on the test set. This folder holds no dataset and no trained
weights.

## 1. Contents

```
README.md                  this guide
requirements.txt           Python packages
data/prepare_data.py       downloads and checks the dataset
common/                    code shared by both models
  data.py                  data loading, normalisation, augmentation, mini-batches
  train.py                 training loop, metrics, early stopping, checkpoints
  runner.py                runs the stages in order and logs every run
  reporting.py             result tables and the training-length selection rule
  run_queue.sh             runs all stages of both models in sequence
cnn_experiments/           Model 1: the CNN
  model.py                 CNN definition
  run_experiments.py       search space and plan of stages 1-6
  analyze.py               rebuilds the result tables from the run log
vit_experiments/           Model 2: the ViT, the same three files
comparison/compare.py      McNemar's test and error overlap of the two final models
saliency/saliency.py       Grad-CAM (CNN) and attention rollout (ViT) on the test set
```

Run every command in this guide from this folder.

## 2. Setup

Python 3.10 or newer is required. Install the packages in a fresh environment:

```
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The code uses a GPU when one is available (NVIDIA CUDA or Apple MPS) and the CPU otherwise.
Training on a CPU works but is much slower.

## 3. Data

### 3.1 Download and check

The dataset is TissueMNIST from MedMNIST v2 (Yang et al., *Scientific Data*, 2023). The code
reads one file, `data/tissuemnist/tissuemnist.npz`. Download and check it with:

```
python data/prepare_data.py
```

If the automatic download fails, download
https://zenodo.org/records/10519652/files/tissuemnist.npz manually and pass it to the script:

```
python data/prepare_data.py --file path/to/tissuemnist.npz
```

To check a file that is already in place without downloading, run
`python data/prepare_data.py --check`. The script verifies the checksum of the official
release, the six arrays (`train_images`, `train_labels`, `val_images`, `val_labels`,
`test_images`, `test_labels`), the split sizes (165,466 / 23,640 / 47,280) and the labels (0-7).
It then prints the class counts and confirms the normalisation constants used in
`common/data.py`.

### 3.2 Data Processing

No processed copy of the data is written to disk. `common/data.py` does the following during
training:

1. **Split:** uses the official training / validation / test split. Validation data drive every
   model-selection decision; the test set is used only for the final models.
2. **Normalisation:** scales pixels to [0, 1], then standardises them with the training-set
   mean and standard deviation.
3. **Augmentation (training images only):** applies random horizontal flips, vertical flips and
   transposes (together, all eight rotations and reflections) and random shifts of up to 2 pixels.

The data are not resampled. Class-imbalance corrections are optional training settings, compared
in stage 3.

## 4. Experiments

### 4.1 Tuning protocol

Both models go through the same stages, defined in `plan()` in each `run_experiments.py`. Every
decision is based on validation macro-F1, and each stage starts from the best configuration
found so far. The search spaces are `SPACE` and `FIXED` at the top of each `run_experiments.py`.

| Stage | Description |
|---|---|
| 1 | Random search over the hyperparameter grid, 10-epoch runs (CNN: 20 configurations, ViT: 12) |
| 2 | Architecture grid (CNN: depth x kernel size; ViT: patch size x number of blocks) |
| 3 | Class imbalance: no correction vs. weighted loss vs. class-balanced sampler |
| 4 | Training length: 10, 20 and 40 epochs; the shortest within 0.005 macro-F1 of the best is kept |
| 5 | Final models: three seeds, evaluated on the test set |
| 6 | 80-epoch schedule with early stopping, one seed, evaluated on the test set |

Stage 6 is the 80-epoch follow-up to stage 4 described in the report. It runs after stage 5 and
does not change the final models.

### 4.2 Running

Run both models, one after the other:

```
bash common/run_queue.sh            # stages 1-5
bash common/run_queue.sh 6          # stage 6
```

Or run one model at a time:

```
python cnn_experiments/run_experiments.py                # stages 1-5
python cnn_experiments/run_experiments.py --stages 6     # stage 6
python vit_experiments/run_experiments.py                # same for the ViT
python vit_experiments/run_experiments.py --stages 6
```

`--stages` also accepts a list, for example `--stages 3,4`. A stage starts only when the
previous one is complete. Running all stages takes many GPU-hours.

### 4.3 Outputs

Each model writes to its own `results/` folder:

```
runs.jsonl              one record per finished run: configuration, metrics, per-epoch history
results.txt             readable result tables, updated after every run
logs/<run>.log          training log of each run
driver.log              console output when started through run_queue.sh
checkpoints/<run>.pt    weights of the test-evaluated runs (stages 5 and 6)
```

To rebuild and print the tables, run `python cnn_experiments/analyze.py` (or the ViT version).

### 4.4 Comparison and saliency analysis

Both scripts need the stage-5 checkpoints of both models:

```
python comparison/compare.py        # McNemar's test and error overlap -> comparison/comparison.txt
python saliency/saliency.py         # Grad-CAM and attention rollout -> saliency/results/
```

## 5. Notes

* **Reproducibility.** Fixed seeds set the random-search sample and the initialisation and data
  order of every run. GPU kernels are not fully deterministic, so repeated runs can differ
  slightly.
* **Resuming.** Runs already recorded in `results/runs.jsonl` are skipped, so an interrupted
  run can be restarted with the same command. To repeat a run, delete its line from
  `runs.jsonl`. To start over, delete the `results/` folder.
* **Quick check.** To test the setup without a full run, start stage 1
  (`python cnn_experiments/run_experiments.py --stages 1`). After the first `epoch  1` line
  appears, stop it with Ctrl-C and delete `cnn_experiments/results/`.
