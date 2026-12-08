# Handwritten digit classification

Experiments with handwritten-digit classification from MITx machine learning coursework. The project includes classical classifiers, dimensionality reduction, explicit NumPy backpropagation, and PyTorch models for images with one or two digits.

| Folder | Contents |
| --- | --- |
| `part1/` | Classical classifiers, dimensionality reduction, and supplied checks |
| `part2-mnist/` | Single-digit model entry points and compatibility entry points for the original two-digit scripts |
| `part2-nn/` | Forward propagation and explicit NumPy gradients |
| `part2-twodigit/` | Two-digit model entry points and the original loader utility |
| `train_digits.py` | Shared PyTorch training, validation, and evaluation |
| `prepare_data.py` | Extracts the five data files needed to run the project |
| `examples/digits-occlusion/` | [Standalone scikit-learn experiment](examples/digits-occlusion/) |

## Set up

From the repository root, create a Python environment, install dependencies, and prepare the data using your original `mnist.zip`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py /path/to/mnist.zip
```

The data utility copies the required compressed inputs into `Datasets/` and skips files already there. `Datasets/` is excluded from Git. Load data only from the original archive you trust, as the course datasets use the Python pickle format.

## Run the classical experiments

```bash
python part1/test.py
python part1/main.py
```

`test.py` runs the supplied numerical checks. `main.py` runs the classical experiments, opens plots, and writes a parameter checkpoint to the current directory. The full-data run can take longer than the reduced run used for review.

## Run the neural network exercises

The single-digit experiments use the original training, validation and test splits in `mnist.pkl.gz`. The paired-digit experiments need all four `*_mini.*.gz` files from the original `Datasets/` folder. They hold out a validation sample from the supplied training set and report both per-digit accuracy and the fraction of images where both digits are correct.

```bash
python part2-nn/neural_nets.py
python train_digits.py --model single-mlp --epochs 1 --limit 2000
python train_digits.py --model single-cnn --epochs 1 --limit 2000
python train_digits.py --model paired-mlp --epochs 1 --limit 2000
python train_digits.py --model paired-cnn --epochs 1 --limit 2000
```

Omit `--limit` to use full data. Pass `--checkpoint PATH` to save the trained weights.

## Verification

- The classical pipeline ran through all experiments on a fixed subset of 1,200 training images and 500 test images. All eleven supplied checks passed after setting a consistent PCA sign convention.
- The NumPy backpropagation exercise ran, and the digit classifiers each completed a one-epoch train, validation and test smoke run on 2,000 images per split. These runs check the pipelines. They are not tuned comparisons.
