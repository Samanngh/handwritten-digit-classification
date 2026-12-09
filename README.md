# Handwritten Digit Classification and Robustness

Experiments with handwritten-digit classification from MITx machine learning coursework. My coursework implementations include regularized linear regression, softmax regression with gradient descent, principal component analysis (PCA), and explicit NumPy backpropagation. The repository also includes PyTorch models for images with one or two digits.

## Quick start with built-in data

The standalone, AI-assisted occlusion experiment uses scikit-learn's 8×8 digits dataset. Run it from the repository root with Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/digits-occlusion/requirements.txt
python examples/digits-occlusion/experiment.py
```

## Results

- **MNIST classification.** The linear multiclass SVM reached **91.80%** test accuracy. The RBF SVM on 10 PCA components reached **93.64%** on the same 10,000-image test split.
- **Digit classification under occlusion.** With a 4×4 block masking part of each image, augmentation raised test accuracy from **53.69% to 76.89%**. On clean images, accuracy went from **96.00% to 94.00%**. The [experiment write-up](examples/digits-occlusion/) describes the fixed test split and masking procedure.

## Project structure

| Path | Contents |
| --- | --- |
| `part1/` | Classical classifiers, dimensionality reduction, and supplied checks |
| `part2-mnist/` | Single-digit model entry points and compatibility entry points for the original two-digit scripts |
| `part2-nn/` | Forward propagation and explicit NumPy gradients |
| `part2-twodigit/` | Two-digit model entry points and the original loader utility |
| `train_digits.py` | Shared PyTorch training, validation, and evaluation |
| `prepare_data.py` | Extracts the five data files needed to run the project |
| `examples/digits-occlusion/` | [Standalone scikit-learn experiment](examples/digits-occlusion/) |

## Set up the MNIST coursework experiments

From the repository root, use an existing virtual environment or create one as shown below. Install the full project dependencies and prepare the data from the original course archive, `mnist.zip`.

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

`test.py` runs the supplied numerical checks. `main.py` runs the classical experiments, opens plots, and writes a parameter checkpoint to the current directory.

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

- The classical pipeline completed on the full coursework dataset, and all 11 numerical checks passed.
- The NumPy backpropagation exercise ran, and the digit classifiers each completed a one-epoch train, validation and test smoke run on 2,000 images per split.
