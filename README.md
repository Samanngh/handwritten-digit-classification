# Handwritten digits under occlusion

Does training on partly covered images improve recognition when part of a digit is missing? This independent portfolio experiment was implemented with AI assistance. It uses the 8×8 handwritten digits distributed with [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

Both models use logistic regression and the same stratified 75/25 split. The baseline trains on two copies of each clean example. The augmented model replaces the second copy with an image containing a randomly placed 2×2, 3×3, or 4×4 black square. Each evaluation uses the same held-out images and the same mask positions for both models. Each occluded row averages five mask draws on the fixed test split.

| Test condition | Clean training | Augmented training | Change |
| --- | ---: | ---: | ---: |
| Clean | 96.00% | 94.00% | −2.00 pp |
| 2×2 square | 88.71% | 89.73% | +1.02 pp |
| 3×3 square | 72.00% | 83.02% | +11.02 pp |
| 4×4 square | 53.69% | 76.89% | +23.20 pp |

The augmented model performed better as occlusion increased and lost two percentage points on clean images. These results describe one train/test split and synthetic square masks. The five draws reuse the same test images.

## Reproduce the results

From this folder, use Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python experiment.py
```

The script prints CSV to standard output. The results above were checked with scikit-learn 1.8.0.
