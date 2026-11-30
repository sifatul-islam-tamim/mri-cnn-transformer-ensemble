# Heterogeneous CNN–Transformer Ensemble with Probability-Level Fusion

Training code, evaluation code, run outputs and result files for the backbones and the proposed ensemble of the paper

> S. I. Tamim and N. J. Bommagani, "Heterogeneous CNN–Transformer Ensemble with Probability-Level Fusion: Large-Scale Multi-Class MRI Classification," IEEE AVSS 2026.

Three backbones (EfficientNet-B0, EfficientNetV2-S, Swin Transformer-Tiny) are fine-tuned on a public 40-class diagnostic MRI dataset, each with three seeds. The nine checkpoints are combined by averaging their class probabilities with equal weight.

## Results

Test split, 5,144 images, 40 classes. Backbone rows and proposed-ensemble row of Table II.

| Model | Accuracy | Balanced acc. | Macro-F1 | Kappa | AUC | Source in this repository |
|---|---|---|---|---|---|---|
| EfficientNet-B0 (mean of 3 seeds) | 0.9347 | 0.9279 | 0.9273 | 0.9329 | 0.9977 | `results/efficientnet_b0_results.csv` |
| EfficientNetV2-S (mean of 3 seeds) | 0.9333 | 0.9257 | 0.9251 | 0.9315 | 0.9961 | `results/efficientnetv2_s_results.csv` |
| Swin Transformer-Tiny (mean of 3 seeds) | 0.9246 | 0.9206 | 0.9162 | 0.9225 | 0.9983 | `results/swin_tiny_results.csv` |
| Proposed ensemble (9 checkpoints) | 0.9357 | 0.9287 | 0.9280 | 0.9339 | 0.9984 | `results/ensemble_results.csv` |

These values can be checked on a CPU in a few seconds:

```bash
pip install numpy pandas scikit-learn
python scripts/check_table2.py
```

The script reads the result files written by the notebooks, recomputes the ensemble row from the saved class probabilities, and stops with an error if a value is not reproduced. It also checks the abstract, the per-seed macro-F1 ranges, the gain over the best single backbone, the training class sizes, the number of epochs and the confidence peak of Fig. 2.

## Repository structure

| Path | Contents |
|---|---|
| `notebooks/1_train_efficientnet_b0.ipynb` | Stratified 70/15/15 split of the dataset, then training and test evaluation of EfficientNet-B0 for seeds 42, 123 and 999 |
| `notebooks/2_train_efficientnetv2_s.ipynb` | The same for EfficientNetV2-S |
| `notebooks/3_train_swin_tiny.ipynb` | The same for Swin Transformer-Tiny |
| `notebooks/4_ensemble_evaluation.ipynb` | Averages the nine checkpoints; proposed-ensemble row of Table II, Fig. 2 and Fig. 4 |
| `results/` | Result files written by the notebooks |
| `results/recheck/` | Later re-evaluation of all nine checkpoints (`scripts/evaluate_checkpoints.py`): metrics, ensemble class probabilities, md5 of each checkpoint file |
| `figures/` | Fig. 2 (confidence density), Fig. 3 (seed-wise stability), Fig. 4 (t-SNE) |
| `scripts/check_table2.py` | Checks the reported values against the saved outputs |
| `scripts/evaluate_checkpoints.py` | Re-evaluates the nine checkpoints on the test split (GPU) |
| `scripts/fig3_seed_stability.py` | Draws Fig. 3 from the per-seed result files |

The notebooks were run on Kaggle (GPU) and are kept with their outputs. For publication, the long file listing printed by the first cell was cleared, account names were removed from the input paths, and draft plotting cells of notebook 4 that are not part of the paper were removed.

## Training settings

| Setting | Value |
|---|---|
| Images | 34,192 in 40 classes; split 23,917 / 5,131 / 5,144 (train / validation / test) |
| Input | 224 × 224, ImageNet mean and standard deviation |
| Augmentation | horizontal flip, rotation ±15°, brightness and contrast jitter 0.1 |
| Pretraining | EfficientNet-B0 and Swin-Tiny: ImageNet-1k; EfficientNetV2-S: ImageNet-21k fine-tuned on ImageNet-1k (`tf_efficientnetv2_s.in21k_ft_in1k`) |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-5, 25 epochs, mixed precision |
| Loss | cross-entropy with inverse-frequency class weights and label smoothing 0.1 |
| Checkpoint kept | best validation macro-F1 per seed |
| Seeds | 42, 123, 999 |

## Reproducing

1. **Check the reported values** (CPU): `python scripts/check_table2.py`.
2. **Re-evaluate the checkpoints** (GPU): download the nine weight files from the release page of this repository and the dataset (below), create the split with the split cell of notebook 1, then run
   `python scripts/evaluate_checkpoints.py <folder holding split_data/test and the .pth files>`.
   The md5 of each weight file is listed in `results/recheck/verification_info.json`.
3. **Train again**: run notebooks 1 to 3. Results will differ slightly from run to run on a GPU.

The re-evaluation in `results/recheck/` was run with PyTorch 2.11 and timm 1.0.30.

## Data

M. R. Ajmain, M. F. Khatun and S. A. Khushbu, "Benchmark diagnostic MRI and medical imaging dataset," Mendeley Data, V1, 2024, doi: [10.17632/d73rs38yk6.1](https://doi.org/10.17632/d73rs38yk6.1). The images are not redistributed here.

## Citation

```bibtex
@inproceedings{tamim2026heterogeneous,
  author    = {Tamim, Sifatul Islam and Bommagani, Naga Jagadesh},
  title     = {Heterogeneous {CNN}--Transformer Ensemble with Probability-Level Fusion: Large-Scale Multi-Class {MRI} Classification},
  booktitle = {IEEE AVSS},
  year      = {2026}
}
```

## License

Code: MIT (see `LICENSE`). The dataset and the paper keep their own licences.
