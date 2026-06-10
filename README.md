# Sound-based Lung Disease Detection (COPD vs Non-COPD)

A deep-learning pipeline that detects **Chronic Obstructive Pulmonary Disease (COPD)** from
respiratory sound recordings by converting them into Mel-spectrogram images and classifying
them with a **ResNet-18** convolutional neural network fine-tuned from ImageNet.

> **Group coursework project** — Cardiff University, MSc Data Science and Analytics
> **Module:** CMT507 (Machine Learning) Coursework 2
> **Group:** 03 · **Supervisor:** Osian Morgan
> **Submitted:** 2026

## Team

| Member |
|---|
| C25014104 |
| C25016654 |
| C25025839 |
| C25020706 |
| C25015040 |

This repository was prepared by C25025839 with the agreement of the group as a portfolio
record of the project. The full report (`docs/G3_Report.pdf`) is a collective work.

---

## Summary

Early detection of COPD is essential to prevent irreversible loss of lung function, but
spirometry and expert auscultation are resource-heavy. Automated analysis of respiratory
sounds offers a low-cost, scalable alternative for point-of-care screening.

This project builds an end-to-end pipeline that:

1. takes raw multi-location lung sound recordings from the **ICBHI 2017 Respiratory Sound
   Database**,
2. preprocesses them into fixed-length 10-second segments,
3. converts each segment into a **224×224×3 log-Mel spectrogram image** (128 Mel bands,
   ~50–4000 Hz),
4. trains a **ResNet-18** model (ImageNet-pretrained, fine-tuned) for binary **COPD vs
   Non-COPD** classification with **class-balanced loss** to handle the 7.27:1 class
   imbalance, and
5. evaluates on a strictly **patient-wise** held-out test set.

### Results (held-out test set)

| Metric            | Value |
|-------------------|-------|
| Test accuracy     | **91.5%** |
| Test loss         | 0.159 |
| COPD precision    | 0.94 |
| COPD recall       | **0.96** |
| COPD F1-score     | 0.95 |
| Non-COPD F1-score | 0.71 |
| **ROC-AUC**       | **0.96** |

High sensitivity (0.96) is the key clinical property — for a screening tool, missing a
COPD case is worse than a false alarm. See `docs/G3_Report.pdf` for the full methodology
and discussion.

---

## Repository structure

```
copd-detection-resnet18/
├── README.md                       <- you are here
├── requirements.txt                <- Python dependencies
├── .gitignore
├── docs/
│   └── G3_Report.pdf               <- full project report
└── notebooks/
    ├── 01_preprocessing.ipynb      <- audio → 10s segments → Mel-spectrogram images
    ├── 02_main_training.ipynb      <- ResNet-18 training & evaluation
    └── 03_figures_stats.ipynb      <- dataset descriptive figures
```

## Pipeline

| Step | Notebook | What it does |
|------|----------|--------------|
| 1 | `01_preprocessing.ipynb` | Load WAV files, resample to 16 kHz, segment into 10-second chunks (zero-padded), compute log-Mel spectrograms (STFT 1024, hop 256, 128 Mel bands, 50–4000 Hz), normalise and save as 224×224×3 RGB images. Split patient-wise into train/valid/test and write label CSVs. |
| 2 | `02_main_training.ipynb` | Build a custom `SpectrogramDataset`, collapse one-hot multi-class labels (COPD, Healthy, LRD, URD) into a binary COPD/Non-COPD label, fine-tune ResNet-18 with `BCEWithLogitsLoss` weighted by class frequency, Adam (lr 1e-4), `ReduceLROnPlateau`, 30 epochs, batch 16. Save best-validation weights; reload and produce classification report, confusion matrix, and ROC-AUC on the test set. |
| 3 | `03_figures_stats.ipynb` | Dataset descriptive statistics and figures used in the report. |

## Data

This repository **does not include the audio dataset**. The project uses the
**ICBHI 2017 Respiratory Sound Database** (920 recordings from 126 patients), which is
publicly available from its original authors:

- Dataset page: <https://bhichallenge.med.auth.gr/>
- Reference: Rocha et al. (2018), *A Respiratory Sound Database for the Development of
  Automated Classification.*

Download it from the source and place it in a local folder, then point `DATA_ROOT` in
`02_main_training.ipynb` at your processed-images directory (see the
*Configuration* section below).

After running `01_preprocessing.ipynb`, the expected layout for training is:

```
DATA_ROOT/
├── train/
│   ├── images/                 (training spectrograms .png)
│   └── train_labels.csv        (columns: filename, COPD, Healthy, LRD, URD)
├── valid/
│   ├── images/
│   └── valid_labels.csv
└── test/
    ├── images/
    └── test_labels.csv
```

The dataset is severely imbalanced (1,766 COPD vs 243 Non-COPD images, ~7.27:1) — this is
handled in training by class-balanced `BCEWithLogitsLoss` via `pos_weight`.

## Running the code

The notebooks were developed in **Google Colab** (the preprocessing notebook uses
`from google.colab import files`). To run locally:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

A CUDA-capable GPU is strongly recommended for `02_main_training.ipynb` (the code
auto-detects `cuda`).

### Configuration

In `02_main_training.ipynb`, set `DATA_ROOT` to your dataset path:

```python
DATA_ROOT = "/path/to/your/dataset"   # contains train/, valid/, test/
```

Hyperparameters at the top of the same notebook:

```
IMG_SIZE   = 224
BATCH_SIZE = 16
EPOCHS     = 30
```

The best validation-loss checkpoint is saved automatically to
`DATA_ROOT/best_resnet18_copd_binary.pth` and reloaded for final test evaluation.

## Tech stack

Python · PyTorch (ResNet-18, `torchvision`) · scikit-learn · Pandas · NumPy · Pillow ·
librosa · Matplotlib · Google Colab.

## Citation

If referring to this work:

> Group 03, Cardiff University CMT507 (2026). *Sound-based Lung Disease Detection.*
> MSc Data Science and Analytics group coursework.

The underlying dataset:

> Rocha, B. M., et al. (2018). *A Respiratory Sound Database for the Development of
> Automated Classification.* In Maglaveras et al. (Eds.), *Precision Medicine Powered by
> pHealth and Connected Health* (pp. 33–37). Springer Singapore.
> <https://doi.org/10.1007/978-981-10-7419-6_6>

## License

No license is set. Until one is added, default copyright applies (all rights reserved by
the group authors).

The ICBHI 2017 dataset is subject to its own terms — see the dataset page linked above.
