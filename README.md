# Dataset-Adaptive Hybrid Patch-Feature Scoring for Unsupervised Video Anomaly Detection

A lightweight 3D Convolutional Autoencoder framework that improves unsupervised video anomaly detection through Dataset-Adaptive Hybrid Patch-Feature Scoring (DA-HPFS), automatically balancing spatial reconstruction errors and latent feature deviations across heterogeneous surveillance domains.

---

## Overview

Most reconstruction-based anomaly detection systems assume that a fixed anomaly scoring strategy generalizes across all surveillance datasets.

However, different datasets exhibit fundamentally different anomaly characteristics:

- Spatial Object Anomalies
- Temporal Behavioral Anomalies
- Mixed Spatial-Temporal Anomalies

This project investigates whether anomaly representations are inherently dataset-dependent and proposes a Dataset-Adaptive Hybrid Patch-Feature Scoring (DA-HPFS) framework that automatically calibrates anomaly scoring using validation-driven optimization.

---

## Architecture

```text
Input Video Sequence
        │
        ▼
3D Convolutional Autoencoder
        │
        ├── Reconstruction Frames
        │
        └── Latent Representation
                │
                ▼
Dataset-Adaptive HPFS
                │
                ▼
Final Anomaly Score
                │
                ▼
ROC-AUC Evaluation
```

---

## Methodology

The framework consists of a 3D Convolutional Autoencoder trained exclusively on normal surveillance sequences.

The anomaly score is computed using Dataset-Adaptive Hybrid Patch-Feature Scoring (DA-HPFS), which combines:

### Patch Score

Localized spatial reconstruction errors computed across image patches.

Captures:

- Object intrusions
- Structural abnormalities
- Local appearance deviations

### Feature Score

Latent-space reconstruction inconsistencies extracted from the encoder bottleneck.

Captures:

- Motion irregularities
- Behavioral anomalies
- Temporal inconsistencies

The final anomaly score is:

```text
Score =
PatchWeight × PatchScore
+
FeatureWeight × FeatureScore
```

The optimal weighting is automatically determined using validation-based grid search.

---

## Engineering Contributions

### Memory-Efficient Video Pipeline

Designed a lazy-loading dataloader that stores native uint8 frames and performs normalization only during batch retrieval, eliminating Out-of-Memory failures on RGB surveillance datasets.

### MATLAB Ground Truth Parsing

Implemented robust parsing for nested CUHK Avenue `.mat` anomaly masks through explicit spatial reduction.

### Cross-Channel Weight Adaptation

Adapted pretrained grayscale autoencoder weights for RGB datasets through normalized channel expansion.

### Unified Evaluation Framework

Developed a single evaluation pipeline supporting:

- UCSD Ped2
- CUHK Avenue
- ShanghaiTech

with automatic dataset routing and adaptive HPFS calibration.

---

## Experimental Results

### Benchmark Performance

| Dataset | Baseline AUC | DA-HPFS AUC | Improvement |
|----------|----------|----------|----------|
| UCSD Ped2 | 0.7082 | 0.7984 | +9.02% |
| CUHK Avenue | 0.7960 | 0.8160 | +2.00% |

---

## Dataset-Adaptive Discovery

A key finding of this work is that anomaly scoring mechanisms are dataset-dependent.

### UCSD Ped2

Characteristics:

- Grayscale imagery
- Spatial object intrusions
- Minimal compression artifacts

Optimal configuration:

```text
Patch Weight   = 1.0
Feature Weight = 0.0
```

Examples:

- Bicycle
- Cart
- Skateboard

### CUHK Avenue

Characteristics:

- RGB surveillance video
- Heavy video compression
- Behavioral anomalies

Optimal configuration:

```text
Patch Weight   = 0.3
Feature Weight = 0.7
```

Examples:

- Running
- Throwing objects
- Unusual human motion

This demonstrates that anomaly representations vary significantly across surveillance domains and should be calibrated dynamically rather than fixed globally.

---

## Comparison with Modern Approaches

Recent transformer-based anomaly detection systems achieve approximately 87–89% AUC on CUHK Avenue through:

- Vision Transformers
- Optical Flow Estimation
- Temporal Attention Modules
- Multi-Branch Feature Fusion

In contrast, the proposed framework achieves:

```text
AUC = 0.8160
```

using:

- Lightweight 3D CNNs
- Reconstruction Learning
- Adaptive Scoring Calibration

without introducing additional inference-time computational overhead.

---

## Repository Structure

```text
dataset-adaptive-video-anomaly-detection
│
├── src
│   ├── model.py
│   ├── dataloader.py
│   ├── hpfs.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── notebooks
│   └── DA_HPFS_Training_and_Evaluation.ipynb
│
├── figures
│   ├── architecture.png
│   ├── avenue_grid_search.png
│   ├── ucsd_roc.png
│   ├── avenue_roc.png
│   └── reconstructions.png
│
├── report
│   └── Research_Progress_Report.pdf
│
├── results
│   └── benchmark_results.csv
│
├── requirements.txt
└── README.md
```

---

## Future Work

- ShanghaiTech Evaluation
- Multi-Scale Adaptive Patch Scoring
- Transformer-Based Temporal Encoders
- Real-Time Deployment
- Adaptive Anomaly Localization

---

## Research Supervision

Conducted under the guidance of:

**Dr. Maheshkumar H. Kolekar**

Associate Professor  
Department of Electrical Engineering  
Indian Institute of Technology Patna

**Video Surveillance and Biomedical Signal Processing Laboratory**

---

## Citation

```bibtex
@misc{singh2026dahpfs,
  title={Dataset-Adaptive Hybrid Patch-Feature Scoring for Unsupervised Video Anomaly Detection},
  author={Abhishek Singh},
  year={2026}
}
```

---

## License

MIT License