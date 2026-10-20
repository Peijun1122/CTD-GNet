<div align="center">

# CTD-GNet

### Context-Aware Topological Distillation Graph Network for Asymmetric EEG–Eye Movement Emotion Recognition

Peijun Shi\*, Xiujin Zhu\*, Zhenguo Lao, Chee-Onn Chow, Wei Ru Wong, Zhen Liu, Xiaobing Jiang

Universiti Malaya · Huazhong University of Science and Technology

<sub>\* Equal contribution</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2610.26084-b31b1b.svg)](https://arxiv.org/abs/2610.26084)

</div>

> **The paper has been submitted to IEEE Transactions on Affective Computing. Code and configs will be released once the paper is accepted.** Watch or star this repository to be notified.

## Overview

EEG–eye movement emotion recognition can support mental-health monitoring and adaptive interfaces, but most fusion models treat the two signals as parallel features, classify each window alone and degrade when eye data are lost. Yet the two signals play different roles: eye movements indicate where attention is directed, and attention changes which cortical regions exchange information. Eye movements describe how regions interact, whereas EEG describes what each region does.

CTD-GNet therefore builds an electrode graph from EEG and lets the eye movements and the preceding windows modulate its edges, nodes and readout.

- **Asymmetric graph fusion.** The differential-entropy features of the 62 electrodes form the nodes. The edges come from an attention over the electrodes with a physical prior, in which a GRU context of the preceding windows enters the queries and the eye movements enter the keys, both through electrode-specific prompts; a gated node pathway and a gated multimodal unit add the eye movements to the nodes and the readout. Because the EEG evidence enters every graph computation, missing or corrupted eye data weaken the prediction instead of corrupting it.
- **Bidirectional topology distillation.** An EEG-only student that sees a single window infers its prompts from EEG and is trained jointly with the multimodal teacher by distillation of the graph, the node relations and the predictions in both directions. The distillation aligns the teacher and student graphs 35-fold and also improves the teacher; the student serves devices without an eye tracker and needs no buffer of past windows.

<p align="center">
  <img src="assets/framework.png" alt="Architecture of CTD-GNet" width="100%">
</p>

## Highlights

- **Highest accuracy against 17 baselines:** in leave-one-subject-out tests with all baselines re-implemented under one protocol, CTD-GNet reaches 84.91% on SEED and 76.17% on SEED-IV, significantly above 9 and 6 of the 13 eye-based baselines after Holm correction.
- **Most consistent across subjects:** the smallest cross-subject standard deviation among multimodal models and the highest worst-subject accuracy, 74.02% on SEED and 54.81% on SEED-IV, 5.8 and 2.7 points above any baseline.
- **Robust to missing eye data:** the most accurate model at every missing rate on SEED-IV, 4.1 points above Bimodal-LSTM with 80% of the eye data missing, and 66.1% on SEED without any eye data, more than any EEG-only model.
- **Robust to noisy eye data:** with eye-movement noise of one standard deviation, 9.3 and 11.9 points above every single-window fusion and missing-modality model.
- **Generalizes to new stimuli:** 77.1% on SEED film clips that no training or validation subject has seen, 4.5 points above Bimodal-LSTM.
- **Lightweight EEG-only student:** 24% of the teacher's FLOPs and 0.21 ms per window on one CPU core, without an eye tracker or a window buffer.

## Results

### SEED and SEED-IV, leave-one-subject-out

Mean ± standard deviation over the test subjects (12 folds on SEED, 15 on SEED-IV), three seeds per fold. All baselines use the same folds, features, session-wise calibration and validation subjects; the labels of the test subject are never used. Worst: accuracy on the most difficult test subject. Hist.: the five preceding windows.

| Method | Input | SEED Acc | SEED F1 | SEED Worst | SEED-IV Acc | SEED-IV F1 | SEED-IV Worst |
|:--|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| SVM | EEG | 64.02 ± 6.36 | 63.76 | 54.51 | 43.85 ± 4.68 | 43.46 | 36.61 |
| EEGNet | EEG | 51.01 ± 7.86 | 47.26 | 35.00 | 35.57 ± 5.33 | 31.99 | 26.60 |
| DGCNN | EEG | 63.68 ± 6.83 | 63.34 | 53.68 | 42.79 ± 5.18 | 42.47 | 34.07 |
| RGNN | EEG | 59.09 ± 5.42 | 58.16 | 50.09 | 36.86 ± 3.26 | 35.85 | 30.42 |
| MLP | Eye | 75.08 ± 9.67 | 75.10 | 57.28 | 71.51 ± 10.97 | 71.13 | 44.70 |
| Random forest | Eye | 74.68 ± 11.27 | 74.60 | 57.84 | 70.71 ± 13.64 | 70.23 | 38.92 |
| Feature concatenation | EEG + Eye | 82.56 ± 6.87 | 82.43 | 66.67 | 73.41 ± 9.44 | 73.30 | 50.84 |
| BDAE | EEG + Eye | 82.29 ± 7.42 | 82.21 | 63.79 | 73.69 ± 9.43 | 73.56 | 51.99 |
| DCCA | EEG + Eye | 76.54 ± 6.55 | 76.29 | 62.66 | 68.36 ± 11.76 | 67.45 | 36.89 |
| DCCA-AM | EEG + Eye | 80.87 ± 6.01 | 80.69 | 68.26 | 73.10 ± 8.91 | 72.97 | 50.05 |
| TFN | EEG + Eye | 80.97 ± 8.90 | 80.83 | 56.91 | 74.74 ± 10.00 | 74.56 | 49.45 |
| LMF | EEG + Eye | 82.10 ± 7.43 | 81.97 | 63.42 | 74.44 ± 9.89 | 74.09 | 49.22 |
| MISA | EEG + Eye | 77.78 ± 8.69 | 77.61 | 63.13 | 71.62 ± 8.82 | 71.41 | 51.94 |
| Cross-attention | EEG + Eye | 75.53 ± 9.42 | 75.35 | 57.21 | 69.69 ± 9.71 | 69.40 | 42.79 |
| Bimodal-LSTM | EEG + Eye + Hist. | 83.75 ± 6.60 | 83.56 | 67.12 | 76.05 ± 9.31 | 75.86 | 52.12 |
| Cross-attention + ModDrop | EEG + Eye | 78.10 ± 8.95 | 77.94 | 55.66 | 70.22 ± 9.99 | 69.98 | 43.01 |
| MMIN | EEG + Eye | 82.61 ± 7.83 | 82.49 | 64.16 | 75.29 ± 9.20 | 75.13 | 51.46 |
| **CTD-GNet teacher** | EEG + Eye + Hist. | **84.91 ± 5.60** | **84.67** | **74.02** | **76.17 ± 7.68** | **76.01** | **54.81** |
| CTD-GNet student | EEG | 64.10 ± 6.30 | 63.63 | 53.95 | 42.04 ± 5.31 | 41.88 | 34.76 |

### Missing and noisy eye data

Accuracy (%) when a fraction of the test windows loses its eye features (replaced by the training mean) or when Gaussian noise of one standard deviation is added to all eye features; mean over the test subjects and five random draws.

| Method | SEED 80% missing | SEED no eye data | SEED noise σ = 1 | SEED-IV 80% missing | SEED-IV no eye data | SEED-IV noise σ = 1 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Feature concatenation | 64.4 | 60.0 | 71.2 | 42.5 | 34.8 | 54.6 |
| TFN | 60.4 | 55.3 | 67.3 | 42.7 | 34.7 | 52.8 |
| LMF | 61.1 | 55.9 | 67.2 | 42.3 | 34.3 | 51.6 |
| Cross-attention | 44.0 | 36.2 | 56.9 | 33.1 | 24.0 | 48.3 |
| Bimodal-LSTM | **74.2** | 61.0 | **80.8** | 52.1 | 37.2 | **67.8** |
| Cross-attention + ModDrop | 65.2 | 62.0 | 59.7 | 44.7 | 38.3 | 49.0 |
| MMIN | 66.7 | 62.8 | 67.0 | 49.1 | 42.6 | 52.0 |
| CTD-GNet student (EEG only) | 64.1 | 64.1 | 64.1 | 42.0 | 42.0 | 42.0 |
| **CTD-GNet teacher** | 74.1 | **66.1** | 80.5 | **56.2** | **43.8** | 66.5 |

<p align="center">
  <img src="assets/robustness.png" alt="Accuracy under missing and noisy eye-movement data" width="100%">
</p>

### Unseen film clips

Every subject of SEED and SEED-IV watches the same film clips. In this stimulus-disjoint protocol, one clip per emotion (on SEED-IV one per emotion and session) is removed from all training and validation subjects in each fold, and the test subject is evaluated on these clips only. Accuracy (%):

| Method | SEED | SEED-IV |
|:--|:-:|:-:|
| DGCNN | 63.4 | 39.8 |
| MLP (eye only) | 63.2 | 57.6 |
| Feature concatenation | 70.2 | 61.7 |
| Bimodal-LSTM | 72.6 | **62.3** |
| MMIN | 71.2 | 58.9 |
| CTD-GNet student | 64.2 | 38.9 |
| **CTD-GNet teacher** | **77.1** | 62.1 |

## Release plan

- [ ] Preprocessing of SEED and SEED-IV: 4-s differential-entropy windows and session-wise calibration
- [ ] Training and evaluation code for CTD-GNet under leave-one-subject-out
- [ ] Re-implementations of the 17 baselines under the same protocol
- [ ] Configs with the selected hyperparameters
- [ ] Scripts for the robustness, unseen-clip and learned-graph analyses

## Citation

If you find CTD-GNet useful, please cite:

```bibtex
@misc{shi2026ctdgnet,
  title         = {Context-Aware Topological Distillation Graph Network for Asymmetric {EEG}--Eye Movement Emotion Recognition},
  author        = {Shi, Peijun and Zhu, Xiujin and Lao, Zhenguo and Chow, Chee-Onn and Wong, Wei Ru and Liu, Zhen and Jiang, Xiaobing},
  year          = {2026},
  eprint        = {2610.26084},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.26084}
}
```

## Acknowledgements

CTD-GNet is evaluated on the [SEED and SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/) datasets of the BCMI laboratory, Shanghai Jiao Tong University. We thank their authors for releasing the data; the datasets are available from the BCMI laboratory on request and are not redistributed here.

## Contact

For questions, please open an issue in this repository.
