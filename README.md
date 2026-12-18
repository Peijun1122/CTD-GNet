<div align="center">

## Context-Aware Topological Distillation Graph Network for Asymmetric EEG-Eye Movement Emotion Recognition

Peijun Shi<sup>&#42;</sup>, Xiujin Zhu<sup>&#42;</sup>, Zhenguo Lao, Chee-Onn Chow, Wei Ru Wong, Zhen Liu, Xiaobing Jiang

Universiti Malaya · Huazhong University of Science and Technology

<sup>&#42;</sup> Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2610.26084-b31b1b.svg)](https://arxiv.org/abs/2610.26084)

</div>

> Submitted to *IEEE Transactions on Affective Computing*.

## Overview

CTD-GNet recognizes emotions from EEG and eye movements by giving the two signals different roles. The differential-entropy features of the 62 EEG electrodes form the nodes of an electrode graph, and the eye movements and the preceding windows modulate its edges, nodes and readout. A single-window EEG student is trained together with this multimodal teacher by bidirectional distillation of the graph, the node relations and the predictions. The code in this repository builds the features of the SEED and SEED-IV datasets, trains CTD-GNet and 17 baselines under leave-one-subject-out cross-validation, and runs every analysis the paper reports: hyperparameter and architecture selection, ablations, distillation baselines, missing and noisy eye data, film clips unseen in training, the learned graphs and the computational cost.

<p align="center">
  <img src="assets/framework.png" alt="Architecture of CTD-GNet" width="100%">
</p>

## Reproduce the results

### 1. Environment

```bash
git clone https://github.com/Peijun1122/CTD-GNet.git
cd CTD-GNet
pip install -r requirements.txt     # install the PyTorch build for your CUDA version first (PyTorch 2.4 or later)
```

The experiments of the paper ran on NVIDIA GeForce RTX 4090 GPUs with PyTorch 2.8 and Python 3.12.

### 2. Data

SEED and SEED-IV are available from the [BCMI laboratory](https://bcmi.sjtu.edu.cn/home/seed/) of Shanghai Jiao Tong University on request and cannot be redistributed. Extract the downloads, as distributed, into one folder:

```
<raw>/
├── SEED/
│   ├── SEED/Preprocessed_EEG/<subject>_<date>.mat
│   └── SEED_Multimodal/Chinese/
│       ├── 02-EEG-DE-feature/eeg_used_4s/<subject>_<session>.npz          (only for --verify)
│       └── 04-Eye-tracking-feature/eye_tracking_feature/<subject>_<session>
└── SEED-IV/
    ├── eeg_raw_data/<session>/<subject>_<date>.mat
    └── eye_feature_smooth/<session>/<subject>_<date>.mat
```

Then build the feature files in `data/processed/`:

```bash
python preprocess.py --dataset seed  --raw_root /path/to/raw --save_raw
python preprocess.py --dataset seed  --raw_root /path/to/raw --verify     # checks the subject and session mapping
python preprocess.py --dataset seed4 --raw_root /path/to/raw --save_raw
```

| File | Subjects | Windows (4 s) | Classes | Eye features |
|---|---|---|---|---|
| `seed.npz` | 12 (with eye movements) | 30,312 | 3 | 33 |
| `seed4.npz` | 15 | 37,575 | 4 | 31 |

The differential-entropy features are computed from the 200-Hz EEG of each window alone; the eye-movement features are the official ones. `--save_raw` also writes the raw 4-s segments in `raw_seed/` and `raw_seed4/` (about 4 GB), which only the EEGNet baseline reads.

### 3. Check the installation

```bash
python smoke_test.py
```

The test trains the final configuration of CTD-GNet, its student without distillation, one ablation, one variant, a run on held-out film clips and two baselines for one epoch on one fold of SEED-IV. It then runs the missing-data, graph and efficiency analyses on their checkpoints, deletes all its outputs and ends with `ALL TESTS PASSED`. It takes a few minutes on one GPU. `bash scripts/setup.sh` installs the requirements, checks the GPUs and the feature files, and then runs the same test.

### 4. Run all experiments

```bash
python launch.py --gpus 3 --workers 21
```

`launch.py` runs the phases below in the order their dependencies require. Each run is one configuration on one leave-one-subject-out fold with one seed; the full pipeline trains about 5,600 models, which takes roughly half a day on three RTX 4090 GPUs. Runs whose result file exists are skipped, so the same command resumes after an interruption, and `--overwrite` trains them again. `bash scripts/run.sh` starts the same command in the background (progress in `logs/launch.log`), `bash scripts/status.sh` shows the progress of every phase and `bash scripts/stop.sh` stops all workers. `python launch.py --phases baselines search` runs only the named phases; `bash scripts/run.sh baselines search` does the same in the background.

| Phase | Runs |
|---|---|
| `baselines` | the 17 baselines |
| `search` | λ, τ and K of the base configuration, selected on the validation subjects |
| `main` | the base configuration (TCN context encoder, one-directional distillation) and its student without distillation |
| `ablation` | components removed from the base configuration |
| `kd` | the student distilled with KD, FitNets, RKD, SP and LSP |
| `arch` | the other architecture candidates (GRU or TCN context encoder, one- or bidirectional distillation) |
| `final` | the candidate with the best teacher validation macro-F1, with checkpoints, and its student without distillation |
| `review` | variants of the final configuration, the film clips held out from all training and validation subjects, and the significance tests (`review_report.py`) |
| `robust` | missing and noisy eye data at test time |
| `graphs` | learned graphs, teacher-student alignment and eye attribution |
| `efficiency` | parameters, FLOPs and latency |
| `summary` | accuracy and macro-F1 of all runs (`summarize.py`) |

All model selection uses the validation subjects; the labels of the test subject are never used. Every run writes `results/<dataset>/<method>/<tag>/foldXX_subYY_seedZ.json` and the test predictions next to it (`.pred.npz`); the significance tests are written to `results/review_report.txt` and `results/review_numbers.json`.

### 5. Find each result of the paper

| Paper | Output in `results/<dataset>/` |
|---|---|
| Table 1: accuracy, macro-F1, worst subject | `summary_all.csv`: `acc_mean`, `acc_std`, `f1_mean`, `f1_std`, `acc_worst`; CTD-GNet rows `ctd`, tag `final`, outputs `teacher` and `student` |
| Table 1: significance markers | `results/review_report.txt` and `results/review_numbers.json` |
| Table 2: F1 of each class | `summary_all.csv`: `f1_class*` |
| Table 3: prediction without eye movements | `summary_all.csv` (tags `nodistill`, `kd_*`, `main`, `final`, `final_nodistill`) and `robustness_final.csv` at a missing rate of 100% |
| Table 4: computational cost | `efficiency_final.csv` |
| Table 5: film clips unseen in training | `results/review_report.txt` (stimulus control) |
| Table 6: ablation of the teacher | `summary_all.csv` (tags `final`, `stud_nostopgrad`, `abl_gru`, `final_nodistill`, `rev_*`, `main`, `abl_*`) and `results/review_report.txt` |
| Table 7 and Fig. 8: missing and noisy eye data | `robustness_final.csv`; `python evaluate_robustness.py --dataset seed4 --print_only` prints the table |
| Table 8: teacher-student graph alignment | `graphs_final_stats.json` |
| Table 9: eye attribution per scalp region | `graphs_final_regions.csv` |
| Fig. 5: accuracy of each test subject | the JSON files of each method, `test` accuracy per fold averaged over the seeds |
| Fig. 6: accuracy versus window position | `graphs_final_position.csv` |
| Fig. 7: hyperparameter sensitivity | `ctd/s1_*`, `ctd/s2_*`, `ctd/s3_*`; `python search_hparams.py --dataset seed4 --report` prints the validation accuracy of every configuration |
| Figs. 9-11: learned graphs and band sensitivity | `graphs_final.npz` |

## Reproduce the tables without training

The result files of every run the paper reports are attached to the [v1.0 release](https://github.com/Peijun1122/CTD-GNet/releases) as `CTD-GNet_results.zip`, together with the selected hyperparameters and architecture, the missing-data results and the stored graphs of the final configuration. Unzip it in the repository root and run:

```bash
python summarize.py --dataset seed4
python summarize.py --dataset seed
python search_hparams.py --dataset seed4 --report
python analyze_graphs.py --dataset seed4 --regions_only
python evaluate_robustness.py --print_only
python review_report.py
```

Repeat `search_hparams.py` and `analyze_graphs.py` with `--dataset seed`. These scripts read the result files only and run on a CPU; `review_report.py` also needs the feature files of step 2 to locate the held-out film clips. Table 4 is a measurement of the local hardware: `python launch.py --phases efficiency` writes `efficiency_final.csv` from the feature files and the selected architecture. Each archived result file records its full configuration, including options of the original code that are fixed in this release to the values of the paper (window-level differential-entropy features, session-wise calibration, all eye-movement features).

## Trained models

The checkpoints of the final configuration (teacher and student of every fold and seed) and of its student without distillation are attached to the same release as `CTD-GNet_checkpoints.zip`. Unzip it in the repository root to obtain `checkpoints/<dataset>/ctd/final/` and `checkpoints/<dataset>/ctd/final_nodistill/`. With the feature files of step 2, `python analyze_graphs.py --dataset seed4` recomputes the graph analyses from these checkpoints. `python evaluate_robustness.py --dataset seed4 --baselines` evaluates CTD-GNet alone under missing and noisy eye data; it replaces `robustness_final.csv` with a file without the baseline rows, which unzipping `CTD-GNet_results.zip` again restores.

## License

MIT License; see [LICENSE](LICENSE). The SEED and SEED-IV datasets are subject to their own terms.

## Citation

If you use this code, please cite:

```bibtex
@misc{shi2026ctdgnet,
  title         = {Context-Aware Topological Distillation Graph Network for Asymmetric {EEG}-Eye Movement Emotion Recognition},
  author        = {Shi, Peijun and Zhu, Xiujin and Lao, Zhenguo and Chow, Chee-Onn and Wong, Wei Ru and Liu, Zhen and Jiang, Xiaobing},
  year          = {2026},
  eprint        = {2610.26084},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.26084}
}
```

## Acknowledgements

CTD-GNet is evaluated on the [SEED and SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/) datasets of the BCMI laboratory, Shanghai Jiao Tong University. We thank their authors for releasing the data.

## Contact

For questions, please open an issue in this repository.
