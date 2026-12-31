# Beyond Decodability: Do Acoustic Factors Drive Predictions in Speech-Based Alzheimer’s Assessment?

**Research code · Submitted to ICASSP 2027 (decision pending)**

[Preprint](https://arxiv.org/abs/2610.01846) · [Author website](https://neselidondurma.github.io/)

This repository accompanies our study of acoustic confounding in speech-based Alzheimer’s disease assessment. We use controlled acoustic counterfactuals and representation-level interventions to investigate how noise and reverberation affect predictions from self-supervised speech representations while holding the underlying speech content fixed.

## Setup

- Python 3.11, conda env `speech_ssh`: `conda create -n speech_ssh python=3.11 && conda activate speech_ssh && pip install -r requirements.txt`
- Run every script from the repository root (or set `ICASSP_REPO_ROOT`).
- Conda: activate the env first, or set `ICASSP_CONDA_BASE` (conda install path) and optionally `ICASSP_CONDA_ENV` (default `speech_ssh`); see `shell_scripts/env.sh`.
- Place the ADReSSo data under `data/Adresso/{train_split,test_split}/` as shipped (`*.wav`, `train_split/speaker_data.csv`, `train_split/adresso-train-mmse-scores_orig.csv`, `test_split/task1.csv`, `test_split/task2.csv`, `test_split/segmentation/`).
- SLURM is used when `sbatch` is available; GPU steps request one GPU per task. Without SLURM the steps run in the foreground.
- Extra `sbatch` flags for every submitted job (e.g. your partition, excluded nodes): `export ICASSP_SBATCH_ARGS="--partition=<gpu-partition> --exclude=<nodes>"`. The `#SBATCH --partition` lines in the scripts are the authors' cluster defaults.

## Run the pipeline

- Full pipeline (HuBERT steps 1-11, random-direction null for all backbones, cross-backbone test): `sbatch run_all.sh`
- Every step skips if its output already exists; delete the output to rerun it.
- The other backbones' development runs (steps 4-9), needed before the random-null and cross-backbone steps:
  - `sbatch run_all.sh config/qc_values.yaml config/folds.yaml config/pat_streams.yaml config/step3_vad.yaml config/step4_features_wav2vec2.yaml config/manual_segmentations.yaml config/step5_probing_wav2vec2.yaml config/step6_synthetic.yaml config/step7_exp2_wav2vec2.yaml config/step8_exp3a_wav2vec2.yaml config/step9_exp3b_wav2vec2.yaml`
  - Same command with `wavlm` in place of `wav2vec2`.
- Steps 12-13 need steps 4-9 for all three backbones, so run plain `sbatch run_all.sh` last.
- Outputs go to `results/`, `reports/` and `logs/`.

## Paper figures and Table 1

- `notebooks/paper_figures.ipynb` reads the saved results and writes the four figures to `Paper_Figures/`; it also prints the LaTeX for Table 1.
- Plotting code: `src/plotting/plot.py`; data loading: `src/plotting/formatting_data.py`.

## Layout

- `run_all.sh`: end-to-end driver.
- `shell_scripts/stepN/`: one script per pipeline stage, in execution order.
- `src/`: Python called by the scripts.
- `config/`: YAML configuration for every step.
- `tests/`: unit and identity checks (`python tests/<file>.py`).

## License

MIT, see `LICENSE`. The ADReSSo data are not included and remain subject to their own terms of use.
