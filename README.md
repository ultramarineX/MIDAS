# MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis

Official PyTorch implementation of the paper:

> **MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis**
> Yuhua Wen, Yingying Zhou, Qifei Li, Yingming Gao, Zhengqi Wen, Jianhua Tao, Ya Li
> *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 2026.
> DOI: [10.1109/TPAMI.2026.3713694](https://doi.org/10.1109/TPAMI.2026.3713694)

MIDAS is a unified framework for multimodal sentiment analysis with incomplete (missing or corrupted) modalities. It adopts a variational modeling strategy to represent each modality with multivariate Gaussian latent variables, decomposes them into shared and exclusive factors via a minimax mutual information objective, and fuses the latent features with an uncertainty-aware mechanism that uses the posterior variance as a reliability indicator.

## Repository structure

```
.
├── main.py                  # Entry point: train and evaluate on the dataset set in config.py
├── config.py                # All hyperparameters, dataset paths, and device settings
├── robust_evaluation.py     # Evaluate trained checkpoints under missing rates 0.0–0.9
├── dataloader/
│   ├── mosi.py              # CMU-MOSI dataset and dataloader (with modality masking)
│   ├── mosei.py             # CMU-MOSEI dataset and dataloader
│   └── sims.py              # CH-SIMS dataset and dataloader
├── model/
│   ├── model.py             # TVA_fusion: the full MIDAS model
│   ├── text_encoder.py      # BERT-based text encoder
│   ├── audio_encoder.py     # Transformer audio encoder
│   ├── vision_encoder.py    # Transformer vision encoder
│   ├── uncertain_fusion.py  # Uncertainty-aware fusion module
│   └── mlp.py               # MLP projector / classifier heads
├── train/
│   └── train.py             # Training and evaluation loops
└── util/
    ├── losses.py            # KL, JSD, and discriminator losses
    ├── metrics.py           # MOSI/MOSEI/SIMS regression metrics
    ├── scheduler.py         # Warmup + cosine annealing scheduler
    └── common.py            # Seeding, logging, checkpoint helpers
```

## Setup

```bash
conda create -n midas python=3.10
conda activate midas
pip install -r requirements.txt
```

The BERT weights (`bert-base-uncased` for MOSI/MOSEI, `bert-base-chinese` for SIMS) are downloaded automatically from the Hugging Face Hub on first run.

## Data preparation

Download the processed CMU-MOSI, CMU-MOSEI, and CH-SIMS features (`unaligned_50.pkl` / `unaligned_39.pkl`) provided by [MMSA](https://github.com/thuiar/MMSA), then set `raw_data_path` for each dataset in `config.py`:

```python
class MOSI:
    raw_data_path = '/path/to/MOSI/Processed/unaligned_50.pkl'
```

## Training

Select the dataset in `config.py` (`dataset = 'mosi' | 'mosei' | 'sims'`), then run:

```bash
python main.py
```

Training runs over the seeds in `config.seed_list`, saves the best checkpoint per seed to `ckpt/`, writes logs to `log/`, and stores a summary CSV in `result/`.

## Robustness evaluation

After training, evaluate the saved checkpoints under missing rates from 0.0 to 0.9:

```bash
python robust_evaluation.py
```

Results are written to `result/<DATASET>/robust-<timestamp>.csv`.

## Citation

If you find this work useful, please cite:

```bibtex
@article{wen2026midas,
  title   = {MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis},
  author  = {Wen, Yuhua and Zhou, Yingying and Li, Qifei and Gao, Yingming and Wen, Zhengqi and Tao, Jianhua and Li, Ya},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  doi     = {10.1109/TPAMI.2026.3713694}
}
```
