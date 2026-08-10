# MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis (IEEE TPAMI 2026)

Code for the paper "**MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis**". [paper](https://doi.org/10.1109/TPAMI.2026.3713694)

## ✨ Overview

**MIDAS** is a unified framework for incomplete multimodal sentiment analysis (MSA), which effectively restructures multimodal representations under incomplete conditions. MIDAS adopts a variational modeling strategy to represent each modality with multivariate Gaussian latent variables and further decomposes them into shared and exclusive factors. To obtain reliable representations, we design a minimax objective that minimizes the mutual information between shared and exclusive spaces for stable disentanglement, while maximizing the mutual information among shared spaces across modalities to enhance semantic alignment. In addition, an uncertainty-aware fusion mechanism is introduced, where posterior variance is leveraged as a reliability indicator to adaptively weight latent features during fusion, ensuring robust integration even when modalities are incomplete. Extensive experiments on three widely used datasets show that MIDAS achieves strong and consistent performance gains over competitive baselines across a wide range of incomplete settings.

![framework](figure/framework.png)

## 📌 Repo Structure

```
MIDAS/
├── figure/
│   └── framework.png              # framework overview
├── src/
│   ├── dataloader/
│   │   ├── mosi.py                # CMU-MOSI loader (with modality masking)
│   │   ├── mosei.py               # CMU-MOSEI loader
│   │   └── sims.py                # CH-SIMS loader
│   ├── model/
│   │   ├── audio_encoder.py       # audio encoder
│   │   ├── vision_encoder.py      # vision encoder
│   │   ├── text_encoder.py        # text encoder (BERT)
│   │   ├── model.py               # whole MIDAS model
│   │   ├── uncertain_fusion.py    # uncertainty-aware fusion module
│   │   └── mlp.py                 # projector & classifier
│   ├── train/
│   │   └── train.py               # train pipeline
│   ├── util/
│   │   ├── losses.py              # KL, JSD & discriminator losses
│   │   ├── metrics.py             # MOSI/MOSEI/SIMS metrics
│   │   ├── scheduler.py           # warmup + cosine annealing scheduler
│   │   └── common.py              # seeding, logging, checkpoint helpers
│   ├── config.py                  # hyperparameter & setting
│   ├── main.py                    # training entry
│   └── robust_evaluation.py       # evaluation under missing rates 0.0-0.9
└── requirements.txt
```

## 🔨 Installation

Dataset: The dataset is available for download at https://github.com/thuiar/MMSA. After downloading, set `raw_data_path` for each dataset in `src/config.py`.

Environment: Our code is built on python version 3.9 & pytorch version 1.13.1. The BERT weights (`bert-base-uncased` for MOSI/MOSEI, `bert-base-chinese` for SIMS) are downloaded automatically from the Hugging Face Hub on first run.

```
conda create -n midas python=3.9
conda activate midas
git clone https://github.com/ultramarineX/MIDAS/
cd MIDAS
pip install -r requirements.txt
```

## 🚀 Quick Start

Choose the dataset in `src/config.py`, and then run `src/main.py` from the repository root. Training runs over the seeds in `config.seed_list`, saves the best checkpoint per seed to `ckpt/`, and stores a summary CSV in `result/`.

```
python src/main.py
```

After training, evaluate the saved checkpoints under missing rates from 0.0 to 0.9:

```
python src/robust_evaluation.py
```

## ✏️ Citation

```
@ARTICLE{wen2026midas,
  author={Wen, Yuhua and Zhou, Yingying and Li, Qifei and Gao, Yingming and Wen, Zhengqi and Tao, Jianhua and Li, Ya},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={MIDAS: Mutual Information Disentanglement with Uncertainty-Aware Fusion for Incomplete Multimodal Sentiment Analysis}, 
  year={2026},
  doi={10.1109/TPAMI.2026.3713694}}
```

## 👍 Acknowledgements

Thanks for the efforts of all the authors.

Part of the code is borrowed from the following repos. We would like to thank the authors of these repos for their contribution.

 - https://github.com/thuiar/MMSA
 - https://github.com/Haoyu-ha/LNLN

## ☎️ Contact

If you have any problems regarding the paper, code, models, or the project itself, please feel free to open an issue or contact me at yuhuawen@bupt.edu.cn
