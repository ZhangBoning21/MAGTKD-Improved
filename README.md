# MAGTKD-Improved

Improvements on [MAGTKD](https://github.com/JieLi-dd/MAGTKD) (IJCAI 2025) for Emotion Recognition in Conversation (ERC).

> Original paper: Jie Li, Shifei Ding, Lili Guo, and Xuan Li, "Multi-modal Anchor Gated Transformer with Knowledge Distillation for Emotion Recognition in Conversation".

<picture>
<img src="./src/Framework.jpg" width="700">
</picture>

## Our Improvements

We improve the MELD fusion training through three training strategy optimizations:

1. **LR Scheduler Fix**: The original code computes `num_training_steps` using dialogue count instead of batch count, causing warmup to span 16 epochs (53% of training) and nearly zero LR decay. We fix this by using `len(train_loader)` instead of `len(train_dataset)`.

2. **Class-Balanced Loss** (Cui et al., CVPR 2019): Reweights the CE loss by effective number of samples per class, using beta=0.995.

3. **Label Smoothing**: Standard CE regularization with smoothing=0.1 to prevent overconfident predictions.

### Results on MELD (seed=2024)

| Method | Acc (%) | W-F1 (%) | Macro-F1 (%) | fear F1 (%) |
|---|---|---|---|---|
| Baseline (original MAGTKD) | 65.13 | 63.67 | 46.12 | 12.7 |
| **+ LR Fix + CB (beta=0.995) + LS (0.1)** | **65.06** | **63.98** | **47.52** | **17.4** |

With almost no accuracy loss (-0.07), we improve Macro-F1 by **+1.40** and fear-class F1 by **+4.7**.

## Environment Setup

```bash
conda create -n magtkd python=3.9 -y
conda activate magtkd
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 \
    --extra-index-url https://download.pytorch.org/whl/cu116
pip install transformers==4.27.2 scikit-learn pandas
```

## Pretrained Models

Download and place under `pretrained_model/`:
1. [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large)
2. [data2vec-audio-base-960h](https://huggingface.co/facebook/data2vec-audio-base-960h)
3. [VideoMAE-base](https://huggingface.co/MCG-NJU/videomae-base)
4. [TimeSformer-base-finetuned-k400](https://huggingface.co/facebook/timesformer-base-finetuned-k400)

## Datasets

- [IEMOCAP](https://sail.usc.edu/iemocap/iemocap_release.htm)
- [MELD](https://github.com/declare-lab/MELD/)

Place dataset CSVs under `datasets/IEMOCAP/` and `datasets/MELD/`.

## Train & Evaluate

### Stage 1: Feature extraction + Knowledge Distillation

```bash
cd MELD  # or IEMOCAP

# Extract features per modality
python text.py
python audio.py
python video_feature_extract.py
python video.py

# Knowledge distillation
python KD.py --student audio --teacher text
python KD.py --student video --teacher text

# Extract fused first-stage features
python extract_first_stage_features.py
```

Or download pre-extracted features from:
- [Baidu Netdisk](https://pan.baidu.com/s/1t3Y1jdWgMXqhCkaT6gB1ww?pwd=dzz5)
- [Google Drive](https://drive.google.com/file/d/19g3hTaBEKF5wXI0DHdvRYbu0BD3XZa3d/view?usp=sharing)

### Stage 2: Multimodal Fusion (with our improvements)

```bash
# Our recommended configuration
CUDA_VISIBLE_DEVICES=0 python MELD/multimodel_fusion.py \
  --run_name our_best \
  --use_class_balanced True --cb_beta 0.995 \
  --label_smoothing 0.1 \
  --seed 2024

# Original baseline (for comparison)
CUDA_VISIBLE_DEVICES=0 python MELD/multimodel_fusion.py \
  --run_name baseline \
  --seed 2024
```

Results are saved under `MELD/save_model/runs/<experiment_name>/`.

## Acknowledgement

Based on the official [MAGTKD](https://github.com/JieLi-dd/MAGTKD) implementation. We also acknowledge:
1. [SPCL](https://github.com/caskcsg/spcl)
2. [TelME](https://github.com/yuntaeyang/TelME)
3. [SDT](https://github.com/butterfliesss/SDT)

## Citation

```bibtex
@inproceedings{Li-2025-MAGTKD,
  title     = {Multi-modal Anchor Gated Transformer with Knowledge Distillation for Emotion Recognition in Conversation},
  author    = {Li, Jie and Ding, Shifei and Guo, Lili and Li, Xuan},
  booktitle = {IJCAI},
  pages     = {8141--8149},
  year      = {2025},
}
```
