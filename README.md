# TiCLS with Beam Search

This repository extends [TiCLS](https://arxiv.org/abs/2602.04030) (Jang, Lin, Chiang and Weinman, WACV 2026), a model that detects and reads text in images. This version, by Valeriia Kosse with a lab partner at Grinnell College, adds beam search decoding to the text decoder, as an alternative to greedy decoding. The original code is at [knowledge-computing/TiCLS](https://github.com/knowledge-computing/TiCLS).

## Results

End-to-end F1 on ICDAR 2015:

| Lexicon | TiCLS (published) | With beam search |
|---|---|---|
| Strong | 90.1 | **90.3** |
| Weak | 85.4 | **85.6** |
| Generic | 81.9 | **82.05** |
| None | 79.1 | **79.3** |

## What changed

- Beam search is implemented in `adet/modeling/text_spotter.py` as tensorized top-k selection with finished-beam masking.
- The beam size is set by `TEST.INFERENCE.BEAM.SIZE` in `adet/config/defaults.py`.
- To turn it on, set `TEST.INFERENCE.METHOD` to `beam` (for example, add `TEST.INFERENCE.METHOD beam` to the command line). The default is still `greedy`.

The rest of this README is from the original project.

---

# TiCLS: Tightly Coupled Language Text Spotter

## News
- TiCLS has been accepted to WACV 2026! ([arXiv](https://arxiv.org/abs/2602.04030))

## Installation

**Python 3.8 + PyTorch 1.9.0 + CUDA 11.1 + Detectron2 (v0.6)**

```
git clone ...
cd sticls

conda env create -f conda-environment.yaml
conda run -n sticls setup-environment.sh
conda run -n sticls python setup.py build develop
```

## Model Weights
### TiCLS Weights

| Dataset            | Pretrain/Finetune | Download URL |
|----------------------|-------------|-------------|
| ICDAR 2015    | Pretrain  | [Download Weights](https://drive.google.com/file/d/1ei_vrvuAnmLZPZ_-yEToRdtoGpgEr8R5/view?usp=drive_link) |
| ICDAR 2015    | Finetune  | [Download Weights](https://drive.google.com/file/d/16sTq5nC_YvFYDXJlzp07dMoGYTMU4T7Y/view?usp=drive_link) |
| TotalText     | Pretrain  | [Download Weights](https://drive.google.com/file/d/1da8HaaVaCIqnJycc4_Y6D6S3GQ9ic1Tl/view?usp=drive_link) |
| TotalText     | Finetune  | [Download Weights](https://drive.google.com/file/d/10orop_RrLtl2OtJfdtVbGwZ36292YcxU/view?usp=drive_link) |

### PLM Weights
| Component            | Download URL |
|----------------------|-------------|
| PLM (Encoder&Decoder)    | [Download PLM Weights](https://drive.google.com/file/d/1hRItsRE2gT3FwBaQNzqrZDksb3ORJZaU/view?usp=drive_link) |
| PLM Decoder for TiCLS   | [Download PLM Decoder Weights](https://drive.google.com/file/d/1asBTIUrhkq0QoknvxaE4vNmZ0Q-2X-Or/view?usp=drive_link) |

## Dataset
### TiCLS Dataset

For downloading the dataset required to train TiCLS, please refer to the [DeepSolo repository](https://github.com/ViTAE-Transformer/DeepSolo/blob/main/DeepSolo/README.md). We provide the corresponding annotation files (.json) below for training TiCLS. For evaluation, please unzip the file below and place it under "./datasets". 

| Annotations            | Download URL |
|----------------------|-------------|
| Training  | [Download Annotations](https://drive.google.com/file/d/1rq3sWh2NxcQOh6wCjUDTl3OoL5OiLwQi/view?usp=sharing) |
| Evaluation  | [Download Annotations](https://drive.google.com/file/d/1HaMVPxx0CzGIGKGqerZtYcoBMfHIP9PM/view?usp=drive_link) |

### PLM Dataset
| Component            | Download URL |
|----------------------|-------------|
| PLM Tokenizer        | [Download Tokenizer](https://drive.google.com/drive/folders/160uSNy0_UpBR6-NVn_1PKPZTdwaDb0xy?usp=drive_link) |
| PLM Train Dataset    | [Download Train](https://drive.google.com/file/d/1I_xR6omIMgvzn4YBB6EQmXQwdikkOKVm/view?usp=drive_link) |
| PLM Test Dataset     | [Download Test](https://drive.google.com/file/d/10uxsdOpAsua7uHIbWHVmsrB8Xlx23X4Y/view?usp=drive_link) |



## How to Run TiCLS 

### Train
```
python tools/train_net.py --config-file ${CONFIG_FILE} --num-gpus 4
```
### Evaluate
```
python tools/train_net.py --config-file ${CONFIG_FILE} --num-gpus 2 --eval-only MODEL.WEIGHTS ${MODEL_PATH}
```

## How to Run TiCLS from *Scratch* 
We provide implementation details for training TiCLS from scratch.  
### Step 1. Pretrain LM (Encoder and decoder)
```
python plm_train/pretrain_LM_for_scenetext.py
```
### Step 2. Detach PLM decoder for TiCLS initialization
```
python plm_train/get_decoder_from_PLM.py
```
### Step 3. Pretrain TiCLS (Spotter)
Before training TiCLS, please make sure to correctly update the placeholder of the PLM weight (from Step 1) and its decoder weight (from Step 2) under ./adet/modeling/model/language.py 
```
python tools/train_net.py --config-file ${CONFIG_FILE} --num-gpus 4
```
### Step 4. Finetune TiCLS (Spotter)  
```
python tools/train_net.py --config-file ${CONFIG_FILE} --num-gpus 2 --eval-only MODEL.WEIGHTS ${MODEL_PATH}
```
