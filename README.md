# MoNetV2

This repository is the official implementation for "[MoNetV2: Enhanced Motion Network for Freehand 3-D Ultrasound Reconstruction](https://ieeexplore.ieee.org/document/11030323)".

## Environment
- PyTorch with GPU
- Run `pip install -r requirements.txt`

## Training
```shell
python3 -m main -m online_bk -d Arm -r hp_bk -g0
```

## Online Learning
```shell
python3 -m main -m online_fm -d Arm -r hp_fm -g0 -t0
```