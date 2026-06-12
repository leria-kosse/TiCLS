#!/bin/bash

pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install git+https://github.com/facebookresearch/detectron2.git@v0.6
