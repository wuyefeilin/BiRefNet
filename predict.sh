#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
# test_dir="test"
test_dir="jira-202506"
# test_dir="outsource_matting_111"
img_root="/root/cgw/SegRefine/data/sky_test/${test_dir}/image"

exp="exp3-8-20250725"
model_name="epoch_20"
model_path="output/${exp}/${model_name}.pth"
output="output/${exp}/${test_dir}_${model_name}"
python predict.py \
    --img_root ${img_root} \
    --ckpt $model_path \
    --output $output