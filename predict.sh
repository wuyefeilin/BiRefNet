#!/bin/bash
export CUDA_VISIBLE_DEVICES=2
test_dir="test"
# test_dir="jira_1107"
img_root="/root/cgw/SegRefine/data/sky_test/${test_dir}"
exp="exp2-1"
model_name="epoch_150"
model_path="output/${exp}/${model_name}.pth"
output="output/${exp}/${test_dir}_${model_name}_resize_area"
python predict.py \
    --img_root ${img_root} \
    --ckpt $model_path \
    --output $output