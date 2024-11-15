echo Evaluation started at $(date)

export CUDA_VISIBLE_DEVICES=0
test_dir="sky1000/val"
img_root="/data_ssd/datasets/SegRefineDatasets/${test_dir}/image"
exp="exp2-2"
model_name="epoch_150"
model_path="output/${exp}/${model_name}.pth"
output="output/${exp}/${test_dir}_${model_name}"
# python predict.py \
#     --img_root ${img_root} \
#     --ckpt $model_path \
#     --output $output

echo Inference finished at $(date)
# Evaluation
log_dir="${output}_logs" && mkdir -p $log_dir
save_dir="${output}_results"
pred_root="${output}"
# gt_root=(`echo ${img_root} | tr 'image' 'alpha'`) 
gt_root=`echo ${img_root} | sed 's/image/alpha/g'`
task=$(python3 config.py --print_task)
python eval_existingOnes.py \
    --pred_root ${pred_root} \
    --gt_root $gt_root \
    --save_dir $save_dir \
    --check_integrity True \

    # > ${log_dir}/eval.out 2>&1 

echo Evaluation started at $(date)