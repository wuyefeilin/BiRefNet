import os
import argparse
from glob import glob
import prettytable as pt

from evaluation.metrics import evaluator
from config import Config


config = Config()


def do_eval(args):
    # evaluation for whole dataset
    # dataset first in evaluation
    pred_data_dir =  args.pred_root
    if not pred_data_dir:
        raise(F"{pred_data_dir} not exist")
    gt_src = args.gt_root
    gt_paths = sorted(glob(os.path.join(gt_src, '*.png')))
    print('#' * 20, pred_data_dir, '#' * 20)
    filename = os.path.join(args.save_dir, 'eval.txt')
    tb = pt.PrettyTable()
    tb.vertical_char = '&'
    if config.task == 'DIS5K':
        field_names = ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU']
    elif config.task == 'COD':
        field_names = ["Dataset", "Method", "Smeasure", "wFmeasure", "meanFm", "meanEm", "maxEm", 'MAE', "maxFm", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU']
    elif config.task == 'HRSOD':
        field_names = ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", 'MAE', "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU']
    elif config.task == 'General':
        field_names = ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU']
    elif config.task == 'General-2K':
        field_names = ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU']
    elif config.task == 'Matting':
        field_names = ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", 'MSE', "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU']
    else:
        field_names = ["Dataset", "Method", "Smeasure", 'MAE', "maxEm", "meanEm", "maxFm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU']
    tb.field_names = field_names[2:]
    
    print('\t', 'Evaluating ...')
    pred_paths = [p.replace(args.gt_root, args.pred_root) for p in gt_paths]
    # print(pred_paths[:1], gt_paths[:1])
    em, sm, fm, mae, mse, wfm, hce, mba, biou = evaluator(
        gt_paths=gt_paths,
        pred_paths=pred_paths,
        metrics=args.metrics.split('+'),
        verbose=config.verbose_eval
    )
    if config.task == 'DIS5K':
        scores = [
            fm['curve'].max().round(3), wfm.round(3), mae.round(3), sm.round(3), em['curve'].mean().round(3), int(hce.round()), 
            em['curve'].max().round(3), fm['curve'].mean().round(3), em['adp'].round(3), fm['adp'].round(3),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]
    elif config.task == 'COD':
        scores = [
            sm.round(3), wfm.round(3), fm['curve'].mean().round(3), em['curve'].mean().round(3), em['curve'].max().round(3), mae.round(3),
            fm['curve'].max().round(3), em['adp'].round(3), fm['adp'].round(3), int(hce.round()),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]
    elif config.task == 'HRSOD':
        scores = [
            sm.round(3), fm['curve'].max().round(3), em['curve'].mean().round(3), mae.round(3),
            em['curve'].max().round(3), fm['curve'].mean().round(3), wfm.round(3), em['adp'].round(3), fm['adp'].round(3), int(hce.round()),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]
    elif config.task == 'General':
        scores = [
            fm['curve'].max().round(3), wfm.round(3), mae.round(3), sm.round(3), em['curve'].mean().round(3), int(hce.round()), 
            em['curve'].max().round(3), fm['curve'].mean().round(3), em['adp'].round(3), fm['adp'].round(3),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]
    elif config.task == 'General-2K':
        scores = [
            fm['curve'].max().round(3), wfm.round(3), mae.round(3), sm.round(3), em['curve'].mean().round(3), int(hce.round()), 
            em['curve'].max().round(3), fm['curve'].mean().round(3), em['adp'].round(3), fm['adp'].round(3),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]
    elif config.task == 'Matting':
        scores = [
            sm.round(3), fm['curve'].max().round(3), em['curve'].mean().round(3), mse.round(5),
            em['curve'].max().round(3), fm['curve'].mean().round(3), wfm.round(3), em['adp'].round(3), fm['adp'].round(3), int(hce.round()),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]
    else:
        scores = [
            sm.round(3), mae.round(3), em['curve'].max().round(3), em['curve'].mean().round(3),
            fm['curve'].max().round(3), fm['curve'].mean().round(3), wfm.round(3),
            em['adp'].round(3), fm['adp'].round(3), int(hce.round()),
            mba.round(3), biou['curve'].max().round(3), biou['curve'].mean().round(3),
        ]

    for idx_score, score in enumerate(scores):
        scores[idx_score] = '.' + format(score, '.3f').split('.')[-1] if score <= 1  else format(score, '<4')
    records = scores
    tb.add_row(records)
    # Write results after every check.
    with open(filename, 'w+') as file_to_write:
        file_to_write.write(str(tb)+'\n')
    print(tb)


if __name__ == '__main__':
    # set parameters
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--gt_root', type=str, help='ground-truth root',
        default=os.path.join(config.data_root_dir, config.task))
    parser.add_argument(
        '--pred_root', type=str, help='prediction root',
        default='./e_preds')
    parser.add_argument(
        '--save_dir', type=str, help='candidate competitors',
        default='e_results')
    parser.add_argument(
        '--check_integrity', type=bool, help='whether to check the file integrity',
        default=False)
    parser.add_argument(
        '--metrics', type=str, help='candidate competitors',
        default='+'.join(['S', 'MAE', 'E', 'F', 'WF', 'MBA', 'BIoU', 'MSE', 'HCE'][:100 if 'DIS5K' in config.task else -1]))
    args = parser.parse_args()
    args.metrics = '+'.join(['S', 'MAE', 'E', 'F', 'WF', 'MBA', 'BIoU', 'MSE', 'HCE'][:-1])

    os.makedirs(args.save_dir, exist_ok=True)

    # check the integrity of each candidates
    if args.check_integrity:
        gt_pth = args.gt_root
        pred_pth = args.pred_root
        if not sorted(os.listdir(gt_pth)) == sorted(os.listdir(pred_pth)):
            print(len(sorted(os.listdir(gt_pth))), len(sorted(os.listdir(pred_pth))))
            print('The {} is not matching to the {}'.format(pred_pth, gt_pth))
    else:
        print('>>> skip check the integrity of each candidates')

    # start engine
    do_eval(args)
