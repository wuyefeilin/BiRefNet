import logging
import os
import torch
from torchvision import transforms
import numpy as np
import random
import cv2
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

import warnings


def path_to_image(path, size=(1024, 1024), color_type=['rgb', 'gray'][0]):
    if isinstance(path, str):
        if color_type.lower() == 'rgb':
            image = cv2.imread(path)
        elif color_type.lower() == 'gray':
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        else:
            print('Select the color_type to return, either to RGB or gray image.')
            return
    else:
        image = path # 直接传入np.ndarray
    if size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    if color_type.lower() == 'rgb':
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert('RGB')
    else:
        image = Image.fromarray(image).convert('L')
    return image



def check_state_dict(state_dict, unwanted_prefix='_orig_mod.'):
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    return state_dict


def generate_smoothed_gt(gts):
    epsilon = 0.001
    new_gts = (1-epsilon)*gts+epsilon/2
    return new_gts


class Logger():
    def __init__(self, path="log.txt"):
        
        self.logger = logging.getLogger('BiRefNet')
        self.logger.setLevel(logging.INFO)
        
        # 清除已有的处理器，避免重复添加
        self.logger.handlers.clear()
        
        self.file_handler = logging.FileHandler(path, "w")
        self.file_handler.setLevel(logging.INFO)
        self.file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        
        self.stdout_handler = logging.StreamHandler()
        self.stdout_handler.setLevel(logging.INFO)
        self.stdout_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        
        self.logger.addHandler(self.file_handler)
        self.logger.addHandler(self.stdout_handler)
        
        self.logger.propagate = False
    
    def info(self, txt):
        self.logger.info(txt)
    
    def close(self):
        self.logger.removeHandler(self.file_handler)
        self.logger.removeHandler(self.stdout_handler)
        
        self.file_handler.close()
        self.stdout_handler.close()


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, path, filename="latest.pth"):
    torch.save(state, os.path.join(path, filename))


def save_tensor_img(tenor_im, path):
    im = tenor_im.cpu().clone()
    im = im.squeeze(0)
    tensor2pil = transforms.ToPILImage()
    im = tensor2pil(im)
    im.save(path)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    
    
import torch, time, gc

# Timing utilities
start_time = None

def start_timer():
    global start_time
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    torch.cuda.synchronize()
    start_time = time.time()

def end_timer_and_print(local_msg):
    torch.cuda.synchronize()
    end_time = time.time()
    print("\n" + local_msg)
    print("Total execution time = {:.3f} sec".format(end_time - start_time))
    print("Max memory used by tensors = {} bytes".format(torch.cuda.max_memory_allocated()))

def get_img_files(root):
    img_paths = []
    for root_, dirs, files in os.walk(root):
        for f in files:
            if f[0] == '.':
                continue
            if os.path.splitext(f)[1] in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                img_paths.append(os.path.join(root_, f))
    return img_paths

def tensor_to_numpy(image):
    image_np = (np.clip(image.numpy() * 255, 0, 255)).astype('uint8')
    return image_np

def detach_to_cpu(x):
    return x.detach().cpu()

def fix_width_trunc(x):
    return ('{:.9s}'.format('{:0.9f}'.format(x)))


class BoardLogger:
    
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, path, img_interval=1000):
        self.global_step = 0
        self.img_interval = img_interval
        self.inv_im_trans = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225])

        self.inv_seg_trans = transforms.Normalize(
            mean=[-0.5/0.5],
            std=[1/0.5])

        self.logger = SummaryWriter(path)
    
    def update_global_step(self, global_step=None):
        if global_step is not None:
            self.global_step = global_step
        else:
            self.global_step += 1

    def log_scalar(self, tag, x, step=None):
        step = self.global_step if step is None else step
        self.logger.add_scalar(tag, x, step)

    def log_metrics(self, l1_tag, l2_tag, val, step=None, f=None):
        step = self.global_step if step is None else step
        tag = l1_tag + '/' + l2_tag
        text = 'It {:8d} [{:5s}] [{:19s}]: {:s}'.format(step, l1_tag.upper(), l2_tag, fix_width_trunc(val))
        print(text)
        if f is not None:
            f.write(text + '\n')
            f.flush()
        self.log_scalar(tag, val, step)

    def log_im(self, tag, x, step=None):
        step = self.global_step if step is None else step
        x = detach_to_cpu(x)
        x = self.inv_im_trans(x)
        x = tensor_to_numpy(x)
        self.logger.add_image(tag, x, step)

    def log_cv2(self, tag, x, step=None):
        step = self.global_step if step is None else step
        x = x.transpose((2, 0, 1))
        self.logger.add_image(tag, x, step)

    def log_seg(self, tag, x, step=None):
        step = self.global_step if step is None else step
        x = detach_to_cpu(x)
        x = self.inv_seg_trans(x)
        x = tensor_to_numpy(x)
        self.logger.add_image(tag, x, step)

    def log_gray(self, tag, x, step=None):
        step = self.global_step if step is None else step
        x = detach_to_cpu(x)
        x = tensor_to_numpy(x)
        self.logger.add_image(tag, x, step)

    def log_string(self, tag, x):
        print(tag, x)
        self.logger.add_text(tag, x)

    def log_total(self, tag, im, gt, pred, gt_grad, pred_grad, step=None):
        if self.global_step % self.img_interval != 0:
            return
            
        step = self.global_step if step is None else step
        row_cnt = min(10, im.shape[0])
        w = im.shape[2]
        h = im.shape[3]
        
        output_image = np.zeros([3, w*row_cnt, h*6], dtype=np.uint8)
        
        for i in range(row_cnt):
            im_ = tensor_to_numpy(self.inv_im_trans(detach_to_cpu(im[i])))
            gt_ = tensor_to_numpy(detach_to_cpu(gt[i]))
            pred_ = tensor_to_numpy(detach_to_cpu(pred[i]))
            gt_grad_ = tensor_to_numpy(detach_to_cpu(gt_grad[i]))
            pred_grad_ = tensor_to_numpy(detach_to_cpu(pred_grad[i]))
            
            output_image[:, i * w : (i+1) * w, 0 : h] = im_
            output_image[:, i * w : (i+1) * w, h : 2*h] = gt_
            output_image[:, i * w : (i+1) * w, 2*h : 3*h] = pred_
            output_image[:, i * w : (i+1) * w, 3*h : 4*h] = gt_grad_
            output_image[:, i * w : (i+1) * w, 4*h : 5*h] = pred_grad_
            output_image[:, i * w : (i+1) * w, 5*h : 6*h] = im_*0.5 + 0.5 * (im_ * (1-(pred_/255)) + (pred_/255) * (np.array([255,0,0],dtype=np.uint8).reshape([1,3,1,1])))
            
        self.logger.add_image(tag, output_image, step)