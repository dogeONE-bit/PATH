import argparse
parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpu', type=str, default='6')
parser.add_argument('--model-file', type=str, required=True, help='pretrained model file path (required)')
parser.add_argument('--model', type=str, default='Deeplab', help='Deeplab')
parser.add_argument('--out-stride', type=int, default=16)
parser.add_argument('--out', type=str, required=True, help='output directory path (required)')
parser.add_argument('--sync-bn', type=bool, default=True)
parser.add_argument('--freeze-bn', type=bool, default=False)
parser.add_argument('--epoch', type=int, default=30)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--lr-decrease-rate', type=float, default=0.9, help='ratio multiplied to initial lr')
parser.add_argument('--lr-decrease-epoch', type=int, default=1, help='interval epoch number for lr decrease')

parser.add_argument('--data-dir', required=True, help='data root directory path (required)')
parser.add_argument('--dataset', type=str, default='Domain2')
# parser.add_argument('--model-source', type=str, default='Domain2')
parser.add_argument('--batch-size', type=int, default=8)

parser.add_argument('--model-ema-rate', type=float, default=0.98)
parser.add_argument('--pseudo-label-threshold', type=float, default=0.75)
parser.add_argument('--mean-loss-calc-bound-ratio', type=float, default=0.2)

parser.add_argument('--keep_ratio', default=0.1, type=float)
parser.add_argument('--import_ratio', default=0.1, type=float)
parser.add_argument('--mode', default="except_bn_bias", type=str, help = "except_bn_bias, except_bn, except_none")

parser.add_argument('--decrease_method', default='linear', type=str, help = "['linear', 'power', 'log', 'sigmoid', 'cosine']")
parser.add_argument('--decrease_low_bound', default=0, type=float)

parser.add_argument('--import_choice', default="grad", type=str, help = "grad_param, grad, Hessian_param, Hessian")
parser.add_argument('--layer_wise_choice', default=False, type=bool)
model_layers_list = [
    'backbone.features.0.', 'backbone.features.1.', 'backbone.features.2.', 'backbone.features.3.',
    'backbone.features.4.', 'backbone.features.5.', 'backbone.features.6.', 'backbone.features.7.',
    'backbone.features.8.', 'backbone.features.9.', 'backbone.features.10.', 'backbone.features.11.',
    'backbone.features.12.', 'backbone.features.13.', 'backbone.features.14.', 'backbone.features.15.', 'backbone.features.16.', 'backbone.features.17.',
    'aspp',
    'decoder']
list_layers_choice = [model_layers_list[0:4],model_layers_list[4:8],model_layers_list[8:12],model_layers_list[12:18],model_layers_list[18],model_layers_list[19]]
print(list_layers_choice)
parser.add_argument('--layer_prefix_groups', default=list_layers_choice, type=list)
parser.add_argument('--layer_keep_ratio', default=[0.3,0.3,0.3,0.3,0.3,0.3], type=list)

parser.add_argument('--connectivity', default=8, type=int)
parser.add_argument('--expanded_neibo', default=0, type=int)

args = parser.parse_args()


import sys
import os
 
class Logger(object):
    def __init__(self, filename="Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")
 
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
 
    def flush(self):
        pass
path = os.path.abspath(os.path.dirname(__file__))
type = sys.getfilesystemencoding()
sys.stdout = Logger('a.txt')


import os

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import os.path as osp

import numpy as np
import torch.nn.functional as F

import torch
from torch.autograd import Variable
import tqdm
from torch.utils.data import DataLoader
from dataloaders import fundus_dataloader
from dataloaders import custom_transforms as trans
from torchvision import transforms
# from scipy.misc import imsave
from matplotlib.pyplot import imsave
from utils.Utils import *
from utils.metrics import *
from datetime import datetime
import pytz
import networks.deeplabv3 as netd
import cv2
import torch.backends.cudnn as cudnn
import random
import glob
import sys
import torch.nn as nn
import gc
from get_mask_layers import get_mask, get_each_mask
from import_choice import get_gradient_importance

from ti_mask import TI_Mask
from map_weight import map_weight


def snd_loss(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    x = x.permute(0,2,3,1).reshape(b,h*w,c)
    p = torch.matmul(x, x.permute(0,2,1))
    p = F.softmax(p, -1)
    e = entropy_loss(p).sum(-1)
    return e.reshape(b, h, w)

def ce_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -(y.detach()*(x+1e-30).log())

def bce_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -(y.detach()*(x+1e-30).log() + (1-y.detach())*((1-x+1e-30).log()))

def entropy_loss(x: torch.Tensor) -> torch.Tensor:
    return -(x*(x+1e-30).log() + (1-x)*((1-x+1e-30).log()))

seed = 42
savefig = False
get_hd = True
model_save = True
cudnn.benchmark = False
cudnn.deterministic = True
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


def print_args(args):
    s = "==========================================\n"
    for arg, content in args.__dict__.items():
        s += "{}:{}\n".format(arg, content)
    return s


def soft_label_to_hard(soft_pls, pseudo_label_threshold):
    pseudo_labels = torch.zeros(soft_pls.size())
    if torch.cuda.is_available():
        pseudo_labels = pseudo_labels.cuda()
    pseudo_labels[soft_pls > pseudo_label_threshold] = 1
    pseudo_labels[soft_pls <= pseudo_label_threshold] = 0

    return pseudo_labels


def init_feature_pred_bank(model, loader):
    feature_bank = {}
    pred_bank = {}
    pred_sum_bank = {}

    pred_sum_bank["iter"] = 1

    model.eval()

    with torch.no_grad():
        for sample in loader:
            data = sample['image']
            img_name = sample['img_name']
            data = data.cuda()

            pred, _, feat = model(data)
            pred = torch.sigmoid(pred)

            pseudo_labels = soft_label_to_hard(pred, args.pseudo_label_threshold)

            for i in range(data.size(0)):
                feature_bank[img_name[i]] = feat[i].detach().clone()
                pred_bank[img_name[i]] = pred[i].detach().clone()
                pred_sum_bank[img_name[i]] = pseudo_labels[i].detach().clone()

    model.train()

    return feature_bank, pred_bank, pred_sum_bank

# def quantile_transform_to_uniform_torch(x: torch.Tensor):
#     # 获取排序后的索引
#     sorted_indices = torch.argsort(x).to("cuda")
#     # 构造 rank（0到N-1）
#     ranks = torch.zeros_like(sorted_indices, dtype=torch.float).to("cuda")
#     ranks[sorted_indices] = torch.arange(len(x), dtype=torch.float).to("cuda")
#     # 映射到 [0,1]
#     uniform_x = ranks / (len(x) - 1)
#     return uniform_x

import matplotlib.pyplot as plt


def quantile_normalize_dict_tensors(dict1):
    # 1. 收集所有 flattened tensors 和它们的原始形状
    flattened_list = []
    shapes = {}
    for key, value in dict1.items():
        shapes[key] = value.shape
        flattened_list.append(torch.flatten(value))

    # 2. 拼接成一个大向量
    all_flattened = torch.cat(flattened_list)

    # 3. 进行分位数归一化（uniformization）
    sorted_indices = torch.argsort(all_flattened)
    ranks = torch.zeros_like(all_flattened, dtype=torch.float)
    ranks[sorted_indices] = torch.arange(len(all_flattened), dtype=torch.float).to("cuda")
    uniform_flattened = ranks / (len(all_flattened) - 1)

    # 4. 拆分并 reshape 回去，构建新的归一化 dict
    normalized_dict = {}
    start = 0
    for key, value in dict1.items():
        numel = value.numel()
        normalized_values = uniform_flattened[start:start + numel].reshape(shapes[key])
        normalized_dict[key] = normalized_values
        start += numel

    return normalized_dict


    
def merge_dict(dict1, dict2, lambda_dict1):
    normalized_dict1 = quantile_normalize_dict_tensors(dict1)
    normalized_dict2 = quantile_normalize_dict_tensors(dict2)


    for name in dict1.keys():
        if not name in dict2.keys():
            raise ValueError("dict1 and dict2 must have the same keys!!!")
        dict1[name] = lambda_dict1 * normalized_dict1[name] + (1 - lambda_dict1) * normalized_dict2[name]
    
    return dict1

def get_import_adapt_epoch(model_t, model_s, optim, train_loader, args, loss_weight=None, get_tolo_mask=None):
    if args.mode == "except_bn_bias":
        gradient_importance = {name: torch.zeros_like(param) 
                         for name, param in model_s.named_parameters()
                         if param.requires_grad and len(param.shape) > 1}
                            # if not "bn" in name}
    
        magnitude_importance = {name: torch.zeros_like(param) 
                            for name, param in model_s.named_parameters()
                            if param.requires_grad and len(param.shape) > 1}
                                # if not "bn" in name}
    elif args.mode == "except_bn":
        gradient_importance = {name: torch.zeros_like(param) 
                            for name, param in model_s.named_parameters()
                            # if param.requires_grad and len(param.shape) > 1}
                                if not "bn" in name}
        
        magnitude_importance = {name: torch.zeros_like(param) 
                            for name, param in model_s.named_parameters()
                            # if param.requires_grad and len(param.shape) > 1}
                                if not "bn" in name}
    elif args.mode == "except_none":
        gradient_importance = {name: torch.zeros_like(param) 
                            for name, param in model_s.named_parameters() }
                            # if param.requires_grad and len(param.shape) > 1}
                                # if not "bn" in name}
        
        magnitude_importance = {name: torch.zeros_like(param) 
                            for name, param in model_s.named_parameters() }
                            # if param.requires_grad and len(param.shape) > 1}
                                # if not "bn" in name}
    
    
    for sample_w, sample_s in train_loader:
        imgs_w = sample_w['image']
        imgs_s = sample_s['image']
        img_name = sample_w['img_name']
        if torch.cuda.is_available():
            imgs_w = imgs_w.cuda()
            imgs_s = imgs_s.cuda()

        model_s.zero_grad()
        # model predict
        predictions_stu_s, _, features_stu_s = model_s(imgs_s)
        with torch.no_grad():
            predictions_tea_w, _, features_tea_w = model_t(imgs_w)

        predictions_stu_s_sigmoid = torch.sigmoid(predictions_stu_s)
        predictions_tea_w_sigmoid = torch.sigmoid(predictions_tea_w)

        # get hard pseudo label
        pseudo_labels = soft_label_to_hard(predictions_tea_w_sigmoid, args.pseudo_label_threshold)

        his_mask = torch.ones(pseudo_labels.size()).cuda()
        tolo_mask = get_tolo_mask(pseudo_labels, img_name).to("cuda")


        nnbceloss = torch.nn.BCELoss(reduction='none')
        loss_seg_pixel = nnbceloss(predictions_stu_s_sigmoid, pseudo_labels)
        # loss_seg_pixel = bce_loss(predictions_stu_s_sigmoid, pseudo_labels) + bce_loss(pseudo_labels, predictions_stu_s_sigmoid)

        mean_loss_weight_mask = torch.ones(pseudo_labels.size()).cuda()
        mean_loss_weight_mask[:, 0, ...][pseudo_labels[:, 0, ...] == 0] = loss_weight

        not_tolo_mask = torch.zeros_like(tolo_mask).cuda()
        not_tolo_mask[tolo_mask==1]=0
        not_tolo_mask[tolo_mask==0]=1

        loss_mask = mean_loss_weight_mask*not_tolo_mask*his_mask

        loss_seg = torch.sum(loss_seg_pixel * loss_mask) / torch.sum(loss_mask)


        # loss_ent = entropy_loss(predictions_stu_s_sigmoid).mean()
        loss = loss_seg

        requires_graph = args.import_choice.startswith("Hessian")
        loss.backward(create_graph=requires_graph)

        get_gradient_importance(model_s, gradient_importance, args)

        optim.step()
        optim.zero_grad()

        del loss
        gc.collect()

        # update teacher
        for param_s, param_t in zip(model_s.parameters(), model_t.parameters()):
            param_t.data = param_t.data.clone() * args.model_ema_rate + param_s.data.clone() * (1.0 - args.model_ema_rate)

    checkpoint = torch.load(args.model_file)
    model_stemp = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=args.out_stride, sync_bn=args.sync_bn,
                    freeze_bn=args.freeze_bn)
    model_stemp.to("cuda")
    model_stemp.load_state_dict(checkpoint['model_state_dict'])
    for (name, param_s), param_stemp in zip(model_s.named_parameters(), model_stemp.parameters()):
        if name in magnitude_importance:
            magnitude_importance[name] = torch.abs(param_stemp.data - param_s.data.clone()).clone().detach()
    
    del model_stemp
    gc.collect()

    for name, param in model_s.named_parameters():
        if name in gradient_importance:
            gradient_importance[name] = torch.abs(gradient_importance[name])


    all_dict = merge_dict(gradient_importance, magnitude_importance, args.import_ratio)

    keep_masks = get_mask(all_dict, args)


    return keep_masks



def adapt_epoch(model_t, model_s, optim, train_loader, args, feature_bank=None, pred_bank=None, pred_sum_bank=None, loss_weight=None, keep_mask = None, get_tolo_mask = None):
    for sample_w, sample_s in train_loader:
        imgs_w = sample_w['image']
        imgs_s = sample_s['image']
        img_name = sample_w['img_name']
        if torch.cuda.is_available():
            imgs_w = imgs_w.cuda()
            imgs_s = imgs_s.cuda()

        # model predict
        predictions_stu_s, _, features_stu_s = model_s(imgs_s)
        with torch.no_grad():
            predictions_tea_w, _, features_tea_w = model_t(imgs_w)

        predictions_stu_s_sigmoid = torch.sigmoid(predictions_stu_s)
        predictions_tea_w_sigmoid = torch.sigmoid(predictions_tea_w)

        # get hard pseudo label
        pseudo_labels = soft_label_to_hard(predictions_tea_w_sigmoid, args.pseudo_label_threshold)

        # his_mask = torch.ones(pseudo_labels.size()).cuda()
        # for idx in range(len(img_name)):
        #     t = entropy_loss(pred_sum_bank[img_name[idx]])
        #     his_mask[idx,...] = 1-t/(t.max()+1e-30)
        tolo_mask = get_tolo_mask(pseudo_labels, img_name).to("cuda")
        his_mask = torch.ones(pseudo_labels.size()).to("cuda")
        for idx in range(len(img_name)):
            t = -entropy_loss(pred_sum_bank[img_name[idx]])

            his_mask[idx,...] = map_weight(t, args.decrease_low_bound, args.decrease_method).to("cuda")


        nnbceloss = torch.nn.BCELoss(reduction='none')
        loss_seg_pixel = nnbceloss(predictions_stu_s_sigmoid, pseudo_labels)
        # loss_seg_pixel = bce_loss(predictions_stu_s_sigmoid, pseudo_labels) + bce_loss(pseudo_labels, predictions_stu_s_sigmoid)

        mean_loss_weight_mask = torch.ones(pseudo_labels.size()).cuda()
        mean_loss_weight_mask[:, 0, ...][pseudo_labels[:, 0, ...] == 0] = loss_weight

        not_tolo_mask = torch.zeros_like(tolo_mask).cuda()
        not_tolo_mask[tolo_mask==1]=0
        not_tolo_mask[tolo_mask==0]=1

        loss_mask = mean_loss_weight_mask*not_tolo_mask*his_mask
        loss_mask = loss_mask.detach()

        loss_seg = torch.sum(loss_seg_pixel * loss_mask) / torch.sum(loss_mask)


        # loss_ent = entropy_loss(predictions_stu_s_sigmoid).mean()
        # loss_ent = torch.sum(loss_ent * loss_mask) / torch.sum(loss_mask)

        loss = loss_seg

        loss.backward()

        if keep_mask is not None:
            with torch.no_grad():
                    for name, params in model_s.named_parameters():
                        if name in keep_mask.keys():
                            mask = nn.Parameter(keep_mask[name], requires_grad=False)
                            params.grad.mul_(mask)

        optim.step()
        optim.zero_grad()

        # update teacher
        for param_s, param_t in zip(model_s.parameters(), model_t.parameters()):
            param_t.data = param_t.data.clone() * args.model_ema_rate + param_s.data.clone() * (1.0 - args.model_ema_rate)


        # update feature/pred bank
        pred_sum_bank["iter"] += 1
        k = pred_sum_bank["iter"]
        for idx in range(len(img_name)):
            feature_bank[img_name[idx]] = features_tea_w[idx].detach().clone()
            pred_bank[img_name[idx]] = predictions_tea_w_sigmoid[idx].detach().clone()
            pred_sum_bank[img_name[idx]] = (k-1)/k*pred_sum_bank[img_name[idx]] + 1/k*pseudo_labels[idx].detach().clone()
            # pred_sum_bank[img_name[idx]] += pseudo_labels[idx].detach().clone()




def eval(model, data_loader):
    model.eval()

    val_dice = {'cup': np.array([]), 'disc': np.array([])}
    val_assd = {'cup': np.array([]), 'disc': np.array([])}

    with torch.no_grad():
        for batch_idx, sample in enumerate(data_loader):
            data = sample['image']
            target_map = sample['label']
            data = data.cuda()
            predictions, _, features = model(data)


            pseudo_label = predictions.clone()
            pseudo_label[pseudo_label > 0.75] = 1.0; pseudo_label[pseudo_label <= 0.75] = 0.0
            target_0_obj = F.interpolate(target_map[:,0:1,...], size=features.size()[2:], mode='nearest')
            target_1_obj = F.interpolate(target_map[:, 1:, ...], size=features.size()[2:], mode='nearest')


            dice_cup, dice_disc = dice_coeff_2label(predictions, target_map)
            val_dice['cup'] = np.append(val_dice['cup'], dice_cup)
            val_dice['disc'] = np.append(val_dice['disc'], dice_disc)

            assd = assd_compute(predictions, target_map)
            val_assd['cup'] = np.append(val_assd['cup'], assd[:, 0])
            val_assd['disc'] = np.append(val_assd['disc'], assd[:, 1])

        avg_dice = [0.0, 0.0, 0.0, 0.0]
        std_dice = [0.0, 0.0, 0.0, 0.0]
        avg_assd = [0.0, 0.0, 0.0, 0.0]
        std_assd = [0.0, 0.0, 0.0, 0.0]
        avg_dice[0] = np.mean(val_dice['cup'])
        avg_dice[1] = np.mean(val_dice['disc'])
        std_dice[0] = np.std(val_dice['cup'])
        std_dice[1] = np.std(val_dice['disc'])
        val_assd['cup'] = np.delete(val_assd['cup'], np.where(val_assd['cup'] == -1))
        val_assd['disc'] = np.delete(val_assd['disc'], np.where(val_assd['disc'] == -1))
        avg_assd[0] = np.mean(val_assd['cup'])
        avg_assd[1] = np.mean(val_assd['disc'])
        std_assd[0] = np.std(val_assd['cup'])
        std_assd[1] = np.std(val_assd['disc'])

    model.train()

    return avg_dice, std_dice, avg_assd, std_assd


def main():
    now = datetime.now()
    if not osp.exists(args.out):
        os.makedirs(args.out)
    # args.out_file = open(osp.join(args.out, now.strftime('%Y%m%d_%H%M%S.%f')+'.txt'), 'w')
    # lr_str = f"{args.lr:.0e}"  # 将 5e-4 保留科学记数法形式
    args.out_file = open(osp.join(args.out, f'keep_ratio' + str(args.keep_ratio) + '.txt'), 'w')
    args.out_file.write(' '.join(sys.argv) + '\n')
    args.out_file.write(print_args(args) + '\n')
    args.out_file.flush()


    # dataset
    composed_transforms_strong = transforms.Compose([
        trans.Resize(512),
        trans.add_salt_pepper_noise(),
        trans.adjust_light(),
        trans.eraser(),
        trans.Normalize_tf(),
        trans.ToTensor()
    ])
    composed_transforms_weak = composed_transforms_test = transforms.Compose([
        trans.Resize(512),
        trans.GaussianNoise_tf(),
        trans.Normalize_tf(),
        trans.ToTensor()
    ])
    composed_transforms_test = transforms.Compose([
        trans.Resize(512),
        trans.Normalize_tf(),
        trans.ToTensor()
    ])

    dataset_train = fundus_dataloader.FundusSegmentation_2transform(base_dir=args.data_dir, dataset=args.dataset,
                                                                    split='train/ROIs',
                                                                    transform_weak=composed_transforms_weak,
                                                                    transform_strong=composed_transforms_strong)
    dataset_train_weak = fundus_dataloader.FundusSegmentation(base_dir=args.data_dir, dataset=args.dataset,
                                                              split='train/ROIs',
                                                              transform=composed_transforms_test)
    dataset_test = fundus_dataloader.FundusSegmentation(base_dir=args.data_dir, dataset=args.dataset, split='test/ROIs',
                                         transform=composed_transforms_test)

    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    train_loader_weak = DataLoader(dataset_train_weak, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # model
    model_s = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=args.out_stride, sync_bn=args.sync_bn,
                           freeze_bn=args.freeze_bn)
    model_t = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=args.out_stride, sync_bn=args.sync_bn,
                           freeze_bn=args.freeze_bn)


    if torch.cuda.is_available():
        model_s = model_s.cuda()
        model_t = model_t.cuda()

    print(args)

    log_str = '==> Loading %s model file: %s' % (model_s.__class__.__name__, args.model_file)
    print(log_str)
    args.out_file.write(log_str + '\n')
    args.out_file.flush()
    checkpoint = torch.load(args.model_file)
    model_s.load_state_dict(checkpoint['model_state_dict'])
    model_t.load_state_dict(checkpoint['model_state_dict'])

    if (args.gpu).find(',') != -1:
        model_s = torch.nn.DataParallel(model_s, device_ids=[0, 1])
        model_t = torch.nn.DataParallel(model_t, device_ids=[0, 1])

    total_param_count = sum(p.numel() for p in model_s.parameters())
    param_log = f"model_s params: {total_param_count / 1e6:.3f}M"
    print(param_log)
    args.out_file.write(param_log + '\n')
    args.out_file.flush()

    optim = torch.optim.Adam(model_s.parameters(), lr=args.lr, betas=(0.9, 0.99))

    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=args.lr_decrease_epoch, gamma=args.lr_decrease_rate)
    # get_tolo_mask = TI_Mask(dim=2, connectivity=args.connectivity, inclusion=[[1,2]], exclusion=[], expanded_neibo = args.expanded_neibo)
    get_tolo_mask = TI_Mask(dim=2, connectivity=4, inclusion=[[1,2]], exclusion=[], expanded_neibo = 0)

    model_s.train()
    model_t.train()
    for param in model_t.parameters():
        param.requires_grad = False


    feature_bank, pred_bank, pred_sum_bank = init_feature_pred_bank(model_s, train_loader_weak)

    avg_dice, std_dice, avg_assd, std_assd = eval(model_t, test_loader)
    log_str = ("initial dice: cup: %.4f+-%.4f disc: %.4f+-%.4f avg: %.4f, assd: cup: %.4f+-%.4f disc: %.4f+-%.4f avg: %.4f" % (
            avg_dice[0], std_dice[0], avg_dice[1], std_dice[1], (avg_dice[0] + avg_dice[1]) / 2.0,
            avg_assd[0], std_assd[0], avg_assd[1], std_assd[1], (avg_assd[0] + avg_assd[1]) / 2.0))
    print(log_str)
    args.out_file.write(log_str + '\n')
    args.out_file.flush()
    best_dice = 0
    best_assd = 100
    for epoch in range(args.epoch):
        log_str = '\nepoch {}/{}:'.format(epoch+1, args.epoch)
        print(log_str)
        args.out_file.write(log_str + '\n')
        args.out_file.flush()

        not_cup_loss_sum = torch.FloatTensor([0]).cuda()
        cup_loss_sum = torch.FloatTensor([0]).cuda()
        not_cup_loss_num = 0
        cup_loss_num = 0
        lower_bound = args.pseudo_label_threshold * args.mean_loss_calc_bound_ratio
        upper_bound = 1 - ((1 - args.pseudo_label_threshold) * args.mean_loss_calc_bound_ratio)
        for pred_i in pred_bank.values():
            not_cup_loss_sum += torch.sum(
                -torch.log(1 - pred_i[0, ...][(pred_i[0, ...] < args.pseudo_label_threshold) * (pred_i[0, ...] > lower_bound)]))
            not_cup_loss_num += torch.sum((pred_i[0, ...] < args.pseudo_label_threshold) * (pred_i[0, ...] > lower_bound))
            cup_loss_sum += torch.sum(-torch.log(pred_i[0, ...][(pred_i[0, ...] > args.pseudo_label_threshold) * (pred_i[0, ...] < upper_bound)]))
            cup_loss_num += torch.sum((pred_i[0, ...] > args.pseudo_label_threshold) * (pred_i[0, ...] < upper_bound))
        loss_weight = (cup_loss_sum.item() / cup_loss_num) / (not_cup_loss_sum.item() / not_cup_loss_num)


        if epoch == 0:
            optim2 = torch.optim.Adam(model_s.parameters(), lr=optim.param_groups[0]['lr'], betas=(0.9, 0.99))

            keep_mask = get_import_adapt_epoch(model_t, model_s, optim2, train_loader, args, loss_weight=loss_weight, get_tolo_mask=get_tolo_mask)
            del optim2
            gc.collect()

            model_s.load_state_dict(checkpoint['model_state_dict'])
            print("===============Get Mask===============")

        adapt_epoch(model_t, model_s, optim, train_loader, args, feature_bank, pred_bank, pred_sum_bank, loss_weight=loss_weight, keep_mask=keep_mask, get_tolo_mask=get_tolo_mask)

        scheduler.step()

        avg_dice, std_dice, avg_assd, std_assd = eval(model_t, test_loader)
        log_str = ("teacher dice: cup: %.4f+-%.4f disc: %.4f+-%.4f avg: %.4f, assd: cup: %.4f+-%.4f disc: %.4f+-%.4f avg: %.4f" % (
            avg_dice[0], std_dice[0], avg_dice[1], std_dice[1], (avg_dice[0] + avg_dice[1]) / 2.0,
            avg_assd[0], std_assd[0], avg_assd[1], std_assd[1], (avg_assd[0] + avg_assd[1]) / 2.0))
        print(log_str)
        args.out_file.write(log_str + '\n')
        args.out_file.flush()

        avg_dice, std_dice, avg_assd, std_assd = eval(model_s, test_loader)
        log_str = ("student dice: cup: %.4f+-%.4f disc: %.4f+-%.4f avg: %.4f, assd: cup: %.4f+-%.4f disc: %.4f+-%.4f avg: %.4f" % (
                avg_dice[0], std_dice[0], avg_dice[1], std_dice[1], (avg_dice[0] + avg_dice[1]) / 2.0,
                avg_assd[0], std_assd[0], avg_assd[1], std_assd[1], (avg_assd[0] + avg_assd[1]) / 2.0))
        if (avg_dice[0] + avg_dice[1])/2>=best_dice and (avg_assd[0] + avg_assd[1]) / 2.0<=best_assd:
            log_str2 = "Best epoch"
            print(log_str2)
            args.out_file.write(log_str2 + '\n')
            args.out_file.flush()
            best_dice = (avg_dice[0] + avg_dice[1]) / 2
            best_assd = (avg_assd[0] + avg_assd[1]) / 2
        print(log_str)
        args.out_file.write(log_str + '\n')
        args.out_file.flush()

        torch.save({'model_state_dict': model_s.state_dict()}, osp.join(args.out, "checkpoint_" + str(epoch+1) + ".pth.tar"))

    del model_s
    del model_t
    del test_loader
    del train_loader
    del train_loader_weak
    del optim
    del scheduler
    torch.cuda.empty_cache()
    gc.collect()

    

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        print("程序发生异常！")
        print(error_msg)
        # 追加写入到 args.out_file（前提是 main() 已成功打开 args.out_file）
        try:
            args.out_file.write("\n[程序异常终止，错误信息如下：]\n")
            args.out_file.write(error_msg + '\n')
            args.out_file.flush()
        except:
            pass

