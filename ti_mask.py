import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label
from PIL import Image

"""
The proposed topological interaction (TI) module encodes topological interactions by computing the critical voxels map. The critical voxels map contains the locations which induce errors in the topological interactions. The TI loss is introduced based on the topological interaction module.
"""
class TI_Mask(torch.nn.Module):
    def __init__(self, dim, connectivity, inclusion, exclusion, expanded_neibo=0, min_thick=1):
        """
        :param dim: 2 if 2D; 3 if 3D
        :param connectivity: 4 or 8 for 2D; 6 or 26 for 3D
        :param inclusion: list of [A,B] classes where A is completely surrounded by B.
        :param exclusion: list of [A,C] classes where A and C exclude each other.
        :param min_thick: Minimum thickness/separation between the two classes. Only used if connectivity is 8 for 2D or 26 for 3D
        """
        super(TI_Mask, self).__init__()

        self.dim = dim
        self.connectivity = connectivity
        self.min_thick = min_thick
        self.interaction_list = []
        self.sum_dim_list = None
        self.conv_op = None
        self.apply_nonlin = lambda x: torch.nn.functional.softmax(x, 1)
        self.ce_loss_func = torch.nn.CrossEntropyLoss(reduction='none')

        if self.dim == 2 : 
            self.sum_dim_list = [1,2,3]
            self.conv_op = torch.nn.functional.conv2d
        elif self.dim == 3 :
            self.sum_dim_list = [1,2,3,4]
            self.conv_op = torch.nn.functional.conv3d

        self.set_kernel()

        for inc in inclusion:
            temp_pair = []
            temp_pair.append(True) # type inclusion
            temp_pair.append(inc[0])
            temp_pair.append(inc[1])
            self.interaction_list.append(temp_pair)

        for exc in exclusion:
            temp_pair = []
            temp_pair.append(False) # type exclusion
            temp_pair.append(exc[0])
            temp_pair.append(exc[1])
            self.interaction_list.append(temp_pair)

        self.expanded_neibo = expanded_neibo


    def set_kernel(self):
        """
        Sets the connectivity kernel based on user's sepcification of dim, connectivity, min_thick
        """
        k = 2 * self.min_thick + 1
        if self.dim == 2:
            if self.connectivity == 4:
                np_kernel = np.array([[0,1,0],[1,1,1],[0,1,0]])
            elif self.connectivity == 8:
                np_kernel = np.ones((k, k))

        elif self.dim == 3:
            if self.connectivity == 6:
                np_kernel = np.array([
                                        [[0,0,0],[0,1,0],[0,0,0]],
                                        [[0,1,0],[1,1,1],[0,1,0]],
                                        [[0,0,0],[0,1,0],[0,0,0]]
                                    ])
            elif self.connectivity == 26:
                np_kernel = np.ones((k, k, k))
        
        self.kernel = torch_kernel = torch.from_numpy(np.expand_dims(np.expand_dims(np_kernel,axis=0), axis=0))


    def topological_interaction_module(self, P):
        """
        Given a discrete segmentation map and the intended topological interactions, this module computes the critical voxels map.
        :param P: Discrete segmentation map
        :return: Critical voxels map
        """

        for ind, interaction in enumerate(self.interaction_list):
            interaction_type = interaction[0]
            label_A = interaction[1]
            label_C = interaction[2]

            # Get Masks
            mask_A = torch.where(P == label_A, 1.0, 0.0).double()
            if interaction_type:
                mask_C = torch.where(P == label_C, 1.0, 0.0).double()
                mask_C = torch.logical_or(mask_C, mask_A).double()
                mask_C = torch.logical_not(mask_C).double()
            else:
                mask_C = torch.where(P == label_C, 1.0, 0.0).double()
            
            # Get Neighbourhood Information
            neighbourhood_C = self.conv_op(mask_C, self.kernel.double(), padding='same')
            neighbourhood_C = torch.where(neighbourhood_C >= 1.0, 1.0, 0.0)
            neighbourhood_A = self.conv_op(mask_A, self.kernel.double(), padding='same')
            neighbourhood_A = torch.where(neighbourhood_A >= 1.0, 1.0, 0.0)

            # Get the pixels which induce errors
            violating_A = neighbourhood_C * mask_A
            violating_C = neighbourhood_A * mask_C
            violating = violating_A + violating_C
            violating = torch.where(violating >= 1.0, 1.0, 0.0)

            if ind == 0:
                critical_voxels_map = violating
            else:
                critical_voxels_map = torch.logical_or(critical_voxels_map, violating).double()

        return critical_voxels_map
    
    def expand_critical_voxels(self, critical_voxels_map, dim=2):
        """
        对 critical_voxels_map 进行 k 阶邻域扩展（dilation），返回扩展后的掩码。

        :param critical_voxels_map: shape (B, 1, H, W) 或 (B, 1, D, H, W)，值为 0 或 1
        :param k: 扩展的邻域阶数，k=1 表示 3x3 或 3x3x3，k=2 表示 5x5 或 5x5x5 ...
        :param dim: 2 或 3，表示 2D 还是 3D 图像
        :return: 扩展后的掩码 (same shape)
        """
        k = self.expanded_neibo
        kernel_size = 2 * k + 1

        if dim == 2:
            kernel = torch.ones((1, 1, kernel_size, kernel_size), device=critical_voxels_map.device)
            expanded = F.conv2d(critical_voxels_map.float(), kernel, padding=k)
        elif dim == 3:
            kernel = torch.ones((1, 1, kernel_size, kernel_size, kernel_size), device=critical_voxels_map.device)
            expanded = F.conv3d(critical_voxels_map.float(), kernel, padding=k)
        else:
            raise ValueError("Only dim=2 or dim=3 supported")

        # 将非零位置变为1，得到二值mask
        expanded_mask = torch.where(expanded > 0, torch.tensor(1.0, device=expanded.device), torch.tensor(0.0, device=expanded.device))
        return expanded_mask


    def forward(self, pseudo_labels, img_name):
        B, C, H, W = pseudo_labels.shape
        pseudo_label = torch.zeros(B,1,H,W)
        pseudo_label[pseudo_labels[:,1:2,...] == 1] = 2# Disc
        pseudo_label[pseudo_labels[:,0:1,...] == 1] = 1# Cup

        # Call the Topological Interaction Module
        critical_voxels_map = self.topological_interaction_module(pseudo_label)

        if self.expanded_neibo != 0:
            critical_voxels_map = self.expand_critical_voxels(critical_voxels_map)


        pseudo_label[pseudo_label != 0] = 1
        non_max_mask = get_non_max_connected_mask(pseudo_label)
        error_mask = torch.logical_or(critical_voxels_map, non_max_mask)

        # save_paths(pseudo_labels.detach().clone().cpu().numpy(), critical_voxels_map.detach().clone().cpu().numpy(), non_max_mask.detach().clone().cpu().numpy(), img_name)


        return error_mask
    

# def save_paths(pseudo_labels, critical_voxels_map, non_max_mask, img_name):
#     mask = np.zeros(pseudo_labels[:,0,...].shape) + 255
#     mask2 = np.zeros(pseudo_labels[:,0,...].shape) + 255
#     mask3 = np.zeros(pseudo_labels[:,0,...].shape) + 255

#     mask[pseudo_labels[:,1,...] == 1] = 128
#     mask[pseudo_labels[:,0,...] == 1] = 0
#     mask = mask.astype(np.uint8)

#     mask2[critical_voxels_map[:,0,...]!=0] = 0
#     mask2 = mask2.astype(np.uint8)

#     mask3[non_max_mask[:,0,...]!=0] = 0
#     mask3 = mask3.astype(np.uint8)

#     for i in range(mask.shape[0]):
#         im = Image.fromarray(mask[i,...])
#         im.save("/home/z/DataStorage3/yfz_data/LDTS/imgs_test/pred_" + img_name[i])
#         im2 = Image.fromarray(mask2[i,...])
#         im2.save("/home/z/DataStorage3/yfz_data/LDTS/imgs_test/critical_" + img_name[i])
#         im3 = Image.fromarray(mask3[i,...])
#         im3.save("/home/z/DataStorage3/yfz_data/LDTS/imgs_test/non_max_" + img_name[i])
#         print("================")
    


def save_paths(pseudo_labels, critical_voxels_map, non_max_mask, img_name): 
    B, _, H, W = pseudo_labels.shape
    mask = np.ones((B, H, W), dtype=np.uint8) * 255

    # 原始 mask：背景255，类别1为128，类别0为0
    mask[pseudo_labels[:,1,...] == 1] = 128
    mask[pseudo_labels[:,0,...] == 1] = 0

    for i in range(B):
        base_gray = mask[i]  # 单通道灰度图
        color_base = np.stack([base_gray]*3, axis=-1)  # 转换为 RGB

        # 创建颜色遮罩：关键像素红色 (255, 0, 0)，非极大值抑制像素绿色 (0, 255, 0)
        overlay_critical = (critical_voxels_map[i,0,...] != 0)
        overlay_nonmax = (non_max_mask[i,0,...] != 0)

        color_mask2 = color_base.copy()
        color_mask2[overlay_critical] = [255, 0, 0]  # 红色标记关键像素

        color_mask3 = color_base.copy()
        color_mask3[overlay_nonmax] = [0, 255, 0]  # 绿色标记非极大值抑制像素

        # 保存图片
        Image.fromarray(color_base).save("/home/z/DataStorage3/yfz_data/LDTS/imgs_test/" + img_name[i][:-4] +"_pred.png")
        Image.fromarray(color_mask2).save("/home/z/DataStorage3/yfz_data/LDTS/imgs_test/" + img_name[i][:-4] +"_"+ str(int(critical_voxels_map[i,0,...].sum())) + "_critical.png")
        Image.fromarray(color_mask3).save("/home/z/DataStorage3/yfz_data/LDTS/imgs_test/" + img_name[i][:-4] +"_"+ str(int(non_max_mask[i,0,...].sum())) + "_non_max.png")
        print("================")




def get_non_max_connected_mask(tensor):
    """
    输入: B x 1 x H x W 的二值torch张量 (只含0和1)
    输出: B x 1 x H x W 的mask张量, 非最大连通区域的1为1，其它为0
    """
    tensor_np = tensor.cpu().numpy()  # 转为 numpy
    B, _, H, W = tensor_np.shape
    output_mask = np.zeros_like(tensor_np)

    for b in range(B):
        binary_img = tensor_np[b, 0]  # shape: H x W
        labeled_array, num_features = label(binary_img)

        if num_features == 0:
            continue

        # 找到最大联通区域的标签
        max_region = 0
        max_size = 0
        for region_id in range(1, num_features + 1):
            region_size = np.sum(labeled_array == region_id)
            if region_size > max_size:
                max_size = region_size
                max_region = region_id

        # 所有非最大连通区域设为1
        non_max_mask = (labeled_array != 0) & (labeled_array != max_region)
        output_mask[b, 0] = non_max_mask.astype(np.uint8)

    return torch.from_numpy(output_mask).to(tensor.device)
