import torch
from collections import defaultdict


def match_prefix(name, prefix_item):
    """
    检查名称是否匹配前缀项（支持字符串或列表）
    
    Args:
        name: 层名称
        prefix_item: 前缀项，可以是字符串或字符串列表
    
    Returns:
        bool: 是否匹配
    """
    if isinstance(prefix_item, list):
        return any(match_prefix(name, p) for p in prefix_item)
    else:
        # 处理 'aspp' 的情况：匹配所有以 'aspp' 开头的名称
        # 包括 'aspp', 'aspp.', 'aspp.aspp1.', 'aspp.conv1' 等
        if prefix_item == 'aspp':
            return name == 'aspp' or name.startswith('aspp.')
        # 处理以点结尾的前缀（如 'aspp.'）：只匹配以该前缀开头的名称
        elif prefix_item.endswith('.'):
            return name.startswith(prefix_item)
        # 处理其他情况：精确匹配或前缀匹配
        else:
            return name == prefix_item or name.startswith(prefix_item + '.')


def find_matching_prefix(name, prefix_items):
    """
    找到匹配的前缀索引，优先匹配更具体（更长）的前缀
    
    Args:
        name: 层名称
        prefix_items: 前缀项列表
    
    Returns:
        int: 匹配的前缀索引，如果没有匹配则返回 None
    """
    # 按前缀长度降序排序，优先匹配更具体的前缀
    # 对于列表类型的前缀，使用第一个元素的长度
    def get_prefix_length(prefix_item):
        if isinstance(prefix_item, list):
            if len(prefix_item) == 0:
                return 0
            return len(prefix_item[0])
        return len(prefix_item)
    
    # 创建带索引的列表，并按长度排序
    indexed_prefixes = [(i, prefix_item) for i, prefix_item in enumerate(prefix_items)]
    indexed_prefixes.sort(key=lambda x: get_prefix_length(x[1]), reverse=True)
    
    # 按排序后的顺序查找匹配
    for i, prefix_item in indexed_prefixes:
        if match_prefix(name, prefix_item):
            return i
    
    return None


def get_display_name(prefix_item):
    """
    获取前缀项的显示名称（支持字符串或列表）
    
    Args:
        prefix_item: 前缀项，可以是字符串或字符串列表
    
    Returns:
        str: 显示名称
    """
    if isinstance(prefix_item, list):
        # 对于列表，生成友好的显示名称
        if len(prefix_item) == 0:
            return 'empty'
        elif len(prefix_item) == 1:
            name = prefix_item[0].rstrip('.')
            return 'aspp.other' if name == 'aspp' else name
        else:
            # 尝试提取数字范围，如 backbone.features.0-3
            first = prefix_item[0].rstrip('.')
            last = prefix_item[-1].rstrip('.')
            # 如果都是 backbone.features.X 格式，提取数字
            if first.startswith('backbone.features.') and last.startswith('backbone.features.'):
                try:
                    first_num = int(first.split('.')[-1])
                    last_num = int(last.split('.')[-1])
                    if first_num < last_num:
                        return f"backbone.features.{first_num}-{last_num}"
                except:
                    pass
            # 否则返回第一个和最后一个的组合
            return f"{first}~{last.split('.')[-1]}"
    else:
        # 字符串形式
        name = prefix_item.rstrip('.')
        return 'aspp.other' if name == 'aspp' else name


model_layers_list = [
    ['backbone.features.0.', 'backbone.features.1.', 'backbone.features.2.', 'backbone.features.3.', 'backbone.features.4.', 'backbone.features.5.', 'backbone.features.6.', 'backbone.features.7.'],  # 第一个元素：匹配 0-7
    ['backbone.features.8.', 'backbone.features.9.', 'backbone.features.10.'],  # 第二个元素：匹配 8-10
    ['backbone.features.11.', 'backbone.features.12.', 'backbone.features.13.', 'backbone.features.14.'],  # 第三个元素：匹配 11-14
    'backbone.features.15.', 'backbone.features.16.', 'backbone.features.17.',
    'aspp',
    # 'aspp.aspp1.', 'aspp.aspp2.', 'aspp.aspp3.', 'aspp.aspp4.', 'aspp.',  # aspp. 放在最后，用于匹配其他 aspp 子模块（global_avg_pool, conv1, bn1 等）
    'decoder']


def get_mask(all_dict, args):
    if args.layer_wise_choice:
        return getmask_layerwise(all_dict, args)
    else:
        return getmask_all_layers(all_dict, args)
    


def getmask_all_layers(all_dict, args):
    all_scores = torch.cat([torch.flatten(score) for score in all_dict.values()])

    num_params_to_keep = int(len(all_scores) * args.keep_ratio)
    threshold, _ = torch.topk(all_scores, num_params_to_keep, sorted=True)
    acceptable_score = threshold[-1]

    keep_masks = {}
    for name, score in all_dict.items():
        keep_masks[name] = (score >= acceptable_score).float()
    
    # 下面的统计与日志输出暂时关闭以节约运行时间，后续如需再启用，
    # 只需把整个 if False 块改成 True 或移除条件。
    if True:
        # 按照 model_layers_list 中的前缀分组统计
        layer_prefixes = model_layers_list
        total_kept = 0.0
        total_params = 0.0
        
        # 第一遍：计算每层的统计信息
        # 初始化每个前缀组的统计（使用索引作为key，因为列表不能作为dict key）
        prefix_items = list(layer_prefixes)
        layer_stats = {}
        for i, prefix_item in enumerate(prefix_items):
            layer_stats[i] = {
                'kept': 0.0,
                'total': 0.0,
                'matched_layers': [],
                'prefix_item': prefix_item
            }
        
        # 遍历所有层，每个层只被第一个匹配的前缀统计（优先匹配更具体的前缀）
        for name, mask in keep_masks.items():
            matched_idx = find_matching_prefix(name, prefix_items)
            if matched_idx is not None:
                matched_layers = layer_stats[matched_idx]['matched_layers']
                matched_layers.append(name)
                kept_count = torch.sum(mask).item()
                total_count = mask.numel()
                
                layer_stats[matched_idx]['kept'] += kept_count
                layer_stats[matched_idx]['total'] += total_count
                total_kept += kept_count
                total_params += total_count
        
        # 第二遍：输出每层的详细统计（包括占总体选中的占比）
        for i, prefix_item in enumerate(prefix_items):
            stats = layer_stats[i]
            prefix_kept = stats['kept']
            prefix_total = stats['total']
            matched_layers = stats['matched_layers']
            
            # 只输出有匹配层的前缀
            if prefix_total > 0:
                # 计算该层保留的百分比（相对于该层的总参数）
                prefix_kept_ratio = (prefix_kept / prefix_total * 100) if prefix_total > 0 else 0.0
                # 计算该层选中数量占总体选中数量的占比
                kept_ratio_of_total = (prefix_kept / total_kept * 100) if total_kept > 0 else 0.0
                
                # 获取显示名称
                display_name = get_display_name(prefix_item)
                
                log_str = "Prefix '{}' ({} layers): kept {:.2f}% ({:.0f}/{:.0f}), 选中数量: {:.0f}, 占总体选中: {:.2f}%".format(
                    display_name, len(matched_layers), prefix_kept_ratio, 
                    prefix_kept, prefix_total,
                    prefix_kept, kept_ratio_of_total
                )
                print(log_str)
                if args.out_file is not None:
                    args.out_file.write(log_str + '\n')
                    args.out_file.flush()
        
        # 输出整体统计
        overall_kept_ratio = (total_kept / total_params * 100) if total_params > 0 else 0.0
        log_str = "Overall: kept {:.2f}% ({} / {})".format(
            overall_kept_ratio, int(total_kept), int(total_params)
        )
        print(log_str)
        if args.out_file is not None:
            args.out_file.write(log_str + '\n')
            args.out_file.flush()

    return keep_masks


def getmask_layerwise(all_dict, args):

    def get_layer_index(name):
        for i, prefix_group in enumerate(args.layer_prefix_groups):
            # prefix_group 是一个列表，可能包含字符串或列表
            for prefix_item in prefix_group:
                if match_prefix(name, prefix_item):
                    return i
        return None
    
    # 1. 聚合每层得分
    layer_scores = defaultdict(list)
    name_to_layer = {}
    for name, score in all_dict.items():
        layer_idx = get_layer_index(name)
        if layer_idx is None:
            raise ValueError(f"[ERROR] '{name}' does not match any known prefix in layer_prefix_groups")
        name_to_layer[name] = layer_idx
        layer_scores[layer_idx].append(score.flatten())

    # 2. 逐层排序剪枝
    keep_masks = {}
    for layer_idx, scores in layer_scores.items():
        layer_keep_ratio = args.layer_keep_ratio[layer_idx]
        all_scores = torch.cat(scores)
        num_to_keep = int(all_scores.numel() * layer_keep_ratio)
        if num_to_keep == 0:
            acceptable_score = torch.tensor(float('inf'))
            raise ValueError("acceptable_score is zero")
        else:
            threshold, _ = torch.topk(all_scores, num_to_keep, sorted=True)
            acceptable_score = threshold[-1]

        # 3. 每个 name 构建掩码
        for name, score in all_dict.items():
            if name_to_layer[name] != layer_idx:
                continue
            keep_masks[name] = (score >= acceptable_score).float()

            kept_ratio = torch.sum(keep_masks[name]) / keep_masks[name].numel() * 100
            log_str = f"Layer {name} (Group {layer_idx}): kept {kept_ratio:.2f}%"
            print(log_str)

    return keep_masks



def get_each_mask(gradient_importance, magnitude_importance, args):
    args.keep_ratio = args.keep_ratio/2
    args.layer_keep_ratio = [x / 2 for x in args.layer_keep_ratio]
    if args.layer_wise_choice:
        mask1 =  getmask_layerwise(gradient_importance, args)
        mask2 =  getmask_layerwise(magnitude_importance, args)
    else:
        mask1 =  getmask_all_layers(gradient_importance, args)
        mask2 =  getmask_all_layers(magnitude_importance, args)


    for name in mask1.keys():
        if not name in mask2.keys():
            raise ValueError("dict1 and dict2 must have the same keys!!!")
        mask1[name] = mask1[name] + mask2[name]
        mask1[name] = torch.where(mask1[name] >= 1.0, 1.0, 0.0)

    return mask1