import torch

def map_weight(x: torch.Tensor, c: float = 0, decrease_method: str = 'power') -> torch.Tensor:
    """
    将输入 x ∈ [a, b] 映射到 [c, 1]，用于损失加权 mask。

    参数:
    - x: torch.Tensor，输入值（可以是任意形状）
    - a, b: float，输入值范围
    - c: float，最小映射值，输出范围为 [c, 1]
    - decrease_method: str，映射方式，支持 ['linear', 'power', 'log', 'sigmoid', 'cosine']
    - kwargs:
        - gamma: float，用于 power 映射，默认 2.0
        - k: float，用于 sigmoid 映射，默认 10

    返回:
    - torch.Tensor：同形状输出
    """

    # 归一化到 [0, 1]
    a = x.min()
    b = x.max()
    if a==b:
        return torch.ones_like(x)
    x_norm = torch.clamp((x - a) / (b - a + 1e-8), min=0.0, max=1.0)

    if decrease_method == 'linear':
        w = x_norm

    elif decrease_method == 'power':
        gamma = 2
        w = x_norm.pow(gamma)

    elif decrease_method == 'log':
        x_norm = torch.clamp(x_norm, min=1e-6)
        w = torch.log(x_norm + 1) / torch.log(torch.tensor(2.0, dtype=x.dtype, device=x.device))

    elif decrease_method == 'sigmoid':
        k = 5
        w = 1.0 / (1.0 + torch.exp(-k * (x_norm - 0.5)))

    elif decrease_method == 'cosine':
        w = 0.5 * (1.0 - torch.cos(torch.pi * x_norm))

    else:
        raise ValueError(f"Unsupported mapping decrease_method: {decrease_method}")

    return c + (1.0 - c) * w
