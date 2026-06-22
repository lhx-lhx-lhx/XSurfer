import torch
from pytorch3d.ops import knn_points
from utils import vert_normal


def surface_repulsion_loss(v_in, v_out, f_in,
                            v_mask=None, l_repulse=5.0, max_dist=1.0, power=4.0):
    
    # 1. 计算内层表面顶点法向量
    norm_in = -vert_normal(v_in, f_in)  # (B, N, 3)

    # 2. KNN查找：对每个外层顶点，找最近的内层顶点
    #    对应FreeSurfer用hash table (MHT) 在局部邻域内查找
    knn = knn_points(v_out, v_in, K=1)
    nearest_idx = knn.idx.squeeze(-1)  # (B, N)
    expand = nearest_idx.unsqueeze(-1).expand(-1, -1, 3)

    # 3. 获取最近内层顶点的位置和法向
    v_in_nearest   = v_in.gather(1, expand)    # (B, N, 3)
    norm_in_nearest = norm_in.gather(1, expand)  # (B, N, 3)

    # 4. 位移向量: 外层顶点 - 内层顶点原始位置
    #    FreeSurfer: dx = v->x - vn->origx
    vec = v_out - v_in_nearest  # (B, N, 3)

    # 5. 有符号投影（点积）
    #    FreeSurfer: dot = dx*norm[0] + dy*norm[1] + dz*norm[2]
    dot = (vec * norm_in_nearest).sum(dim=-1)  # (B, N)

    # 6. 活跃区域：dot >= max_dist 的顶点不受排斥
    #    FreeSurfer: if (dot > 1) continue;
    active = (dot < max_dist).float()  # (B, N)

    # 7. 防止数值溢出（对应FreeSurfer的MAX_NEG_RATIO限制）
    dot_clamped = torch.clamp(dot, min=-10.0, max=max_dist)

    # 8. FreeSurfer核心公式: E = l_repulse * (1 - dot)^power
    #    FreeSurfer force: scale = l_repulse * pow(1.0 - dot, 4.0)
    energy = l_repulse * ((max_dist - dot_clamped)/max_dist).pow(power) * active  # (B, N)

    # 9. 顶点mask：排除中线/脑室区域（对应FreeSurfer的MRISripMidline + ripflag）
    #    这些区域pial和white曲面天然贴合，不应施加排斥
    if v_mask is not None:
        print(energy.shape,v_mask.shape)
        energy = energy * v_mask
        num_valid = v_mask.sum(dim=1).clamp_min(1.0)
        loss = (energy.sum(dim=1) / num_valid).mean()
    else:
        loss = energy.mean()

    return loss



def inflation_loss(v_out, v_in, f_in, vert_normal_fn):
    """
    计算膨胀损失（形变应该沿着法向）

    Args:
        v_out: (B, N, 3) 输出顶点
        v_in: (B, N, 3) 输入顶点
        f_in: (B, F, 3) 面片
        vert_normal_fn: 计算顶点法向的函数

    Returns:
        inflate_loss: 标量损失
    """
    normal_in = vert_normal_fn(v_in, f_in)
    disp = v_out - v_in
    disp = disp / (torch.norm(disp, dim=-1).unsqueeze(-1) + 1e-12)
    inflate_loss = (1 - (torch.abs(normal_in * disp)).sum(-1)).mean()
    return inflate_loss


