"""
基于内外皮层贴合的部分生成mask
识别内皮层(white)和外皮层(pial)表面相互接触的区域
"""

from multiprocessing import Pool
import multiprocessing as ml

import numpy as np
import nibabel as nib
from scipy.spatial import cKDTree
import os
import networkx as nx


def identify_contact_regions(v_white, v_pial, f_white, f_pial, 
                            distance_threshold=0.5, percentile_threshold=5):
    """
    识别内外表面的接触区域
    使用自适应阈值方法
    
    Args:
        v_white: 白质表面顶点
        v_pial: 软脑膜表面顶点  
        f_white: 白质表面面片
        f_pial: 软脑膜表面面片
        distance_threshold: 绝对距离阈值 (mm)
        percentile_threshold: 百分位数阈值 (用于自适应)
        
    Returns:
        接触区域mask字典
    """
    print(f"  识别接触区域...")
    
    # 构建KD树
    tree_white = cKDTree(v_white)
    tree_pial = cKDTree(v_pial)
    
    # 白质到软脑膜的距离
    dist_w2p, idx_w2p = tree_pial.query(v_white, k=1)
    
    # 软脑膜到白质的距离
    dist_p2w, idx_p2w = tree_white.query(v_pial, k=1)
    
    # 计算自适应阈值
    adaptive_thresh_w = np.percentile(dist_w2p, percentile_threshold)
    adaptive_thresh_p = np.percentile(dist_p2w, percentile_threshold)
    
    # 使用较小的阈值
    final_thresh_w = min(distance_threshold, adaptive_thresh_w)
    final_thresh_p = min(distance_threshold, adaptive_thresh_p)
    
    print(f"    白质表面: 使用阈值 {final_thresh_w:.3f}mm (第{percentile_threshold}百分位)")
    print(f"    软脑膜表面: 使用阈值 {final_thresh_p:.3f}mm (第{percentile_threshold}百分位)")
    
    # 识别接触点
    contact_white = dist_w2p < final_thresh_w
    contact_pial = dist_p2w < final_thresh_p
    
    # 相互映射验证（可选：要求双向接触）
    for i in np.where(contact_white)[0]:
        j = idx_w2p[i]  # 对应的pial点
        if idx_p2w[j] != i:  # 如果pial点最近的white点不是i
            if dist_w2p[i] > 0.1:  # 保留非常近的点
                contact_white[i] = False
    
    print(f"    白质接触点: {np.sum(contact_white)}/{len(v_white)} ({100*np.sum(contact_white)/len(v_white):.2f}%)")
    print(f"    软脑膜接触点: {np.sum(contact_pial)}/{len(v_pial)} ({100*np.sum(contact_pial)/len(v_pial):.2f}%)")
    
    return {'white': contact_white, 'pial': contact_pial}


def clean_contact_mask(mask, faces, min_size=50):
    """
    清理接触mask，去除小的孤立区域
    
    Args:
        mask: 接触区域mask
        faces: 表面面片
        min_size: 最小区域大小
        
    Returns:
        清理后的mask
    """
    # 构建表面图
    G = nx.Graph()
    n_vertices = len(mask)
    G.add_nodes_from(range(n_vertices))
    
    # 添加边
    for face in faces:
        G.add_edge(face[0], face[1])
        G.add_edge(face[1], face[2])
        G.add_edge(face[2], face[0])
    
    # 找接触区域的连通分量
    contact_vertices = np.where(mask)[0]
    if len(contact_vertices) == 0:
        return mask
    
    subgraph = G.subgraph(contact_vertices)
    components = list(nx.connected_components(subgraph))
    
    # 过滤小分量
    cleaned_mask = np.zeros_like(mask)
    kept_components = 0
    for comp in components:
        if len(comp) >= min_size:
            cleaned_mask[list(comp)] = True
            kept_components += 1
    
    print(f"    保留 {kept_components}/{len(components)} 个连通分量")
    
    return cleaned_mask


def smooth_mask(mask, faces, iterations=1):
    """
    在表面上平滑mask
    
    Args:
        mask: 二值mask
        faces: 表面面片
        iterations: 平滑迭代次数
        
    Returns:
        平滑后的mask
    """
    if iterations == 0:
        return mask
        
    # 构建邻接关系
    n_vertices = len(mask)
    neighbors = [set() for _ in range(n_vertices)]
    
    for face in faces:
        for i in range(3):
            neighbors[face[i]].update(face)
            neighbors[face[i]].discard(face[i])
    
    # 迭代平滑
    smoothed = mask.copy()
    for _ in range(iterations):
        new_mask = smoothed.copy()
        for i in range(n_vertices):
            if len(neighbors[i]) > 0:
                # 包括自己和邻居的投票
                votes = [smoothed[i]] + [smoothed[n] for n in neighbors[i]]
                new_mask[i] = np.mean(votes) > 0.5
        smoothed = new_mask
    
    return smoothed


def save_annotation(vertices, faces, mask, output_path, label_name="contact"):
    """
    保存FreeSurfer annotation文件
    
    Args:
        vertices: 顶点坐标
        faces: 面片索引
        mask: 二值mask
        output_path: 输出路径
        label_name: 标签名称
    """
    # 创建标签数组
    labels = mask.astype(np.int32)
    
    # 颜色表：0-灰色(非接触), 1-红色(接触)
    ctab = np.array([
        [100, 100, 100, 0, 0],      # 非接触区域
        [255, 0, 0, 0, 1],          # 接触区域
    ], dtype=np.int32)
    
    names = ['non_contact', label_name]
    
    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    nib.freesurfer.io.write_annot(output_path, labels, ctab, names)
    print(f"  保存到: {output_path}")


def process_surfaces(data_dir, hemi='lh', tag='_seg2', 
                     distance_threshold=0.5, percentile_threshold=5,
                     min_component_size=50, smooth_iterations=1):
    """
    处理一对内外表面，生成接触区域mask
    
    Args:
        data_dir: 数据目录
        hemi: 半球 ('lh' 或 'rh')
        tag: 文件标签
        distance_threshold: 距离阈值
        percentile_threshold: 百分位数阈值
        min_component_size: 最小分量大小
        smooth_iterations: 平滑迭代次数
    """
    print(f"\n处理 {hemi} 半球...")

    
    # 构建文件路径
    white_path = os.path.join(data_dir, f'surf/{hemi}{tag}.white')
    pial_path = os.path.join(data_dir, f'surf/{hemi}{tag}.pial')
    
    # 检查文件存在性
    if not os.path.exists(white_path) or not os.path.exists(pial_path):
        print(f"  缺少表面文件，跳过")
        return None
    
    # 加载表面
    print(f"  加载表面...")
    v_white, f_white = nib.freesurfer.io.read_geometry(white_path)
    v_pial, f_pial = nib.freesurfer.io.read_geometry(pial_path)
    print(f"    白质: {len(v_white)} 顶点, {len(f_white)} 面片")
    print(f"    软脑膜: {len(v_pial)} 顶点, {len(f_pial)} 面片")
    
    # 识别接触区域
    contact_masks = identify_contact_regions(
        v_white, v_pial, f_white, f_pial,
        distance_threshold, percentile_threshold
    )
    
    # 清理mask
    print(f"  清理接触mask...")
    contact_masks['white'] = clean_contact_mask(
        contact_masks['white'], f_white, min_component_size
    )
    contact_masks['pial'] = clean_contact_mask(
        contact_masks['pial'], f_pial, min_component_size
    )
    
    # 平滑mask
    if smooth_iterations > 0:
        print(f"  平滑mask ({smooth_iterations} 次迭代)...")
        contact_masks['white'] = smooth_mask(
            contact_masks['white'], f_white, smooth_iterations
        )
        contact_masks['pial'] = smooth_mask(
            contact_masks['pial'], f_pial, smooth_iterations
        )
    
    # 最终统计
    print(f"  最终接触区域:")
    n_white = np.sum(contact_masks['white'])
    n_pial = np.sum(contact_masks['pial'])
    print(f"    白质: {n_white} 顶点 ({100*n_white/len(v_white):.2f}%)")
    print(f"    软脑膜: {n_pial} 顶点 ({100*n_pial/len(v_pial):.2f}%)")
    
    # 保存结果
    output_dir = os.path.join(data_dir, 'mask')
    
    save_annotation(
        v_white, f_white, contact_masks['white'],
        os.path.join(output_dir, f'{hemi}{tag}.white_mask.annot'),
        'white_contact'
    )
    
    save_annotation(
        v_pial, f_pial, contact_masks['pial'],
        os.path.join(output_dir, f'{hemi}{tag}.pial_mask.annot'),
        'pial_contact'
    )
    
    return contact_masks


if __name__ == '__main__':
    # 测试数据路径
    dp = '../output'
    
    # 获取受试者列表
    subs = os.listdir(dp)

    subs.sort()
    # 准备并行处理参数
    num_processes = 20
    arg_list = []

    # 处理参数
    params = {
        'distance_threshold': 0.5,      # 绝对距离阈值
        'percentile_threshold': 5,      # 百分位数阈值
        'min_component_size': 50,       # 最小连通分量
        'smooth_iterations': 1           # 平滑迭代次数
    }
    
    for sub in subs:
        sub_dir = os.path.join(dp, sub)
 
        process_surfaces(sub_dir,'lh','_segSS_ace',**params)
        process_surfaces(sub_dir,'rh','_segSS_ace',**params)
    
    


