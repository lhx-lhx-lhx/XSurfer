import numpy as np
import nibabel as nib
import os
from typing import List, Dict
from scipy import ndimage
import multiprocessing as ml
from multiprocessing import Pool


def load_freesurfer_aseg(aseg_path: str) -> tuple:

    print(f"Loading FreeSurfer aseg from: {aseg_path}")
    
    # 加载mgz文件
    aseg_img = nib.load(aseg_path)
    aseg_data = aseg_img.get_fdata()
    affine = aseg_img.affine
    header = aseg_img.header
    
    print(f"  Shape: {aseg_data.shape}")
    print(f"  Data type: {aseg_data.dtype}")
    print(f"  Unique labels: {np.unique(aseg_data).astype(int)}")
    
    return aseg_data, affine, header


def fill_holes_3d(mask: np.ndarray, structure: np.ndarray = None) -> np.ndarray:
    """
    对3D二值掩码进行fill-hole操作
    
    Args:
        mask: 二值掩码（0和1）
        structure: 结构元素，默认为3x3x3的球体
        
    Returns:
        填充孔洞后的掩码
    """
    if structure is None:
        # 创建3x3x3的球体结构元素
        structure = np.ones((3, 3, 3), dtype=bool)
    
    # 使用二进制填充算法
    filled_mask = ndimage.binary_fill_holes(mask, structure=structure)
    
    return filled_mask


def fill_white_matter_holes(seg_data: np.ndarray) -> np.ndarray:
    """
    对白质标签（1和4）分别进行fill-hole操作
    
    Args:
        seg_data: 原始分割数据
        
    Returns:
        填充孔洞后的分割数据
    """
    print("\nFilling holes in white matter...")
    
    # 创建副本
    filled_seg = seg_data.copy()
    
    # 处理左白质（标签1）
    left_wm_mask = (seg_data == 1)
    if np.any(left_wm_mask):
        print("  Processing left white matter (label 1)...")
        original_voxels = np.sum(left_wm_mask)
        
        # 填充孔洞
        filled_left_wm = fill_holes_3d(left_wm_mask)
        filled_voxels = np.sum(filled_left_wm)
        
        # 更新分割数据
        filled_seg[filled_left_wm] = 1
        
        print(f"    Original left WM voxels: {original_voxels}")
        print(f"    After filling holes: {filled_voxels}")
        print(f"    Added voxels: {filled_voxels - original_voxels}")
    else:
        print("  No left white matter found.")
    
    # 处理右白质（标签4）
    right_wm_mask = (seg_data == 4)
    if np.any(right_wm_mask):
        print("  Processing right white matter (label 4)...")
        original_voxels = np.sum(right_wm_mask)
        
        # 填充孔洞
        filled_right_wm = fill_holes_3d(right_wm_mask)
        filled_voxels = np.sum(filled_right_wm)
        
        # 更新分割数据
        filled_seg[filled_right_wm] = 4
        
        print(f"    Original right WM voxels: {original_voxels}")
        print(f"    After filling holes: {filled_voxels}")
        print(f"    Added voxels: {filled_voxels - original_voxels}")
    else:
        print("  No right white matter found.")
    
    return filled_seg


def convert_labels(aseg_data: np.ndarray,
                  left_wm_labels: List[int],
                  left_pial_labels: List[int],
                  right_wm_labels: List[int],
                  right_pial_labels: List[int]) -> np.ndarray:
    """
    根据映射规则转换标签
    
    Args:
        aseg_data: 原始aseg数据
        left_wm_labels: 左半球映射到WM(label 1)的标签列表
        left_pial_labels: 左半球映射到pial的标签列表
        right_wm_labels: 右半球映射到WM(label 4)的标签列表
        right_pial_labels: 右半球映射到pial的标签列表
        
    Returns:
        转换后的分割数据
    """
    print("\nConverting labels...")
    
    # 初始化输出（全部为背景0）
    seg_data = np.zeros_like(aseg_data, dtype=np.float32)
    
    # 找出pial独有的标签（用于灰质）
    left_wm_set = set(left_wm_labels)
    left_pial_set = set(left_pial_labels)
    left_gm_only_labels = list(left_pial_set - left_wm_set)  # 左半球pial有但wm没有的标签
    
    right_wm_set = set(right_wm_labels)
    right_pial_set = set(right_pial_labels)
    right_gm_only_labels = list(right_pial_set - right_wm_set)  # 右半球pial有但wm没有的标签
    
    print(f"  Left WM labels: {left_wm_labels}")
    print(f"  Left Pial labels: {left_pial_labels}")
    print(f"  Left GM-only labels (pial - wm): {left_gm_only_labels}")
    print(f"  Right WM labels: {right_wm_labels}")
    print(f"  Right Pial labels: {right_pial_labels}")
    print(f"  Right GM-only labels (pial - wm): {right_gm_only_labels}")
    
    # 统计原始标签分布
    unique_labels, counts = np.unique(aseg_data, return_counts=True)
    label_stats = {}
    for label, count in zip(unique_labels, counts):
        if label > 0:  # 忽略背景
            label_stats[int(label)] = count
    
    # 映射标签
    # Label 1: 左白质（左WM标签）
    left_wm_voxels = 0
    for label in left_wm_labels:
        mask = (aseg_data == label)
        seg_data[mask] = 1
        left_wm_voxels += np.sum(mask)
        if label in label_stats:
            print(f"    Label {label:3d} -> Left WM (1): {label_stats[label]:8d} voxels")
    
    # Label 2: 左灰质（左pial独有标签）
    left_gm_voxels = 0
    for label in left_gm_only_labels:
        mask = (aseg_data == label)
        seg_data[mask] = 2
        left_gm_voxels += np.sum(mask)
        if label in label_stats:
            print(f"    Label {label:3d} -> Left GM (2): {label_stats[label]:8d} voxels")
    
    # Label 4: 右白质（右WM标签）
    right_wm_voxels = 0
    for label in right_wm_labels:
        mask = (aseg_data == label)
        seg_data[mask] = 4
        right_wm_voxels += np.sum(mask)
        if label in label_stats:
            print(f"    Label {label:3d} -> Right WM (4): {label_stats[label]:8d} voxels")
    
    # Label 5: 右灰质（右pial独有标签）
    right_gm_voxels = 0
    for label in right_gm_only_labels:
        mask = (aseg_data == label)
        seg_data[mask] = 5
        right_gm_voxels += np.sum(mask)
        if label in label_stats:
            print(f"    Label {label:3d} -> Right GM (5): {label_stats[label]:8d} voxels")
    
    # 统计转换结果
    print(f"\n  Conversion summary:")
    print(f"    Background (0): {np.sum(seg_data == 0):10d} voxels")
    print(f"    Left WM (1): {np.sum(seg_data == 1):10d} voxels")
    print(f"    Left GM (2): {np.sum(seg_data == 2):10d} voxels")
    print(f"    Right WM (4): {np.sum(seg_data == 4):10d} voxels")
    print(f"    Right GM (5): {np.sum(seg_data == 5):10d} voxels")
    
    return seg_data


def save_segmentation(seg_data: np.ndarray,
                     affine: np.ndarray,
                     output_path: str):
    """
    保存转换后的分割
    
    Args:
        seg_data: 分割数据
        affine: 仿射矩阵
        output_path: 输出路径
    """
    print(f"\nSaving segmentation to: {output_path}")
    
    # 创建NIfTI图像
    seg_img = nib.Nifti1Image(seg_data, affine)
    
    # 保存
    nib.save(seg_img, output_path)
    
    print(f"  Saved successfully!")
    
    # 验证
    print(f"\n  Verification:")
    loaded = nib.load(output_path)
    loaded_data = loaded.get_fdata()
    print(f"    Shape: {loaded_data.shape}")
    print(f"    Unique values: {np.unique(loaded_data).astype(int)}")
    print(f"    Value counts:")
    for val in np.unique(loaded_data):
        count = np.sum(loaded_data == val)
        percentage = 100 * count / loaded_data.size
        if val == 0:
            print(f"      {int(val)} (Background): {count:10d} ({percentage:.1f}%)")
        elif val == 1:
            print(f"      {int(val)} (Left WM): {count:10d} ({percentage:.1f}%)")
        elif val == 2:
            print(f"      {int(val)} (Left GM): {count:10d} ({percentage:.1f}%)")
        elif val == 4:
            print(f"      {int(val)} (Right WM): {count:10d} ({percentage:.1f}%)")
        elif val == 5:
            print(f"      {int(val)} (Right GM): {count:10d} ({percentage:.1f}%)")


def convert_aseg_to_seg(aseg_path: str,
                       output_path: str,
                       left_wm_labels: List[int] = None,
                       left_pial_labels: List[int] = None,
                       right_wm_labels: List[int] = None,
                       right_pial_labels: List[int] = None,
                       fill_holes: bool = True):
    """
    主函数：转换aseg到简化分割
    
    Args:
        aseg_path: 输入aseg文件路径
        output_path: 输出seg文件路径
        left_wm_labels: 左半球WM标签列表
        left_pial_labels: 左半球Pial标签列表
        right_wm_labels: 右半球WM标签列表
        right_pial_labels: 右半球Pial标签列表
        fill_holes: 是否对白质进行fill-hole操作
    """
    # 默认标签映射
    if left_wm_labels is None:
        left_wm_labels = [2, 4, 10, 11, 12, 13, 26, 28, 30, 31]
    
    if left_pial_labels is None:
        left_pial_labels = [2, 3, 4, 10, 11, 12, 13, 26, 28, 30, 31] 
    
    if right_wm_labels is None:
        right_wm_labels = [41, 43, 49, 50, 51, 52, 58, 60, 62, 63]
    
    if right_pial_labels is None:
        right_pial_labels = [41, 42, 43, 49, 50, 51, 52, 58, 60, 62, 63] 
    
    print("=" * 80)
    print("FreeSurfer ASEG to Simplified Segmentation Converter (with Right Hemisphere)")
    print("=" * 80)
    
    # 1. 加载aseg
    aseg_data, affine, header = load_freesurfer_aseg(aseg_path)
    
    # 2. 转换标签
    seg_data = convert_labels(aseg_data, left_wm_labels, left_pial_labels, 
                             right_wm_labels, right_pial_labels)
    
    # 3. 填充白质孔洞
    if fill_holes:
        seg_data = fill_white_matter_holes(seg_data)
    
    # 4. 保存结果
    save_segmentation(seg_data, affine, output_path)
    
    print("\n" + "=" * 80)
    print("Conversion completed successfully!")
    print("=" * 80)
    
    return seg_data




def conv_seg(data_dir,out_dir):
    # 设置路径
    aseg_path = os.path.join(data_dir, "seg/asegSS.nii.gz")
    output_path = os.path.join(out_dir, "seg/segSS.nii.gz")
    
    # 检查文件是否存在
    if not os.path.exists(aseg_path):
        print(f"Error: File not found: {aseg_path}")
        return
    
    os.makedirs(out_dir+'/seg', exist_ok=True)
    # 定义标签映射

    left_wm_labels = [2, 4, 10, 11, 12, 13, 26, 28, 30, 31]
    left_pial_labels = [2, 3, 4, 10, 11, 12, 13, 26, 28, 30, 31]
    right_wm_labels = [41, 43, 49, 50, 51, 52, 58, 60, 62, 63]
    right_pial_labels = [41, 42, 43, 49, 50, 51, 52, 58, 60, 62, 63]

    
    # 执行转换
    seg_data = convert_aseg_to_seg(
        aseg_path=aseg_path,
        output_path=output_path,
        left_wm_labels=left_wm_labels,
        left_pial_labels=left_pial_labels,
        right_wm_labels=right_wm_labels,
        right_pial_labels=right_pial_labels,
        fill_holes=False  
    )
    

if __name__ == '__main__':
    dp = '../output'
    subs = os.listdir(dp)
    subs.sort()
    num_processes = 10
    P = Pool(num_processes)
    arg_list = []
    for sub in subs:
        data_dir = os.path.join(dp,sub)
        out_dir = os.path.join(dp,sub)
        arg_list.append((data_dir,out_dir))
    P.starmap(conv_seg,arg_list)
    P.close()
    P.join()
        
        




