import os
import numpy as np
import nibabel as nib
from pathlib import Path
from scipy import ndimage
from multiprocessing import Pool
from scipy.ndimage import (distance_transform_edt, binary_erosion, 
                           binary_dilation, generate_binary_structure)

structure = generate_binary_structure(3, 2)  # 3D球状结构元素


# 6-邻域
struct_6 = np.zeros((3, 3, 3), dtype=bool)
struct_6[1, 1, 1] = True
struct_6[0, 1, 1] = True  # -x
struct_6[2, 1, 1] = True  # +x
struct_6[1, 0, 1] = True  # -y
struct_6[1, 2, 1] = True  # +y
struct_6[1, 1, 0] = True  # -z
struct_6[1, 1, 2] = True  # +z

def compute_sdf(mask):
    """Compute signed distance field"""
    return -distance_transform_edt(mask) + distance_transform_edt(1 - mask)


def is_simple_point(point, binary_image):
        x, y, z = point
        add = 1
        # 边界检查
        if (x < add or x >= binary_image.shape[0]-add or 
            y < add or y >= binary_image.shape[1]-add or 
            z < add or z >= binary_image.shape[2]-add):
            return False
        
        # 获取3x3x3邻域
        neighborhood = binary_image[x-add:x+1+add, y-add:y+1+add, z-add:z+1+add].copy()
        center_original = neighborhood[add, add, add]
        
        # 计算前景拓扑数 T
        neighborhood[add, add, add] = 0
        _, T = ndimage.label(neighborhood, structure=struct_6)
        
        # 计算背景拓扑数 Tb
        neighborhood[add, add, add] = 1
        _, Tb = ndimage.label(1 - neighborhood, structure=struct_6)
        
        return T == 1 and Tb == 1


def sulc_detect(seg_data, add_data, wm_label, gm_label, pre_data_sdf=None):
    """Detect sulci regions for both hemispheres"""
    final_sulci = np.zeros_like(seg_data, dtype=bool)
    
    wm_mask = (seg_data == wm_label).astype(np.uint8)
    gm_mask = (seg_data == gm_label).astype(np.uint8)
    brain_mask = wm_mask | gm_mask
    
    new_region = add_data.astype(bool)
    extended_gm = wm_mask | gm_mask 
    
    new_points = np.where(new_region)
    

    # 获取所有新点的坐标和对应的SDF值
    points_with_sdf = []
    for i in range(len(new_points[0])):
        x, y, z = new_points[0][i], new_points[1][i], new_points[2][i]
        sdf_val = pre_data_sdf[x, y, z]
        points_with_sdf.append((x, y, z, sdf_val))
    
    # 按SDF值从小到大排序（从最近到最远）
    points_with_sdf.sort(key=lambda p: p[3], reverse=False)
    
    for x, y, z, sdf_val in points_with_sdf:
        point = (x, y, z)
        if is_simple_point(point, extended_gm):
            final_sulci[point] = False
            extended_gm[x, y, z] = True
        else:
            final_sulci[point] = True
            extended_gm[x, y, z] = False

    
    return final_sulci


def ace_process(raw_seg_data, distance_list):
    """ACE processing: remove GM that is far from WM"""
    results = []
    seg_data = raw_seg_data.copy()
    # Pre-compute SDFs for both hemispheres
    wm_left = (seg_data == 1).astype(np.float32)
    wm_right = (seg_data == 4).astype(np.float32)
    gm_left = (seg_data == 2)
    gm_right = (seg_data == 5)
    for dis in distance_list:
        print(dis)
        if dis == distance_list[0]:
            pre_data = np.zeros_like(seg_data, dtype=np.uint8)
            pre_data[seg_data == 1] = 1

            neighborhood = pre_data.copy()
            _, T = ndimage.label(neighborhood, structure=np.ones((3,3,3)))
            
            # 计算背景拓扑数 Tb
            _, Tb = ndimage.label(1 - neighborhood, structure=np.ones((3,3,3)))

            print(T, Tb)
            
        new_data = pre_data.copy()
        pre_data_sdf = compute_sdf((pre_data>0).astype(np.float32))
        dilated_pre_data = (pre_data_sdf <= 1) & (pre_data_sdf >= 0)
        new_data[gm_left & dilated_pre_data] = 2
        add_data = (new_data != 0) & (pre_data == 0)

        # 传递pre_data_sdf给sulc_detect函数
        sulc = sulc_detect(pre_data, add_data, wm_label=1, gm_label=2, pre_data_sdf=pre_data_sdf)
        if dis != distance_list[0]:
            new_data[sulc] = 0  # Remove sulci regions
        pre_data = new_data.copy()
    new_data_left = new_data.copy()

    for dis in distance_list:
        print(dis)
        if dis == distance_list[0]:
            pre_data = np.zeros_like(seg_data, dtype=np.uint8)
            pre_data[seg_data == 4] = 4

        new_data = pre_data.copy()
        pre_data_sdf = compute_sdf((pre_data>0).astype(np.float32))
        dilated_pre_data = binary_dilation((pre_data>0),structure,1)
        new_data[gm_right & dilated_pre_data] = 5
        add_data = (new_data != 0) & (pre_data == 0)
        sulc = sulc_detect(pre_data, add_data, wm_label=4, gm_label=5, pre_data_sdf=pre_data_sdf)
        if dis != distance_list[0]:
            new_data[sulc] = 0
        pre_data = new_data.copy()
    new_data_right = new_data.copy()
    result = new_data_left + new_data_right
    
    return result


def process_segmentation(seg_path, output_dir=None, ace_distances=[8]):
    """Main processing pipeline: WM editing first, then ACE"""
    seg_nii = nib.load(seg_path)
    seg_data = seg_nii.get_fdata().astype(np.int16)
    
    if output_dir is None:
        output_dir = os.path.dirname(seg_path)
    os.makedirs(output_dir, exist_ok=True)

    # ACE processing for gray matter
    if ace_distances:
        print(f"ACE processing with distances: {ace_distances}")
        result = ace_process(seg_data, ace_distances)
        
        # Save only the final ACE result
        final_output = os.path.join(output_dir, f'segSS_ace.nii.gz')
        nib.save(nib.Nifti1Image(result.astype(np.float32), seg_nii.affine), final_output)
        print(f"  Saved final result: {final_output}")
        
        return result
    
    return seg_data


if __name__ == "__main__":
    dp = '../output'
    subs = os.listdir(dp)
    subs.sort()
    num_processes = 10
    P = Pool(num_processes)
    arg_list = []
    for sub in subs:
        print(sub)
        sub_dir = os.path.join(dp,sub)
        sub_dir = Path(sub_dir)
        seg_path = sub_dir / 'seg/segSS.nii.gz'
        output_dir = sub_dir / 'seg'

        if not os.path.exists(seg_path):
            continue
        
        arg_list.append((str(seg_path), str(output_dir), [1,2,3,4,5,6,7,8,9,10,11,12]))
        
    P.starmap(process_segmentation, arg_list)
    P.close()
    P.join()


