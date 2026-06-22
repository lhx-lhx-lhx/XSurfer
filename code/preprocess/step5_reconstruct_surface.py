import numpy as np
import nibabel as nib
import os
import torch
from scipy.ndimage import distance_transform_cdt as cdt
from skimage.measure import marching_cubes
from skimage.measure import label as compute_cc
from skimage.filters import gaussian
from multiprocessing import Pool
from preprocess import seg2surf,laplacian_smooth_torch
from skimage.measure import marching_cubes
from util.tca import topology

topo_correct = topology()

def laplacian_smooth_torch(verts,faces,lambd=1):
    v = verts[0]
    f = faces[0]
    with torch.no_grad():
        V = v.shape[0]
        edge = torch.cat([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],0).T
        L = torch.sparse_coo_tensor(edge, torch.ones_like(edge[0]).float(), (V,V))
        norm_w = 1.0 / torch.sparse.sum(L, dim=1).to_dense().view(-1,1)
    v_bar = L.mm(v) * norm_w
    return ((1-lambd)*v + lambd*v_bar).unsqueeze(0)

# From CortexODE, https://github.com/m-qiang/CortexODE
def seg2surf(seg,
             device=torch.device('cuda:0'),
             sigma=0.5,
             alpha=16,
             level=0,
             n_smooth=2):
    
    # ------ connected components checking ------ 
    cc, nc = compute_cc(seg, connectivity=2, return_num=True)
    cc_id = 1 + np.argmax(np.array([np.count_nonzero(cc == i)\
                                    for i in range(1, nc+1)]))
    seg = (cc==cc_id).astype(np.float64)

    # ------ generate signed distance function ------ 
    sdf = -cdt(seg) + cdt(1-seg)
    sdf = sdf.astype(float)
    sdf = gaussian(sdf, sigma=sigma)

     # ------ topology correction ------
    sdf_topo= topo_correct.apply(sdf, threshold=alpha)

    # ------ marching cubes ------
    v_mc, f_mc, _, _ = marching_cubes(-sdf_topo, level=-level, method='lorensen')
    v_mc = v_mc.copy()
    f_mc = f_mc.copy()
    
    # ------ mesh smoothing ------
    v_mc = torch.Tensor(v_mc).unsqueeze(0).to(device)
    f_mc = torch.LongTensor(f_mc).unsqueeze(0).to(device)
    for j in range(n_smooth):    # smooth and inflate the mesh
        v_mc = laplacian_smooth_torch(v_mc, f_mc, lambd=1)
    v_mc = v_mc[0].cpu().numpy()
    f_mc = f_mc[0].cpu().numpy()
    
    return v_mc, f_mc


def smooth_surf(v_mc,f_mc):
    # ------ mesh smoothing ------
    v_mc = v_mc.copy()
    f_mc = f_mc.copy()
    n_smooth = 1
    device = torch.device('cuda:0')
    v_mc = torch.Tensor(v_mc).unsqueeze(0).to(device)
    f_mc = torch.LongTensor(f_mc).unsqueeze(0).to(device)
    for j in range(n_smooth):    # smooth and inflate the mesh
        v_mc = laplacian_smooth_torch(v_mc, f_mc, lambd=1)
    v_mc = v_mc[0].cpu().numpy()
    f_mc = f_mc[0].cpu().numpy()
    return v_mc, f_mc

def get_part_seg(seg_data,hemi,lbs):
    data = seg_data
    result = np.zeros_like(data)
    result[np.isin(data,lbs)] = 1
    seg = result
    return seg

def convert_to_freesurfer(v,dx,dy,dz,shape):
    data_shape = shape[-3:]
    v_tmp = v.copy()
    m = [
        [-dx, 0, 0, data_shape[0]*dx/2],
        [0, 0, dz, -data_shape[2]*dz/2],
        [0, -dy, 0, data_shape[1]*dy/2],
        [0, 0, 0, 1]
    ]
    v_tmp = np.hstack([v_tmp,np.ones((v_tmp.shape[0],1))])
    v = v_tmp.dot(np.array(m).T)[:,:3]
    return v


def geneate_surface(data_dir,hemi,lbwm,lbgm,segfile='seg.nii.gz',tag=''):

    level = 0
    # 设置路径
    seg_path = os.path.join(data_dir, segfile)

    if not os.path.exists(seg_path):
        print('not exists:',seg_path)
        return
    
    print(f"Loading segmentation from: {seg_path}")
    
    # 加载分割数据
    seg_nii = nib.load(seg_path)
    seg_data = seg_nii.get_fdata()
    seg_data = np.squeeze(seg_data)
    affine = seg_nii.affine
    
    print(f"Segmentation shape: {seg_data.shape}")
    print(f"Unique labels: {np.unique(seg_data).astype(int)}")
    print(f"Affine matrix:\n{affine}")
    
    # 检查标签分布
    for label in np.unique(seg_data):
        if label > 0:  # 跳过背景
            count = np.sum(seg_data == label)
            print(f"  Label {int(label)}: {count} voxels")
    

    
    # 1. 重建内皮层（白质表面，只使用label 1）
    print("\n1. Reconstructing WHITE MATTER surface (inner cortical surface)...")
    print("   Using label 1 (WM) only")
    

    seg_wm = get_part_seg(seg_data,hemi,lbwm)
    v_wm,f_wm = seg2surf(seg_wm,level=level)
    # v_wm, f_wm, _, _ = marching_cubes(seg_wm, level=level, method='lorensen')
    # v_wm, f_wm = smooth_surf(v_wm, f_wm)
    print(f"   WM surface: {len(v_wm)} vertices, {len(f_wm)} faces")
    
    # 2. 重建外皮层（软脑膜表面，合并label 1和2）
    print("\n2. Reconstructing PIAL surface (outer cortical surface)...")
    print("   Using labels 1 (WM) and 2 (GM) combined")
    
    seg_gm = get_part_seg(seg_data,hemi,lbgm)
    v_pial,f_pial = seg2surf(seg_gm,level=level)
    # v_pial, f_pial, _, _ = marching_cubes(seg_gm, level=level, method='lorensen')
    # v_pial, f_pial = smooth_surf(v_pial, f_pial)
    print(f"   Pial surface: {len(v_pial)} vertices, {len(f_pial)} faces")
    
    # 坐标系转换（转换到FreeSurfer坐标系）
    print("\n3. Converting to FreeSurfer coordinates...")
    dx,dy,dz = seg_nii.header.get_zooms()
    v_wm_fs = convert_to_freesurfer(v_wm, dx,dy,dz,seg_wm.shape)
    v_pial_fs = convert_to_freesurfer(v_pial, dx,dy,dz,seg_gm.shape)
    
    # 保存结果
    print("\n4. Saving surfaces...")
    
    # 保存白质表面
    wm_path = os.path.join(data_dir, f'surf/{hemi}{tag}.white')
    os.makedirs(os.path.dirname(wm_path), exist_ok=True)
    nib.freesurfer.io.write_geometry(wm_path, v_wm_fs, f_wm)
    print(f"   White matter surface saved to: {wm_path}")
    
    # 保存软脑膜表面
    pial_path = os.path.join(data_dir, f'surf/{hemi}{tag}.pial')
    os.makedirs(os.path.dirname(pial_path), exist_ok=True)
    nib.freesurfer.io.write_geometry(pial_path, v_pial_fs, f_pial)
    print(f"   Pial surface saved to: {pial_path}")
    
    
    return {'wm': (v_wm_fs, f_wm), 'pial': (v_pial_fs, f_pial)}



if __name__ == '__main__':
    dp = '../output'
    subs = os.listdir(dp)
    
    subs.sort()
    num_processes = 10
    P = Pool(num_processes)
    arg_list = []
    for sub in subs:
        print(sub)
        sub_dir = os.path.join(dp,sub)
        if os.path.exists(os.path.join(sub_dir,'surf/lh_segSS_ace.pial')):
            print('exists, skip:',sub)
            continue
        arg_list.append((sub_dir,'lh',[1],[1,2],'seg/segSS_ace.nii.gz','_segSS_ace'))
        arg_list.append((sub_dir,'rh',[4],[4,5],'seg/segSS_ace.nii.gz','_segSS_ace'))
    P.starmap(geneate_surface,arg_list)
    P.close()
    P.join()




