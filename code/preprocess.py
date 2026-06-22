import numpy as np
from scipy.sparse import coo_matrix
import torch
from scipy.ndimage import distance_transform_cdt as cdt
from skimage.measure import marching_cubes
from skimage.measure import label as compute_cc
from skimage.filters import gaussian
from util.tca import topology
import torch.nn as nn

topo_correct = topology()


def faces_to_edges(faces):
    # 提取出所有边
    edges = np.vstack((faces[:, [0, 1]],
                       faces[:, [1, 2]],
                       faces[:, [2, 0]]))

    # 对每个边排序，以确保 (i, j) 和 (j, i) 被视为同一条边
    edges = np.sort(edges, axis=1)

    # 去除重复的边
    edges = np.unique(edges, axis=0)
    
    return edges


def process_volume(x,data_name):
    volshape = x.shape
    if data_name == 'mp7T':
        y = x[None,204:394,60:394,30:514].copy()
    else:
        y = x[None,:,:,:].copy()
    return y



def process_surface_inverse(v,dx,dy,dz,shape,data_name):
    if data_name == 'mp7T':
        v = v + (204,60,30) - (132,60,30)
    data_shape = shape[-3:]
    print(data_shape)
    print(dx,dy,dz)
    v_tmp = v.copy()
    m = [
        [-dx, 0, 0, data_shape[0]*dx/2],
        [0, 0, dz, -data_shape[2]*dz/2],
        [0, -dy, 0, data_shape[1]*dy/2],
        [0, 0, 0, 1]
    ]
    v_tmp = np.hstack([v_tmp,np.ones((v_tmp.shape[0],1))])
    print(v_tmp.shape)
    v = v_tmp.dot(np.array(m).T)[:,:3]
    return v

def process_surface(v,dx,dy,dz,shape,data_name):
    data_shape = shape[-3:]
    v_tmp = v.copy()
    m = [
        [-dx, 0, 0, data_shape[0]*dx/2],
        [0, 0, dz, -data_shape[2]*dz/2],
        [0, -dy, 0, data_shape[1]*dy/2],
        [0, 0, 0, 1]
    ]
    m = np.linalg.inv(np.array(m))
    v_tmp = np.hstack([v_tmp,np.ones((v_tmp.shape[0],1))])
    v = v_tmp.dot(m.T)[:,:3]
    if data_name == 'mp7T':
        v = v - (204,60,30) + (132,60,30)
    
    return v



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

def compute_normal_torch(v, f):
    with torch.no_grad():
        n_v = torch.zeros_like(v)
        v_f = v[:,f[0]]

        n_f_0 = torch.cross(v_f[:,:,1]-v_f[:,:,0], v_f[:,:,2]-v_f[:,:,0], dim=2) 
        n_f_1 = torch.cross(v_f[:,:,2]-v_f[:,:,1], v_f[:,:,0]-v_f[:,:,1], dim=2) 
        n_f_2 = torch.cross(v_f[:,:,0]-v_f[:,:,2], v_f[:,:,1]-v_f[:,:,2], dim=2) 

        n_v = n_v.index_add(1, f[0,:,0], n_f_0)
        n_v = n_v.index_add(1, f[0,:,1], n_f_1)
        n_v = n_v.index_add(1, f[0,:,2], n_f_2)

        n_v = n_v / torch.norm(n_v, dim=-1).unsqueeze(-1)
    
    return n_v

def laplacian_smooth(verts, faces, lambd=1):
    v = verts
    f = faces
    
    V = v.shape[0]
    
    # 构造稀疏矩阵 L
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0).T
    row, col = edges
    data = np.ones_like(row, dtype=np.float32)
    
    # 稀疏矩阵表示邻接矩阵
    L = coo_matrix((data, (row, col)), shape=(V, V), dtype=np.float32)
    
    # 计算每个顶点的权重归一化
    norm_w = 1.0 / np.array(L.sum(axis=1)).reshape(-1, 1)
    
    # 使用稀疏矩阵乘法计算拉普拉斯平滑后的顶点位置
    v_bar = L.dot(v) * norm_w
    
    # 返回新的顶点位置
    return ((1 - lambd) * v + lambd * v_bar).reshape(-1, 3)

def compute_normal(v, f):
    # 初始化顶点法向量为零
    n_v = np.zeros_like(v)
    v_f = v[f]
    
    # 计算每个面的法向量
    n_f_0 = np.cross(v_f[:, 1] - v_f[:, 0], v_f[:, 2] - v_f[:, 0], axis=1)
    n_f_1 = np.cross(v_f[:, 2] - v_f[:, 1], v_f[:, 0] - v_f[:, 1], axis=1)
    n_f_2 = np.cross(v_f[:, 0] - v_f[:, 2], v_f[:, 1] - v_f[:, 2], axis=1)


    # 累加到每个顶点的法向量
    np.add.at(n_v, f[:, 0], n_f_0[:,:])
    np.add.at(n_v, f[:, 1], n_f_1[:,:])
    np.add.at(n_v, f[:, 2], n_f_2[:,:])

    # 归一化法向量
    norms = np.linalg.norm(n_v, axis=-1, keepdims=True)
    n_v = n_v / norms

    return n_v


def seg2surf(seg,
             device=torch.device('cuda:0'),
             data_name='hcp',
             sigma=0.5,
             alpha=16,
             level=0,#0,# 0.8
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
    # v_mc = v_mc[:,[2,1,0]].copy()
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

def compute_v_mask(v,seg, data_name):
    v_mask = np.zeros(v.shape[0])
    return v_mask




