import numpy as np
import torch
import trimesh
from heapq import *
import numpy as np
from numba import njit
import gzip
import nibabel as nib
from scipy.ndimage import binary_dilation

from preprocess import compute_normal



def compute_distance_to_neighbor_centroid(v, neighbors_idx):
    """
    计算每个顶点到邻居重心的距离

    v: (N, 3) float tensor，顶点坐标
    neighbors_idx: (N, max_neighbors) long tensor，邻居索引矩阵，-1为填充

    返回：
      loss: 标量tensor，距离均值
      distances: (N,) tensor，每个顶点距离
    """
    mask = (neighbors_idx != -1).unsqueeze(-1).float()  # (N, max_neighbors, 1)
    padded_neighbor_coords = v[neighbors_idx.clamp(min=0)]  # (N, max_neighbors, 3)

    neighbor_counts = mask.sum(dim=1)  # (N, 1)
    neighbor_sum = (padded_neighbor_coords * mask).sum(dim=1)  # (N, 3)
    neighbor_centroid = neighbor_sum / neighbor_counts.clamp(min=1)

    distances = torch.norm(v - neighbor_centroid, dim=1)
    distances = distances * (neighbor_counts.squeeze(-1) > 0).float()

    loss = distances.mean()
    return loss, distances

def compute_mean_curvature(vertices, faces):
    """
    计算三角网格的平均曲率
    :param vertices: (V, 3) 顶点坐标
    :param faces: (F, 3) 三角面片索引
    :return: mean_curvature (V,) 每个顶点的平均曲率
    """
    V = vertices.shape[0]
    device = vertices.device

    # 初始化平均曲率
    mean_curvature = torch.zeros_like(vertices, device=device)

    # 计算每个顶点的局部面积
    vertex_areas = torch.zeros(V, device=device)

    # 遍历所有面片
    for face in faces:
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]

        # 计算边的向量
        e0 = v2 - v1
        e1 = v0 - v2
        e2 = v1 - v0

        # 计算三角形的面积
        area = 0.5 * torch.norm(torch.cross(e0, e1), dim=-1)

        # 将面积分配到三个顶点
        vertex_areas[face[0]] += area
        vertex_areas[face[1]] += area
        vertex_areas[face[2]] += area

        # 计算 cotangent 权重
        cot0 = 0.5 * torch.sum(e1 * e2) / (area + 1e-8)
        cot1 = 0.5 * torch.sum(e2 * e0) / (area + 1e-8)
        cot2 = 0.5 * torch.sum(e0 * e1) / (area + 1e-8)

        # 更新平均曲率
        mean_curvature[face[0]] += cot1 * (v1 - v0) + cot2 * (v2 - v0)
        mean_curvature[face[1]] += cot0 * (v0 - v1) + cot2 * (v2 - v1)
        mean_curvature[face[2]] += cot0 * (v0 - v2) + cot1 * (v1 - v2)

    # 归一化平均曲率
    mean_curvature = 0.25 * mean_curvature / (vertex_areas.unsqueeze(-1) + 1e-8)
    mean_curvature = torch.norm(mean_curvature, dim=-1)

    return mean_curvature

def mean_curvature_loss(vertices, faces, target_curvature):
    """
    计算平均曲率损失
    :param vertices: (V, 3) 顶点坐标
    :param faces: (F, 3) 三角面片索引
    :param target_curvature: (V,) 目标平均曲率
    :return: 平均曲率损失
    """
    # 计算当前网格的平均曲率
    current_curvature = compute_mean_curvature(vertices, faces)

    # 计算损失（L2损失）
    loss = torch.mean((current_curvature - target_curvature) ** 2)

    return loss, current_curvature

def face_normal(vert, face):
    """
    Compute the normal vector of each face.
    
    Inputs:
    - vert: input mesh vertices, (1,|V|,3) torch.Tensor
    - face: input mesh faces, (1,|F|,3) torch.LongTensor
    
    Returns:
    - f_normal: face normals, (1,|F|,3) torch.Tensor
    """
    
    v_f = vert[:, face[0]]
    # compute normals of faces
    f_normal = torch.cross(v_f[:,:,1]-v_f[:,:,0],
                           v_f[:,:,2]-v_f[:,:,0], dim=2) 
    f_normal = f_normal / (torch.norm(f_normal, dim=-1).unsqueeze(-1) + 1e-12)

    return f_normal

def vert_normal(vert, face):
    """
    Compute the normal vector of each vertex.
    
    This function is retrieved from pytorch3d.
    For original code please see: 
    _compute_vertex_normals function in
    https://pytorch3d.readthedocs.io/en/latest/
    _modules/pytorch3d/structures/meshes.html
    
    Inputs:
    - vert: input mesh vertices, (1,|V|,3) torch.Tensor
    - face: input mesh faces, (1,|F|,3) torch.LongTensor
    
    Returns:
    - v_normal: vertex normals, (1,|V|,3) torch.Tensor
    """
    
    v_normal = torch.zeros_like(vert,device=vert.device)   # normals of vertices
    v_f = vert[:, face[0]]   # vertices of each face

    # compute normals of faces
    f_normal_0 = torch.cross(v_f[:,:,1]-v_f[:,:,0], v_f[:,:,2]-v_f[:,:,0], dim=2) 
    f_normal_1 = torch.cross(v_f[:,:,2]-v_f[:,:,1], v_f[:,:,0]-v_f[:,:,1], dim=2) 
    f_normal_2 = torch.cross(v_f[:,:,0]-v_f[:,:,2], v_f[:,:,1]-v_f[:,:,2], dim=2) 

    # sum the faces normals
    v_normal = v_normal.index_add(1, face[0,:,0], f_normal_0)
    v_normal = v_normal.index_add(1, face[0,:,1], f_normal_1)
    v_normal = v_normal.index_add(1, face[0,:,2], f_normal_2)

    v_normal = v_normal / (torch.norm(v_normal, dim=-1).unsqueeze(-1) + 1e-12)
    return v_normal

def adjacent_faces(face):
    """
    Find the adjacent two faces for each edge
    
    Inputs:
    - face: mesh faces, (1,|F|,3) torch.LongTensor
    
    Returns:
    - adj_faces: indices of two adjacent two faces
    for each edge, (|E|, 2) torch.LongTensor
    
    """
    edge = torch.cat([face[0,:,[0,1]],
                      face[0,:,[1,2]],
                      face[0,:,[2,0]]], axis=0)  # (2|E|, 2)
    nf = face.shape[1]
    # map the edge to its belonging face
    fid = torch.arange(nf).to(face.device)
    adj_faces = torch.cat([fid]*3)  # (3|F|)

    edge = edge.cpu().numpy()
    # sort the edge such that v_i < v_j
    edge = np.sort(edge, axis=-1)
    # sort the edge to find the correspondence 
    # between e_ij and e_ji
    eid = np.lexsort((edge[:,1], edge[:,0]))  # (2|E|)

    # map edge to its adjacent two faces
    adj_faces = adj_faces[eid].reshape(-1,2)  # (|E|, 2)
    return adj_faces



# def compute_neighbors(faces, N):
#     """使用trimesh库计算邻接关系，返回固定大小的邻接矩阵"""
#     # 创建临时网格
#     mesh = trimesh.Trimesh(vertices=np.zeros((N, 3)), faces=faces)
    
#     # 获取顶点邻接关系
#     vertex_adjacency = mesh.vertex_adjacency_graph
    
#     # 计算最大邻接数
#     max_neighbors = 0
#     for i in range(N):
#         if i in vertex_adjacency:
#             # 确保我们能获取到邻接列表的长度
#             adj_list = list(vertex_adjacency[i])
#             max_neighbors = max(max_neighbors, len(adj_list))
#     print('Max neighbors:', max_neighbors, N)
#     # 创建固定大小的邻接矩阵
#     neighbors_idx = np.full((N, max_neighbors), -1, dtype=np.int64)
    
#     for i in range(N):
#         if i in vertex_adjacency:
#             adj_list = list(vertex_adjacency[i])
#             neighbors_idx[i, :len(adj_list)] = adj_list
    
#     return neighbors_idx

def compute_neighbors(faces, N):
    # 构建无向边
    edges = np.concatenate([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]],
    ], axis=0)

    # 确保无向：排序每条边端点
    edges = np.sort(edges, axis=1)

    # 去重
    edges = np.unique(edges, axis=0)

    # 用列表收集邻接
    adj_lists = [[] for _ in range(N)]
    for u, v in edges:
        adj_lists[u].append(v)
        adj_lists[v].append(u)

    # 统计最大度
    max_deg = max((len(l) for l in adj_lists), default=0)
    print('Max neighbors:', max_deg)

    # 固定大小矩阵
    neighbors_idx = np.full((N, max_deg), -1, dtype=np.int64)
    for i, lst in enumerate(adj_lists):
        if lst:
            neighbors_idx[i, :len(lst)] = np.array(sorted(lst), dtype=np.int64)
    return neighbors_idx


def compute_distance(surface1, surface2,res):
    # 将数据移动到 GPU（如果可用）
    device = torch.device('cpu')
    surface1 = torch.tensor(surface1).float()
    surface2 = torch.tensor(surface2).float()
    surface1 = surface1.to(device)
    surface2 = surface2.to(device)

    # 计算距离矩阵
    d1 = torch.norm(surface1[:, None] - surface2, dim=2)  # shape: (N, M)
    d2 = torch.norm(surface2[:, None] - surface1, dim=2)  # shape: (M, N)

    # 计算最小距离和平均距离
    dc = torch.mean(torch.min(d1, dim=1).values)
    assd = (torch.mean(torch.min(d1, dim=1).values) + torch.mean(torch.min(d2, dim=1).values)) / 2
    # hd = torch.max(torch.max(torch.min(d1, dim=1).values), torch.max(torch.min(d2, dim=1).values))
    # h90 = max(torch.quantile(d1, 0.9).item(), torch.quantile(d2, 0.9).item())
    min_distances1 = d1.min(dim=1).values.cpu().numpy()
    min_distances2 = d2.min(dim=1).values.cpu().numpy()
    h90 = max(np.percentile(min_distances1, 90), np.percentile(min_distances2, 90))


    return np.array(dc.item())*res, np.array(assd.item())*res, np.array(h90)*res



def compare_DC(fpWm,fpPial,fpOut):

    def array2samples_distance(array1, array2):
        num_point1, num_features1 = array1.shape
        num_point2, num_features2 = array2.shape
    
        expanded_array1 = array1.repeat(num_point2, 1) 
        expanded_array2 = torch.reshape(torch.unsqueeze(array2, 1).repeat(1, num_point1, 1), (-1, num_features2))
        distances = (expanded_array1 - expanded_array2) * (expanded_array1 - expanded_array2)
        distances = torch.sum(distances, dim=1)  # s1中的点和s2中的点两两之间的平方距离
        distances = torch.sqrt(distances)
        distances = torch.reshape(distances, (num_point2, num_point1))  
    
        distances = torch.min(distances, dim=0)[0]
        return distances
    device = torch.device('cuda:1')
    
    v_wm, f_wm = nib.freesurfer.io.read_geometry(fpWm)
    v_pial, f_pial = nib.freesurfer.io.read_geometry(fpPial)
    v_wm = torch.tensor(v_wm, dtype=torch.float32).to(device)
    v_pial = torch.tensor(v_pial, dtype=torch.float32).to(device)

    CD_dis_wm = array2samples_distance(v_wm, v_pial)
    CD_dis_pial = array2samples_distance(v_pial, v_wm)

    CD_dis = (CD_dis_wm + CD_dis_pial) / 2

    # save
    nib.freesurfer.io.write_morph_data(fpOut,CD_dis.cpu().numpy())


def compare_signedDC(fpWm,fpPial,fpPred,fpOut,res=1):

    def array2samples_distance(array1, array2):
        num_point1, num_features1 = array1.shape
        num_point2, num_features2 = array2.shape
    
        expanded_array1 = array1.repeat(num_point2, 1) 
        expanded_array2 = torch.reshape(torch.unsqueeze(array2, 1).repeat(1, num_point1, 1), (-1, num_features2))
        distances = (expanded_array1 - expanded_array2) * (expanded_array1 - expanded_array2)
        distances = torch.sum(distances, dim=1)  # s1中的点和s2中的点两两之间的平方距离
        distances = torch.sqrt(distances)
        distances = torch.reshape(distances, (num_point2, num_point1))  
    
        distances = torch.min(distances, dim=0)[0]
        return distances
    def find_nearest_point(array1,array2):
        num_point1, num_features1 = array1.shape
        num_point2, num_features2 = array2.shape
    
        expanded_array1 = array1.repeat(num_point2, 1) 
        expanded_array2 = torch.reshape(torch.unsqueeze(array2, 1).repeat(1, num_point1, 1), (-1, num_features2))
        distances = (expanded_array1 - expanded_array2) * (expanded_array1 - expanded_array2)
        distances = torch.sum(distances, dim=1)  # s1中的点和s2中的点两两之间的平方距离
        distances = torch.sqrt(distances)
        distances = torch.reshape(distances, (num_point2, num_point1))  
    
        min_distances = torch.min(distances, dim=0)[0]
        min_index = torch.argmin(distances, dim=0)
        min_array = array2[min_index]
        return min_index
    device = torch.device('cpu')
    
    v_wm, f_wm = nib.freesurfer.io.read_geometry(fpWm)
    v_pial, f_pial = nib.freesurfer.io.read_geometry(fpPial)
    v_pred, f_pred = nib.freesurfer.io.read_geometry(fpPred)
    v_wm = torch.tensor(v_wm, dtype=torch.float32).to(device)
    v_pial = torch.tensor(v_pial, dtype=torch.float32).to(device)
    v_pred = torch.tensor(v_pred, dtype=torch.float32).to(device)
    # 找到v_pial中，每个点到v_wm中最近的点
    index_nearest = find_nearest_point(v_pred,v_pial)
    v_pial_nearest = v_pial[index_nearest]
    v_wm_nearest = v_wm[index_nearest]
    vector1 = v_pial_nearest - v_wm_nearest
    vector2 = v_pred - v_pial_nearest

    sign = torch.sum(vector1 * vector2, dim=1)
    sign = sign / torch.abs(sign)

    CD_dis_pred = array2samples_distance(v_pred, v_pial)

    CD_dis = CD_dis_pred * sign * res

    # save
    nib.freesurfer.io.write_morph_data(fpOut,CD_dis.cpu().numpy())
    return CD_dis.cpu().numpy()

def smooth_loss(v_out,edges):
    """
    Compute the smoothness loss
    """
    v_norm = compute_normal(v_out,edges)
    neighbors = v_out[edges[:,0]] - v_out[edges[:,1]]

    v_out = v_out.squeeze(0)
    v_gt = v_gt.squeeze(0)
    edges = edges.squeeze(0)
    v_out = v_out[edges[:,0]] - v_out[edges[:,1]]
    v_gt = v_gt[edges[:,0]] - v_gt[edges[:,1]]
    loss = torch.mean(torch.norm(v_out-v_gt,dim=1))
    return loss



def laplacian_cot(verts, faces):
    """
    Laplacian cotangent weights based on pytorch3d.ops.cot_laplacian.
    For the original code please see:
    - https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/laplacian_matrices.html
    
    Note that in previous version (v0.4.0) this function is defined
    in pytorch3d.loss.mesh_laplacian_smoothing.
    """

    V, F = verts.shape[0], faces.shape[0]

    face_verts = verts[faces]
    v0, v1, v2 = face_verts[:, 0], face_verts[:, 1], face_verts[:, 2]

    A = (v1 - v2).norm(dim=1)
    B = (v0 - v2).norm(dim=1)
    C = (v0 - v1).norm(dim=1)

    s = 0.5 * (A + B + C)
    area = (s * (s - A) * (s - B) * (s - C)).clamp_(min=1e-12).sqrt()

    A2, B2, C2 = A * A, B * B, C * C
    cota = (B2 + C2 - A2) / area
    cotb = (A2 + C2 - B2) / area
    cotc = (A2 + B2 - C2) / area
    cot = torch.stack([cota, cotb, cotc], dim=1)
    cot /= 4.0

    ii = faces[:, [1, 2, 0]]
    jj = faces[:, [2, 0, 1]]
    idx = torch.stack([ii, jj], dim=0).view(2, F * 3)
    L = torch.sparse.FloatTensor(idx, cot.view(-1), (V, V))

    L += L.t()
    
    return L
def laplacian_smooth(verts, faces, method="uniform", lambd=1.):
    """
    Laplacian smoothing based on pytorch3d.loss.mesh_laplacian_smoothing.
    For the original code please see:
    - https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/loss/mesh_laplacian_smoothing.html
    """
    
    v = verts[0]
    f = faces[0]

    with torch.no_grad():
        if method == "uniform":
            V = v.shape[0]
            edge = torch.cat([f[:,[0,1]],
                              f[:,[1,2]],
                              f[:,[2,0]]], dim=0).T
            L = torch.sparse_coo_tensor(edge, torch.ones_like(edge[0]).float(), (V, V))
            norm_w = 1.0 / torch.sparse.sum(L, dim=1).to_dense().view(-1, 1)
            
        elif method == "cot":
            L = laplacian_cot(v, f)
            norm_w = torch.sparse.sum(L, dim=1).to_dense().view(-1, 1)
            idx = norm_w > 0
            norm_w[idx] = 1.0 / norm_w[idx]
            
    v_bar = L.mm(v) * norm_w   # new vertices    
    return ((1-lambd)*v + lambd*v_bar).unsqueeze(0)

class topology():
    """
    apply topology correction algorithm
    inpt: input volume
    threshold: used to create initial mask. We set threshold=16 for CortexODE.
    """
    def __init__(self):
        bit, lut = tca_init_fill('./critical186LUT.raw.gz', threshold=1.0)
        self.bit = bit
        self.lut = lut
    def apply(self, inpt, threshold=1.0):
        mask, init_pts = tca_mask_fill(inpt, threshold)
        output = tca_fill(inpt, mask, init_pts, self.bit, self.lut)
        return output  # , mask


@njit
def bit_map():
    """used for compute key"""
    twobit = np.array([2**k for k in range(26)], dtype=np.float64)
    bit = np.zeros(27, dtype=np.float64)
    bit[:13] = twobit[:13]
    bit[14:] = twobit[13:]
    bit = bit.copy().reshape(3,3,3)
    
    return bit


@njit
def check_topology(img, LUT, bit):
    """check the critical points"""
    res = False
    if img[1,1,1] == 1:  # inside the original object
        res = True
    else:  # check topology
        # load key from pattern: should keep dtypes as the same
        key = 0.
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    key += img[i,j,k] * bit[i,j,k]
        key = int(key)
        if LUT[key]:        
            res = True
        else:
            res = False
        return res


""" tca_fill
This algorithm propagates from background to object.
It fills all holes and is used to fix WM segemntation. 
"""

def tca_mask_fill(levelset, threshold=1.0):
    """intialize processing mask"""
    
    initmask = np.zeros_like(levelset)
    initmask[2:-2, 2:-2, 2:-2] = 1
    initmask *= (levelset <= threshold)
    mask = binary_dilation(initmask, structure=np.ones([3,3,3]))
    init_pts = np.stack(np.where((mask-initmask)==1)).astype(int).T
    
    return mask, init_pts


def tca_init_fill(path, threshold=1.0):
    """
    Initialization for topology correction.
    Step 1. load look up table
    Step 2. load bit map
    Step 3. compile the Numba by a toy example
    """
    # load look up tables
    with gzip.open(path, 'rb') as lut_file:
        LUT = lut_file.read()
        
    # load bit map
    bit = bit_map()
    
    # create a toy example to compile the Numba
    img = (threshold-0.1) * np.ones([10,10,10])
    img[4:6,4:6,4:6] = threshold + 0.1
    mask, init_pts = tca_mask_fill(img, threshold)
    img_fix = tca_fill(img, mask, init_pts, bit, LUT)
    
    return bit, LUT


@njit
def tca_fill(levelset, mask, init_pts, bit, LUT):
    
    """Configuration"""
    minDistance = 1e-5
    UNKNOWN = 10e+10
    nx,ny,nz = levelset.shape
    # connectivity
    C6 = [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]
    
    """Initialize indicators"""
    corrected = np.ones_like(levelset) * UNKNOWN  # gdm functions
    processed = np.zeros_like(levelset).astype(np.float64)
    inheap = np.zeros_like(levelset).astype(np.float64)
    mainval = 1e15
    maskval = -1e15
    maskval = np.max(mask*levelset)
    
    """add neighbors to the heap"""
    heap = []  # max heap
    for x0,y0,z0 in init_pts:
        processed[x0,y0,z0] = 1.
        corrected[x0,y0,z0] = levelset[x0,y0,z0]
        if corrected[x0,y0,z0] < mainval:
            mainval = corrected[x0,y0,z0]

        for dx, dy, dz in C6:
            xn = x0 + dx
            yn = y0 + dy
            zn = z0 + dz
            if mask[xn,yn,zn] and not processed[xn,yn,zn]:
                heap.append((-levelset[xn,yn,zn],(xn,yn,zn)))
                inheap[xn,yn,zn] = 1.
    heapify(heap)
    
    """Run Topology Correction"""
    while len(heap) > 0:

        # pop the heap
        val_, (x, y, z) = heappop(heap)
        val = - val_
        inheap[x, y, z] = 0.

        if processed[x, y, z]:
            continue
        cube = processed[x-1:x+2, y-1:y+2, z-1:z+2]
        non_critical = check_topology(cube, LUT, bit)
        
        if non_critical:
            # all correct: update and find new neighbors
            corrected[x,y,z] = val
            processed[x,y,z]= 1.  #  update the current level
            mainval = val

            # find new neighbors
            for dx, dy, dz in C6:
                xn = x + dx
                yn = y + dy
                zn = z + dz
                if mask[xn,yn,zn] and not processed[xn,yn,zn] and not inheap[xn,yn,zn]:
                    heappush(heap, (-min(levelset[xn,yn,zn], val-minDistance), (xn, yn, zn)))
                    inheap[xn,yn,zn] = True
                    
    corrected += (mainval-corrected) * (1-processed)
    corrected += (maskval-corrected) * (1-mask)
    
    return corrected



""" tca_cut (to be validated)
This algorithm propagates from object to background.
It cuts all handles and is used to fix GM segemntation. 

Note: this function is not fully validated because we only use tca_fill for CortexODE.
"""

def tca_mask_cut(levelset, threshold=1.0):
    """intialize processing mask"""
    initmask = np.zeros_like(levelset)
    initmask[2:-2, 2:-2, 2:-2] = 1
    initmask *= (levelset <= threshold)
    mask = binary_dilation(initmask, structure=np.ones([3,3,3]))
    init_pts = np.stack(np.where(levelset==np.min(levelset))).astype(int).T
    return mask, init_pts


def tca_init_cut(path, threshold=1.0):
    """
    Initialization for topology correction.
    Step 1. load look up table
    Step 2. load bit map
    Step 3. compile the Numba by a toy example
    """
    # load look up tables
    with gzip.open(path, 'rb') as lut_file:
        LUT = lut_file.read()
        
    # load bit map
    bit = bit_map()
    
    # create a toy example to compile the Numba
    img = (threshold+0.1) * np.ones([10,10,10])
    img[4:6,4:6,4:6] = threshold - 0.1
    img[5,5,5] = threshold - 0.2
    mask, init_pts = tca_mask_cut(img, threshold)
    img_fix = tca_cut(img, mask, init_pts, bit, LUT)
    
    return bit, LUT



@njit
def tca_cut(levelset, mask, init_pts, bit, LUT):
    
    """Configuration"""
    minDistance = 1e-5
    UNKNOWN = 10e+10
    nx,ny,nz = levelset.shape
    # connectivity
    C6 = [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]
    
    """Initialize indicators"""
    corrected = np.ones_like(levelset) * UNKNOWN  # gdm functions
    processed = np.zeros_like(levelset).astype(np.float64)
    inheap = np.zeros_like(levelset).astype(np.float64)
    mainval = -1e15
    maskval = -1e15
    maskval = np.max(mask*levelset)
    
    """add neighbors to the heap"""
    heap = []  # max heap
    for x0,y0,z0 in init_pts:
        processed[x0,y0,z0] = 1.
        corrected[x0,y0,z0] = levelset[x0,y0,z0]
        if corrected[x0,y0,z0] > mainval:
            mainval = corrected[x0,y0,z0]

        for dx, dy, dz in C6:
            xn = x0 + dx
            yn = y0 + dy
            zn = z0 + dz
            if mask[xn,yn,zn] and not processed[xn,yn,zn]:
                heap.append((levelset[xn,yn,zn],(xn,yn,zn)))
                inheap[xn,yn,zn] = 1.
    heapify(heap)
    

    """Run Topology Correction"""
    while len(heap) > 0:

        # pop the heap
        val_, (x, y, z) = heappop(heap)
        val = val_
        inheap[x, y, z] = 0.

        if processed[x, y, z]:
            continue
        cube = processed[x-1:x+2, y-1:y+2, z-1:z+2]
        non_critical = check_topology(cube, LUT, bit)
        
        if non_critical:
            # all correct: update and find new neighbors
            corrected[x,y,z] = val
            processed[x,y,z]= 1.  #  update the current level
            mainval = val

            # find new neighbors
            for dx, dy, dz in C6:
                xn = x + dx
                yn = y + dy
                zn = z + dz
                if mask[xn,yn,zn] and not processed[xn,yn,zn] and not inheap[xn,yn,zn]:
                    heappush(heap, (max(levelset[xn,yn,zn], val-minDistance), (xn, yn, zn)))
                    inheap[xn,yn,zn] = True
                    
    corrected += (mainval-corrected) * (1-processed)
    corrected += (maskval-corrected) * (1-mask)
    
    return corrected
    