import os
import numpy as np
import nibabel as nib
import pandas as pd
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import shutil
from torch.utils.data import DataLoader
from pytorch3d.loss import chamfer_distance
from torch.nn.functional import grid_sample
from pyhocon import ConfigFactory
from losses import surface_repulsion_loss, inflation_loss
from dataloader import load_data
from model import TANet
from utils import face_normal, adjacent_faces, compute_distance_to_neighbor_centroid, vert_normal
from preprocess import process_surface, process_surface_inverse



def train(config):
    # 命令行参数
    conf = ConfigFactory.parse_file(config.conf)
    device = torch.device('cuda:'+config.gpu_id)
    conf_name = os.path.basename(config.conf).split('.')[0]
    conf_sub = config.subject
    
    # 读取配置文件
    tag = conf.tag
    data_name = conf.data_name
    n_epochs = conf.network.n_epochs
    lr = conf.network.lr
    model_type = conf.network.model_type
    surf_hemi = conf.surf_hemi
    step_size = conf.network.step_size
    train_dir = conf.train_dir
    model_dir = conf.model_dir
    lbs_wm = conf.lbs_wm
    lbs_gm = conf.lbs_gm
    layers = conf.network.layers
    M = conf.network.M
    R = conf.network.R
    best_loss = 1e22

    if tag == 'None':
        tag = ''

    if train_dir is None:
        raise ValueError('dataset not exist')

    # 加载数据集
    subjects = sorted(os.listdir(train_dir))
    total_nums = len(subjects)
    train_subjects = subjects[:1]  # 仅使用第1个样本进行训练

    if conf.selected_sub:
        train_subjects = conf.subjects
        for i in range(len(train_subjects)):
            train_subjects[i] = str(train_subjects[i])
    
    if conf_sub:
        train_subjects = [conf_sub]


    print(conf.data)
    print(conf.train_dir)
    print(f'\nTrain subjects: {train_subjects}')


    trainset = load_data(conf, train_dir, train_subjects, surf_hemi)
    trainloader = DataLoader(trainset, batch_size=1, shuffle=True)



    # 根据数据集设置输入形状
    data = next(iter(trainloader))
    volume, raw_volume, v_in, v_gt, f_in, f_gt, neighbors, affine, dx, dy, dz, edges, seg, subid, v_mask = data
    inshape = np.array(volume.shape[2:])
    
    # 初始化loss记录
    loss_records = {
        'total_loss': [],
        'cd_loss': [],
        'cd_bi_loss': [],
        'surf_rep_loss': [],
        'inflate_loss': [],
        'spring_loss': [],
    }

    # 初始化模型和优化器
    if conf.network.cat:
        C_in = 3
    else:
        C_in = 1
    model = TANet(C_in=C_in, C_hid=layers, inshape=inshape, step_size=step_size, M=M, R=R, device=device, model_type=model_type)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 加载预训练模型
    if conf.pretrain:
        fpmodel = conf.fpmodel
        model.load_state_dict(torch.load(fpmodel))
        model.to(device)

    # 初始化损失记录
    train_losses = []

    # 训练循环
    model.train()
    for epoch in range(n_epochs):
        avg_loss = []
        epoch_losses = {k: [] for k in loss_records.keys()}

        for i, data in enumerate(trainloader):
            volume, raw_volume, v_in, v_gt, f_in, f_gt, neighbors, affine, dx, dy, dz, edges, seg, subid, v_mask = data
            
            # 将数据移动到设备
            volume = volume.to(device).float()
            raw_volume = raw_volume.to(device).float()
            v_in = v_in.to(device)
            v_gt = v_gt.to(device)
            f_in = f_in.to(device)
            f_gt = f_gt.to(device)
            edges = edges.to(device)
            seg = seg.to(device)
            v_mask = v_mask.to(device)
            neighbors = neighbors.to(device)
            dx = dx[0]
            dy = dy[0]
            dz = dz[0]

            # seg: (B, 1, D, H, W) or (B, D, H, W), labels in {0,1,2,4,5}
            seg_lbl = seg.clone()

            if seg_lbl.dim() == 5 and seg_lbl.size(1) == 1:
                seg_lbl = seg_lbl[:, 0]  # -> (B, D, H, W)

            # 使用布尔张量进行逻辑操作
            seg_wm = torch.zeros_like(seg_lbl, dtype=torch.bool)
            for lb in lbs_wm:
                seg_wm = seg_wm | (seg_lbl == lb)

            seg_gm = torch.zeros_like(seg_lbl, dtype=torch.bool)
            for lb in lbs_gm:
                seg_gm = seg_gm | (seg_lbl == lb)

            # 最后转换为目标数据类型
            seg_oh = torch.stack([seg_wm.to(volume.dtype), 
                      seg_gm.to(volume.dtype)], dim=1)  # (B,2,D,H,W)
            
            # concat with volume (assume volume is (B,C,D,H,W))
            volumecat = torch.cat([volume, seg_oh], dim=1)

            if conf.network.cat:
                volumein = volumecat
            else:
                volumein = volume

            optimizer.zero_grad()
            print(edges.shape)
            v_out = model(v_in, volumein)#, edges[0].permute(1,0))
            print(f'\n Epoch {epoch}, Subject {subid}')

            # 计算各项损失
            # FreeSurfer-style smoothness loss
            spring_loss = torch.tensor(0.0, device=device)
            if hasattr(conf.loss, 'spring') and conf.loss.spring != 0:
                spring_loss, distance = compute_distance_to_neighbor_centroid(v_out[0], neighbors[0])
                print('spring_loss:',spring_loss.item())
            

            cd_loss = torch.tensor(0.0, device=device)
            cd_bi_loss = torch.tensor(0.0, device=device)
            if hasattr(conf.loss, 'cd') and conf.loss.cd != 0 or hasattr(conf.loss, 'cd_bi') and conf.loss.cd_bi != 0:
                if hasattr(conf.loss, 'cd') and conf.loss.cd != 0:
                    cd_loss = chamfer_distance(v_gt, v_out, single_directional=True)[0]
                    print('cd_loss:',cd_loss.item())
                if hasattr(conf.loss, 'cd_bi') and conf.loss.cd_bi != 0:
                    cd_bi_loss = chamfer_distance(v_gt, v_out, single_directional=False)[0]
                    print('cd_bi_loss:',cd_bi_loss.item())

            # FreeSurfer风格的表面间排斥力损失
            surf_rep_loss = torch.tensor(0.0, device=device)
            if hasattr(conf.loss, 'surf_rep') and conf.loss.surf_rep != 0:
                l_repulse = getattr(conf.loss, 'surf_rep_l', 1.0)
                max_dist = getattr(conf.loss, 'surf_rep_dist', 4.0)
                power = getattr(conf.loss, 'surf_rep_power', 4.0)
                surf_rep_loss = surface_repulsion_loss(v_in, v_out, f_in,
                                                       l_repulse=l_repulse,
                                                       max_dist=max_dist,
                                                       power=power)
                print('surf_rep_loss:',surf_rep_loss.item())


            # seg mean (for monitoring)
            brain_shape = torch.tensor(volume.shape[2:], dtype=torch.double, device=device)
            v_norm_out = 2 * v_out / brain_shape - 1
            v_norm_out = v_norm_out.unsqueeze(0).unsqueeze(0)
            seg_mean = grid_sample(seg, v_norm_out, align_corners=True)
            seg_mean = seg_mean.view(-1, seg_mean.shape[-1])
            seg_mean = torch.mean(seg_mean)
            print('seg_mean:', seg_mean.item())


            inflate_loss = torch.tensor(0.0, device=device)
            if hasattr(conf.loss, 'inflate') and conf.loss.inflate != 0:
                inflate_loss = inflation_loss(v_out, v_in, f_in, vert_normal)
                print('inflate_loss:',inflate_loss.item())



            # 损失权重
            w_cd_bi = conf.loss.cd_bi if hasattr(conf.loss, 'cd_bi') else 0
            w_cd = conf.loss.cd if hasattr(conf.loss, 'cd') else 0
            w_surf_rep = conf.loss.surf_rep if hasattr(conf.loss, 'surf_rep') else 0
            w_inflate = conf.loss.inflate if hasattr(conf.loss, 'inflate') else 0
            w_spring = conf.loss.spring if hasattr(conf.loss, 'spring') else 0

            def is_nonzero(x, eps=0.0):
                return abs(float(x)) > eps

            # 构建文件名前缀（固定部分）
            base_prefix = f"{surf_hemi}_{tag}_{n_epochs}_lr_{lr}"


            # 定义所有权重（键、值、文件名前缀字段），顺序决定展示顺序
            weights = [
                ("w_cd", w_cd, "w_cd"),
                ("w_cd_bi", w_cd_bi, "w_cd_bi"),
                ("w_inflate", w_inflate, "w_inflate"),
                ("w_spring", w_spring, "w_spring"),
            ]

            # 仅拼接非零项
            parts = [base_prefix]
            for _, val, key_in_name in weights:
                if is_nonzero(val):
                    parts.append(f"{key_in_name}_{val}")

            # 生成最终文件名
            filename_stem = "_".join(parts)

            # 总损失 
            recon_loss = (w_cd * cd_loss + w_cd_bi * cd_bi_loss + w_surf_rep * surf_rep_loss + 
                          w_spring * spring_loss +  w_inflate * inflate_loss)
            
            loss = recon_loss
            avg_loss.append(loss.item())


            # 记录各项loss
            epoch_losses['total_loss'].append(loss.item())
            epoch_losses['cd_loss'].append(cd_loss.item())
            epoch_losses['cd_bi_loss'].append(cd_bi_loss.item())
            epoch_losses['surf_rep_loss'].append(surf_rep_loss.item())
            epoch_losses['inflate_loss'].append(inflate_loss.item())
            epoch_losses['spring_loss'].append(spring_loss.item())

            loss.backward()
            optimizer.step()


            # 保存中间结果
            print(subid)
            if type(subid) == tuple:
                subid = subid[0]
            dpOut = os.path.join(train_dir, subid, 'out', data_name + '_' + model_type + '_'+ conf_name+'_'+tag+'_'+filename_stem)
            os.makedirs(dpOut, exist_ok=True)
            
            if epoch % 10 == 9:
                fpOut = os.path.join(dpOut, f'{surf_hemi}_{epoch}.pial')
                v_out = v_out.cpu().detach().numpy()[0]
                f_in = f_in.cpu().detach().numpy()[0]
                affine = affine[0]
                # v_out, f = process_surface_inverse(v_out, f_in, data_name, affine, volume, data_name)
                v_out = process_surface_inverse(v_out,dx,dy,dz,volume.shape,data_name)
                f = f_in
                nib.freesurfer.io.write_geometry(fpOut, v_out, f)

            if epoch == 1:
                fpconf = config.conf
                fpconfOut = os.path.join(dpOut, os.path.basename(fpconf))
                shutil.copy2(fpconf,fpconfOut)
    
        # 计算并记录每个epoch的平均loss
        for k in loss_records.keys():
            loss_records[k].append(np.mean(epoch_losses[k]))

        train_loss_epoch = np.mean(avg_loss)
        train_losses.append(train_loss_epoch)
        print(f'Training Loss: {train_loss_epoch}')

    
        # 保存最佳模型
        model_path = os.path.join(model_dir, f"model_best_{tag}_{model_type}_{data_name}_{len(train_subjects)}subs_{surf_hemi}.pth")
        if train_loss_epoch < best_loss:
            best_loss = train_loss_epoch
            torch.save(model.state_dict(), model_path)
        

    # 路径与保存
    ckpt_dir = os.path.join(train_dir, subid, "ckpt_final")
    os.makedirs(ckpt_dir, exist_ok=True)
    model_path = os.path.join(ckpt_dir, f"{filename_stem}.pth")
    torch.save(model.state_dict(), model_path)

    test_dir = os.path.join(train_dir, subid, "out_final")
    os.makedirs(test_dir, exist_ok=True)
    fpOut = os.path.join(test_dir, f"{filename_stem}.pial")
    nib.freesurfer.io.write_geometry(fpOut, v_out, f)
    
    # 保存loss记录
    loss_df = pd.DataFrame(loss_records)
    loss_csv_path = os.path.join(model_dir, f"loss_records_{tag}_{model_type}_{data_name}_{len(train_subjects)}subs_{n_epochs}epochs.csv")
    loss_df.to_csv(loss_csv_path, index=False)
    
def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', default='0', type=str)
    parser.add_argument('--conf',default='../conf/T1.conf',type=str)
    parser.add_argument('--subject',default='',type=str)
    config = parser.parse_args()
    return config


if __name__ == '__main__':
    config = load_config()
    train(config)




