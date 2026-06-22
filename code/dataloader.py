import torch
import torch.nn as nn
from torch.utils.data import Dataset
import os
import torch.nn.functional as F
import nibabel as nib
from tqdm import tqdm
import numpy as np
from pathlib import Path
from utils import compute_neighbors
from scipy.ndimage import distance_transform_cdt as cdt
from model import *
from preprocess import *




class BrainData():
    def __init__(self, volume, v_in, v_gt, f_in, f_gt, affine=None,dx=None,dy=None,dz=None, seg=None,subid=None,v_mask=None):

        self.edges = faces_to_edges(f_in)
        self.edges = torch.LongTensor(self.edges)
        self.volume = torch.from_numpy(volume)
        self.raw_volume = self.volume.clone()
        self.volume = F.normalize(self.volume)
        self.seg = torch.from_numpy(seg).squeeze(-1)
        self.v_in = torch.Tensor(v_in)
        self.v_gt = torch.Tensor(v_gt)
        self.subid = subid
        self.dx = dx
        self.dy = dy
        self.dz = dz
        
        f_gt = np.array(f_gt).byteswap().view(f_gt.dtype.newbyteorder())
        f_in = np.array(f_in).byteswap().view(f_in.dtype.newbyteorder())
        # f_gt = np.array(f_gt).byteswap().newbyteorder()
        # f_gt = np.array(f_gt).byteswap().view(f_gt.dtype.newbyteorder())
        self.f_in = torch.LongTensor(f_in)
        self.f_gt = torch.LongTensor(f_gt)
        self.affine = affine

        self.v_mask = torch.from_numpy(v_mask)
        self.neighbors = compute_neighbors(self.f_in, self.v_in.shape[0])
        print('neighbors shape:', self.neighbors.shape)




class BrainDataset(Dataset):
    def __init__(self, data):
        super(BrainDataset, self).__init__()
        self.data = data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,i):
        brain = self.data[i]
        return brain.volume, brain.raw_volume, brain.v_in, brain.v_gt, brain.f_in, brain.f_gt, brain.neighbors, brain.affine, brain.dx,brain.dy,brain.dz, brain.edges, brain.seg, brain.subid, brain.v_mask



def load_data(conf, data_dir, subject_list, data_name):


    data_list = []

    for i in tqdm(range(len(subject_list))):
        subid = subject_list[i]
        fpbrain = os.path.join(data_dir,subid,conf.data.brain)
        brain = nib.load(fpbrain)
        brain_data = brain.get_fdata()
        affine = brain.affine
        header = brain.header
        dx,dy,dz = np.squeeze(header.get_zooms())

        fpseg = os.path.join(data_dir,subid,conf.data.seg)
        seg = nib.load(fpseg)
        seg_data = seg.get_fdata()
        


        seg_data = process_volume(seg_data,data_name)
        brain_data = process_volume(brain_data,data_name)


        fpwm = os.path.join(data_dir,subid,conf.data.wm)
        v_in, f_in = nib.freesurfer.io.read_geometry(fpwm)
        v_in = process_surface(v_in,dx,dy,dz,brain_data.shape,data_name)


        if conf.vmask:
            fpmask = os.path.join(data_dir,subid,conf.data.mask)
            v_mask,_,_ = nib.freesurfer.io.read_annot(fpmask)
            v_mask = v_mask.astype(np.float32)
            v_mask[v_mask==1] = 2
            v_mask[v_mask==0] = 1
            v_mask[v_mask==2] = 0
        else:
            v_mask = np.ones((v_in.shape[0]))

        # load gt surface
        fppial = os.path.join(data_dir,subid,conf.data.pial)
        v_gt, f_gt = nib.freesurfer.io.read_geometry(fppial)
        v_gt = process_surface(v_gt,dx,dy,dz,brain_data.shape,data_name)
        

        braindata = BrainData(volume=brain_data, v_in=v_in,v_gt=v_gt,f_in=f_in,f_gt=f_gt,affine=affine,dx=dx,dy=dy,dz=dz,seg=seg_data,subid=subid,v_mask=v_mask)
        data_list.append(braindata)
    dataset = BrainDataset(data_list)
    return dataset






