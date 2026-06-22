import numpy as np
import nibabel as nib
import os
import multiprocessing as ml
from multiprocessing import Pool


def synthseg(src,dst,threads=20):
    print(src)
    if os.path.exists(dst):
        print(dst,'exists')
        return
    cmd = f'mri_synthseg --i {src} --o {dst} --threads {threads}'
    os.system(cmd)


if __name__ == '__main__':
    dp = '../output'
    subs = os.listdir(dp)
    subs.sort()
    num_processes = 3
    P = Pool(num_processes)
    arg_list = []
    for sub in subs:
        fpIn = os.path.join(dp,sub,'mri/T1.nii.gz')
        fpOut = os.path.join(dp,sub,'seg/asegSS.nii.gz')
        arg_list.append((fpIn,fpOut))
    P.starmap(synthseg,arg_list)
    P.close()
    P.join()




