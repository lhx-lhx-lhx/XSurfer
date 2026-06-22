import os
import shutil
import nibabel as nib 
import multiprocessing as mp
from multiprocessing import Pool

def copy_files(dpOld, dpNew, fileLT, fileLTN):
    print(dpNew)
    for file,fileN in zip(fileLT,fileLTN):
        src = os.path.join(dpOld, file)
        dst = os.path.join(dpNew, fileN)
        if os.path.exists(dst):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if src.endswith('.mgz') and dst.endswith('.nii.gz'):
                img = nib.load(src)
                nib.save(img,dst)
            elif src.endswith('.pial') or src.endswith('.white'):
                v,f = nib.freesurfer.io.read_geometry(src)
                nib.freesurfer.io.write_geometry(dst,v,f)
            else:
                shutil.copy2(src, dst)

if __name__ == '__main__':
    dpOld = '../example'
    dpNew = '../output'
    fileLT = ['mri/T1.nii.gz']
    fileLTN = ['mri/T1.nii.gz']

    os.makedirs(dpNew, exist_ok=True)
    subs = os.listdir(dpOld)
    subs = list(sorted(subs))
    
    num_processes = 10
    P = Pool(num_processes)
    arg_list = []
    for sub in subs:
        dpSubOld = os.path.join(dpOld, sub)
        dpSubNew = os.path.join(dpNew, sub)
        if not os.path.exists(dpSubOld):
            continue
        arg_list.append((dpSubOld, dpSubNew, fileLT, fileLTN))
    P.starmap(copy_files,arg_list)
    P.close()
    P.join()





