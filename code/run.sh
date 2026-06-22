# preprocess
cd XSurfer/code
python step1_copydata.py
python step2_synthseg.py
python step3_convert_aseg_to_seg.py
python step4_csf_recovery.py
python step5_reconstruct_surface.py
python step6_surf_mask.py


## train
cd XSurfer/code
python train.py  --gpu_id 0 --conf ../conf/ukb.conf --subject sub1




