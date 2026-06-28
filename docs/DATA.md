# VERIFIED benchmark-data sources (checked against official repos/archives)

Datasets are large and must be downloaded on YOUR side (Colab/HPC). The loaders
below produce a .npz that drops straight into run_full.py (replace the synthetic
patch source as shown at the bottom).

================================================================
## 1) FaultSeg3D  (labelled SYNTHETIC benchmark — do first)
Official repo : https://github.com/xinwucwp/faultSeg
Dataset (GDrive, from that README):
    https://drive.google.com/drive/folders/1FcykAxpqiy2NpLP1icdatrrSQgLRXLP8
Pretrained model (optional):
    https://drive.google.com/drive/folders/1q8sAoLJgbhYHRubzyqMi9KkTeZWXWtNd
Format  : 200 train + 20 valid pairs; each 128x128x128 float32 .dat
          folders:  train/seis/*.dat  train/fault/*.dat  (binary labels)
License : CC BY-NC 4.0 (research use OK; non-commercial)

Download in Colab:
    !pip -q install gdown
    !gdown --folder https://drive.google.com/drive/folders/1FcykAxpqiy2NpLP1icdatrrSQgLRXLP8 -O faultseg

Loader -> 2D slices (.npz):
```python
import numpy as np, glob
def load_faultseg(root="faultseg", n=128, out="real_faultseg.npz", max_vol=60, step=10):
    X,M=[],[]
    for sp in sorted(glob.glob(f"{root}/**/seis/*.dat", recursive=True))[:max_vol]:
        fp=sp.replace("/seis/","/fault/")
        s=np.fromfile(sp,dtype=np.single).reshape(n,n,n)
        f=np.fromfile(fp,dtype=np.single).reshape(n,n,n)
        for k in range(20,n-20,step):                 # inline slices
            sl=s[k]; sl=(sl-sl.mean())/(sl.std()+1e-6)
            X.append(sl[None]); M.append((f[k]>0.5).astype(np.float32)[None])
    np.savez(out, X=np.array(X,np.float32), M=np.array(M,np.float32))
    print("saved",out,np.array(X).shape)
# load_faultseg()
```

================================================================
## 2) Thebe  (REAL field data, expert fault labels — strong validation)
Archive : Harvard Dataverse  DOI 10.7910/DVN/YBYGBK
          https://doi.org/10.7910/DVN/YBYGBK
Data paper: An et al., Data in Brief 37 (2021) 107219 (doi:10.1016/j.dib.2021.107219)
Source  : Thebe Gas Field, Exmouth Plateau, Carnarvan Basin, NW Australia
Format  : NumPy volumes (~180 x 3174 x 1537), binary fault annotations
License : CC BY 4.0 (fully open)
CAVEAT  : only the LARGER faults are labelled -> real IoU will be lower than
          synthetic; report this honestly as a label-completeness limitation.

Download: open the DOI page, download the seismic + fault .npy volume(s) into ./thebe/

Loader -> 2D slices (.npz):
```python
import numpy as np
def load_thebe(seis_npy, fault_npy, out="real_thebe.npz", step=4, zmax=1024):
    S=np.load(seis_npy, mmap_mode="r"); F=np.load(fault_npy, mmap_mode="r")
    X,M=[],[]
    for k in range(0, S.shape[0], step):              # crossline slices (axis 0 ~180)
        sl=np.asarray(S[k,:,:zmax],dtype=np.float32)
        ms=(np.asarray(F[k,:,:zmax])>0.5).astype(np.float32)
        sl=(sl-sl.mean())/(sl.std()+1e-6)
        X.append(sl[None]); M.append(ms[None])
    np.savez(out, X=np.array(X,np.float32), M=np.array(M,np.float32))
    print("saved",out,np.array(X).shape)
```
(Axis order may need a transpose depending on how the volume loads — if the first
slices look wrong, try S=S.transpose(2,1,0). Slice seis and fault identically.)

Pre-organised layout reference (Thebe+FaultSeg3D+SubF3, same seis/fault folders):
    https://github.com/mkl04/UDAforFaultDetection

================================================================
## Plug real data into run_full.py
Replace the synthetic block:
    secs=[make_section(...)]; Xtr,Mtr=seg_patches(...); Xte,Mte=seg_patches(...)
with:
```python
d=np.load("real_faultseg.npz"); X,M=d["X"],d["M"]   # or real_thebe.npz
def real_patches(X,M,n,p=64,frac=0.6,rng=None):
    Xo,Mo=[],[]; H,W=X.shape[2],X.shape[3]; half=p//2
    while len(Xo)<n:
        i=rng.integers(0,len(X))
        if rng.random()<frac:
            ys,xs=np.where(M[i,0]>0.5)
            if len(ys)==0: continue
            k=rng.integers(0,len(ys)); cz,cx=ys[k],xs[k]
        else: cz,cx=rng.integers(half,H-half),rng.integers(half,W-half)
        cz=np.clip(cz,half,H-half); cx=np.clip(cx,half,W-half)
        Xo.append(X[i,:,cz-half:cz+half,cx-half:cx+half])
        Mo.append(M[i,:,cz-half:cz+half,cx-half:cx+half])
    return np.array(Xo,np.float32),np.array(Mo,np.float32)
rng=np.random.default_rng(1)
Xtr,Mtr=real_patches(X,M,C["n_train"],rng=rng)
Xte,Mte=real_patches(X,M,C["n_test"], rng=np.random.default_rng(2))
```
Everything downstream (training, XAI, UQ, correlations, figure) is unchanged.

## Strongest paper design (honest + Q1)
- Train on FaultSeg3D, test on FaultSeg3D  -> in-domain benchmark numbers
- Train on synthetic/FaultSeg3D, test on THEBE -> the synthetic->real DOMAIN GAP
  (a quantified generalisation result; this is the figure reviewers want)
- Report per-pixel uncertainty maps on real Thebe sections
- Test whether the XAI-metric ~ uncertainty correlations hold on real data
