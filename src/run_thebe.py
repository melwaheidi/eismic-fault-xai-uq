"""
Synthetic -> Real domain-gap experiment (Thebe), CHECKPOINTED.
Saves each trained model to disk and skips seeds already done, so a disconnect
costs at most one seed. Re-running resumes automatically.
Requires: run_full.py and real_thebe.npz in the session. GPU auto-detected.
"""
import os, json, time, numpy as np, torch, pandas as pd
from scipy import stats
from skimage.metrics import structural_similarity as ssim
import shap
from captum.attr import Saliency, LayerGradCam, LayerAttribution, IntegratedGradients
src=open("run_full.py").read().split("# ================= RUN =================")[0]
g={}; exec(src,g)
make_section=g["make_section"]; seg_patches=g["seg_patches"]; UNet=g["UNet"]; train_unet=g["train_unet"]
Scalar=g["Scalar"]; expl=g["expl"]; gini=g["gini"]; iou_map=g["iou_map"]; aopc=g["aopc"]
mc_ent=g["mc_ent"]; ci=g["ci"]; seg_iou=g["seg_iou"]; DEV=g["DEV"]; C=g["C"]

OUT="results_thebe"; CK=f"{OUT}/ckpt"; os.makedirs(CK,exist_ok=True)
t0=time.time(); print(f"[device={DEV}] domain-gap run (checkpointed)",flush=True)

# ---- 1. train ensemble on SYNTHETIC, checkpointing each seed ----
secs=[make_section(seed=s) for s in range(C["n_sections"])]
Xtr,Mtr=seg_patches(C["n_train"],secs,dil=C["dilation"],rng=np.random.default_rng(1))
print(f"synthetic train {Xtr.shape}",flush=True)
nets=[]
for sd in C["seeds"]:
    pth=f"{CK}/unet_seed{sd}.pt"
    net=UNet(C["ch"]).to(DEV)
    if os.path.exists(pth):
        net.load_state_dict(torch.load(pth,map_location=DEV)); net.eval()
        print(f"  seed{sd} loaded from checkpoint",flush=True)
    else:
        ts=time.time(); net=train_unet(Xtr,Mtr,sd); torch.save(net.state_dict(),pth)
        print(f"  seed{sd} trained+saved ({time.time()-ts:.0f}s)",flush=True)
    nets.append(net)

# ---- 2. real test patches from Thebe ----
d=np.load("real_thebe.npz", mmap_mode="r"); RX,RM=d["X"],d["M"]  # mmap: avoids loading 1.3GB into RAM
def real_patches(X,M,n,p=64,frac=0.7,rng=None):
    Xo,Mo=[],[]; H,W=X.shape[2],X.shape[3]; half=p//2; tries=0
    while len(Xo)<n and tries<n*50:
        tries+=1; i=rng.integers(0,len(X))
        if rng.random()<frac:
            ys,xs=np.where(M[i,0]>0.5)
            if len(ys)==0: continue
            k=rng.integers(0,len(ys)); cz,cx=ys[k],xs[k]
        else: cz,cx=rng.integers(half,H-half),rng.integers(half,W-half)
        cz=np.clip(cz,half,H-half); cx=np.clip(cx,half,W-half)
        pm=M[i,0,cz-half:cz+half,cx-half:cx+half].astype(np.float32)
        if M[i,0].sum()>0 and pm.sum()<10 and rng.random()<0.7: continue
        Xo.append(X[i,:,cz-half:cz+half,cx-half:cx+half]); Mo.append(pm[None])
    return np.array(Xo,np.float32),np.array(Mo,np.float32)
Xte,Mte=real_patches(RX,RM,2000,rng=np.random.default_rng(7))
print(f"real test patches {Xte.shape} faultpix%={Mte.mean():.4f}",flush=True)

# ---- 3. ensemble prediction on REAL ----
probs=[]
for net in nets:
    with torch.no_grad(): probs.append(torch.sigmoid(net(torch.tensor(Xte).to(DEV))).cpu().numpy())
probs=np.array(probs); ens_prob=probs.mean(0); ens_unc=probs.var(0)
ens_iou=seg_iou(torch.logit(torch.tensor(ens_prob).clamp(1e-4,1-1e-4)),torch.tensor(Mte))
print(f"[REAL ensemble IoU={ens_iou.mean():.3f}]  (synthetic was 0.75)",flush=True)
# save intermediate immediately so the headline survives any later interruption
np.savez(f"{OUT}/maps_thebe.npz",Xte=Xte,Mte=Mte,ens_prob=ens_prob,ens_unc=ens_unc)
json.dump(dict(dataset="Thebe(real)",real_ensemble_meanIoU=float(ens_iou.mean()),synthetic_meanIoU=0.746,
    domain_gap=round(0.746-float(ens_iou.mean()),3),real_faultpix=float(Mte.mean())),
    open(f"{OUT}/results_thebe_partial.json","w"),indent=2)

# ---- 4. explanations + metrics + UQ + correlation on REAL ----
scals=[Scalar(n) for n in nets]; methods=["Saliency","Grad-CAM","SHAP","LRP"]; lrp=["LRP"]
fidx=[i for i in range(len(Xte)) if Mte[i].sum()>15][:C["SUB"]]
bg=torch.tensor(Xte[np.random.default_rng(0).choice(len(Xte),C["SHAP_BG"],replace=False)]).to(DEV)
sv=shap.GradientExplainer(scals[0],bg).shap_values(torch.tensor(Xte[fidx]).to(DEV))
sv=sv[0] if isinstance(sv,list) else (sv[...,0] if sv.ndim==5 else sv)
store={m:{"IoU":[],"AOPC":[],"Gini":[]} for m in methods}; rec=[]
for j,ti in enumerate(fidx):
    x=torch.tensor(Xte[ti][None]).to(DEV); ex=expl(scals[0],x,lrp)
    sm=np.abs(sv[j,0]); ex["SHAP"]=sm/(sm.max()+1e-9); gt=Mte[ti,0]
    for m in methods:
        store[m]["IoU"].append(iou_map(ex[m],gt,C["PCT"])); store[m]["Gini"].append(gini(ex[m])); store[m]["AOPC"].append(aopc(scals[0],x,ex[m],C["AOPC"]))
    piou=float(seg_iou(torch.logit(torch.tensor(ens_prob[ti][None]).clamp(1e-4,1-1e-4)),torch.tensor(Mte[ti][None]))[0])
    rec.append(dict(idx=int(ti),seg_err=1-piou,ens_unc=float(ens_unc[ti].mean()),mc_ent=mc_ent(nets[0],x,C["MC_T"]),
                    GradCAM_IoU=store["Grad-CAM"]["IoU"][-1],SHAP_AOPC=store["SHAP"]["AOPC"][-1],LRP_IoU=store["LRP"]["IoU"][-1]))
    if j%25==0: print(f"  xai {j}/{len(fidx)} t={time.time()-t0:.0f}s",flush=True)
ss={m:[] for m in methods}
for ti in fidx[:max(8,C["SUB"]//4)]:
    x=torch.tensor(Xte[ti][None]).to(DEV); E=[expl(s,x,lrp) for s in scals]
    for m in ["Saliency","Grad-CAM","LRP"]:
        ss[m].append(np.mean([ssim(E[a][m],E[b][m],data_range=1.0) for a in range(len(scals)) for b in range(a+1,len(scals))]))
sb=[shap.GradientExplainer(s,bg).shap_values(torch.tensor(Xte[fidx[:max(8,C['SUB']//4)]]).to(DEV)) for s in scals]
sb=[(v[0] if isinstance(v,list) else (v[...,0] if v.ndim==5 else v)) for v in sb]
for j in range(len(fidx[:max(8,C["SUB"]//4)])):
    mp=[np.abs(sb[k][j,0])/(np.abs(sb[k][j,0]).max()+1e-9) for k in range(len(scals))]
    ss["SHAP"].append(np.mean([ssim(mp[a],mp[b],data_range=1.0) for a in range(len(scals)) for b in range(a+1,len(scals))]))
mtab={m:{"IoU":ci(store[m]["IoU"]),"AOPC":ci(store[m]["AOPC"]),"SSIM":ci(ss[m]),"Gini":ci(store[m]["Gini"])} for m in methods}
df=pd.DataFrame(rec); corr={}
for xc in ["mc_ent","ens_unc"]: r,p=stats.spearmanr(df[xc],df["seg_err"]); corr[f"seg_err~{xc}"]=[float(r),float(p)]
for xc in ["GradCAM_IoU","SHAP_AOPC","LRP_IoU"]: r,p=stats.spearmanr(df[xc],df["ens_unc"]); corr[f"{xc}~ens_unc"]=[float(r),float(p)]

json.dump(dict(dataset="Thebe(real)",real_ensemble_meanIoU=float(ens_iou.mean()),synthetic_meanIoU=0.746,
    domain_gap=round(0.746-float(ens_iou.mean()),3),metric_table=mtab,correlation=corr,lrp=lrp[0],
    n=len(fidx),real_faultpix=float(Mte.mean()),runtime_s=round(time.time()-t0,1)),open(f"{OUT}/results_thebe.json","w"),indent=2)
df.to_csv(f"{OUT}/per_patch_thebe.csv",index=False)
np.savez(f"{OUT}/maps_thebe.npz",Xte=Xte,Mte=Mte,ens_prob=ens_prob,ens_unc=ens_unc,fidx=np.array(fidx))
print("\n=== REAL-DATA (THEBE) RESULTS ===")
print(f"real IoU={ens_iou.mean():.3f} | synthetic IoU=0.746 | domain gap={0.746-ens_iou.mean():.3f}")
print("correlations:");  [print(f"  {k:22s} r={v[0]:+.3f} p={v[1]:.2e}") for k,v in corr.items()]
print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}/")
