"""
Thebe real-label fine-tuning (Option B).
Starts from the synthetic-trained checkpoints, fine-tunes on REAL Thebe sections,
and evaluates on a DISJOINT held-out set of real sections. Reports:
  - raw synthetic-transfer IoU on held-out real (the domain gap)
  - fine-tuned IoU on the SAME held-out real (the recovery)
  - explanations + per-pixel uncertainty + uncertainty-error correlation on real
Uses saved checkpoints; fine-tune is short. GPU auto-detected.
"""
import os, json, time, numpy as np, torch, torch.nn as nn, pandas as pd
from scipy import stats
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity as ssim
import shap
src=open("run_full.py").read().split("# ================= RUN =================")[0]
g={}; exec(src,g)
UNet=g["UNet"]; Scalar=g["Scalar"]; expl=g["expl"]; gini=g["gini"]; iou_map=g["iou_map"]; aopc=g["aopc"]
mc_ent=g["mc_ent"]; ci=g["ci"]; seg_iou=g["seg_iou"]; dice_loss=g["dice_loss"]; DEV=g["DEV"]; C=g["C"]
t0=time.time(); OUT="results_thebe"; FK=f"{OUT}/ft_ckpt"; os.makedirs(FK,exist_ok=True)

# ---- DISJOINT split of the 100 real sections ----
d=np.load("real_thebe.npz",mmap_mode="r"); RX,RM=d["X"],d["M"]
N=RX.shape[0]; rng0=np.random.default_rng(2024); perm=rng0.permutation(N)
train_sec=perm[:70]; test_sec=perm[70:]          # 70 sections fine-tune, 30 held-out test
print(f"split: {len(train_sec)} train sections, {len(test_sec)} held-out test sections",flush=True)

def patches_from(sections,n,p=64,frac=0.7,dil=3,seed=0):
    rng=np.random.default_rng(seed); Xo,Mo=[],[]; H,W=RX.shape[2],RX.shape[3]; half=p//2; tries=0
    while len(Xo)<n and tries<n*60:
        tries+=1; i=int(sections[rng.integers(0,len(sections))])
        if rng.random()<frac:
            ys,xs=np.where(RM[i,0]>0.5)
            if len(ys)==0: continue
            k=rng.integers(0,len(ys)); cz,cx=ys[k],xs[k]
        else: cz,cx=rng.integers(half,H-half),rng.integers(half,W-half)
        cz=np.clip(cz,half,H-half); cx=np.clip(cx,half,W-half)
        sp=np.asarray(RX[i,0,cz-half:cz+half,cx-half:cx+half],np.float32); sp=sp/(np.abs(sp).max()+1e-6)
        mm=binary_dilation(np.asarray(RM[i,0,cz-half:cz+half,cx-half:cx+half],bool),iterations=dil).astype(np.float32)
        if RM[i,0].sum()>0 and mm.sum()<15 and rng.random()<0.7: continue
        Xo.append(sp[None]); Mo.append(mm[None])
    return np.array(Xo,np.float32),np.array(Mo,np.float32)

Xft,Mft=patches_from(train_sec,3000,seed=1)        # real fine-tune set
Xte,Mte=patches_from(test_sec,2000,seed=2)         # disjoint held-out real test
print(f"fine-tune {Xft.shape} faultpix%={Mft.mean():.3f} | held-out test {Xte.shape} faultpix%={Mte.mean():.3f}",flush=True)

def ens_eval(nets):
    ps=[]
    for net in nets:
        with torch.no_grad(): ps.append(torch.sigmoid(net(torch.tensor(Xte).to(DEV))).cpu().numpy())
    ps=np.array(ps); ep=ps.mean(0); ev=ps.var(0)
    iou=seg_iou(torch.logit(torch.tensor(ep).clamp(1e-4,1-1e-4)),torch.tensor(Mte))
    return float(iou.mean()),ep,ev

# ---- 1) RAW transfer (synthetic checkpoints) on held-out real ----
raw=[]
for sd in C["seeds"]:
    n=UNet(C["ch"]).to(DEV); n.load_state_dict(torch.load(f"{OUT}/ckpt/unet_seed{sd}.pt",map_location=DEV)); n.eval(); raw.append(n)
raw_iou,_,_=ens_eval(raw)
print(f"[RAW synthetic transfer  IoU on held-out real = {raw_iou:.3f}]",flush=True)

# ---- 2) FINE-TUNE each checkpoint on real train sections (short) ----
def finetune(net,epochs=15,bs=32,lr=3e-4,pw=4.0):
    opt=torch.optim.Adam(net.parameters(),lr=lr); bce=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw).to(DEV))
    Xt=torch.tensor(Xft).to(DEV); Mt=torch.tensor(Mft).to(DEV); nb=len(Xt)
    for ep in range(epochs):
        net.train(); perm=torch.randperm(nb)
        for i in range(0,nb,bs):
            idx=perm[i:i+bs]; opt.zero_grad(); o=net(Xt[idx]); (bce(o,Mt[idx])+dice_loss(o,Mt[idx])).backward(); opt.step()
    net.eval(); return net
ft=[]
for sd in C["seeds"]:
    pth=f"{FK}/ft_seed{sd}.pt"; n=UNet(C["ch"]).to(DEV); n.load_state_dict(torch.load(f"{OUT}/ckpt/unet_seed{sd}.pt",map_location=DEV))
    if os.path.exists(pth): n.load_state_dict(torch.load(pth,map_location=DEV)); n.eval(); print(f"  ft seed{sd} loaded",flush=True)
    else:
        ts=time.time(); n=finetune(n); torch.save(n.state_dict(),pth); print(f"  ft seed{sd} ({time.time()-ts:.0f}s)",flush=True)
    ft.append(n)
ft_iou,ens_prob,ens_unc=ens_eval(ft)
print(f"[FINE-TUNED IoU on held-out real = {ft_iou:.3f}]  (raw transfer {raw_iou:.3f}, synthetic in-domain 0.746)",flush=True)
np.savez(f"{OUT}/maps_thebe.npz",Xte=Xte,Mte=Mte,ens_prob=ens_prob,ens_unc=ens_unc)

# ---- 3) explanations + UQ + correlation on fine-tuned real predictions ----
scals=[Scalar(n) for n in ft]; methods=["Saliency","Grad-CAM","SHAP","LRP"]; lrp=["LRP"]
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
    rec.append(dict(idx=int(ti),seg_err=1-piou,ens_unc=float(ens_unc[ti].mean()),mc_ent=mc_ent(ft[0],x,C["MC_T"]),
                    GradCAM_IoU=store["Grad-CAM"]["IoU"][-1],SHAP_AOPC=store["SHAP"]["AOPC"][-1],LRP_IoU=store["LRP"]["IoU"][-1]))
    if j%50==0: print(f"  xai {j}/{len(fidx)}",flush=True)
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
json.dump(dict(dataset="Thebe(real, fine-tuned)",synthetic_in_domain_IoU=0.746,
    raw_transfer_IoU=round(raw_iou,3),finetuned_IoU=round(ft_iou,3),
    recovery=round(ft_iou-raw_iou,3),n_finetune=int(len(Xft)),n_test=int(len(Xte)),
    train_sections=int(len(train_sec)),test_sections=int(len(test_sec)),
    metric_table=mtab,correlation=corr,lrp=lrp[0],n=len(fidx),real_faultpix=float(Mte.mean()),
    runtime_s=round(time.time()-t0,1)),open(f"{OUT}/results_thebe.json","w"),indent=2)
df.to_csv(f"{OUT}/per_patch_thebe.csv",index=False)
np.savez(f"{OUT}/maps_thebe.npz",Xte=Xte,Mte=Mte,ens_prob=ens_prob,ens_unc=ens_unc,fidx=np.array(fidx))
print("\n=== THEBE FINE-TUNING RESULTS (held-out real) ===")
print(f"synthetic in-domain IoU : 0.746")
print(f"raw transfer  -> real    : {raw_iou:.3f}   (domain gap)")
print(f"fine-tuned    -> real    : {ft_iou:.3f}   (recovery +{ft_iou-raw_iou:.3f})")
print("uncertainty/correlation on real:")
for k,v in corr.items(): print(f"  {k:22s} r={v[0]:+.3f} p={v[1]:.2e}")
print(f"DONE {time.time()-t0:.0f}s")
