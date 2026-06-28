"""
Single-file, GPU-ready pipeline: synthetic data -> U-Net ensemble -> XAI ->
per-pixel uncertainty -> correlations -> manuscript figure + results JSON.

Set SCALE = "full" for the paper run (GPU), "demo" for a quick CPU smoke test.
Auto-detects CUDA. Everything computed; nothing simulated.
"""
import os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd
from scipy import stats
from scipy.ndimage import binary_dilation
from skimage.metrics import structural_similarity as ssim
from captum.attr import Saliency, LayerGradCam, LayerAttribution, LRP, IntegratedGradients
import shap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SCALE = os.environ.get("SCALE", "full")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "results_full"; os.makedirs(OUT, exist_ok=True)
print(f"[device={DEV}] [scale={SCALE}]", flush=True)

if SCALE == "full":
    C = dict(n_sections=40, n_train=8000, n_test=2000, epochs=80, seeds=list(range(10)),
             SUB=300, MC_T=50, AOPC=20, PCT=80, SHAP_BG=100, dilation=3, pos_w=4.0, bs=32, ch=24)
else:  # demo
    C = dict(n_sections=8, n_train=300, n_test=80, epochs=6, seeds=[0,1,2],
             SUB=8, MC_T=8, AOPC=5, PCT=80, SHAP_BG=15, dilation=3, pos_w=4.0, bs=16, ch=16)

# ---------- synthetic forward model ----------
def make_section(nx=200, nz=160, seed=0):
    rng=np.random.default_rng(seed); model=np.zeros((nz,nx))
    nl=rng.integers(7,10); dep=np.sort(rng.choice(range(8,nz-5),nl,replace=False))
    dep=np.concatenate([[0],dep,[nz]]); vals=rng.uniform(-0.6,0.6,len(dep)-1)
    undu=rng.uniform(3,8); per=rng.uniform(1.5,3.0)
    for i in range(len(dep)-1):
        for x in range(nx):
            off=int(undu*np.sin(2*np.pi*x/nx*per))
            z0=np.clip(dep[i]+off,0,nz-1); z1=np.clip(dep[i+1]+off,0,nz-1); model[z0:z1,x]=vals[i]
    fx=int(rng.uniform(0.4,0.6)*nx); throw=int(rng.uniform(10,20)); dip=rng.uniform(-0.15,0.15)
    fm=np.zeros((nz,nx),bool); sh=model.copy()
    for x in range(fx,nx):
        d=x-fx; ls=min(throw,int(throw*(1-np.exp(-d/25.0)))); col=np.zeros(nz)
        for z in range(nz):
            sz=z-ls; col[z]=model[sz,fx-1] if 0<=sz<nz else 0.0
        sh[:,x]=col
    model=sh
    for z in range(nz):
        fxx=int(fx+dip*z)
        for dx in (-1,0,1):
            if 0<=fxx+dx<nx and z>6: fm[z,fxx+dx]=True
    refl=np.diff(model,axis=0,prepend=model[0:1,:]); f0=25; dt=0.004; t=np.arange(-0.04,0.04,dt)
    ric=(1-2*(np.pi*f0*t)**2)*np.exp(-(np.pi*f0*t)**2); seis=np.zeros_like(refl)
    for x in range(nx): seis[:,x]=np.convolve(refl[:,x],ric,mode="same")
    seis+=rng.standard_normal(seis.shape)*0.05
    if rng.random()<0.5:
        coh=np.zeros_like(seis)
        for z in range(nz):
            xx=int((z*rng.uniform(0.3,0.7))%nx); coh[z,xx:xx+2]=rng.uniform(0.1,0.2)
        seis+=coh
    seis/=(np.abs(seis).max()+1e-9); return seis.astype(np.float32),fm

def seg_patches(n,sections,p=64,frac=0.6,dil=3,rng=None):
    X,M=[],[]; half=p//2
    while len(X)<n:
        seis,fm=sections[rng.integers(0,len(sections))]; nz,nx=seis.shape
        wf=rng.random()<frac
        if wf:
            ys,xs=np.where(fm)
            if len(ys)==0: continue
            k=rng.integers(0,len(ys)); cz,cx=np.clip(ys[k],half,nz-half),np.clip(xs[k],half,nx-half)
        else: cz,cx=rng.integers(half,nz-half),rng.integers(half,nx-half)
        patch=seis[cz-half:cz+half,cx-half:cx+half]
        mask=binary_dilation(fm[cz-half:cz+half,cx-half:cx+half],iterations=dil).astype(np.float32)
        if wf and mask.sum()<15: continue
        X.append(patch); M.append(mask)
    return np.stack(X)[:,None].astype(np.float32), np.stack(M)[:,None].astype(np.float32)

# ---------- U-Net ----------
class UNet(nn.Module):
    def __init__(s,c=16,pd=0.3):
        super().__init__()
        cb=lambda i,o: nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.ReLU(False),nn.Conv2d(o,o,3,padding=1),nn.ReLU(False))
        s.e1=cb(1,c); s.e2=cb(c,2*c); s.pool=nn.MaxPool2d(2); s.bott=cb(2*c,4*c); s.drop=nn.Dropout2d(pd)
        s.u2=nn.ConvTranspose2d(4*c,2*c,2,2); s.d2=cb(4*c,2*c); s.u1=nn.ConvTranspose2d(2*c,c,2,2); s.d1=cb(2*c,c); s.out=nn.Conv2d(c,1,1)
    def forward(s,x):
        e1=s.e1(x); e2=s.e2(s.pool(e1)); b=s.drop(s.bott(s.pool(e2)))
        d2=s.d2(torch.cat([s.u2(b),e2],1)); d1=s.d1(torch.cat([s.u1(d2),e1],1)); return s.out(d1)
def dice(l,t,e=1.): p=torch.sigmoid(l); n=2*(p*t).sum((2,3))+e; d=p.sum((2,3))+t.sum((2,3))+e; return (1-n/d).mean()
def seg_iou(l,m,thr=0.5):
    p=(torch.sigmoid(l)>thr).float(); i=(p*m).sum((2,3)); u=((p+m)>0).float().sum((2,3)); return (i/(u+1e-6)).detach().cpu().numpy().ravel()
def train_unet(Xtr,Mtr,seed):
    torch.manual_seed(seed); np.random.seed(seed); net=UNet(C["ch"]).to(DEV)
    opt=torch.optim.Adam(net.parameters(),1e-3); bce=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(C["pos_w"]).to(DEV))
    Xt=torch.tensor(Xtr).to(DEV); Mt=torch.tensor(Mtr).to(DEV); n=len(Xt)
    for ep in range(C["epochs"]):
        net.train(); perm=torch.randperm(n)
        for i in range(0,n,C["bs"]):
            idx=perm[i:i+C["bs"]]; opt.zero_grad(); o=net(Xt[idx]); (bce(o,Mt[idx])+dice(o,Mt[idx])).backward(); opt.step()
    net.eval(); return net

class Scalar(nn.Module):
    def __init__(s,net): super().__init__(); s.net=net
    def forward(s,x): return torch.sigmoid(s.net(x)).mean(dim=(2,3))

def expl(scal,x,lrp):
    o={}; o["Saliency"]=Saliency(scal).attribute(x.clone().requires_grad_(True),target=0,abs=True).detach().cpu().squeeze().numpy()
    gc=LayerGradCam(scal,scal.net.bott[2]).attribute(x.clone().requires_grad_(True),target=0,relu_attributions=True)
    o["Grad-CAM"]=LayerAttribution.interpolate(gc,(64,64),"bilinear").detach().cpu().squeeze().numpy()
    if lrp[0]=="LRP":
        try: o["LRP"]=LRP(scal).attribute(x.clone().requires_grad_(True),target=0).detach().cpu().squeeze().numpy()
        except Exception: lrp[0]="IntegratedGradients(fallback)"
    if lrp[0]!="LRP": o["LRP"]=IntegratedGradients(scal).attribute(x.clone().requires_grad_(True),target=0,n_steps=24).detach().cpu().squeeze().numpy()
    for k in o: a=np.abs(o[k]); o[k]=a/(a.max()+1e-9)
    return o
def gini(a): v=np.sort(np.abs(a).ravel()); n=len(v); idx=np.arange(1,n+1); return float(np.sum((2*idx-n-1)*v)/(n*np.sum(v)+1e-9))
def iou_map(e,m,pct): E=e>=np.percentile(e,pct); M=m>0.5; return float((E&M).sum()/((E|M).sum()+1e-9))
def aopc(scal,x,e,steps):
    with torch.no_grad(): base=float(scal(x)[0,0])
    order=np.argsort(-e.ravel()); xp=x.detach().cpu().squeeze().numpy().copy(); k=max(1,len(order)//steps); dr=[]
    for s in range(steps):
        t=xp.copy().ravel(); t[order[:(s+1)*k]]=0.
        with torch.no_grad(): p=float(scal(torch.tensor(t.reshape(64,64))[None,None].to(DEV))[0,0])
        dr.append(base-p)
    return float(np.mean(dr))
def mc_ent(net,x,T):
    net.train(); ps=[]
    with torch.no_grad():
        for _ in range(T): ps.append(torch.sigmoid(net(x)).cpu().numpy()[0,0])
    net.eval(); pb=np.mean(ps,0); return float(np.mean(-(pb*np.log(pb+1e-9)+(1-pb)*np.log(1-pb+1e-9))))
def ci(a): a=np.array(a,float); return [float(a.mean()), float(1.96*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.0]

# ================= RUN =================
t0=time.time(); rng=np.random.default_rng(123)
secs=[make_section(seed=s) for s in range(C["n_sections"])]
Xtr,Mtr=seg_patches(C["n_train"],secs,dil=C["dilation"],rng=np.random.default_rng(1))
Xte,Mte=seg_patches(C["n_test"], secs,dil=C["dilation"],rng=np.random.default_rng(2))
print(f"train{Xtr.shape} faultpix%={Mtr.mean():.3f} test{Xte.shape}",flush=True)
nets=[]; probs=[]
for sd in C["seeds"]:
    ts=time.time(); net=train_unet(Xtr,Mtr,sd); nets.append(net)
    with torch.no_grad(): pr=torch.sigmoid(net(torch.tensor(Xte).to(DEV))).cpu().numpy()
    probs.append(pr); iou=seg_iou(torch.logit(torch.tensor(pr).clamp(1e-4,1-1e-4)),torch.tensor(Mte))
    print(f"  seed{sd} IoU={iou.mean():.3f} ({time.time()-ts:.0f}s)",flush=True)
probs=np.array(probs); ens_prob=probs.mean(0); ens_unc=probs.var(0)
ens_iou=seg_iou(torch.logit(torch.tensor(ens_prob).clamp(1e-4,1-1e-4)),torch.tensor(Mte))
print(f"[ensemble IoU={ens_iou.mean():.3f}]",flush=True)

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
json.dump(dict(scale=SCALE,device=DEV,ensemble_meanIoU=float(ens_iou.mean()),per_seed_IoU=[float(seg_iou(torch.logit(torch.tensor(p).clamp(1e-4,1-1e-4)),torch.tensor(Mte)).mean()) for p in probs],
    metric_table=mtab,correlation=corr,lrp=lrp[0],n=len(fidx),runtime_s=round(time.time()-t0,1)),open(f"{OUT}/results.json","w"),indent=2)
df.to_csv(f"{OUT}/per_patch.csv",index=False); np.savez(f"{OUT}/maps.npz",Xte=Xte,Mte=Mte,ens_prob=ens_prob,ens_unc=ens_unc,fidx=np.array(fidx))
print(json.dumps(json.load(open(f"{OUT}/results.json")),indent=2)[:1200])
print(f"\nDONE {time.time()-t0:.0f}s -> {OUT}/  (results.json, per_patch.csv, maps.npz)")
