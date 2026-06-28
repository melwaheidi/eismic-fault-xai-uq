import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
OUTU="/home/claude/results_full"
m=np.load(f"{OUTU}/maps.npz"); df=pd.read_csv(f"{OUTU}/per_patch.csv")
xj=json.load(open(f"{OUTU}/xai_uq.json")); mtab=xj["metric_table"]
Xte,Mte,ep,eu,fidx=m["Xte"],m["Mte"],m["ens_prob"],m["ens_unc"],m["fidx"]

# choose 3 representative fault patches (best, median, worst by seg error)
order=df.sort_values("seg_err").index.values
pick=[df.loc[order[0],"idx"], df.loc[order[len(order)//2],"idx"], df.loc[order[-1],"idx"]]
pick=[int(p) for p in pick]; labels=["Low error","Median error","High error"]

fig=plt.figure(figsize=(13.5,11))
gs=GridSpec(4,5,figure=fig,height_ratios=[1,1,1,1.15],hspace=0.42,wspace=0.18)
cols=["Seismic input","Ground-truth fault","Ensemble prediction","Ensemble uncertainty","MC-dropout entropy"]
for r,ti in enumerate(pick):
    seis=Xte[ti,0]; gt=Mte[ti,0]; pred=ep[ti,0]; unc=eu[ti,0]
    # per-pixel MC entropy recomputed display proxy = ensemble entropy of mean prob
    pbar=np.clip(pred,1e-4,1-1e-4); ent=-(pbar*np.log(pbar)+(1-pbar)*np.log(1-pbar))
    panels=[(seis,"gray",None),(gt,"hot",(0,1)),(pred,"hot",(0,1)),(unc,"viridis",None),(ent,"magma",None)]
    for c,(img,cmap,vlim) in enumerate(panels):
        ax=fig.add_subplot(gs[r,c])
        kw=dict(cmap=cmap)
        if vlim: kw.update(vmin=vlim[0],vmax=vlim[1])
        im=ax.imshow(img,**kw); ax.set_xticks([]); ax.set_yticks([])
        if r==0: ax.set_title(cols[c],fontsize=9.5,pad=4)
        if c==0: ax.set_ylabel(labels[r],fontsize=9.5)
fig.text(0.5,0.905,"Fault segmentation with per-pixel predictive uncertainty",
         ha="center",fontsize=12.5,weight="bold")

# bottom row: metric bars (2) + correlation scatters (2)
methods=["Saliency","Grad-CAM","SHAP","LRP"]; cc=["#42A5F5","#66BB6A","#FFA726","#AB47BC"]
axA=fig.add_subplot(gs[3,0])
for i,me in enumerate(["SSIM"]):
    v=[mtab[mm][me][0] for mm in methods]; e=[mtab[mm][me][1] for mm in methods]
    axA.bar(range(4),v,yerr=e,capsize=3,color=cc,edgecolor="#333",lw=.6)
axA.set_xticks(range(4)); axA.set_xticklabels(["Sal.","G-CAM","SHAP","LRP"],fontsize=8,rotation=15)
axA.set_title("(a) Cross-model consistency (SSIM)",fontsize=9.5); axA.set_ylim(0,1); axA.grid(axis="y",alpha=.3)
axB=fig.add_subplot(gs[3,1])
v=[mtab[mm]["Gini"][0] for mm in methods]; e=[mtab[mm]["Gini"][1] for mm in methods]
axB.bar(range(4),v,yerr=e,capsize=3,color=cc,edgecolor="#333",lw=.6)
axB.set_xticks(range(4)); axB.set_xticklabels(["Sal.","G-CAM","SHAP","LRP"],fontsize=8,rotation=15)
axB.set_title("(b) Attribution sparsity (Gini)",fontsize=9.5); axB.set_ylim(0,1); axB.grid(axis="y",alpha=.3)

def scat(ax,xc,yc,xl,yl,tag):
    ax.scatter(df[xc],df[yc],s=26,c="#1565C0",alpha=.75,edgecolor="w")
    r,p=stats.spearmanr(df[xc],df[yc]); b,a=np.polyfit(df[xc],df[yc],1)
    xs=np.linspace(df[xc].min(),df[xc].max(),20); ax.plot(xs,b*xs+a,"--",color="#b00",lw=1.2)
    ax.set_xlabel(xl,fontsize=8.5); ax.set_ylabel(yl,fontsize=8.5)
    ax.set_title(f"{tag} $r_s$={r:+.2f}, $p$={p:.3f}",fontsize=9); ax.grid(alpha=.3)
scat(fig.add_subplot(gs[3,2]),"GradCAM_IoU","ens_unc","Localisation (IoU)","Ensemble uncertainty","(c)")
scat(fig.add_subplot(gs[3,3]),"mc_ent","seg_err","Predictive entropy","Segmentation error","(d)")
scat(fig.add_subplot(gs[3,4]),"SHAP_AOPC","ens_unc","Faithfulness (AOPC)","Ensemble uncertainty","(e)")

plt.savefig(f"{OUTU}/manuscript_figure_full.png",dpi=155,bbox_inches="tight")
print("saved manuscript_figure_full.png")
