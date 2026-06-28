# Generates the labelled image-panel figures from the saved synthetic maps.
# Run AFTER run_thebe.py finishes (kernel will be free). Uses results_full/.
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
m=np.load("results_full/maps.npz"); df=pd.read_csv("results_full/per_patch.csv")
Xte,Mte,ep,eu=m["Xte"],m["Mte"],m["ens_prob"],m["ens_unc"]
o=df.sort_values("seg_err").index.values
pick=[int(df.loc[o[0],"idx"]),int(df.loc[o[len(o)//2],"idx"]),int(df.loc[o[-1],"idx"])]
rl=["Low error","Median error","High error"]
L="abcdefghijklmnop"

def panel_letter(ax,i):
    ax.text(0.04,0.92,f"({L[i]})",transform=ax.transAxes,fontsize=10,fontweight="bold",
            color="w",bbox=dict(boxstyle="round,pad=0.12",fc="black",alpha=0.55,ec="none"))

# ---------- FIGURE: segmentation ----------
cols=["Seismic input","Ground-truth fault","Ensemble prediction"]
fig,axs=plt.subplots(3,3,figsize=(9,9)); k=0
for r,ti in enumerate(pick):
    imgs=[(Xte[ti,0],"gray",None),(Mte[ti,0],"hot",(0,1)),(ep[ti,0],"hot",(0,1))]
    for c,(img,cm,vl) in enumerate(imgs):
        ax=axs[r,c]; kw=dict(cmap=cm)
        if vl: kw.update(vmin=vl[0],vmax=vl[1])
        ax.imshow(img,**kw); ax.set_xticks([]); ax.set_yticks([]); panel_letter(ax,k); k+=1
        if r==0: ax.set_title(cols[c],fontsize=11)
        if c==0: ax.set_ylabel(rl[r],fontsize=11)
plt.tight_layout(); plt.savefig("results_full/Fig_segmentation.png",dpi=200,bbox_inches="tight"); plt.close()

# ---------- FIGURE: uncertainty ----------
cols=["Seismic input","Ensemble prediction","Ensemble variance","Predictive entropy"]
fig,axs=plt.subplots(3,4,figsize=(12,9)); k=0
for r,ti in enumerate(pick):
    pb=np.clip(ep[ti,0],1e-4,1-1e-4); ent=-(pb*np.log(pb)+(1-pb)*np.log(1-pb))
    imgs=[(Xte[ti,0],"gray",None),(ep[ti,0],"hot",(0,1)),(eu[ti,0],"viridis",None),(ent,"magma",None)]
    for c,(img,cm,vl) in enumerate(imgs):
        ax=axs[r,c]; kw=dict(cmap=cm)
        if vl: kw.update(vmin=vl[0],vmax=vl[1])
        im=ax.imshow(img,**kw); ax.set_xticks([]); ax.set_yticks([]); panel_letter(ax,k); k+=1
        if r==0: ax.set_title(cols[c],fontsize=11)
        if c==0: ax.set_ylabel(rl[r],fontsize=11)
plt.tight_layout(); plt.savefig("results_full/Fig_uncertainty.png",dpi=200,bbox_inches="tight"); plt.close()
print("saved results_full/Fig_segmentation.png and results_full/Fig_uncertainty.png")
