import sys,glob,re,os,numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score,precision_score,recall_score,accuracy_score
S,OUT=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
C=["Healthy","Benign","OPMD","OCA"]; CL={"Healthy":"Healthy","Benign":"Benign","OPMD":"OPMD","OCA":"Oral cancer"}
COL=["#2a78d6","#eb6834","#1baf7a","#eda100"]; INK="#0b0b0b"; INK2="#52514e"; GRID="#e4e3df"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK2,"axes.labelcolor":INK,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
  "grid.color":GRID,"grid.linewidth":0.6,"figure.facecolor":"white","axes.facecolor":"white","legend.frameon":False})
M={"C1":("DINOv2-B + LoRA","dinov2_b_lora_meta_448",f"{S}/s1/x"),
   "C6":("DINOv2-B full fine-tune","dinov2_b_full_meta_448",f"{S}/s2"),
   "C7":("ViT-B/16 full fine-tune","vit_b_full_meta_384",f"{S}/s2"),
   "C5":("ViT-B/16 + LoRA","vit_b_lora_meta_384",f"{S}/s2"),
   "C3":("BiomedCLIP + LoRA","biomedclip_lora_meta_224",f"{S}/s1/x")}
def oof(m,root):
    fs=glob.glob(f"{root}/results/oral_cancer/{m}/*/oof_predictions.csv") or glob.glob(f"{S}/s2/results/oral_cancer/{m}/*/oof_predictions.csv")
    return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("image_hash")
rows=[]; pc=[]
for k,(nm,m,root) in M.items():
    d=oof(m,root); y=d.true.map(C.index).values; P=d[[f"p_{c}" for c in C]].values; pr=P.argmax(1)
    rows.append({"Model":f"{k} {nm}","Accuracy":accuracy_score(y,pr),"Precision (macro)":precision_score(y,pr,average="macro"),
                 "Recall (macro)":recall_score(y,pr,average="macro"),"AUC (macro, OvR)":roc_auc_score(y,P,multi_class="ovr",average="macro")})
    for i,c in enumerate(C):
        pc.append({"Model":k,"Class":CL[c],"Precision":precision_score(y==i,pr==i),"Recall":recall_score(y==i,pr==i),"AUC":roc_auc_score(y==i,P[:,i]),"Images":int((y==i).sum())})
T=pd.DataFrame(rows); PC=pd.DataFrame(pc)
T.round(3).to_csv(f"{OUT}/metrics_summary.csv",index=False); PC.round(3).to_csv(f"{OUT}/metrics_per_class.csv",index=False)
with open(f"{OUT}/metrics_tables.md","w") as f:
    f.write("**Pooled out-of-fold results, 5-fold patient-level CV (3,000 images, 714 patients)**\n\n"+T.round(3).to_markdown(index=False)+"\n\n")
    for k in ["C1","C6"]:
        f.write(f"**Per class: {k} {M[k][0]}**\n\n"+PC[PC.Model==k].drop(columns="Model").round(3).to_markdown(index=False)+"\n\n")
print(T.round(3).to_string(index=False))
# ROC
for k in ["C1","C6"]:
    nm,m,root=M[k]; d=oof(m,root); y=d.true.map(C.index).values; P=d[[f"p_{c}" for c in C]].values
    fig,ax=plt.subplots(figsize=(5,4.6),dpi=200)
    ax.plot([0,1],[0,1],color=INK2,lw=1,ls=(0,(3,3)))
    for i,c in enumerate(C):
        fpr,tpr,_=roc_curve(y==i,P[:,i]); ax.plot(fpr,tpr,color=COL[i],lw=2,label=f"{CL[c]}  (AUC {roc_auc_score(y==i,P[:,i]):.3f})")
    ax.set_xlim(0,1); ax.set_ylim(0,1.01); ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(f"ROC curves, one class vs rest: {k} {nm}",fontsize=10.5,color=INK,loc="left")
    ax.legend(loc="lower right",fontsize=9); fig.tight_layout(); fig.savefig(f"{OUT}/roc_{k}.png"); plt.close(fig)
# loss / accuracy curves
pat=re.compile(r"Epoch (\d+)/\d+ .*?train_loss=([\d.]+) \| val_loss=([\d.]+) val_acc=([\d.]+)")
def curves(k,root):
    out=[]
    for f in sorted(glob.glob(f"{root}/logs/{k}_fold*_train.log")):
        txt=open(f,errors="ignore").read(); recs=[tuple(map(float,x)) for x in pat.findall(txt)]
        runs=[]; 
        for r in recs:
            if r[0]==1 or not runs: runs.append([])
            runs[-1].append(r)
        if runs: out.append(np.array(runs[-1]))
    return out
for k in ["C1","C6"]:
    nm,m,root=M[k]; cs=curves(k,root); assert len(cs)==5,(k,len(cs))
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),dpi=200)
    for j,a in enumerate(cs):
        lab=j==0
        axs[0].plot(a[:,0],a[:,1],color=COL[0],lw=1,alpha=.35); axs[0].plot(a[:,0],a[:,2],color=COL[1],lw=1,alpha=.35)
        axs[1].plot(a[:,0],a[:,3],color=COL[2],lw=1,alpha=.35)
    L=max(e for e in range(1,100) if sum(len(a)>=e for a in cs)>=3); ep=np.arange(1,L+1)   # mean only where >=3 folds still run
    def mean(col): return np.array([np.mean([a[e-1,col] for a in cs if len(a)>=e]) for e in ep])
    axs[0].plot(ep,mean(1),color=COL[0],lw=2.2,label="Training loss (mean of 5 folds)")
    axs[0].plot(ep,mean(2),color=COL[1],lw=2.2,label="Validation loss (mean of 5 folds)")
    axs[1].plot(ep,mean(3),color=COL[2],lw=2.2,label="Validation accuracy (mean of 5 folds)")
    for a in cs:
        b=int(np.argmax(a[:,3])); axs[1].plot(a[b,0],a[b,3],"o",ms=6,mfc="white",mec=INK,mew=1.2,zorder=5)
    axs[1].plot([],[],"o",ms=6,mfc="white",mec=INK,mew=1.2,ls="none",label="Epoch kept (best val. accuracy, per fold)")
    axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Cross-entropy loss"); axs[0].set_title("Loss",loc="left",fontsize=10.5)
    axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Accuracy (4 classes)"); axs[1].set_title("Validation accuracy",loc="left",fontsize=10.5)
    axs[0].legend(fontsize=8.5); axs[1].legend(fontsize=8.5,loc="lower right")
    fig.suptitle(f"Training curves: {k} {nm} (thin lines = individual folds; folds stop early at different epochs)",x=0.01,ha="left",fontsize=11,color=INK)
    fig.tight_layout(); fig.savefig(f"{OUT}/curves_{k}.png"); plt.close(fig)
# comparison bars
fig,ax=plt.subplots(figsize=(10,4.2),dpi=200)
mets=["Accuracy","Precision (macro)","Recall (macro)","AUC (macro, OvR)"]; x=np.arange(len(T)); w=0.2
for i,mt in enumerate(mets):
    b=ax.bar(x+(i-1.5)*w,T[mt],w*0.9,color=COL[i],label=mt)
    for xi,v in zip(x+(i-1.5)*w,T[mt]): ax.text(xi,v+0.008,f"{v:.2f}",ha="center",fontsize=7,color=INK2)
ax.set_xticks(x); ax.set_xticklabels(T.Model.str.replace(" + ","\n+ ",regex=False).str.replace(" full","\nfull",regex=False),fontsize=8.5)
ax.set_ylim(0,1.0); ax.set_ylabel("Score"); ax.grid(axis="x",visible=False)
ax.set_title("All models, pooled out-of-fold ",loc="left",fontsize=10.5)
ax.legend(ncol=4,fontsize=8.5,loc="upper left"); fig.tight_layout(); fig.savefig(f"{OUT}/model_comparison.png"); plt.close(fig)
