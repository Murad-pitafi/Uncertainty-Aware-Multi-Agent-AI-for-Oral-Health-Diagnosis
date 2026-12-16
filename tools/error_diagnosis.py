import sys,glob,numpy as np,pandas as pd
S=sys.argv[1]; C=["Healthy","Benign","OPMD","OCA"]
M={"C1":("dinov2_b_lora_meta_448","s1/x"),"C3":("biomedclip_lora_meta_224","s1/x"),"C5":("vit_b_lora_meta_384","s2"),"C6":("dinov2_b_full_meta_448","s2"),"C7":("vit_b_full_meta_384","s2")}
D={}
for k,(m,r) in M.items():
    D[k]=pd.concat([pd.read_csv(f) for f in glob.glob(f"{S}/{r}/results/oral_cancer/{m}/*/oof_predictions.csv")]).drop_duplicates("image_hash").set_index("image_hash").sort_index()
d=D["C1"].copy()
print("== C1 confusion (rows true, cols pred)"); print(pd.crosstab(d.true,d.pred).reindex(index=C,columns=C))
err=d[d.true!=d.pred]; pairs=err.groupby(["true","pred"]).size().sort_values(ascending=False)
print("\n== error share by pair"); print((pairs/len(err)).round(3).head(6))
# patients with mixed labels
nl=d.groupby("patient_hash").true.nunique(); d["mixed"]=d.patient_hash.map(nl)>1
print("\n== patients with >1 label:",(nl>1).sum(),"of",len(nl),"| images in them",d.mixed.sum())
print("acc single-label pts",round((d.true==d.pred)[~d.mixed].mean(),3),"| mixed-label pts",round((d.true==d.pred)[d.mixed].mean(),3))
print("label combos in mixed patients:"); print(d[d.mixed].groupby("patient_hash").true.agg(lambda s:"+".join(sorted(set(s)))).value_counts().head(8))
# all-model agreement
W=pd.DataFrame({k:(D[k].true!=D[k].pred) for k in D})
allw=W.all(axis=1); print("\n== images every model gets wrong:",allw.sum(),f"({allw.mean():.1%})","| any model right:",(~W.all(axis=1)).mean().round(3))
cons=pd.DataFrame({k:D[k].pred for k in D}); same=cons.nunique(1)==1
print("all 5 models agree on SAME wrong label:",(allw&same).sum(), f"({(allw&same).mean():.1%} of images)")
print((d[allw&same].true+"->"+d[allw&same].pred).value_counts().head(6))
oracle=(~W).any(axis=1).mean(); print("upper bound if best model picked per image (oracle):",round(oracle,3))
# confidence
P=d[[f"p_{c}" for c in C]].values; conf=P.max(1)
for t in [0.5,0.7,0.9]: 
    s=conf>=t; print(f"conf>={t}: share {s.mean():.2f}, acc {(d.true==d.pred)[s].mean():.3f}")
# OCA
print("\n== OCA patients",d[d.true=="OCA"].patient_hash.nunique(),"images",(d.true=="OCA").sum())
oca=d[d.true=="OCA"]; print("OCA predicted as:",oca.pred.value_counts().to_dict())
# fold
print("\nper-fold acc C1:",d.groupby("fold").apply(lambda g:(g.true==g.pred).mean()).round(3).to_dict())

combo=d.patient_hash.map(d.groupby("patient_hash").true.agg(lambda s:"+".join(sorted(set(s)))))
h=d[d.true=="Healthy"]
print("\n== Healthy photos -> predicted OPMD rate")
print("  from all-healthy patients:",round((h.pred=="OPMD")[~h.mixed].mean(),3),"n",(~h.mixed).sum())
print("  from patients who also have OPMD:",round((h.pred=="OPMD")[combo[h.index].str.contains("OPMD")].mean(),3),"n",combo[h.index].str.contains("OPMD").sum())
b=d[d.true=="Benign"]
print("Benign photos -> OPMD: single",round((b.pred=="OPMD")[~b.mixed].mean(),3),"| mixed",round((b.pred=="OPMD")[b.mixed].mean(),3))
# metadata effect: compare risk factors? use metadata-only model
for m in ["metadata_logreg","metadata_gbm"]:
    fs=glob.glob(f"{S}/s2/results/oral_cancer/{m}/*/oof_predictions.csv")
    if fs:
        x=pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates("image_hash"); print(m,"acc",round((x.true==x.pred).mean(),3))
