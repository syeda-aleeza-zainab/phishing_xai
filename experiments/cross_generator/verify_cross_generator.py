import csv, math, random, statistics, json, os
BASE=os.path.expanduser('~/workspace/phishing_xai_impl/experiments/cross_generator')
EV=os.path.join(BASE,'evaluation_results/cross_generator_evaluation')
rows=list(csv.DictReader(open(os.path.join(EV,'cross_generator_per_example_probs.csv'))))
y=[int(r['label']) for r in rows]; n=len(y)
assert n==1165 and sum(y)==580
runs=['roberta_original_seed42','roberta_augmented_seed42','distilbert_original_seed42','distilbert_original_seed1','distilbert_original_seed7','distilbert_augmented_seed42','distilbert_augmented_seed1','distilbert_augmented_seed7']
def metrics(y,p,thr=0.5):
    n=len(y)
    tp=sum(1 for a,b in zip(y,p) if a==1 and b>=thr); fp=sum(1 for a,b in zip(y,p) if a==0 and b>=thr)
    tn=sum(1 for a,b in zip(y,p) if a==0 and b<thr); fn=sum(1 for a,b in zip(y,p) if a==1 and b<thr)
    prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0; fpr=fp/(fp+tn) if fp+tn else 0
    # ROC AUC Mann-Whitney with ties
    pos=[b for a,b in zip(y,p) if a==1]; neg=[b for a,b in zip(y,p) if a==0]
    # rank method
    pairs=sorted(zip(p,y)); ranks={}; i=0; rank_sum_pos=0.0
    vals=[q for q,_ in pairs]
    r=[0.0]*n
    while i<n:
        j=i
        while j+1<n and vals[j+1]==vals[i]: j+=1
        avg=(i+j)/2+1
        for k in range(i,j+1): r[k]=avg
        i=j+1
    rank_sum_pos=sum(rk for rk,(_,a) in zip(r,pairs) if a==1)
    auc=(rank_sum_pos-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
    # PR AUC step (average precision)
    # average precision, grouped by distinct score thresholds (ties together)
    order=sorted(range(n),key=lambda i:-p[i]); tp_c=0; fp_c=0; ap=0.0; prev_rec=0.0; idx=0
    while idx<n:
        j=idx
        while j+1<n and p[order[j+1]]==p[order[idx]]: j+=1
        for k in range(idx,j+1):
            if y[order[k]]==1: tp_c+=1
            else: fp_c+=1
        rec_ap=tp_c/len(pos); ap+=(rec_ap-prev_rec)*(tp_c/(tp_c+fp_c)); prev_rec=rec_ap; idx=j+1
    brier=sum((b-a)**2 for a,b in zip(y,p))/n
    ece=0.0
    for b in range(10):
        lo,hi=b/10,(b+1)/10
        idx=[i for i in range(n) if lo<=p[i]<hi or (b==9 and p[i]==1.0)]
        if idx: ece+=len(idx)/n*abs(sum(y[i] for i in idx)/len(idx)-sum(p[i] for i in idx)/len(idx))
    return dict(precision=prec,recall=rec,f1=f1,fpr=fpr,specificity=tn/(tn+fp),balanced_accuracy=(rec+tn/(tn+fp))/2,accuracy=(tp+tn)/n,roc_auc=auc,pr_auc=ap,brier=brier,ece10=ece,tp=tp,fp=fp,tn=tn,fn=fn)
probs={r:[float(x[r]) for x in rows] for r in runs}
probs_m={r:[float(x[r+'_urlmasked']) for x in rows] for r in runs}
mine={}
for r in runs:
    mine[(r,'frozen')]=metrics(y,probs[r]); mine[(r,'url_masked')]=metrics(y,probs_m[r])
# domain
domains=sorted(set(x['domain'] for x in rows))
for r in runs:
    for d in domains:
        idx=[i for i,x in enumerate(rows) if x['domain']==d]
        mine[(r,'domain:'+d)]=metrics([y[i] for i in idx],[probs[r][i] for i in idx])
mrows=list(csv.DictReader(open(os.path.join(EV,'cross_generator_metrics.csv'))))
mism=0; checked=0; maxdiff=0
for mr in mrows:
    key=(mr['run'],mr['variant'])
    if key not in mine: print('missing',key); mism+=1; continue
    for f in ['precision','recall','f1','fpr','specificity','balanced_accuracy','accuracy','roc_auc','pr_auc','brier','ece10']:
        checked+=1; d=abs(float(mr[f])-mine[key][f]); maxdiff=max(maxdiff,d)
        if d>1e-9: mism+=1; print('MISMATCH',key,f,mr[f],mine[key][f])
    for f in ['tp','fp','tn','fn']:
        checked+=1
        if int(mr[f])!=mine[key][f]: mism+=1; print('MISMATCH',key,f)
print(f'verified rows={len(mrows)} fields={checked} mismatches={mism} maxdiff={maxdiff:.3g}')
# paired bootstrap
pairs=[('roberta',42,'roberta_original_seed42','roberta_augmented_seed42'),
('distilbert',42,'distilbert_original_seed42','distilbert_augmented_seed42'),
('distilbert',1,'distilbert_original_seed1','distilbert_augmented_seed1'),
('distilbert',7,'distilbert_original_seed7','distilbert_augmented_seed7')]
def fast(y,p):
    tp=fp=tn=fn=0
    for a,b in zip(y,p):
        if b>=0.5:
            if a: tp+=1
            else: fp+=1
        else:
            if a: fn+=1
            else: tn+=1
    prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0; fpr=fp/(fp+tn) if fp+tn else 0
    return f1,rec,fpr
def deltas(y,po,pa):
    mo=fast(y,po); ma=fast(y,pa)
    return ma[0]-mo[0], ma[1]-mo[1], ma[2]-mo[2]
rng=random.Random(42)
out=[]
for model,seed,o,a in pairs:
    for variant,po,pa in [('frozen',probs[o],probs[a]),('url_masked',probs_m[o],probs_m[a])]:
        d=deltas(y,po,pa)
        boots=[[],[],[]]
        for _ in range(10000):
            idx=[rng.randrange(n) for _ in range(n)]
            yy=[y[i] for i in idx]
            if sum(yy)==0 or sum(yy)==n: continue
            dd=deltas(yy,[po[i] for i in idx],[pa[i] for i in idx])
            for k in range(3): boots[k].append(dd[k])
        cis=[]
        for k in range(3):
            s=sorted(boots[k]); cis.append((s[int(0.025*len(s))],s[int(0.975*len(s))-1]))
        # McNemar exact on correctness (frozen only meaningful; compute both)
        b=sum(1 for i in range(n) if (po[i]>=0.5)==bool(y[i]) and (pa[i]>=0.5)!=bool(y[i]))
        c=sum(1 for i in range(n) if (po[i]>=0.5)!=bool(y[i]) and (pa[i]>=0.5)==bool(y[i]))
        nn=b+c; k=min(b,c)
        pval=min(1.0,2*sum(math.comb(nn,i) for i in range(k+1))/(2**nn)) if nn else 1.0
        out.append(dict(model=model,seed=seed,variant=variant,n=n,
            orig_f1=mine[(o,variant)]['f1'],aug_f1=mine[(a,variant)]['f1'],d_f1=d[0],d_f1_ci_lo=cis[0][0],d_f1_ci_hi=cis[0][1],
            orig_recall=mine[(o,variant)]['recall'],aug_recall=mine[(a,variant)]['recall'],d_recall=d[1],d_recall_ci_lo=cis[1][0],d_recall_ci_hi=cis[1][1],
            orig_fpr=mine[(o,variant)]['fpr'],aug_fpr=mine[(a,variant)]['fpr'],d_fpr=d[2],d_fpr_ci_lo=cis[2][0],d_fpr_ci_hi=cis[2][1],
            orig_roc_auc=mine[(o,variant)]['roc_auc'],aug_roc_auc=mine[(a,variant)]['roc_auc'],
            orig_pr_auc=mine[(o,variant)]['pr_auc'],aug_pr_auc=mine[(a,variant)]['pr_auc'],
            orig_ece10=mine[(o,variant)]['ece10'],aug_ece10=mine[(a,variant)]['ece10'],
            orig_brier=mine[(o,variant)]['brier'],aug_brier=mine[(a,variant)]['brier'],
            mcnemar_b_orig_correct_aug_wrong=b,mcnemar_c_orig_wrong_aug_correct=c,mcnemar_exact_p=pval))
        print(model,seed,variant,[round(x,4) for x in d],[(round(a_,4),round(b_,4)) for a_,b_ in cis],'McN b/c/p',b,c,pval)
with open(os.path.join(BASE,'cross_generator_paired_comparisons.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for variant in ['frozen','url_masked']:
    ds=[r for r in out if r['model']=='distilbert' and r['variant']==variant]
    for f in ['d_f1','d_recall','d_fpr']:
        vals=[r[f] for r in ds]; print('DistilBERT mean/SD',variant,f,round(statistics.mean(vals),4),round(statistics.stdev(vals),4),[round(v,4) for v in vals])
for r in runs:
    m=mine[(r,'frozen')]; mm=mine[(r,'url_masked')]
    print(r,'P%.4f R%.4f F1%.4f FPR%.4f ROC%.4f PR%.4f ECE%.4f Brier%.4f | masked F1%.4f R%.4f FPR%.4f'%(m['precision'],m['recall'],m['f1'],m['fpr'],m['roc_auc'],m['pr_auc'],m['ece10'],m['brier'],mm['f1'],mm['recall'],mm['fpr']))
json.dump({'mismatches':mism,'checked_fields':checked,'maxdiff':maxdiff},open('/tmp/cg_verify.json','w'))
