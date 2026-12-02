import re, json, random, csv, bisect
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import wordnet as wn, stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path('outputs/wsd'); OUT.mkdir(parents=True,exist_ok=True)
for resource in ['punkt','punkt_tab','wordnet','omw-1.4','stopwords','averaged_perceptron_tagger_eng']: nltk.download(resource,quiet=True)
stop=set(stopwords.words('english')); lemmatizer=WordNetLemmatizer(); punkt=nltk.data.load('tokenizers/punkt/english.pickle')
def read(name):
    p=Path('wsd-data')/name
    if not p.exists(): p=Path(name)
    records=[]
    for line in p.open(encoding='utf8'):
        if not line.strip(): continue
        gold,entry,index,text=line.rstrip('\n').split('\t',3); tokens=text.split(); index=int(index)
        assert 0<=index<len(tokens)
        lemma,pos=entry.rsplit('.',1)
        records.append(dict(gold=gold,entry=entry,lemma=lemma,pos=pos,index=index,tokens=tokens,text=text))
    return records
train=read('wsd_train.txt'); blind=read('wsd_test_blind.txt')
print('Training:',len(train),'Blind:',len(blind),'Target entries:',len(set(r['entry'] for r in train)),flush=True)
assert all(r['gold']!='?' for r in train) and all(r['gold']=='?' for r in blind)
def wn_pos(tag): return {'N':'n','V':'v','J':'a','R':'r'}.get(tag[:1])
@lru_cache(maxsize=250000)
def lemma_word(word,pos): return lemmatizer.lemmatize(word,pos or 'n')
def words(text): return re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())
@lru_cache(maxsize=None)
def candidates(lemma,pos=None):
    # Preserve WordNet sense ordering and emit the key for the target lemma, not an arbitrary synonym.
    out=[]
    for syn in wn.synsets(lemma,pos=pos):
        for l in syn.lemmas():
            if l.name().lower()==lemma.lower(): out.append((l.key(),syn,l.count())); break
    return tuple(out)
@lru_cache(maxsize=None)
def syn_for_key(key):
    try: return wn.lemma_from_key(key).synset()
    except (nltk.corpus.reader.wordnet.WordNetError, KeyError, ValueError): return None

def segment(r):
    # Map sentence boundaries back to the original whitespace-token positions.
    tokens=r['tokens']; text=' '.join(tokens); starts=[]; offset=0
    for t in tokens: starts.append(offset); offset+=len(t)+1
    spans=list(punkt.span_tokenize(text)); bounds=[]
    for a,b in spans:
        lo=bisect.bisect_left(starts,a); hi=bisect.bisect_left(starts,b)
        if hi>lo: bounds.append((lo,hi))
    if not bounds: bounds=[(0,len(tokens))]
    return bounds

def prepare(records,split):
    # POS-tag each sentence in batches, preserving the original index.
    with (OUT/f'{split}_pos.jsonl').open('w',encoding='utf8') as f:
        for start in range(0,len(records),256):
            batch=records[start:start+256]; all_sents=[]; metadata=[]
            for r in batch:
                bounds=segment(r); metadata.append(bounds); all_sents.extend(r['tokens'][a:b] for a,b in bounds)
            tagged=nltk.pos_tag_sents(all_sents); cursor=0
            for r,bounds in zip(batch,metadata):
                tags=['']*len(r['tokens']); target_bounds=(0,len(tags)); target_sentence=0
                for j,(a,b) in enumerate(bounds):
                    tags[a:b]=[tag for _,tag in tagged[cursor]]; cursor+=1
                    if a<=r['index']<b: target_bounds=(a,b); target_sentence=j
                assert all(tags)
                r.update(tags=tags,bounds=bounds,target_bounds=target_bounds,target_sentence=target_sentence)
                f.write(json.dumps(dict(entry=r['entry'],gold=r['gold'],target_index=r['index'],sentences=[list(zip(r['tokens'][a:b],tags[a:b])) for a,b in bounds]),ensure_ascii=False)+'\n')
            if start%8192==0: print(split,'POS:',start,flush=True)
prepare(train,'train'); prepare(blind,'blind')
# First ten actual sentences, in file order (not ten multi-sentence records).
inventory=[]
for r in train:
    for a,b in r['bounds']:
        entries=[]
        for i in range(a,b):
            p=wn_pos(r['tags'][i]); token=r['tokens'][i]
            if not p or not words(token): continue
            base=lemma_word(token.lower(),p)
            senses=[dict(sense_key=key,synset=syn.name(),definition=syn.definition(),examples=syn.examples()) for key,syn,_ in candidates(base,p)]
            entries.append(dict(token=token,pos=r['tags'][i],lemma=base,senses=senses))
        inventory.append(dict(sentence=' '.join(r['tokens'][a:b]),content_words=entries))
        if len(inventory)==10: break
    if len(inventory)==10: break
(OUT/'first_10_sentence_senses.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2))

def normalize(text):
    # POS-aware normalization of glosses; cached at signature level.
    toks=words(text); return {lemma_word(w,wn_pos(t)) for w,t in nltk.pos_tag(toks) if w not in stop}
@lru_cache(maxsize=None)
def signature(syn,normalized,relations):
    text=syn.definition()
    if relations:
        related=syn.hypernyms()+syn.hyponyms()+syn.instance_hypernyms()+syn.instance_hyponyms()
        text+=' '+' '.join(s.definition() for s in related)
    return normalize(text) if normalized else set(words(text))

def context(r,normalized,expanded):
    a,b=r['target_bounds']
    if expanded:
        j=r['target_sentence']; a=r['bounds'][max(0,j-1)][0]; b=r['bounds'][min(len(r['bounds'])-1,j+1)][1]
    out=set()
    for i in range(a,b):
        if i==r['index']: continue
        for w in words(r['tokens'][i]):
            if normalized:
                if w in stop: continue
                w=lemma_word(w,wn_pos(r['tags'][i]))
            out.add(w)
    return out

def mfs(r):
    c=candidates(r['lemma'],r['pos']); return max(c,key=lambda x:x[2])[0] if c else None

def lesk(r,normalized=False,pos_filter=False,relations=False,expanded=False,details=False):
    c=candidates(r['lemma'],r['pos'] if pos_filter else None); ctx=context(r,normalized,expanded)
    rows=[]; best=None; best_score=-1
    # Ties resolved by WordNet ordering, including zero-overlap cases.
    for key,syn,count in c:
        overlap=ctx & signature(syn,normalized,relations); score=len(overlap)
        if details: rows.append(dict(key=key,gloss=syn.definition(),overlap=sorted(overlap),score=score))
        if score>best_score: best=key; best_score=score
    return (best,sorted(ctx),rows) if details else best

configs={'Basic Lesk':{},'Lesk + normalization':dict(normalized=True),'Lesk + normalization + POS':dict(normalized=True,pos_filter=True),'Improved Lesk':dict(normalized=True,pos_filter=True,relations=True),'Improved + neighboring sentences':dict(normalized=True,pos_filter=True,relations=True,expanded=True)}
def predict(records):
    pred={'MFS':[]}; pred.update({name:[] for name in configs})
    for i,r in enumerate(records):
        pred['MFS'].append(mfs(r))
        for name,cfg in configs.items(): pred[name].append(lesk(r,**cfg))
        if i%5000==0: print('Lesk predictions:',i,'/',len(records),flush=True)
    return pred
train_pred=predict(train); blind_pred=predict(blind)
# Fixed stratified holdout by entry and sense, keeping singleton senses in fitting data.
rng=random.Random(42); groups=defaultdict(list)
for i,r in enumerate(train): groups[(r['entry'],r['gold'])].append(i)
fit=[]; test=[]
for idx in groups.values():
    rng.shuffle(idx); n=min(len(idx)-1,max(1,round(.2*len(idx)))) if len(idx)>1 else 0
    test.extend(idx[:n]); fit.extend(idx[n:])
fit.sort(); test.sort(); assert not set(fit)&set(test)
# Exact text/target overlap is removed from the holdout to prevent duplicate leakage.
fit_keys={(train[i]['entry'],train[i]['index'],train[i]['text']) for i in fit}
old_n=len(test); test=[i for i in test if (train[i]['entry'],train[i]['index'],train[i]['text']) not in fit_keys]
print('Fit:',len(fit),'Holdout:',len(test),'Duplicate holdout removed:',old_n-len(test),flush=True)

def features(r):
    t=r['tokens']; tags=r['tags']; i=r['index']; a,b=r['target_bounds']; f=Counter()
    for j in range(a,b):
        if j==i: continue
        for w in words(t[j]):
            if w not in stop: f['bow='+lemma_word(w,wn_pos(tags[j]))]+=1
    for d in (-3,-2,-1,1,2,3):
        j=i+d
        if a<=j<b:
            f[f'w{d}='+t[j].lower()]+=1; f[f'p{d}='+tags[j]]+=1
    f['target_form='+t[i].lower()]+=1
    return dict(f)

def nb_predict(fitting,evaluation):
    by=defaultdict(list); ev=defaultdict(list)
    for r in fitting: by[r['entry']].append(r)
    for i,r in enumerate(evaluation): ev[r['entry']].append(i)
    out=[None]*len(evaluation)
    for entry,indices in ev.items():
        data=by[entry]
        if not data:
            for i in indices: out[i]=mfs(evaluation[i])
            continue
        vec=DictVectorizer(); x=vec.fit_transform([features(r) for r in data]); y=[r['gold'] for r in data]
        clf=MultinomialNB(alpha=1.0).fit(x,y)
        predictions=clf.predict(vec.transform([features(evaluation[i]) for i in indices]))
        for i,p in zip(indices,predictions): out[i]=str(p)
    return out
holdout=[train[i] for i in test]; hold_pred={name:[p[i] for i in test] for name,p in train_pred.items()}
hold_pred['Naive Bayes']=nb_predict([train[i] for i in fit],holdout)
blind_pred['Naive Bayes']=nb_predict(train,blind)

def metrics(records,predictions,split):
    gold=[r['gold'] for r in records]; rows=[]
    for name,pred in predictions.items():
        answered=sum(p is not None for p in pred); correct=sum(g==p for g,p in zip(gold,pred)); p=correct/answered if answered else 0; r=correct/len(gold); f=2*p*r/(p+r) if p+r else 0
        _,_,macro,_=precision_recall_fscore_support(gold,[x or '__ABSTAIN__' for x in pred],labels=sorted(set(gold)),average='macro',zero_division=0)
        rows.append(dict(split=split,method=name,total=len(gold),answered=answered,correct=correct,coverage=answered/len(gold),precision=p,recall=r,f1=f,accuracy=r,macro_f1_gold_senses=macro))
    return rows
metrics_df=pd.DataFrame(metrics(train,train_pred,'full_training')+metrics(holdout,hold_pred,'labelled_holdout'))
metrics_df.to_csv(OUT/'metrics.csv',index=False); print(metrics_df.to_string(index=False),flush=True)
def export(records,pred,name):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f); writer.writerow(['row_id','entry','target_index','target','gold',*pred])
        for i,r in enumerate(records): writer.writerow([i+1,r['entry'],r['index'],r['tokens'][r['index']],r['gold'],*(p[i] for p in pred.values())])
export(train,train_pred,'training_predictions.csv'); export(holdout,hold_pred,'holdout_predictions.csv'); export(blind,blind_pred,'blind_predictions.csv')
pd.DataFrame({'training_row_1based':[i+1 for i in test]}).to_csv(OUT/'holdout_indices.csv',index=False)
# Dataset audit and per-entry metrics.
audit=dict(train=len(train),blind=len(blind),target_entries=len(set(r['entry'] for r in train)),gold_senses=len(set(r['gold'] for r in train)),unresolvable_gold_keys=sum(syn_for_key(r['gold']) is None for r in train),gold_not_in_pos_candidates=sum(r['gold'] not in {k for k,_,_ in candidates(r['lemma'],r['pos'])} for r in train),fit=len(fit),holdout=len(test),duplicate_holdout_removed=old_n-len(test))
(OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2)); print(audit)
per=[]
for entry in sorted(set(r['entry'] for r in holdout)):
    ix=[i for i,r in enumerate(holdout) if r['entry']==entry]
    for name,p in hold_pred.items(): per.append(dict(entry=entry,method=name,support=len(ix),accuracy=sum(holdout[i]['gold']==p[i] for i in ix)/len(ix)))
pd.DataFrame(per).to_csv(OUT/'per_entry_holdout.csv',index=False)
# A worked example selected deterministically for positive basic-Lesk overlap.
for i,r in enumerate(train):
    key,ctx,rows=lesk(r,details=True)
    if len(rows)>1 and max(x['score'] for x in rows)>0 and key==r['gold']:
        a,b=r['target_bounds']; example=dict(row=i+1,entry=r['entry'],target=r['tokens'][r['index']],sentence=' '.join(r['tokens'][a:b]),gold=r['gold'],prediction=key,context_words=ctx,candidates=rows); break
else:
    r=train[0]; key,ctx,rows=lesk(r,details=True); example=dict(row=1,entry=r['entry'],sentence=r['text'],gold=r['gold'],prediction=key,context_words=ctx,candidates=rows)
(OUT/'worked_lesk_example.json').write_text(json.dumps(example,indent=2))
# Ten distinct target entries sampled from held-out data; human judgement remains to be filled.
sample_rng=random.Random(42); entry_groups=defaultdict(list)
for i,r in enumerate(holdout): entry_groups[r['entry']].append(i)
manual=[]
for entry in sample_rng.sample(sorted(entry_groups),min(10,len(entry_groups))):
    i=sample_rng.choice(entry_groups[entry]); r=holdout[i]; a,b=r['target_bounds']; row=dict(training_row=test[i]+1,entry=entry,target=r['tokens'][r['index']],sentence=' '.join(r['tokens'][a:b]),full_context=r['text'],gold=r['gold'])
    for name,key in [('gold',r['gold'])]+[(name,p[i]) for name,p in hold_pred.items()]:
        syn=syn_for_key(key) if key else None; row[name+'_key']=key; row[name+'_gloss']=syn.definition() if syn else ''; row[name+'_matches_gold']=key==r['gold']
    row['manual_intended_sense']=''; row['manual_linguistic_analysis']=''; manual.append(row)
pd.DataFrame(manual).to_csv(OUT/'manual_evaluation_10.csv',index=False)
ax=metrics_df.pivot(index='method',columns='split',values='f1').plot.barh(figsize=(10,6)); ax.set_xlabel('Micro F1'); ax.set_xlim(0,1); ax.figure.tight_layout(); ax.figure.savefig(OUT/'model_comparison.png',dpi=200); plt.close(ax.figure)
print('Part II complete.',flush=True)
