import re, html, time, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import nltk
from scipy.sparse import coo_matrix, csr_matrix, save_npz
from scipy.sparse.linalg import svds
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('outputs/embeddings'); OUT.mkdir(parents=True, exist_ok=True)
nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)
df = pd.read_csv('train.csv')
assert not df.Description.isna().any()
print('Dataset:', df.shape, '\nMissing:', df.isna().sum().to_dict(), '\nClasses:', df['Class Index'].value_counts().to_dict(), flush=True)
sentences = []
for text in df.Description:
    for s in nltk.sent_tokenize(html.unescape(text.replace('\\', ' ')).replace('’', "'")):
        tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower())
        if tokens: sentences.append(tokens)
counts = Counter(w for s in sentences for w in s)
vocab = sorted(counts); ids = {w:i for i,w in enumerate(vocab)}
lengths = np.array(list(map(len,sentences)))
stats = dict(descriptions=len(df), unique_descriptions=int(df.Description.nunique()), duplicate_descriptions=int(df.Description.duplicated().sum()), sentences=len(sentences), tokens=int(lengths.sum()), vocabulary=len(vocab), mean_sentence_length=float(lengths.mean()), min_sentence_length=int(lengths.min()), max_sentence_length=int(lengths.max()), type_token_ratio=len(vocab)/int(lengths.sum()), hapax=sum(c==1 for c in counts.values()))
print(json.dumps(stats, indent=2), flush=True)
(OUT/'corpus_statistics.json').write_text(json.dumps(stats,indent=2))
pd.DataFrame([(w,counts[w]) for w in vocab],columns=['word','frequency']).to_csv(OUT/'vocabulary.csv',index=False)
top = pd.DataFrame(counts.most_common(20),columns=['word','frequency'])
print(top.to_string(index=False))
plt.figure(figsize=(9,6)); plt.barh(top.word[::-1],top.frequency[::-1]); plt.xlabel('Frequency'); plt.title('Top 20 words'); plt.tight_layout(); plt.savefig(OUT/'word_frequency.png',dpi=200); plt.close()
f=np.array(sorted(counts.values(),reverse=True)); r=np.arange(1,len(f)+1)
plt.figure(); plt.loglog(r,f,label='Observed'); plt.loglog(r,f[0]/r,'--',label='1/r reference'); plt.xlabel('Rank'); plt.ylabel('Frequency'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'zipf.png',dpi=200); plt.close()
encoded=[np.array([ids[w] for w in s],dtype=np.int32) for s in sentences]
# Build symmetric matrices from unordered position pairs, retaining repeated-word diagonal counts.
def build(window):
    m=csr_matrix((len(vocab),len(vocab)),dtype=np.float64)
    for start in range(0,len(encoded),10000):
        left=[]; right=[]
        for s in encoded[start:start+10000]:
            for d in range(1,min(window+1,len(s))):
                left.append(s[:-d]); right.append(s[d:])
        if not left: continue
        a=np.concatenate(left); b=np.concatenate(right)
        batch=coo_matrix((np.ones(len(a)),(a,b)),shape=m.shape).tocsr()
        m=m+batch+batch.T
    return m
pairs=[('buy','purchase','synonym'),('good','bad','antonym'),('dog','animal','hyponym'),('stock','market','association'),('football','inflation','unrelated')]
assert all(a in ids and b in ids for a,b,_ in pairs), 'A selected word is absent; inspect vocabulary.'
selected=[w for w in ['market','stock','bank','money','oil','price','team','game','win','player'] if w in ids]
sel=[ids[w] for w in selected]; results=[]; matrix_stats=[]; neighbors=[]; previous=None
for w in (2,5):
    print('Building window',w,flush=True); start=time.perf_counter(); m=build(w)
    elapsed=time.perf_counter()-start
    expected=int(2*sum(np.maximum(lengths-d,0).sum() for d in range(1,w+1)))
    assert m.sum()==expected and (m!=m.T).nnz==0 and np.all(m.data>=0)
    if previous is not None: assert np.all((m-previous).data>=0)
    previous=m
    save_npz(OUT/f'cooccurrence_w{w}.npz',m)
    sub=m[sel,:][:,sel].toarray(); pd.DataFrame(sub,index=selected,columns=selected).to_csv(OUT/f'submatrix_w{w}.csv')
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(np.log1p(sub),cmap='Blues'); ax.set_xticks(range(len(sel)),selected,rotation=45,ha='right'); ax.set_yticks(range(len(sel)),selected)
    for i in range(len(sel)):
        for j in range(len(sel)): ax.text(j,i,str(int(sub[i,j])),ha='center',va='center',fontsize=8,color='white' if np.log1p(sub[i,j])>0.6*np.log1p(sub.max()) else 'black')
    fig.colorbar(im,ax=ax,label='log(1 + count)'); ax.set_title(f'Window {w}'); fig.tight_layout(); fig.savefig(OUT/f'heatmap_w{w}.png',dpi=200); plt.close(fig)
    k=min(100,len(vocab)-1); print('Running SVD',w,flush=True); t=time.perf_counter()
    u,s,vt=svds(m,k=k,random_state=42); order=np.argsort(s)[::-1]; u=u[:,order]; s=s[order]; vt=vt[order]
    residual=np.linalg.norm(m@vt.T-u*s)/max(np.linalg.norm(s),1e-15)
    energy=float(np.sum(s*s)/np.dot(m.data,m.data))
    matrix_stats.append(dict(window=w,vocabulary=len(vocab),nonzero=m.nnz,total_cooccurrences=expected,density_pct=100*m.nnz/(len(vocab)**2),sparsity_pct=100*(1-m.nnz/(len(vocab)**2)),csr_mib=(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes)/2**20,build_seconds=elapsed,svd_seconds=time.perf_counter()-t,dimensions=k,retained_squared_energy=energy,svd_relative_residual=float(residual)))
    np.save(OUT/f'embeddings_w{w}.npy',u); np.save(OUT/f'singular_values_w{w}.npy',s)
    norms=np.linalg.norm(u,axis=1); z=np.divide(u,norms[:,None],out=np.zeros_like(u),where=norms[:,None]>1e-15)
    for a,b,rel in pairs:
        score=float(z[ids[a]]@z[ids[b]]) if min(norms[ids[a]],norms[ids[b]])>1e-15 else np.nan
        results.append(dict(window=w,word1=a,word2=b,relationship=rel,frequency1=counts[a],frequency2=counts[b],cosine=score))
    for a in ['market','bank','football','good','buy']:
        if a not in ids: continue
        scores=z@z[ids[a]]; scores[ids[a]]=-np.inf
        scores[np.array([counts[v]<5 for v in vocab])]=-np.inf
        for j in np.argsort(scores)[-5:][::-1]: neighbors.append(dict(window=w,target=a,neighbor=vocab[j],cosine=float(scores[j])))
    print(matrix_stats[-1],flush=True)
res=pd.DataFrame(results); ms=pd.DataFrame(matrix_stats)
ms.to_csv(OUT/'matrix_statistics.csv',index=False); res.to_csv(OUT/'similarities.csv',index=False); pd.DataFrame(neighbors).to_csv(OUT/'neighbors.csv',index=False)
print(ms.to_string(index=False)); print(res.to_string(index=False))
fig,ax=plt.subplots()
for w in (2,5): ax.semilogy(np.arange(1,k+1),np.load(OUT/f'singular_values_w{w}.npy'),label=f'Window {w}')
ax.set(xlabel='Rank',ylabel='Singular value'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'singular_values.png',dpi=200); plt.close(fig)
pivot=res.assign(pair=res.word1+' / '+res.word2).pivot(index='pair',columns='window',values='cosine'); ax=pivot.plot.bar(rot=20,figsize=(9,5)); ax.set_ylabel('Cosine similarity'); ax.axhline(0,color='black',lw=.6); ax.figure.tight_layout(); ax.figure.savefig(OUT/'similarities.png',dpi=200); plt.close(ax.figure)
print('Part I complete.',flush=True)
