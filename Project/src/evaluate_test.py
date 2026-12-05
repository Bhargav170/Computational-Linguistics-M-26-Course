import csv,json,random
from pathlib import Path
from collections import Counter,defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
import argparse

parser = argparse.ArgumentParser(description="Evaluate three TF-IDF models on two GoEmotions test sets.")
parser.add_argument("--train", type=Path, default=Path("data/processed/goemotions/train.csv"))
parser.add_argument("--test", type=Path, default=Path("data/processed/goemotions/test.csv"))
parser.add_argument("--balanced", type=Path, default=Path("data/goemotions_test_balanced.csv"))
parser.add_argument("--output", type=Path, default=Path("outputs/goemotions_v2/test/results.json"))
args = parser.parse_args()
labels = ["Joy", "Anger", "Disgust", "Sadness", "Fear", "Surprise", "Neutral"]

def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

train = [(r["text"], r["label"]) for r in read_rows(args.train)]
test = read_rows(args.test)
balanced = read_rows(args.balanced)
assert len(train) == 39555 and len(test) == 4968
assert Counter(r["label"] for r in balanced) == {label: 1863 for label in labels}
args.output.parent.mkdir(parents=True, exist_ok=True)

rng=random.Random(42)
def extra(items,key):
    by=defaultdict(list)
    for row in items: by[key(row)].append(row)
    target=max(map(len,by.values()))
    return [row for label in labels for row in rng.choices(by[label],k=target-len(by[label]))]
rng.seed(42)
indices=list(range(len(train)))
ros=indices+extra(indices,lambda i:train[i][1])
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=100000,sublinear_tf=True,token_pattern=r"(?u)\b\w+(?:['’]\w+)*\b|[^\w\s]")
x=v.fit_transform([t for t,_ in train]);y=[l for _,l in train]
sets={k:([r['label'] for r in rows],v.transform([r['text'] for r in rows])) for k,rows in [('original_test',test),('resampled_test',balanced)]}
results={'label_order':labels,'test_counts':dict(Counter(x['label'] for x in balanced)),'method':'test resampling with replacement, seed 42','models':{}}
for name,c,weight,ix in [('original',10,None,indices),('weighted',10,'balanced',indices),('oversampled_training',1,None,ros)]:
    with threadpool_limits(limits=4):
        model=LogisticRegression(C=c,class_weight=weight,max_iter=2000).fit(x[ix],[y[i] for i in ix])
    results['models'][name]={}
    for split,(gold,features) in sets.items():
        pred=model.predict(features)
        report=classification_report(gold,pred,labels=labels,output_dict=True,zero_division=0)
        results['models'][name][split]={'report':report,'confusion_matrix':confusion_matrix(gold,pred,labels=labels).tolist()}
        print(name,split,report['accuracy'],report['macro avg']['f1-score'],flush=True)
    args.output.write_text(json.dumps(results, indent=2), encoding='utf-8')
