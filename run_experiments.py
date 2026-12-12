"""Arabic hate speech / offensive language detection: classical baselines on OSACT5 (OSACT 2022).

Usage:  python run_experiments.py --data_dir data --out_dir results
Expects data/OSACT2022-sharedTask-train.txt and data/OSACT2022-sharedTask-dev.txt
(tab-separated: id, text, OFF label, HS label, VLG label, VIO label).
"""
import argparse, csv, json, os, re, time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SEED = 42

# ---------------- preprocessing ----------------
DIACRITICS = re.compile(r'[ؗ-ًؚ-ْٰ]')
def normalize(t: str) -> str:
    t = t.replace('<LF>', ' ')
    t = re.sub(r'@USER', ' ', t)
    t = re.sub(r'URL|https?://\S+', ' ', t)
    t = DIACRITICS.sub('', t)
    t = t.replace('ـ', '')                       # tatweel
    t = re.sub('[إأآا]', 'ا', t)                       # alef forms
    t = t.replace('ى', 'ي').replace('ة', 'ه')           # yaa / taa marbuta
    t = re.sub(r'(.)\1{2,}', r'\1\1', t)              # elongation: keep max 2 repeats
    t = re.sub(r'[A-Za-z0-9_#]+', lambda m: m.group(0).replace('_', ' '), t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def load(path):
    d = pd.read_csv(path, sep='\t', header=None, quoting=csv.QUOTE_NONE,
                    names=['id', 'text', 'off', 'hs', 'vlg', 'vio'])
    d['clean'] = d['text'].astype(str).map(normalize)
    d['y_off'] = (d['off'] == 'OFF').astype(int)
    d['y_hs'] = (d['hs'] != 'NOT_HS').astype(int)
    return d

# ---------------- models ----------------
def word_vec():
    return TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2, sublinear_tf=True)
def char_vec():
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000)

def models(balanced):
    cw = 'balanced' if balanced else None
    return {
        'Majority class': (lambda C: Pipeline([('v', word_vec()), ('clf', DummyClassifier(strategy='most_frequent'))]), [1.0]),
        'Naive Bayes (word TF-IDF)': (lambda a: Pipeline([('v', word_vec()), ('clf', MultinomialNB(alpha=a))]), [0.05, 0.1, 0.3, 1.0]),
        'Logistic Regression (word TF-IDF)': (lambda C: Pipeline([('v', word_vec()), ('clf', LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=SEED))]), [1, 3, 10, 30]),
        'Linear SVM (word TF-IDF)': (lambda C: Pipeline([('v', word_vec()), ('clf', LinearSVC(C=C, class_weight=cw, random_state=SEED))]), [0.1, 0.3, 1, 3]),
        'Linear SVM (char 2-5 TF-IDF)': (lambda C: Pipeline([('v', char_vec()), ('clf', LinearSVC(C=C, class_weight=cw, random_state=SEED))]), [0.1, 0.3, 1, 3]),
        'Linear SVM (word + char TF-IDF)': (lambda C: Pipeline([('v', FeatureUnion([('w', word_vec()), ('c', char_vec())])), ('clf', LinearSVC(C=C, class_weight=cw, random_state=SEED))]), [0.1, 0.3, 1, 3]),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data'); ap.add_argument('--out_dir', default='results')
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    train_full = load(os.path.join(a.data_dir, 'OSACT2022-sharedTask-train.txt'))
    test = load(os.path.join(a.data_dir, 'OSACT2022-sharedTask-dev.txt'))   # official dev set used as held-out test
    results, preds = [], {}
    for task, ycol in [('A_offensive', 'y_off'), ('B_hate', 'y_hs')]:
        tr, va = train_test_split(train_full, test_size=0.1, stratify=train_full[ycol], random_state=SEED)
        for name, (make, grid) in models(balanced=True).items():
            # tune the single hyper-parameter on the validation split (Macro-F1)
            best = None
            for g in grid:
                m = make(g).fit(tr['clean'], tr[ycol])
                f = f1_score(va[ycol], m.predict(va['clean']), average='macro')
                if best is None or f > best[1]: best = (g, f)
            t0 = time.time()
            m = make(best[0]).fit(train_full['clean'], train_full[ycol])     # refit on full training set
            train_time = time.time() - t0
            p = m.predict(test['clean'])
            rep = classification_report(test[ycol], p, output_dict=True, zero_division=0)
            row = dict(task=task, model=name, param=best[0], val_macro_f1=round(best[1], 4),
                       accuracy=round(accuracy_score(test[ycol], p), 4),
                       macro_f1=round(f1_score(test[ycol], p, average='macro'), 4),
                       pos_precision=round(rep['1']['precision'], 4), pos_recall=round(rep['1']['recall'], 4),
                       pos_f1=round(rep['1']['f1-score'], 4), train_seconds=round(train_time, 2),
                       cm=confusion_matrix(test[ycol], p).tolist())
            print(row); results.append(row); preds[(task, name)] = p
    pd.DataFrame(results).to_csv(os.path.join(a.out_dir, 'results.csv'), index=False)
    json.dump(results, open(os.path.join(a.out_dir, 'results.json'), 'w'), ensure_ascii=False, indent=1)
    # save predictions of best model per task for error analysis
    for task, ycol in [('A_offensive', 'y_off'), ('B_hate', 'y_hs')]:
        best = max([r for r in results if r['task'] == task], key=lambda r: r['macro_f1'])
        out = test[['id', 'text', 'off', 'hs', ycol]].copy(); out['pred'] = preds[(task, best['model'])]
        out.to_csv(os.path.join(a.out_dir, f'predictions_{task}.csv'), index=False)
    # dataset statistics
    stats = {s: dict(n=len(d), off=int(d['y_off'].sum()), hs=int(d['y_hs'].sum()),
                     hs_types=d['hs'].value_counts().to_dict()) for s, d in [('train', train_full), ('test(dev)', test)]}
    json.dump(stats, open(os.path.join(a.out_dir, 'dataset_stats.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
