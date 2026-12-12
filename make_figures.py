import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']='DejaVu Serif'
R=json.load(open('results/results.json'))
# workflow
fig,ax=plt.subplots(figsize=(10,3.2)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,3.2)
steps=['OSACT5 tweets\n(train 8,887 /\ntest 1,270)','Pre-processing\n(remove @USER, URL,\ndiacritics; normalise\nletters; elongation)','Feature\nextraction\n(TF-IDF word 1-2,\nchar 2-5 grams)','Model training\n(NB, LR, SVM;\nC tuned on 10%\nvalidation split)','Evaluation\n(Macro-F1, P, R,\nconfusion matrix,\nerror analysis)']
x=0.1
for i,s in enumerate(steps):
    ax.add_patch(FancyBboxPatch((x,0.9),1.7,1.6,boxstyle='round,pad=0.05',fc='#E8EEF7',ec='#2F5597',lw=1.4))
    ax.text(x+0.85,1.7,s,ha='center',va='center',fontsize=8.5)
    if i<4: ax.annotate('',xy=(x+2.0,1.7),xytext=(x+1.78,1.7),arrowprops=dict(arrowstyle='->',lw=1.6,color='#2F5597'))
    x+=2.0
ax.text(5,0.35,'Literature comparison: our baselines are placed beside transformer results reported in published studies (AraBERT, MARBERT, mBERT, XLM-R).',ha='center',fontsize=8.5,style='italic')
plt.tight_layout(); plt.savefig('figures/workflow.png',dpi=200); plt.close()
# bar chart
names=['Majority class','Naive Bayes (word TF-IDF)','Logistic Regression (word TF-IDF)','Linear SVM (word TF-IDF)','Linear SVM (char 2-5 TF-IDF)','Linear SVM (word + char TF-IDF)']
short=['Majority','NB\n(word)','LR\n(word)','SVM\n(word)','SVM\n(char)','SVM\n(word+char)']
get=lambda t,n:[r for r in R if r['task']==t and r['model']==n][0]['macro_f1']
import numpy as np
xs=np.arange(len(names)); w=0.38
fig,ax=plt.subplots(figsize=(8,3.8))
a=[get('A_offensive',n) for n in names]; b=[get('B_hate',n) for n in names]
b1=ax.bar(xs-w/2,a,w,label='Subtask A: Offensive',color='#2F5597'); b2=ax.bar(xs+w/2,b,w,label='Subtask B: Hate speech',color='#C55A11')
for bars in (b1,b2):
    for r in bars: ax.text(r.get_x()+r.get_width()/2,r.get_height()+0.01,f'{r.get_height():.3f}',ha='center',fontsize=7.5)
ax.set_xticks(xs); ax.set_xticklabels(short,fontsize=8.5); ax.set_ylim(0,0.9); ax.set_ylabel('Macro-F1 (test)')
ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,fontsize=8.5,loc='upper left')
plt.tight_layout(); plt.savefig('figures/macro_f1.png',dpi=200); plt.close()
# confusion matrices
fig,axs=plt.subplots(1,2,figsize=(7.5,3.2))
for ax,(t,n,lab) in zip(axs,[('A_offensive','Linear SVM (word + char TF-IDF)',['NOT_OFF','OFF']),('B_hate','Linear SVM (char 2-5 TF-IDF)',['NOT_HS','HS'])]):
    cm=np.array([r for r in R if r['task']==t and r['model']==n][0]['cm'])
    ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2): ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=11)
    ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_xticklabels(lab); ax.set_yticklabels(lab)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(('(a) Offensive: '+'SVM word+char') if t[0]=='A' else '(b) Hate: SVM char',fontsize=9)
plt.tight_layout(); plt.savefig('figures/confusion.png',dpi=200); plt.close()
print('ok')
