"""Render standalone benchmark figures with the existing analysis environment."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm

# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generation.score_csv import MATRIX, read_rows

p=Path(__file__).resolve().parent
s=json.loads((p/'summary.json').read_text())
assert s['complete'],'Figures require all 465 valid trials'
names=['bf16','fp8','nvfp4'];colors={'bf16':'#475569','fp8':'#2563eb','nvfp4':'#059669'};budgets=[256,512,1024]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
fig,axes=plt.subplots(1,3,figsize=(13.5,4.2),layout='constrained')
for name in names:
    rows=[s['groups'][f'{name}_{b}'] for b in budgets]
    axes[0].plot(budgets,[r['median_seconds'] for r in rows],'-o',label=name.upper(),color=colors[name],lw=2)
    axes[1].plot(budgets,[r['mean_reasoning_tokens'] for r in rows],'-o',label=name.upper(),color=colors[name],lw=2)
axes[0].set(title='Latency (50 cases per point)',xlabel='Thinking-token budget',ylabel='Median request latency (s)',xticks=budgets)
axes[1].plot(budgets,budgets,'--',color='#cbd5e1',label='Budget ceiling')
axes[1].set(title='Actual thinking used',xlabel='Thinking-token budget',ylabel='Mean re-tokenized reasoning tokens',xticks=budgets)
for ax in axes[:2]:ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
bars=axes[2].bar([n.upper() for n in names],[s['memory'][n]['max_system_used_GiB'] for n in names],color=[colors[n] for n in names],width=.6)
axes[2].axhline(121.624,color='#dc2626',ls='--',lw=1,label='Visible shared memory')
for bar in bars:axes[2].text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{bar.get_height():.1f}',ha='center')
axes[2].set(title='Memory sampled during inference',ylabel='Peak total system used (GiB)',ylim=(0,130));axes[2].legend(fontsize=8)
fig.suptitle('Qwen3.8-27B | low effort | same 50 cases | concurrency 8 | 32k context',fontsize=12)
fig.savefig(p/'budget_performance.png',dpi=180);fig.savefig(p/'budget_performance.svg');plt.close(fig)
conds = [f'{name}_{budget}' for name in names for budget in budgets]
matrix = {}
for row in read_rows(p / 'scores_matrix.csv', MATRIX):
    matrix.setdefault(row['sample_number'], {})[row['condition']] = row.get('scores', {}).get('overall', np.nan)
values = np.array([[scores[condition] for condition in conds] for scores in matrix.values()])
agreement=np.array([[(values[:,i]==values[:,j]).mean() for j in range(9)] for i in range(9)])
labels=[f'{n.upper()} / {b}' for n in names for b in budgets]
fig,ax=plt.subplots(figsize=(9,7.6),layout='constrained');im=ax.imshow(agreement,vmin=0,vmax=1,cmap='Blues')
for i in range(9):
    for j in range(9):ax.text(j,i,f'{agreement[i,j]:.0%}',ha='center',va='center',color='white' if agreement[i,j]>.62 else '#172554',fontsize=9)
ax.set(xticks=range(9),yticks=range(9),xticklabels=labels,yticklabels=labels,title='Exact overall-score agreement on 50 paired cases\nAgreement measures consistency, not clinical correctness')
plt.setp(ax.get_xticklabels(),rotation=45,ha='right');fig.colorbar(im,ax=ax,label='Fraction with identical overall scores',shrink=.8)
fig.savefig(p/'overall_agreement.png',dpi=180);fig.savefig(p/'overall_agreement.svg');plt.close(fig)
cmap=ListedColormap(['#b91c1c','#f59e0b','#e2e8f0','#60a5fa','#1d4ed8']);norm=BoundaryNorm(np.arange(.5,6),5)
fig,ax=plt.subplots(figsize=(10,14.5),layout='constrained');im=ax.imshow(values,aspect='auto',cmap=cmap,norm=norm)
for i in range(50):
    for j in range(9):ax.text(j,i,str(values[i,j]),ha='center',va='center',fontsize=7,color='white' if values[i,j] in [1,5] else '#0f172a')
ax.set(xticks=range(9),xticklabels=labels,yticks=range(50),yticklabels=[f'{i:02d}' for i in range(1,51)],ylabel='Sample number (fixed random order)',title='All 50 overall scores: three precisions x three thinking budgets')
plt.setp(ax.get_xticklabels(),rotation=40,ha='right');fig.colorbar(im,ax=ax,ticks=[1,2,3,4,5],label='Overall score (1–5)',shrink=.4)
fig.savefig(p/'scores_heatmap.png',dpi=180);fig.savefig(p/'scores_heatmap.svg');plt.close(fig)
print('Saved six figure artifacts')
