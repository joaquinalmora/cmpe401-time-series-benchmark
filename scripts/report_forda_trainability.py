"""Verify and plot cached AP TRAIN diagnostic; never loads a model."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];out=root/'outputs/forda-trainability-20261015'
r=json.loads((out/'result.json').read_text());control=json.loads((out/'control.json').read_text());cfg=json.loads((out/'config.json').read_text())
assert control['status']=='complete' and r['status']=='complete' and not r['official_test_scored'] and not r['development_scored']
raw=np.loadtxt(root/'data/forda/FordA_TRAIN.tsv',delimiter='\t');subset=np.load(out/'subset.npz');ids=subset['original_train_row'];y=subset['labels'];assert len(set(ids))==32 and list(np.bincount(y))==[16,16]
np.testing.assert_array_equal(y,(raw[ids,0]==1).astype(int));assert len({c['initial_trainable_sha256'] for c in r['cells']})==1
checks=[];fig,axes=plt.subplots(1,2,figsize=(11,4))
for cell in r['cells']:
 folder=out/cell['name'];p=np.load(folder/'training-predictions.npz');np.testing.assert_array_equal(p['original_train_row'],ids);np.testing.assert_array_equal(p['labels'],y)
 probabilities=p['probabilities'];acc=float((probabilities.argmax(1)==y).mean());ce=float(-np.log(np.clip(probabilities[np.arange(32),y],1e-7,1)).mean())
 assert acc==cell['training_accuracy'] and abs(ce-cell['training_cross_entropy'])<1e-7
 for name,key in [('model.keras','checkpoint_sha256'),('training-predictions.npz','predictions_sha256')]:assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==cell[key]
 assert cell['checkpoint_reload_verified'] and cell['maximum_checkpoint_probability_difference']==0
 history=cell['history'];assert history[0]['update']==0 and history[-1]['update']==cell['optimizer_steps']
 assert all(a['update']<b['update'] for a,b in zip(history,history[1:]))
 if cell['gate_passed']:assert all(h['training_accuracy']<.95 for h in history[:-1])
 assert all(v==0 for v in cell['effective_dropout'].values()) if cell['dropout']=='off' else any(v>0 for v in cell['effective_dropout'].values())
 for ax,key in zip(axes,['training_accuracy','training_cross_entropy']):ax.plot([h['update'] for h in history],[h[key] for h in history],label=cell['name'])
 checks.append({'cell':cell['name'],'independent_training_accuracy':acc,'independent_cross_entropy':ce,'checkpoint_and_cache_hashes':True})
axes[0].axhline(.95,color='grey',linestyle='--',linewidth=1);axes[0].set_ylabel('Training accuracy on fixed 32 rows');axes[1].set_ylabel('Training cross entropy')
for ax in axes:ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
axes[1].legend(fontsize=7);fig.suptitle('AP trainability diagnostic — TRAIN only; each cell stops at first ≥95% check');fig.tight_layout()
figures=root/'reports/figures';figures.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(figures/f'forda-trainability-20261015.{ext}',dpi=160)
verification={'passed':True,'control_sha256':hashlib.sha256((out/'control.json').read_bytes()).hexdigest(),'config_sha256':hashlib.sha256((out/'config.json').read_bytes()).hexdigest(),'balanced_32_unique_original_train_rows_verified':True,'shared_initial_trainable_hash':r['cells'][0]['initial_trainable_sha256'],'cells':checks,'development_or_official_test_scored':False,'owned_supervisor_and_worker_exited':'verified separately using launch PID/create-time receipts','wall_seconds':control['wall_seconds'],'peak_tree_rss_bytes':control['peak_tree_rss_bytes']}
(root/'reports/forda-trainability-20261015-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
lines=['# FordA AP trainability diagnostic — October 15, 2026','','The AP architecture can fit the fixed balanced 32-example TRAIN subset at Adam 1e-3. At the original 1e-4 rate neither dropout condition reaches the prespecified ≥95% gate within 1,000 updates. This identifies learning-rate sensitivity, not improved generalization or attention-specific value.','','| Rate | Dropout | Updates | Correct / 32 | CE | Gate |','|---|---|---:|---:|---:|---|']
for c in r['cells']:lines.append(f"| {c['learning_rate']:g} | {c['dropout']} | {c['optimizer_steps']} | {round(c['training_accuracy']*32)} | {c['training_cross_entropy']:.5f} | {'pass' if c['gate_passed'] else 'fail'} |")
lines+=['',f"All four cells completed normally in {control['wall_seconds']:.2f}s, peak sampled worker-tree RSS {control['peak_tree_rss_bytes']/1e6:.1f}MB, CPU2. Initial trainable tensors match across cells. Every saved checkpoint reloads to identical cached predictions; independent checks reproduce subset IDs/labels, accuracy, CE and file hashes.",'','![TRAIN learning histories](figures/forda-trainability-20261015.png)','','The dropout-off high-rate cell reached its first passing check sooner. Terminal accuracies are not comparable fixed-budget outcomes: each cell stops at its first scheduled passing check. 500 batch-eight updates represent approximately 125 passes over these 32 examples; the historical full-data AP run stopped after 15 epochs. This small-set fit cannot explain the full-data result by itself, establish useful learned attention, or rank generalization. No development or official TEST was scored. Diagnostic weights will not be transferred.','','Astra recommends MiniRocket+ridge and a small CNN timing/trainability reference first, then at most one fresh AP experiment changing only learning rate to 1e-3 with original dropout, full-data shared protocol and a separate 3,600s cumulative cap if the shared batch budget permits. Verified continuation is required before splitting that fit into sessions; no new AP grid or official TEST reopening.','','[Frozen protocol](../docs/forda-trainability.md) · [Independent verification](forda-trainability-20261015-verification.json) · [Raw result](../outputs/forda-trainability-20261015/result.json) · [Resource receipt](../outputs/forda-trainability-20261015/control.json).']
(root/'reports/forda-trainability-2026-10-15.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'passed':True,'cells':checks,'wall_seconds':control['wall_seconds']}))
