"""Cached AP1e-3 analysis and handoff; no model loading, fitting or forwarding."""
import argparse
import json
import os
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np
from run_forda_minirocket import ROOT,sha,save,real_data


def report(out,update_handoff=False):
    dest=ROOT/'reports/forda-ap-lr-20261015';dest.mkdir(exist_ok=True)
    cfg=json.loads((out/'config.json').read_text());state_path=out/'fit/state.json'
    trial_result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {'status':'partial','reason':'no_committed_trial_ending'}
    state=json.loads(state_path.read_text()) if state_path.exists() else None
    history=state['history'] if state else []
    old=ROOT/'outputs/forda-study-20261015/AP';old_result=json.loads((old/'result.json').read_text());old_history=old_result['history']
    controls=[]
    for p in sorted((out/'sessions').glob('*/control.json')):
        control=json.loads(p.read_text());stage_cfg=json.loads((p.parent/'config.json').read_text());assert sha(p.parent/'config.json')==control['config_sha256']
        assert stage_cfg['trial_config_sha256']==sha(out/'config.json') and stage_cfg['trial_output']==str(out)
        controls.append(control)
    seconds=sum(c['wall_seconds'] for c in controls);assert seconds<=3600 and len(controls)<=2
    result={'status':trial_result['status'],'reason':trial_result.get('reason'),'development_only':True,'official_test_scored':False,'supervised_seconds':seconds,'controls':controls,'completed_epochs':len(history),'history':history,'historical_AP_history':old_history,'common_epoch_contrasts':[{'epoch':a['epoch'],'AP1e3_training_cross_entropy':a['training_cross_entropy'],'AP1e4_training_cross_entropy':b['training_cross_entropy'],'AP1e3_development_cross_entropy':a['development_cross_entropy'],'AP1e4_development_cross_entropy':b['development_cross_entropy'],'AP1e3_development_accuracy':a['development_accuracy'],'AP1e4_development_accuracy':b['development_accuracy']} for a,b in zip(history,old_history)]}
    complete=trial_result['status']=='complete'
    verified={'complete':complete,'no_model_fit_or_forward':True,'committed_control_config_hashes_verified':True,'checkpoint_and_selected_prediction_verified':False}
    if complete:
        r=json.loads((out/'fit/result.json').read_text());assert r['status']=='complete' and state['status']=='complete' and all(c['status']=='complete' for c in controls)
        path=out/'fit/selected-predictions.npz';assert sha(path)==r['selected_predictions_sha256']
        raw,y,train,dev=real_data();p=np.load(path);np.testing.assert_array_equal(p['original_train_row'],dev);np.testing.assert_array_equal(p['labels'],y[dev]);probability=p['probabilities'];assert probability.shape==(721,2) and np.isfinite(probability).all();np.testing.assert_allclose(probability.sum(1),1,atol=1e-6)
        accuracy=float((probability.argmax(1)==y[dev]).mean());ce=float(-np.log(np.clip(probability[np.arange(721),y[dev]],1e-7,1)).mean());assert accuracy==r['development_accuracy'] and abs(ce-r['development_cross_entropy'])<1e-7
        for kind in ['checkpoint','variables']:assert sha(out/'fit'/r['selected_snapshot'][kind+'_file'])==r['selected_snapshot'][kind+'_sha256']
        selected=min(history,key=lambda row:row['development_cross_entropy']);assert selected['epoch']==r['best_epoch']
        result.update(best_epoch=r['best_epoch'],development_accuracy=accuracy,development_cross_entropy=ce,historical_AP_accuracy=old_result['development_accuracy'],historical_AP_cross_entropy=old_result['development_cross_entropy'],within_one_point_of_MiniRocket=accuracy>=.9306518723994452-.01)
        original=json.loads((ROOT/'reports/forda-study-20261015-verification.json').read_text())['evidence_sha256'];old_cache=old/'development-predictions.npz';assert sha(old_cache)==original[str(old_cache)]
        with np.load(old_cache) as previous:old_prediction=previous['probabilities'].argmax(1)
        result.update(predicted_class_counts=np.bincount(probability.argmax(1),minlength=2).tolist(),changed_decisions_vs_historical=int((probability.argmax(1)!=old_prediction).sum()),selected_class0_probability_range=[float(probability[:,0].min()),float(probability[:,0].max())],selected_CE_change=ce-old_result['development_cross_entropy'],first_training_CE=history[0]['training_cross_entropy'],last_training_CE=history[-1]['training_cross_entropy'])
        verified.update(checkpoint_and_selected_prediction_verified=True,canonical_ID_and_labels_verified=True,independent_metric_verified=True)
    save(dest/'results.json',result);save(dest/'verification.json',verified)
    text=['# AP learning-rate follow-up — October 15, 2026','',f"Scientific trial status: **{result['status']}**; {len(history)} completed epochs; {seconds:.2f}s committed supervised time. Reason: {result['reason'] or 'normal completed fit'}. A normally completed session can still leave a partial scientific trial.",'']
    if complete:text += [f"Selected epoch {result['best_epoch']}: development accuracy **{result['development_accuracy']:.3%}**, CE {result['development_cross_entropy']:.6f}. Historical AP1e-4: {result['historical_AP_accuracy']:.3%}, CE {result['historical_AP_cross_entropy']:.6f}.",'']
    else:text += ['Preserved checkpoints and available learning history are partial evidence; no selected completed-fit score is claimed.','']
    text += ['Fresh seed401; only learning rate changes1e-4→1e-3, with unchanged AP architecture/dropout, batch8, max50epochs, patience10, deterministic shuffle and minimum-development-CE selection. The unchanged pinned constructor and seed recreate initialization; historical raw initial tensors were not retained for direct comparison. The original run stays untouched.','',f"Common-epoch comparison covers {min(len(history),len(old_history))} epochs. Full training/development histories and per-epoch contrasts are in results.json; differing stopping points are retained. Training loss and development scores answer different questions.",'',(f"The completed higher-LR follow-up did not improve development performance: class counts {result['predicted_class_counts']}, changed decisions versus historical AP {result['changed_decisions_vs_historical']}, CE change {result['selected_CE_change']:+.9f}. Training CE {result['first_training_CE']:.6f}→{result['last_training_CE']:.6f}; the small-subset fitting gain did not transfer under this frozen recipe. Outputs are near the class prior with small probability variation, rather than exactly constant. Stop AP experimentation; emphasize the stronger FCN/MiniRocket references. This does not establish that attention cannot work." if complete else 'This partial run does not establish a full-data improvement.')+' Official TEST stays closed. The development split has already been exposed. No extra seed, grid, cap increase or final scoring is launched automatically.','', '[Protocol](../../docs/forda-ap-lr-followup.md) · [Verified temporal references](../forda-references-20261015/summary.md) · [Cached verification](verification.json) · [Histories and controls](results.json).']
    if history:
        os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/reference-report-mpl'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for label,rows in [('AP1e-4 historical',old_history),('AP1e-3 follow-up',history)]:
            epochs=[r['epoch'] for r in rows];axes[0].plot(epochs,[r['development_cross_entropy'] for r in rows],label=label);axes[1].plot(epochs,[100*r['development_accuracy'] for r in rows],label=label)
        for ax in axes:ax.set_xlabel('Completed epoch');ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[0].set_ylabel('Development cross entropy');axes[1].set_ylabel('Development accuracy (%)');fig.tight_layout()
        for ext in ['png','svg']:fig.savefig(dest/('learning-histories.'+ext),dpi=160)
        plt.close(fig);text += ['','![Complete available development histories](learning-histories.png)']
    (dest/'summary.md').write_text('\n'.join(text)+'\n')
    if update_handoff:
        handoff=ROOT.parent/'HANDOFF.md';body=handoff.read_text();header='## Latest AP follow-up ending — October 15\n\n';end='<!-- END AP FOLLOWUP ENDING -->\n'
        if header in body:body=body[:body.index(header)]+body[body.index(end)+len(end):]
        note=header+f"Trial `{out.relative_to(ROOT)}` is **{result['status']}**, {len(history)} completed epochs, {seconds:.2f}s committed wall. "
        if complete:note+=f"Selected epoch{result['best_epoch']}, development{result['development_accuracy']:.3%}, CE{result['development_cross_entropy']:.6f}. "
        else:note+=f"Reason `{result['reason']}`; preserve evidence and do not silently restart. "
        note+='The owned sequence has ended; no next experiment was launched. See [cached report](time-series-benchmark/reports/forda-ap-lr-20261015/summary.md). Official TEST remains closed; budget is cumulative, no reset. Verify current ledger/process identities before any next job.\n\n'+end
        first,rest=body.split('\n',1);handoff.write_text(first+'\n\n'+note+rest)
    print(json.dumps({k:v for k,v in result.items() if k not in ['history','historical_AP_history','common_epoch_contrasts','controls']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--update-handoff',action='store_true');args=p.parse_args();report(args.output.resolve(),args.update_handoff)
