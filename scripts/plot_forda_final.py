"""Plot frozen cached final metrics without data loading or model inference."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();data=json.loads(args.metrics.read_text());assert data['complete'] and not data['qa']
    rows=data['models'];names=[r['name'] for r in rows];values=np.array([r['accuracy'] for r in rows]);intervals=np.array([r['wilson95'] for r in rows])
    candidate=next(r for r in rows if r['name']==data['candidate'])
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
    colors=['#76539b' if r['name']==data['candidate'] else '#537d92' if r['name']=='A' else '#9aa7af' for r in rows]
    axes[0].bar(np.arange(len(rows)),values,color=colors,width=.67)
    axes[0].errorbar(np.arange(len(rows)),values,yerr=np.array([values-intervals[:,0],intervals[:,1]-values]),fmt='none',ecolor='#333333',capsize=3)
    for i,value in enumerate(values):axes[0].text(i,intervals[i,1]+.012,f'{value:.2%}',ha='center',fontsize=9)
    axes[0].set_xticks(np.arange(len(rows)),['M','P','A','AP','Original','Majority']);axes[0].set_ylim(0,1);axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].set_ylabel('TEST accuracy');axes[0].set_title('Frozen checkpoints, conditional 95% Wilson intervals');axes[0].grid(axis='y',alpha=.17);axes[0].set_axisbelow(True)
    confusion=np.array(candidate['confusion_matrix']);axes[1].imshow(confusion,cmap='Blues',vmin=0,vmax=confusion.max())
    for i in range(2):
        for j in range(2):axes[1].text(j,i,str(confusion[i,j]),ha='center',va='center',color='white' if confusion[i,j]>.55*confusion.max() else '#172530',fontsize=15)
    axes[1].set(xticks=[0,1],yticks=[0,1],xlabel='Predicted class',ylabel='True class',title=f"Dev-selected {data['candidate']}: {candidate['correct']}/{candidate['count']} correct")
    fig.suptitle('FordA official TEST — one frozen assessment, single seed',fontsize=14)
    args.output.mkdir(exist_ok=True,parents=True)
    for suffix in ['png','svg']:
        target=args.output/f'forda-final-20261015.{suffix}';assert not target.exists(),'Preserve existing figure';fig.savefig(target,dpi=180)
    plt.close(fig)
    receipt={'metrics_sha256':hashlib.sha256(args.metrics.read_bytes()).hexdigest(),'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'figures':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('forda-final-20261015.*')},'model_calls':0}
    (args.output/'forda-final-20261015-plot.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
