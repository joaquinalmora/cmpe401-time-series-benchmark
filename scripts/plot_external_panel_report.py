"""Plot cached external-panel summary only; no model or data loading."""
import argparse,json,os,tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'cmpe401-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--summary',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args();s=json.loads(a.summary.read_text())
    if s['status']!='complete' or s['completed']!=27 or s['test_scored']:raise ValueError('Requires complete27-fit development summary')
    destinations=[a.output.with_suffix('.png'),a.output.with_suffix('.pdf')]
    if any(p.exists() for p in destinations):raise ValueError('Plot exists; preserve evidence')
    methods=['M','MiniRocket','FCN'];colors=['#596579','#087f79','#ae5039'];datasets=['FordB','Wafer','ECG200'];fig,axes=plt.subplots(2,3,figsize=(12,7.2));fig.set_facecolor('white')
    for column,data in enumerate(datasets):
        groups=s['groups'][data];top,bottom=axes[:,column]
        for i,(method,color) in enumerate(zip(methods,colors,strict=True)):
            g=groups[method];rows=g['seed_results'];x=[i-.08,i,i+.08]
            if g['count']!=3:raise ValueError('Three seeds required for each method/task')
            top.errorbar(i,100*g['mean_balanced_accuracy'],yerr=100*g['sample_sd_balanced_accuracy'],fmt='D',color=color,capsize=5,markersize=7,zorder=3)
            top.scatter(x,[100*r['development']['balanced_accuracy'] for r in rows],color=color,s=24,alpha=.7,zorder=4)
            bottom.bar(i,g['median_worker_wall_seconds'],color=color,alpha=.22,width=.55)
            bottom.scatter(x,[r['wall_seconds'] for r in rows],color=color,s=28,zorder=3)
        top.set_title(f"{data} · development n={groups['M']['seed_results'][0]['development_count']}",fontsize=12,pad=12)
        top.set_ylim(0,103);top.set_yticks([0,25,50,75,100]);bottom.set_yscale('log')
        for axis in [top,bottom]:
            axis.set_xticks(range(3),methods);axis.set_xlim(-.5,2.5);axis.grid(axis='y',color='#dde2e5',linewidth=.6);axis.set_axisbelow(True);axis.spines[['top','right']].set_visible(False);axis.spines[['left','bottom']].set_color('#b8c0c5');axis.tick_params(labelsize=9)
        if column==0:top.set_ylabel('Balanced accuracy (%)');bottom.set_ylabel('Full worker wall time (seconds, log scale)')
    fig.suptitle('External time-series panel · three seeds on fixed TRAIN/development splits',fontsize=15,y=.98)
    fig.text(.5,.025,'Top: seed points and mean ± sample SD (not confidence intervals). Bottom: seed points and median wall time.\nFull worker cost includes imports/compilation, fitting, predictions, serialization and reload. All official TEST sets remain closed.',ha='center',fontsize=9,color='#45515a')
    fig.tight_layout(rect=(0,.09,1,.94));a.output.parent.mkdir(parents=True,exist_ok=True)
    for path in destinations:fig.savefig(path,dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig);print(json.dumps(dict(status='plotted_cached_only',files=list(map(str,destinations)))))

if __name__=='__main__':main()
