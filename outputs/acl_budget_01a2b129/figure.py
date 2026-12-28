from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
X=Path(__file__).resolve().parent
rows=list(csv.DictReader((X/'counts.csv').open(encoding='utf-8-sig')))
mpl.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#bbc5ce'})
fig,axes=plt.subplots(2,2,figsize=(9.7,6.1))
fig.subplots_adjust(left=.075,right=.97,top=.81,bottom=.13,wspace=.17,hspace=.55)
for ax,(d,n,title,limits) in zip(axes.flat,[('OLiMPiC',407,'OLiMPiC   /   407 pages',(45,80)),('GrandStaff-LMX',10,'GrandStaff-LMX   /   10 excerpts',(15,50)),('DoReMi',10,'DoReMi   /   10 pages',(45,80)),('Kozeluh',10,'Koželuh   /   10 pages',(45,80))]):
 ax.set_title(title,loc='left',size=11,weight='bold',pad=8)
 ax.set_axisbelow(True);ax.grid(axis='y',color='#dfe6ed',linewidth=.8);ax.tick_params(length=0,pad=5)
 for model,c,marker in [('Zeus','#687688','s'),('CNN','#bf621e','^'),('Divisi','#007577','o')]:
  z=[r for r in rows if r['dataset']==d and r['test_units']==str(n) and r['model']==model]
  labels=[r['shots'] for r in z];values=[float(r['event_f1']) for r in z]
  assert len(values)==(5 if d=='Kozeluh' else 6)
  ax.plot(range(1,len(z)),values[1:],color=c,lw=2 if model=='Divisi' else 1.5)
  ax.plot(range(len(z)),values,marker=marker,ls='none',ms=6,color=c,label=model,mec='white',mew=.55)
 ax.axvline(.5,ls=':',color='#a4afb9')
 ax.set_xticks(range(len(labels)),labels);ax.set_ylim(limits);ax.set_xlim(-.28,len(labels)-.7)
fig.text(.075,.93,'Event-F1 (%) by target support size',size=16,weight='bold')
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.98),frameon=False,ncol=3,handletextpad=.25,columnspacing=1)
fig.text(.075,.045,'Support pages or excerpts (categorical). Zero uses four views for CNN and Divisi. Adaptation uses one view.',fontsize=9)
fig.text(.075,.017,'Top row: held-out works. Bottom row: other pages from test works. Each panel has a 35-point vertical range.',fontsize=9)
fig.savefig(X/'budget.pdf');fig.savefig(X/'budget.png',dpi=120)

