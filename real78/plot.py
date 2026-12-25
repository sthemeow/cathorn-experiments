import json,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.font_manager as fm
f='../sim76/t/font.ttc';fm.fontManager.addfont(f);plt.rcParams.update({'font.family':fm.FontProperties(fname=f).get_name(),'axes.unicode_minus':False,'font.size':12,'axes.labelcolor':'#555','xtick.color':'#555','ytick.color':'#555'})
S=json.load(open('g/stats.json'))['seq'];X=[1,2,4,8];fig,ax=plt.subplots(figsize=(8.6,4.3),dpi=150)
for k,m,c,n,dy in(('g35/all','median','#8a94a3','逐帧估计取中位数',6),('g35/all','fuse','#0b7a6b','多帧轮廓一起拟合',-15),('ref/all','fuse','#c77700','多帧拟合，换成参考掩码',6)):
 y=[S[k][f'{m}{i}']['med'] for i in X];ax.plot(X,y,'-o',color=c,lw=2.2,ms=6)
 for a,b in zip(X,y):
  if a>1 or m!='median':ax.annotate(f'{b:.1f}',(a,b),(0,dy),textcoords='offset points',ha='center',color=c,fontsize=11)
 ax.annotate(n,(8,y[-1]),(12,0),textcoords='offset points',va='center',color=c)
ax.set_xscale('log',base=2);ax.set_xticks(X,[f'{i} 帧' for i in X]);ax.set_xlim(.9,17);ax.set_ylim(0,10.5);ax.set_ylabel('三维误差中位数（mm）');ax.grid(axis='y',color='#e6e6e6')
[p.set_visible(False) for p in ax.spines.values()];ax.tick_params(length=0);fig.tight_layout();fig.savefig('g/chart.png')
