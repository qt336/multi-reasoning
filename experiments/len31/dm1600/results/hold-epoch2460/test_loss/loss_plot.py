"""Render two fixed-test-set cross-entropy histories."""
import csv,hashlib,io,json,os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

def atomic(path,data):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_bytes(data)
    os.replace(temporary,path)

def render_history(root,state):
    rows=sorted(state.get('rows',[]),key=lambda r:r['epoch'])
    if not rows:
        return
    payload=json.dumps(rows,sort_keys=True).encode()
    digest=hashlib.sha256(payload).hexdigest()
    status=root/'test_loss_plot_status.json'
    if status.exists() and (root/'test_loss.png').exists() and (root/'test_loss.csv').exists():
        if json.loads(status.read_text()).get('history_sha256')==digest:
            return
    names={f.name for f in font_manager.fontManager.ttflist}
    selected=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','WenQuanYi Micro Hei','Droid Sans Fallback'] if f in names),'DejaVu Sans')
    plt.rcParams.update({'font.family':selected,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    figure,axes=plt.subplots(2,1,figsize=(12,8.2),sharex=True)
    figure.subplots_adjust(left=.10,right=.97,top=.81,bottom=.14,hspace=.30)
    figure.suptitle('dm1600 · Canonical 与 Noncanonical 测试 loss',fontsize=19,fontweight='bold',y=.97)
    figure.text(.5,.90,'同一 checkpoint · 各 10,000 条固定测试样本 · 平均交叉熵',ha='center',fontsize=12,color='#465763')
    epochs=[r['epoch'] for r in rows]
    for ax,key,label,color in [(axes[0],'test_canonical_loss','Canonical','#d46013'),(axes[1],'test_noncanonical_loss','Noncanonical','#088873')]:
        values=[r[key] for r in rows]
        ax.plot(epochs,values,color=color,marker='o',markersize=5,lw=1.8)
        ax.set_ylabel('交叉熵 loss',fontsize=11)
        ax.set_title(f'{label}    最新 {values[-1]:.4f}',loc='left',fontsize=13,color=color)
        ax.grid(axis='y',color='#e6ebef')
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        if len(rows)==1:
            ax.set_ylim(max(0,values[0]*.8),max(.02,values[0]*1.2))
    axes[-1].set_xlabel('Checkpoint epoch',fontsize=11)
    if len(rows)==1:
        axes[-1].set_xlim(epochs[0]-5,epochs[0]+5)
        axes[-1].set_xticks([epochs[0]-5,epochs[0],epochs[0]+5])
    else:
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.text(.10,.065,f'已记录 {len(rows)} 个 checkpoint，范围 {epochs[0]}–{epochs[-1]}。两幅图使用各自的纵轴范围。',fontsize=10,color='#465763')
    figure.text(.10,.027,'每 5 轮保存 checkpoint 后补算；显示实际测量点，连接相邻已测轮次。',fontsize=10,color='#465763')
    buffer=io.BytesIO()
    try:
        figure.savefig(buffer,format='png',dpi=160,facecolor='white')
    finally:
        plt.close(figure)
    fields=['epoch','test_canonical_loss','test_noncanonical_loss','canonical_accuracy','noncanonical_accuracy','canonical_n','noncanonical_n','checkpoint_sha256','evaluated_at']
    data=io.StringIO(newline='')
    writer=csv.DictWriter(data,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow(dict(epoch=r['epoch'],test_canonical_loss=r['test_canonical_loss'],test_noncanonical_loss=r['test_noncanonical_loss'],canonical_accuracy=r['groups']['test_canonical']['accuracy'],noncanonical_accuracy=r['groups']['test_noncanonical']['accuracy'],canonical_n=r['groups']['test_canonical']['n'],noncanonical_n=r['groups']['test_noncanonical']['n'],checkpoint_sha256=r['checkpoint_sha256'],evaluated_at=r['evaluated_at']))
    atomic(root/'test_loss.csv',data.getvalue().encode())
    atomic(root/'test_loss.png',buffer.getvalue())
    atomic(status,(json.dumps(dict(history_sha256=digest,points=len(rows),latest_epoch=epochs[-1],latest_canonical_loss=rows[-1]['test_canonical_loss'],latest_noncanonical_loss=rows[-1]['test_noncanonical_loss']),indent=2)+'\n').encode())

