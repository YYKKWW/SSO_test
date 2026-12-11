"""Build the December projection review from checked scalar exports, without cluster access."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager

ROOT = Path(__file__).resolve().parents[2] / "docs/experiments"
OUT = ROOT / "projection_review_20261211"
OLD = ROOT / "mcsd_architecture_angles_20261209"
RUNS = {r["job"]:r for r in json.loads((OUT/"runs.json").read_text())}
PAIRS = [(4545791,4545792),(4573789,4573790),(4566405,4566406),(4573700,4573701)]
INK, MUTED, BLUE, RED, GREEN = "#142a39","#476071","#2167a1","#bc4527","#087d6d"
available={f.name for f in fontManager.ttflist}
fonts=[n for n in ("Arial","Arial Unicode MS","Noto Sans CJK SC","Hiragino Sans GB","DejaVu Sans") if n in available]
plt.rcParams.update({"font.family":fonts[:2] if "Arial Unicode MS" in available else fonts,
                     "axes.unicode_minus":False,"pdf.fonttype":42,"text.color":INK,"axes.edgecolor":"#9aaab6",
                     "axes.spines.right":False,"axes.spines.top":False,"xtick.color":MUTED,"ytick.color":MUTED})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def label(x,y,text,size=13,color=INK,bold=False,align="left"):
    return fig.text(x,y,text,fontsize=size,color=color,weight="bold" if bold else "normal",
                    va="center",ha=align,linespacing=1.48)


def line(y,x=.055,end=.945,col="#cbd7dd"):
    fig.add_artist(Line2D([x,end],[y,y],transform=fig.transFigure,color=col,lw=.85))


def page(n,section,title,sub):
    global fig
    fig=plt.figure(figsize=(13,8))
    label(.055,.949,"MCSD   /   "+section,11,GREEN,True)
    label(.945,.949,"2026.12.11     /     %02d"%(n,),11,MUTED,align="right")
    line(.915)
    label(.055,.85,title,23,INK,True)
    label(.055,.785,sub,13,MUTED)


def finish(pdf,foot):
    line(.065)
    label(.055,.035,foot,9.6,MUTED)
    fig.canvas.draw()
    for t in fig.texts:
        box=t.get_window_extent()
        if box.x0<0 or box.x1>fig.bbox.width or box.y0<0:
            raise ValueError(t.get_text())
    pdf.savefig(fig)
    plt.close(fig)


def table(x,y,w,heights,rows,fs=13):
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            label(x+sum(w[:j])+.006,y-i*heights,value,fs if i else fs-1,
                  GREEN if not i else INK,not i)
        line(y-(i+.5)*heights,x,x+sum(w))


def axis(rect,title):
    ax=fig.add_axes(rect)
    ax.set_title(title,loc="left",fontsize=13,pad=11,color=INK)
    ax.grid(axis="y",alpha=.24)
    ax.set_axisbelow(True)
    return ax


def saveplot(name):
    fig.savefig(OUT/name,dpi=160)


with PdfPages(OUT/"MCSD_review.pdf",metadata={"Title":"MCSD：早期谱集中、前投影与训练表现"}) as pdf:
    page(1,"研究结论","前投影的角度尖峰可以复现，但不能单独解释最终损失",
         "Frobenius 球面  /  width 256  /  28 层  /  每组约 3B tokens  /  两种架构，各两个随机种子")
    rows=[["架构","Seed","无前投影 A","全前投影 B","最终 B − A","后期平均差","B 峰值 / 步"]]
    for a,b in PAIRS:
        u,v=RUNS[a],RUNS[b]
        rows.append([u["arch"],str(u["seed"]),f'{u["final"]:.6f}',f'{v["final"]:.6f}',
                     f'{v["final"]-u["final"]:+.6f}',f'{v["late"]-u["late"]:+.6f}',f'{v["peak"]:.2f}° / {v["peak_step"]}'])
    table(.055,.702,[.09,.09,.14,.14,.14,.14,.15],.062,rows)
    label(.055,.353,"四组后期验证均为 A 领先。峰值相近，MLA 的最终差距却更大。",16,RED,True)
    label(.055,.275,"A 为 MuonH 式输入 S；B 为 MCSD + unit-F，输入为 S 的切向投影。两者均无 LMO 后投影。")
    label(.055,.217,"相同 Nesterov 动量 0.95、峰值 ELR 0.01、229 步预热、cosine 衰减。实际角步长只记录、不匹配。")
    label(.055,.145,"研究目标：解释谱何时集中，测量其训练代价，再判断是否需要修改 LMO。",14,GREEN,True)
    finish(pdf,"损失越低越好。后期为第 9000 至 11400 步每 200 步及终点，共 14 次相关验证。峰值为前 500 步逐步矩阵中位数的最大值。")

    page(2,"时间顺序","尖峰只持续几百步，验证损失的反转却晚得多",
         "左：B 的实际 msign 输出与切平面的绝对夹角。右：同一架构、同一 seed 的验证损失差；正值表示 B 更差。")
    ax=axis([.085,.30,.38,.39],"前 500 步的偏角 (°)")
    bx=axis([.558,.30,.383,.39],"验证损失差 B − A，放大第 1000 步以后")
    for a,b in PAIRS:
        u,v=RUNS[a],RUNS[b]
        style=dict(color=BLUE if u["arch"]=="GQA" else RED,ls="-" if u["seed"]==1234 else "--",lw=1.75)
        ax.plot(np.arange(1,501),v["angles"],label=f'{u["arch"]}  {u["seed"]}',**style)
        ks=[k for k in u["validation"] if int(k)>=1000]
        bx.plot(list(map(int,ks)),[v["validation"][k]-u["validation"][k] for k in ks],**style)
    bx.axhline(0,color=INK,lw=.8)
    ax.set_xlabel("训练步"); bx.set_xlabel("训练步")
    fig.legend(*ax.get_legend_handles_labels(),loc="center",ncol=4,frameon=False,bbox_to_anchor=(.5,.21))
    label(.055,.125,"GQA 中期领先，两个 seed 最后一次领先分别在第 8400、8800 步。MLA 对应第 4000、4200 步。",13)
    finish_note="验证每 200 步一次，末次为第 11445 步。这里报告采样点而非精确交叉时刻。右图省略早期较大的正差，原始数据含全部 58 次验证。"
    label(.055,.082,finish_note,9,MUTED)
    saveplot("paired.png")
    finish(pdf,"同样的峰值不推出同样的最终差距。GQA 和 MLA 的模块构成不同，应在各自架构内比较。")

    page(3,"机制证据","早期动量出现法向分量，同时弱奇异方向对投影敏感",
         "三组共享数据、预热和模型结构。成熟起点来自第 9000 步。以下统计取 3 层 × 7 种矩阵，和全模型统计分开。")
    tr=read(OLD/"origin/trajectory.csv")
    for i,(key,title,factor) in enumerate([("B","投影后 msign 偏角 (°)",1),("S_energy","原输入弱半谱能量 (%)",100),("S_slope","固定法向扰动响应",1)]):
        ax=axis([.08+.305*i,.43,.256,.245],title)
        for t,c,n in [("R",RED,"随机起点"),("T",BLUE,"成熟权重，清空 EMA"),("TM",GREEN,"成熟权重，保留 EMA")]:
            z=[r for r in tr if r["start"]==t]
            ax.plot([int(r["step"]) for r in z],[factor*float(r[key]) for r in z],".-",lw=1.7,color=c,label=n)
        if key=="S_energy": ax.set_yscale("log")
        ax.set_xlabel("训练步")
    fig.legend(*ax.get_legend_handles_labels(),loc="center",ncol=3,frameon=False,bbox_to_anchor=(.5,.335))
    label(.055,.265,"第 115 步，随机组只投影当前梯度也得到 26.45°；成熟清零组仅 0.60°。当步 EMA 并非必要条件。",13)
    label(.055,.202,"随机组有 17/21 个矩阵的法向修正主要来自历史梯度与当前法向的相对变化。到第 400 步仍有 19/21 个。",13)
    label(.055,.133,"后期不是切面停止移动，而是输入对法向扰动不再那么敏感。",15,GREEN,True)
    finish(pdf,"弱半谱按奇异值数量取较小一半。固定响应为单位输入沿法向加减 0.01 后，单位 polar 的有符号径向分量之差除以 0.02。")

    page(4,"干预证据","换掉奇异值能压低偏角，但压低偏角不保证降低损失",
         "左侧只交换输入的奇异值，保留权重与左右奇异向量。右侧改变前投影比例，逐矩阵匹配实际角位移。")
    table(.055,.67,[.125,.116,.104,.102],.068,[
        ["权重与方向","奇异值","响应","偏角"],
        ["早期","早期","28.73","21.12°"],["早期","后期","3.52","2.92°"],
        ["后期","后期","2.13","1.21°"],["后期","早期","22.17","12.52°"]],12)
    label(.055,.289,"早期 = 第 115 步，后期 = 第 400 步。",12)
    label(.055,.228,"早换晚时 19/21 个角度下降；晚换早时 17/21 个上升。",11)
    ax=axis([.585,.299,.347,.382],"独立微批 loss 相对 A 的变化 × 1000")
    trials=read(OLD/"origin/loss.csv")
    for k,c in [(80,BLUE),(115,RED),(200,"#885d97"),(400,GREEN)]:
        v={r["rule"]:float(r["mean_delta"]) for r in trials if r["start"]=="R" and int(r["step"])==k}
        ax.plot(np.arange(5)/4,[1000*(v[n]-v["A"]) for n in ("A","P0.25","P0.5","P0.75","B")],".-",color=c,label=f"Step {k}")
    ax.axhline(0,color=INK,lw=.8);ax.set_xticks(np.arange(5)/4)
    ax.set_xlabel("前投影比例：0 为 A，1 为 B")
    ax.legend(frameon=False,fontsize=9)
    label(.055,.142,"第 80 与 115 步偏角都超过 20°，但投影对独立 loss 的影响相反。不能用偏角阈值直接切换算法。",14,GREEN,True)
    finish(pdf,"左图是同层、同类型矩阵的合成干预，使用 FP64 SVD。右图使用实际 BF16 核，在随机组轨迹上试算并恢复，不代表长期训练收益。")

    page(5,"离线试算","平滑 polar 可以减小偏角，但会牺牲线性目标",
         "固定原始 MCSD 轨迹的投影输入。平滑尺度取本矩阵奇异值中位数的 k 倍。这里只替换奇异值权重，不更新模型。")
    soft=json.loads((OUT/"smoothing.json").read_text())
    for i,(key,title) in enumerate([("angle_deg","精确谱试算的偏角中位数 (°)"),
                                    ("relative_gap","相对 LMO 缺口中位数 (%)")]):
        ax=axis([.092+.463*i,.36,.374,.32],title)
        for k,c in [(0,BLUE),(1,GREEN),(4,RED)]:
            data=[r for r in soft if r["trajectory"]=="B" and r["k"]==k]
            ax.plot([r["step"] for r in data],[r[key]*(100 if i else 1) for r in data],"o-",ms=4,color=c,label=f"k = {k}")
        ax.set_xlabel("采样步")
        ax.set_ylim(bottom=0)
    fig.legend(*ax.get_legend_handles_labels(),loc="center",ncol=3,frameon=False,bbox_to_anchor=(.5,.264))
    label(.055,.19,"第 115 步：k = 4 把偏角从 21.72° 降至 10.49°，但线性目标损失 11.44%。",14)
    label(.055,.126,"第 500 步：同样强度只减少约 0.54°，缺口却达到 33.9%。不建议直接全程强平滑。",14,GREEN,True)
    finish(pdf,"旧 GQA 原始轨迹，非重启组。缺口按 unit-F 前的谱范数球线性目标计算，不代表训练或验证损失。每点 21 个矩阵。")

    page(6,"优先实验","第一轮用两张 H20，区分梯度谱集中的几种来源",
         "沿用 GQA、width 256、seed 1234。随机起点与成熟起点各重放 500 步，均清空 EMA。已有保留 EMA 组无需重跑。")
    table(.055,.693,[.142,.334,.414],.083,[
        ["问题","操作","如何判断"],
        ["输入激活","记录第 15 层 Gate 输入 H 的奇异谱","若 H 先集中，再看跨层、跨起点能否复现"],
        ["反向信号","记录同批输出梯度 D 和交叉乘积 DᵀH","若 D 更集中，追踪上游损失与回传路径"],
        ["公共方向","分解均值外积和中心化交叉项","若去均值后谱恢复，公共方向是候选来源"],
        ["配对相关","固定边际，打乱有效 token 的配对","若谱改变，说明输入与回传信号配对有贡献"],
        ["跨批累积","对比微批、累积梯度与动量的谱","区分单批集中、跨批一致方向和 EMA 效应"]],12)
    label(.055,.208,"采样步：1、20、40、80、115、150、200、300、400、500。另查第 1、28 层 Gate 和注意力 O。",12)
    label(.055,.133,"先核对梯度重构和观察器不改变轨迹；只有原谱和投影敏感度一起变化，才追踪上游模块。",14,GREEN,True)
    finish(pdf,"建议实验，未提交。H、D 用同一批有效 token；保留标量和谱摘要。局部替换不写回模型。")

    page(7,"后续安排","先检验早期训练代价，再决定要不要改算法",
         "顺序以信息价值为主。下面均为拟议实验，不是已取得的结果。")
    rows=[
        ("01","早期效应能否持续？","在第 300 步交叉切换 A→B、B→A，复用 A→A、B→B。先跑 GQA seed 1234。",
         "若相同后缀下早期差异保留，再复验 seed 2026。若差异消失，转向中后期方向与泛化。"),
        ("02","更宽时峰值还在吗？","先在 width 512 做 A/B 两组 500 步，保持深度、批量和半径规则。沿用 width 256 对照。",
         "同时报告峰值、出现时刻、前 300 步平均偏角和固定扰动响应。确认趋势后再加 width 1024。"),
        ("03","稳定化 LMO 值得吗？","先在相同状态对比 A、B、四分之一投影及平滑 polar；加入 A 的同等平滑对照。",
         "同时检查等角独立损失、LMO 缺口、BF16 实际位移和耗时。不能只看角度下降。"),
        ("04","何时启动新的完整训练？","冻结一个短测候选，用新诊断批次与新 seed 验证，通过后再匹配调参预算跑 3B。",
         "暂缓 AIR 扩网格、环状约束、固定角度门限和 6B 扩训。半投影单次终局仅比 A 低 0.000007。")]
    for j,(i,t,a,b) in enumerate(rows):
        y=.688-.147*j
        label(.059,y,i,18,GREEN,True)
        label(.120,y,t,15,INK,True)
        label(.120,y-.046,a,12)
        label(.120,y-.084,b,12,MUTED)
    finish(pdf,"结论边界：已有证据解释前投影的局部谱敏感性；还不能宣称它决定最终泛化，也不能直接把原收敛结果推广到新方向。")
