# -*- coding: utf-8 -*-
"""根据 outputs/ml 下的真实实验结果生成《建模实验报告》DOCX。

运行：
    .\\.venv\\Scripts\\python.exe src\\make_report.py
输出：
    outputs/农作物病害识别建模实验报告.docx
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import config as C

ML = C.OUTPUT_DIR / "ml"
FIG = ML / "figs"
REPORT_PATH = C.OUTPUT_DIR / "农作物病害识别建模实验报告.docx"

with open(ML / "summary.json", encoding="utf-8") as f:
    S = json.load(f)
s2 = pd.read_csv(ML / "step2_initial_compare.csv")
s3 = pd.read_csv(ML / "step3_svm_tuning.csv")
s4 = pd.read_csv(ML / "step4_data_scheme.csv")
s6 = pd.read_csv(ML / "step6_improvement.csv")
s7 = pd.read_csv(ML / "step7_stability.csv")
test_pred = pd.read_csv(ML / "predictions" / "step8_test_predictions.csv")
classes = list(np.load(ML / "features.npz", allow_pickle=True)["full_classes"].astype(str))


def pct(x):
    return f"{float(x) * 100:.2f}%"


def get2(task, model, col):
    return float(s2[(s2.task == task) & (s2.model == model)].iloc[0][col])


# ------------------------------------------------------------ 案例拼图
def build_case_combo():
    paths = [c["image"] for c in S["cases"]]
    labels = ["(a)", "(b)", "(c)"]
    h = 340
    bar = 34
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w = int(im.width * h / im.height)
        im = im.resize((w, h), Image.LANCZOS)
        canvas = Image.new("RGB", (w, h + bar), "white")
        canvas.paste(im, (0, bar))
        d = ImageDraw.Draw(canvas)
        d.text((8, 8), labels[len(imgs)], fill="black")
        imgs.append(canvas)
    gap = 16
    total_w = sum(im.width for im in imgs) + gap * (len(imgs) - 1)
    combo = Image.new("RGB", (total_w, h + bar), "white")
    x = 0
    for im in imgs:
        combo.paste(im, (x, 0))
        x += im.width + gap
    out = ML / "cases" / "cases_combo.png"
    combo.save(out, dpi=(200, 200))
    return out


CASE_COMBO = build_case_combo()

# ------------------------------------------------------------ docx 基础
doc = Document()

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(2.5)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(0)


def _set_font(run, cn="宋体", en="Times New Roman", size=10.5, bold=False, color=(0, 0, 0)):
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), cn)


def _first_line_indent(paragraph, chars=200):
    pPr = paragraph._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:firstLineChars"), str(chars))
    ind.set(qn("w:firstLine"), "420")


def title(text, sub=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    _set_font(p.add_run(text), cn="黑体", size=18, bold=True)
    if sub:
        ps = doc.add_paragraph()
        ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ps.paragraph_format.space_after = Pt(10)
        _set_font(ps.add_run(sub), cn="楷体", size=12)


def info_line(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    _set_font(p.add_run(text), cn="楷体", size=10.5)


def h1(text):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Cm(0)
    _set_font(p.add_run(text), cn="黑体", size=14, bold=True)


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Cm(0)
    _set_font(p.add_run(text), cn="黑体", size=11, bold=True)


def body(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _first_line_indent(p)
    _set_font(p.add_run(text), size=10.5)
    return p


def caption(text, before=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4 if before else 2)
    p.paragraph_format.space_after = Pt(6 if not before else 2)
    _set_font(p.add_run(text), cn="宋体", size=9)


def figure(path, width_cm=15.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(str(path), width=Cm(width_cm))


def _set_cell_shading(cell, fill="D9D9D9"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _row_no_split(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    trPr.append(cant)
    if header:
        th = OxmlElement("w:tblHeader")
        trPr.append(th)


def table(headers, rows, widths=None, first_col_left=True):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0]
    _row_no_split(hdr, header=True)
    for j, htext in enumerate(headers):
        cell = hdr.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        _set_font(p.add_run(str(htext)), cn="黑体", size=9, bold=True)
    for ri, row in enumerate(rows):
        tr = t.add_row()
        _row_no_split(tr)
        for j, val in enumerate(row):
            cell = tr.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if ri % 2 == 1:
                _set_cell_shading(cell, "F2F2F2")
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            if j == 0 and first_col_left:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _set_font(p.add_run(str(val)), size=9)
    if widths:
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# 页脚页码
footer_p = sec.footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
footer_p._p.append(fld)
for r in footer_p.runs:
    _set_font(r, size=9)

# ============================================================ 正文
title("农作物病害图像识别建模实验报告", "——《机器学习实战》项目实践指南（三）")
info_line("南宁师范大学　计算机科学与技术专业　　姓名：葛静怡　　学号/班级：________")

# ---------- 一 ----------
h1("一、建模任务与评价方式")

h2("1.1　建模任务、输入与输出")
body("本实验沿用前两份实践指南确定的 PlantDoc 农作物病害图像数据集与清洗、划分结果，"
     "围绕“识别农作物种类以及判断叶片是否患病”这一目标开展传统机器学习建模。"
     "模型输入为统一缩放至 224×224 的 RGB 叶片图像；输出设计为三个层级："
     "一是 25 类“作物—健康/病害”联合标签（如 Corn rust、Tomato healthy），"
     "作为本次建模的主任务；二是由联合标签派生的 12 类作物种类；"
     "三是健康/病害二分类标签。联合类别同时编码了作物与健康信息，"
     "因此主实验在 25 类上进行，并在初始模型比较时同时报告另外两个派生任务的结果。")
body("与端到端训练深度卷积网络不同，本部分采用“固定图像特征 + 传统分类器”的路线："
     "先用在 ImageNet 上预训练的 MobileNetV3-Small 提取 576 维池化特征，"
     "再训练 sklearn 中的各类分类模型。特征提取阶段不使用本数据集的任何标签，"
     "避免特征层面的信息泄露；同时提取 96 维 HSV 颜色直方图作为手工特征对照。")

h2("1.2　数据划分")
body("数据集共 1,045 张图像，按官方来源与分层抽样划分为训练集、验证集和测试集，"
     "数量如表 1 所示。测试集为 PlantDoc 官方测试集的小样子集，"
     "在模型选择、调参、数据方案比较、改进与稳定性检验全过程中均预留不用，"
     "仅在最终方案确定后评估一次；验证集由官方训练集分层切分得到，用于所有方案选择。")
caption("表 1　数据集划分与标签分布", before=True)
table(
    ["数据子集", "样本数", "来源与用途"],
    [["训练集 train", "750", "官方训练集抽样，用于拟合模型"],
     ["验证集 val", "150", "官方训练集分层切分，用于选参与方案比较"],
     ["测试集 test", "145", "官方测试集抽样，仅用于最终评估"],
     ["合计", "1,045", "25 个联合类别、12 种作物；病害 667 张、健康 378 张"]],
    widths=[3.2, 2.2, 10.6])

h2("1.3　评价指标")
body("考虑到各类别样本数不完全一致（测试集中部分类别仅 3 张），"
     "除准确率（Accuracy）外，以宏平均 F1（Macro-F1）作为主要选择指标，"
     "同时报告加权 F1（Weighted-F1）。宏平均 F1 对 25 个类别等权平均，"
     "能够反映小样本类别上的识别表现，避免样本较多的番茄类主导总体评价。"
     "所有模型使用完全相同的划分、特征、标签与指标；标准化器只在当前训练数据上拟合，"
     "验证与测试数据仅做变换。")

# ---------- 二 ----------
h1("二、模型比较与参数调整")

h2("2.1　初始参数设置")
body("首先运行一个非机器学习的多数类基线（始终预测训练集中最多的类别）作为参照，"
     "随后在相同的 576 维深度特征上比较六种典型机器学习方法。"
     "除为保证收敛、固定随机性和并行效率所做的工程设置外，各模型均使用 sklearn 默认参数，"
     "初始设置如表 2 所示。随机种子统一固定为 42。")
caption("表 2　各模型初始参数设置", before=True)
table(
    ["模型", "初始参数"],
    [["多数类基线", "strategy = most_frequent"],
     ["逻辑回归", "max_iter = 2000，random_state = 42，其余默认"],
     ["K 近邻", "n_neighbors = 5"],
     ["决策树", "random_state = 42，其余默认"],
     ["随机森林", "n_estimators = 100，random_state = 42，n_jobs = -1"],
     ["支持向量机", "RBF 核，C = 1.0，gamma = scale"],
     ["高斯朴素贝叶斯", "默认参数"]],
    widths=[3.6, 12.4])

h2("2.2　初始模型对照")
body("三个任务的验证集结果如表 3 所示，25 类主任务的准确率与宏平均 F1 及对比如图 1。"
     "多数类基线在 25 类上准确率仅为 4.00%、宏平均 F1 为 0.31%，"
     "说明类别近似均衡时“猜最多类”几乎没有判别能力，机器学习模型的提升是真实的。"
     "在 25 类任务上，RBF 支持向量机表现最好，验证集准确率为 44.67%、宏平均 F1 为 43.37%；"
     "逻辑回归次之（42.67%、42.46%），二者均属于在高维稠密特征上表现稳定的间隔或线性模型。"
     "K 近邻、高斯朴素贝叶斯和随机森林处于同一区间，决策树最弱（宏平均 F1 仅 24.16%），"
     "反映单棵树在 576 维特征、每类约 30 个样本时容易过拟合。")
body("在两个派生任务上，模型排序有所不同：健康/病害二分类相对容易，"
     "随机森林宏平均 F1 达到 87.88%，SVM 为 87.31%，K 近邻为 84.62%，"
     "多数类基线仅 39.02%；作物种类任务上逻辑回归最好（宏平均 F1 为 61.48%），"
     "说明作物层面的整体形态特征线性可分性较强，而具体病害子类需要更复杂的决策边界。")
caption("表 3　初始模型在三个任务验证集上的对照（宏平均 F1 等）", before=True)
order = ["MajorityBaseline", "LogisticRegression", "KNN", "DecisionTree",
         "RandomForest", "SVM", "GaussianNB"]
cn = {"MajorityBaseline": "多数类基线", "LogisticRegression": "逻辑回归",
      "KNN": "K 近邻", "DecisionTree": "决策树", "RandomForest": "随机森林",
      "SVM": "支持向量机", "GaussianNB": "高斯朴素贝叶斯"}
rows = []
for m in order:
    rows.append([
        cn[m],
        pct(get2("full", m, "acc")), pct(get2("full", m, "macro_f1")),
        pct(get2("crop", m, "macro_f1")), pct(get2("health", m, "macro_f1")),
    ])
table(["模型", "25类准确率", "25类Macro-F1", "作物Macro-F1", "健康Macro-F1"],
      rows, widths=[3.4, 3.0, 3.2, 3.2, 3.2])
figure(FIG / "fig1_initial_compare.png", 15.0)
caption("图 1　六种模型与基线在 25 类验证集上的初始对照")

h2("2.3　参数调整")
body("根据初始比较，选择表现最好且对超参数敏感的 RBF-SVM 进行网格调整。"
     "固定核函数为 RBF，对惩罚系数 C 取 0.1、1、10、100，"
     "对核宽度 gamma 取 scale、0.01、0.001，共 12 组参数，"
     "在相同训练集上拟合、相同验证集上比较，结果如表 4 与图 2。"
     "最优组合为 C=10、gamma=0.001，验证集准确率 45.33%、宏平均 F1 为 45.13%，"
     "较默认参数（C=1、gamma=scale）的 43.37% 提升约 1.8 个百分点。"
     "较小的 gamma 使单个支持向量的影响范围更平滑，配合较大的 C 提高整体拟合程度，"
     "在本数据集的高维迁移特征上取得了更好的偏差—方差平衡；继续增大 C 到 100 后结果不再提升，"
     "因此最终保留 C=10、gamma=0.001。")
caption("表 4　SVM 超参数网格的验证集宏平均 F1", before=True)
t3rows = []
for _, r in s3.iterrows():
    g = r["gamma"]
    gtxt = g if isinstance(g, str) else f"{g:g}"
    t3rows.append([f"{r['C']:g}", gtxt, pct(r["acc"]), pct(r["macro_f1"])])
table(["C", "gamma", "准确率", "Macro-F1"], t3rows,
      widths=[3.0, 3.6, 3.6, 3.6])
figure(FIG / "fig2_tuning.png", 12.5)
caption("图 2　SVM 参数网格验证集 Macro-F1 热力图")

# ---------- 三 ----------
h1("三、数据方案比较")
body("数据方案比较遵循“每次只调整一项”的原则，模型统一使用默认参数的 RBF-SVM，"
     "划分与评价指标保持不变，分别考察输入特征组合与训练样本数量的影响，结果如表 5 和图 3。")
h2("3.1　特征组合")
body("仅使用 96 维 HSV 颜色直方图时，验证集宏平均 F1 只有 12.82%，"
     "说明病害识别依赖的病斑形状、纹理与局部结构无法由全局颜色分布充分表达；"
     "576 维深度特征达到 43.37%。将两类特征直接拼接后反而降至 41.27%，"
     "原因是手工直方图维度虽小但与深度特征尺度、相关性不一致，"
     "拼接引入了冗余与噪声维度，在样本量有限时干扰了 SVM 的距离计算。"
     "因此最终数据方案不保留 HSV 拼接，单独使用深度特征。")
h2("3.2　训练样本数量")
body("在每类训练样本分别取 10、20、30 张时，宏平均 F1 依次为 33.76%、41.78%、43.37%，"
     "呈单调上升但边际收益递减：从 10 张增加到 20 张提升约 8 个百分点，"
     "从 20 张增加到 30 张仅提升约 1.6 个百分点。这表明样本数量仍是性能瓶颈之一，"
     "但在每类约 30 张的小样条件下，单纯继续增加同类抽样的收益正在变小，"
     "扩充更多样的田间样本与病害形态比简单复制现有样本更重要。")
caption("表 5　数据方案对照（固定默认 SVM，25 类验证集）", before=True)
drows = []
for _, r in s4.iterrows():
    drows.append([r["experiment"], r["setting"], int(r["n_train"]),
                   pct(r["acc"]), pct(r["macro_f1"])])
table(["调整维度", "具体方案", "训练样本数", "准确率", "Macro-F1"],
      drows, widths=[3.0, 4.2, 2.8, 2.8, 3.2])
figure(FIG / "fig3_data_scheme.png", 16.0)
caption("图 3　特征组合与每类训练样本量对验证集 Macro-F1 的影响")

# ---------- 四 ----------
h1("四、案例分析与模型改进")
h2("4.1　代表性案例")
body("结合验证集预测结果，选取高置信正确、健康/病害混淆和同作物近缘类别混淆三类代表案例，"
     "如图 4 所示。案例（a）为南瓜白粉病，模型以 98.82% 的置信度正确预测，"
     "该类叶片表面的白色粉层特征明显、类内形态较一致，是模型表现较好的类别。"
     "案例（b）为真实标签“桃健康”的叶片，被模型以 45.10% 的置信度误判为"
     "“番茄黄化曲叶病毒”，作物与健康状态同时出错；这类错误多发生在背景复杂、"
     "病斑或黄化特征不典型的健康叶片上，联合分类头在作物判断失误后无法再给出正确的健康结论。"
     "案例（c）为玉米锈病被误判为玉米灰斑病，置信度 52.05%，"
     "二者同属玉米叶部病害，锈病孢子堆与灰斑病坏死斑在颜色和局部纹理上存在重叠，"
     "而每类仅有约 30 张训练样本，模型难以学到稳定的细微判别边界。")
body("按类别汇总后，表现较好的多为视觉特征独特的类别，如南瓜白粉病、葡萄黑腐病、"
     "草莓健康叶等；表现较弱的主要集中在两类情形：一是蓝莓、树莓、大豆等外观相近的健康叶片"
     "相互混淆，二是玉米灰斑病/叶枯病/锈病、番茄早疫病/晚疫病/斑枯病等近缘病害之间的混淆。"
     "此外，部分作物在小样中只出现健康样本或只出现病害样本，也可能使模型借助作物类别"
     "间接判断健康状态，这一数据层面的相关性需要通过补充配对样本来消除。")
figure(CASE_COMBO, 16.0)
caption("图 4　代表性案例：(a) 高置信正确；(b) 健康/病害与作物同时误判；(c) 同作物近缘病害混淆")

h2("4.2　改进尝试与效果")
body("针对类别不均衡与模型互补性，实施两项改进并在同一验证集上比较，结果如表 6 和图 5。"
     "第一项改进对 SVM 启用 class_weight=balanced，按类别频率倒数调整损失权重；"
     "由于本数据集经过分层抽样后各类样本量本身接近（训练集每类约 30 张），"
     "权重调整几乎不改变优化结果，各项指标与调参后 SVM 完全相同（宏平均 F1 为 45.13%），"
     "因此不保留该改动。第二项改进利用模型互补性，将调参 SVM、300 棵树的随机森林和"
     "逻辑回归组成软投票集成，宏平均 F1 为 41.95%，反而低于单模型；"
     "原因是随机森林等较弱成员的概率估计区分度不足，平均后稀释了 SVM 的判断，"
     "因此同样不保留。")
body("两项改进均未带来提升，最终仍采用调参后的单 SVM 方案。"
     "结合案例分析，更可能有效的改进方向包括：利用较可靠的健康二分类模型对 25 类输出做"
     "分层校正（先判健康/病害、再判具体病害），补充易混类别的训练样本与田间背景多样性，"
     "以及采用数据增强或对深度骨干进行微调；这些方向超出本次“默认参数传统模型比较”的范围，"
     "在此作为后续工作记录。")
caption("表 6　改进前后验证集结果对照", before=True)
irows = []
for _, r in s6.iterrows():
    irows.append([r["scheme"], pct(r["acc"]), pct(r["macro_f1"]), pct(r["weighted_f1"])])
table(["方案", "准确率", "Macro-F1", "Weighted-F1"], irows,
      widths=[5.6, 3.2, 3.2, 3.2])
figure(FIG / "fig4_improvement.png", 14.0)
caption("图 5　改进方案与调参后 SVM 的验证集对照")

# ---------- 五 ----------
h1("五、稳定性检验与最终测试")
h2("5.1　稳定性检验")
body("选取默认随机森林与最终的调参 SVM 两套代表性方案，在训练集与验证集合并后的 895 个样本上，"
     "按相同分层规则用 5 个不同随机种子重新抽取 5 批验证集（每批 150 张），"
     "每轮均在对应训练折内重新拟合标准化器并训练两个模型，结果如表 7 和图 6。"
     "调参 SVM 五轮宏平均 F1 均值为 45.38%、标准差为 1.58 个百分点，"
     "随机森林均值为 36.42%、标准差为 2.31 个百分点；SVM 在全部 5 轮中均优于随机森林，"
     "优劣关系没有发生翻转，说明前述模型选择对验证集抽样波动不敏感，结论较稳定。")
caption("表 7　5 轮重抽验证集的稳定性结果（均值±标准差）", before=True)
st = S["stability"]
srows = []
name_map = {"调参SVM(改进前)": "调参 SVM", "RF默认参数": "随机森林（默认）"}
for name, stat in st["per_scheme"].items():
    wins = st["round_wins"].get(name, 0)
    srows.append([name_map.get(name, name),
                  f"{stat['acc_mean']*100:.2f}±{stat['acc_std']*100:.2f}%",
                  f"{stat['macro_f1_mean']*100:.2f}±{stat['macro_f1_std']*100:.2f}%",
                  f"{wins}/5"])
table(["方案", "准确率（均值±标准差）", "Macro-F1（均值±标准差）", "获胜轮数"],
      srows, widths=[3.8, 4.6, 4.8, 2.4])
figure(FIG / "fig5_stability.png", 14.0)
caption("图 6　两套方案在 5 轮重抽验证集上的 Macro-F1 波动")

h2("5.2　最终方案与测试结果")
body("根据验证集比较、调参、数据方案、改进与稳定性结果，最终入选方案为："
     "ImageNet 预训练 MobileNetV3-Small 的 576 维深度特征，经标准化后输入 "
     "RBF-SVM（C=10、gamma=0.001）。确定方案后，将训练集与验证集合并为 895 张重新拟合"
     "标准化器与模型，并在全程未使用的 145 张测试集上评估一次，结果如表 8。"
     "测试集准确率为 51.03%、宏平均 F1 为 50.26%、加权 F1 为 50.64%，"
     "与验证集水平接近，未出现明显的选择偏差。测试集混淆矩阵如图 7。")
caption("表 8　最终方案预留测试集结果", before=True)
table(["方案", "测试准确率", "测试 Macro-F1", "测试 Weighted-F1"],
      [["深度特征 + 调参 RBF-SVM",
        pct(S["test"]["acc"]), pct(S["test"]["macro_f1"]), pct(S["test"]["weighted_f1"])]],
      widths=[5.4, 3.2, 3.4, 3.4])
figure(FIG / "fig6_test_confusion.png", 15.5)
caption("图 7　最终模型在测试集上的混淆矩阵")

# 各类 F1（两列并排压缩）
y_true = test_pred["true"].tolist()
y_pred = test_pred["pred"].tolist()
per_f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
order_idx = np.argsort(per_f1)[::-1]
left = order_idx[:13]
right = order_idx[13:]
pairs = []
for i in range(13):
    li = left[i]
    row = [classes[li], f"{per_f1[li]:.3f}"]
    if i < len(right):
        ri = right[i]
        row += [classes[ri], f"{per_f1[ri]:.3f}"]
    else:
        row += ["", ""]
    pairs.append(row)
caption("表 9　测试集各类别 F1（按 F1 降序，左右两栏）", before=True)
table(["类别", "F1", "类别", "F1"], pairs, widths=[5.2, 1.8, 5.2, 1.8])

body("从类别层面看，南瓜白粉病、草莓健康叶、葡萄健康叶、马铃薯早疫病和桃健康叶等类别"
     "F1 较高，而蓝莓健康叶等与其他健康叶片高度相似的类别仍然偏弱，"
     "与案例分析和验证集结论一致。作为参照，同一数据上此前训练的端到端 MobileNetV3 "
     "多任务深度模型在测试集上的 25 类准确率约为 46.90%、健康二分类准确率为 88.97%、"
     "作物种类准确率为 60.00%；固定迁移特征加 SVM 的小样本方案在 25 类上并不逊色，"
     "且训练更快、结果更易复现，但深度模型额外提供了可联合训练的作物与健康任务头。")

h2("5.3　适用范围与局限")
body("本模型适用于与 PlantDoc 采集条件相近的田间叶片图像，且输出限定在上述 12 种作物、"
     "25 个类别之内，不能直接推广到未出现的作物、病害或非叶片场景。"
     "主要局限包括：每类训练样本仅约 30 张，测试集每类仅 3 至 6 张，"
     "指标抽样波动较大；部分作物的健康与病害样本覆盖不对称，模型可能利用作物相关性而非病斑特征；"
     "图像未做目标检测与背景分割，复杂土壤、杂草和光照背景会影响特征质量；"
     "传统模型使用冻结特征，无法针对病害领域微调，对近缘病害的区分能力有限。")

h2("5.4　模型保存与复现")
body("入选模型（含标准化器、类别标签与最优超参数）已保存为 "
     "outputs/ml/final_ml_model.joblib；特征缓存为 outputs/ml/features.npz。"
     "代码包括特征提取脚本 src/ml_features.py、完整实验脚本 src/ml_experiments.py、"
     "推理脚本 src/ml_predict.py，运行说明见 README.md。"
     "全部实验使用固定随机种子，按“提取特征—运行实验—生成报告”的顺序可复现本文表格与图形。"
     "项目代码与模型已整理于 Git 仓库，仓库链接：________________（提交前补充）。")

# ---------- 参考文献 ----------
h1("参考文献")
refs = [
    "[1] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
    "[2] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2019: 1314-1324.",
    "[3] Singh D, Jain N, Jain P, et al. PlantDoc: A Dataset for Visual Plant Disease Detection[C]//Proceedings of the 7th ACM IKDD CoDS and 25th COMAD. 2020: 249-253.",
]
for r in refs:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(-0.74)
    p.paragraph_format.line_spacing = 1.3
    _set_font(p.add_run(r), size=9)

doc.save(REPORT_PATH)
print(f"[保存] {REPORT_PATH}")
