from __future__ import annotations

import tkinter as tk
from collections import Counter
from dataclasses import dataclass
from tkinter import ttk

from guidance import disease_name, pest_name
from inference import PEST_SCORE, DiseaseResult


@dataclass(frozen=True)
class Chart:
    title: str
    axis: str
    bars: tuple[tuple[str, float], ...] = ()
    empty: str = ""
    percent: bool = True

    @property
    def maximum(self) -> int:
        if self.percent:
            return 100
        return max((int(value) for _, value in self.bars), default=1)

    def display(self, value: float) -> str:
        return f"{value:.1f}%" if self.percent else str(int(value))


def charts_from_results(results: dict) -> tuple[Chart, ...]:
    disease = results.get("disease")
    pests = results.get("pest")
    if isinstance(disease, DiseaseResult):
        candidates = tuple((disease_name(p.label), p.score * 100) for p in disease.candidates)
        healthy = disease.health.score if disease.health.label == "healthy" else 1 - disease.health.score
        health = (("健康", healthy * 100), ("病害", (1 - healthy) * 100))
        disease_empty = ""
    else:
        candidates = health = ()
        disease_empty = "病害模型运行失败。" if isinstance(disease, str) else "本次未运行叶片病害模型。"

    pest_bars = ()
    if isinstance(pests, tuple):
        counts = Counter(d.prediction.label for d in pests)
        pest_bars = tuple((pest_name(label), count) for label, count in counts.most_common())
        pest_empty = f"达到 {PEST_SCORE:.0%} 显示阈值的目标为 0 个。"
    elif isinstance(pests, str):
        pest_empty = "害虫模型运行失败。"
    else:
        pest_empty = "本次未运行可见害虫模型。"

    return (
        Chart("细分类得分 · 前三候选", "横轴  细分类模型得分（%）", candidates, disease_empty),
        Chart("健康状态得分", "横轴  健康状态模型得分（%）", health, disease_empty),
        Chart("可见害虫类别分布", "横轴  本图疑似目标数（个）", pest_bars, pest_empty, percent=False),
    )


class ChartPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.charts: tuple[Chart, ...] = ()
        self.empty = "运行识别后，这里将显示当前照片的模型图表。"
        self.canvas = tk.Canvas(self, bg="#ffffff", highlightthickness=0, width=340)
        scrollbar = ttk.Scrollbar(self, command=self.canvas.yview)
        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.canvas.bind("<MouseWheel>", self.scroll)

    def scroll(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def show(self, charts=(), empty=""):
        self.charts = charts
        self.empty = empty
        self.draw()
        self.canvas.yview_moveto(0)

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        width = canvas.winfo_width()
        if width < 200:
            return
        left, right = 22, width - 24
        pos = 8
        if not self.charts:
            canvas.create_text(left, pos + 17, anchor="nw", text=self.empty, width=right-left,
                               font=("Microsoft YaHei UI", 10), fill="#4c6659")
            canvas.configure(scrollregion=(0, 0, width, 80))
            return
        for chart in self.charts:
            canvas.create_text(left, pos + 9, anchor="nw", text=chart.title,
                               font=("Microsoft YaHei UI", 12, "bold"), fill="#192e25")
            pos += 34
            if chart.bars:
                for label, value in chart.bars:
                    canvas.create_text(left, pos, anchor="nw", text=label, width=right-left-60,
                                       font=("Microsoft YaHei UI", 9), fill="#192e25")
                    canvas.create_text(right, pos, anchor="ne", text=chart.display(value),
                                       font=("Microsoft YaHei UI", 9, "bold"), fill="#226344")
                    canvas.create_rectangle(left, pos + 20, right, pos + 30, fill="#e5f1e6", width=0)
                    end = left + (right - left) * value / chart.maximum
                    color = "#226344" if chart.percent else "#995321"
                    if end > left:
                        canvas.create_rectangle(left, pos + 20, end, pos + 30, fill=color, width=0)
                    pos += 38
                ticks = (0, 25, 50, 75, 100) if chart.percent else tuple(
                    sorted({0, chart.maximum // 2, chart.maximum}))
                for tick in ticks:
                    x = left + (right - left) * tick / chart.maximum
                    canvas.create_text(x, pos - 3, anchor="n", text=str(tick),
                                       font=("Microsoft YaHei UI", 8), fill="#4c6659")
                pos += 17
            else:
                canvas.create_text(left, pos, anchor="nw", text=chart.empty, width=right-left,
                                   font=("Microsoft YaHei UI", 9), fill="#4c6659")
                pos += 24
            canvas.create_text(left, pos, anchor="nw", text=chart.axis,
                               font=("Microsoft YaHei UI", 9), fill="#4c6659")
            pos += 31
            canvas.create_line(left, pos, right, pos, fill="#d6e2d9")
            pos += 13
        canvas.configure(scrollregion=(0, 0, width, pos + 3))
