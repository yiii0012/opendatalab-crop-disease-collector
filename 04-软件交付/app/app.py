from __future__ import annotations

import queue
import tkinter as tk
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from charts import ChartPanel, charts_from_results
from export import write_report
from guidance import CROPS, DISEASES, disease_name, pest_guide, pest_name
from inference import ROOT, Detection, DiseaseModel, DiseaseResult, PestModel, read_clipboard_image, read_image

BG = "#edf2ed"
WHITE = "#ffffff"
INK = "#192e25"
MUTED = "#4c6659"
GREEN = "#226344"
PALE = "#e5f1e6"
DARK = "#15382c"
ORANGE = "#9c4b16"
LINE = "#d6e2d9"
FONT = "Microsoft YaHei UI"
MODES = {"combined": "病害和害虫", "disease": "仅叶片病害", "pest": "仅可见害虫"}
SAMPLES = (
    ("南瓜白粉病", "leaf.jpg", "disease"),
    ("苹果黑星病", "apple-scab.jpg", "disease"),
    ("玉米灰斑病", "corn-gray-leaf-spot.jpg", "disease"),
    ("葡萄黑腐病", "grape-black-rot.jpg", "disease"),
    ("马铃薯早疫病", "potato-early-blight.jpg", "disease"),
    ("番茄叶霉病", "tomato-leaf-mold.jpg", "disease"),
    ("大豆健康叶片", "soybean-healthy.jpg", "disease"),
    ("蚜虫近照", "insect.jpg", "pest"),
)
D_STATUS = {
    "healthy": ("倾向健康", "当前叶片更接近模型见过的健康类别。若有异常，请补拍或复查。"),
    "specific": ("疑似病害", "可对照首选类别的典型症状，再决定是否处理。"),
    "diseased": ("疑似病害，类型待确认", "健康状态提示异常，细分类证据不足。请核对候选并补拍。"),
    "uncertain": ("结果待确认", "模型得分偏低或输出不一致。建议补拍同一植株的不同叶片。"),
}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("田间识别 · 农作物病虫害助手")
        self.root.geometry("1160x770")
        self.root.minsize(935, 670)
        self.root.configure(bg=BG)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.finished = queue.SimpleQueue()
        self.models = {}
        self.image = None
        self.preview_image = None
        self.detections: tuple[Detection, ...] = ()
        self.chart_data = ()
        self.sources: list[str] = []
        self.run_mode = "combined"
        self.busy = False
        self.mode = tk.StringVar(value="combined")
        self.file_name = tk.StringVar(value="尚未选择照片")
        self.status = tk.StringVar(value="就绪")
        self.build()
        self.root.bind("<Control-o>", lambda _event: self.choose())
        self.root.bind("<Control-v>", lambda _event: self.paste())
        self.root.bind("<Control-Return>", lambda _event: self.start())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(75, self.poll)

    def label(self, parent, text, size=10, *, bg=WHITE, fg=INK, bold=False, **kwargs):
        return tk.Label(parent, text=text, font=(FONT, size, "bold" if bold else "normal"),
                        bg=bg, fg=fg, anchor="w", **kwargs)

    def build(self):
        header = tk.Frame(self.root, bg=DARK, padx=28, pady=15)
        header.pack(fill="x")
        self.label(header, "田间识别", 23, bg=DARK, fg=WHITE, bold=True).pack(side="left")
        self.label(header, "农作物病虫害助手", 11, bg=DARK, fg="#c0dfce").pack(side="left", padx=19)
        self.label(header, "本地识别 · 照片无需上传", 10, bg=DARK, fg="#c0dfce").pack(side="right")

        workspace = tk.Frame(self.root, bg=BG)
        workspace.pack(fill="both", expand=True, padx=24, pady=(22, 12))
        workspace.columnconfigure(0, weight=5, minsize=345)
        workspace.columnconfigure(1, weight=6, minsize=445)
        workspace.rowconfigure(0, weight=1)
        left = tk.Frame(workspace, bg=WHITE, highlightthickness=1, highlightbackground=LINE)
        right = tk.Frame(workspace, bg=WHITE, highlightthickness=1, highlightbackground=LINE)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        right.grid(row=0, column=1, sticky="nsew")
        self.label(left, "照片", 17, bold=True).pack(fill="x", padx=19, pady=(16, 8))

        toolbar = tk.Frame(left, bg=WHITE)
        toolbar.pack(fill="x", padx=19, pady=(0, 7))
        self.open_button = self.button(toolbar, "导入文件  Ctrl+O", self.choose)
        self.open_button.pack(side="left")
        self.paste_button = self.button(toolbar, "粘贴图片  Ctrl+V", self.paste)
        self.paste_button.pack(side="left", padx=(7, 0))
        self.samples = {title: (ROOT / "examples" / filename, mode)
                        for title, filename, mode in SAMPLES if (ROOT / "examples" / filename).is_file()}
        if self.samples:
            sample_row = tk.Frame(left, bg=WHITE)
            self.sample_choice = ttk.Combobox(sample_row, values=tuple(self.samples), state="readonly",
                                              font=(FONT, 10), width=14)
            self.sample_choice.current(0)
            self.sample_choice.pack(side="left", fill="x", expand=True, padx=(0, 7))
            self.sample_button = self.button(sample_row, "载入样例", self.load_sample)
            self.sample_button.pack(side="right")
            sample_row.pack(fill="x", padx=19, pady=(0, 10))

        self.preview = tk.Canvas(left, bg=PALE, highlightthickness=0, width=320, height=230)
        self.preview.pack(fill="both", expand=True, padx=19, pady=(0, 6))
        self.preview.bind("<Configure>", lambda _event: self.draw_preview())
        name = self.label(left, "", fg=MUTED, wraplength=325, justify="left", textvariable=self.file_name)
        name.pack(fill="x", padx=19, pady=(2, 7))

        self.label(left, "识别范围", 10, bold=True).pack(fill="x", padx=19, pady=(6, 5))
        mode_row = tk.Frame(left, bg=WHITE)
        mode_row.pack(fill="x", padx=17)
        self.mode_buttons = []
        for key, label in MODES.items():
            button = tk.Radiobutton(mode_row, text=label, value=key, variable=self.mode, bg=WHITE,
                                    activebackground=WHITE, fg=INK, selectcolor=PALE,
                                    cursor="hand2", font=(FONT, 9))
            button.pack(side="left", padx=(0, 6))
            self.mode_buttons.append(button)

        self.start_button = self.button(left, "开始识别", self.start, primary=True)
        self.start_button.pack(fill="x", padx=19, pady=(13, 16))
        self.start_button.configure(state="disabled")

        right_header = tk.Frame(right, bg=WHITE)
        right_header.pack(fill="x", padx=19, pady=(15, 10))
        self.label(right_header, "分析结果", 17, bold=True).pack(side="left")
        self.export_button = self.button(right_header, "导出 HTML 报告", self.export_report)
        self.export_button.pack(side="right")
        self.export_button.configure(state="disabled")

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill="both", expand=True, padx=17, pady=(0, 13))
        content = tk.Frame(self.tabs, bg=WHITE, padx=6, pady=9)
        self.charts = ChartPanel(self.tabs)
        self.tabs.add(content, text="识别与建议")
        self.tabs.add(self.charts, text="数据图表")
        scrollbar = ttk.Scrollbar(content)
        scrollbar.pack(side="right", fill="y")
        self.report = tk.Text(content, wrap="word", yscrollcommand=scrollbar.set, bg=WHITE, fg=INK,
                              relief="flat", borderwidth=0, cursor="arrow", width=1, padx=3,
                              font=(FONT, 10), spacing1=2, spacing3=4)
        self.report.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=self.report.yview)
        self.report.tag_configure("heading", font=(FONT, 13, "bold"), foreground=GREEN, spacing1=8)
        self.report.tag_configure("strong", font=(FONT, 11, "bold"), foreground=INK, spacing1=6)
        self.report.tag_configure("warning", font=(FONT, 11, "bold"), foreground=ORANGE, spacing1=6)
        self.report.tag_configure("muted", foreground=MUTED)
        self.report.tag_configure("link", foreground=GREEN, underline=True)

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=25, pady=(0, 11))
        self.label(footer, "", bg=BG, fg=GREEN, textvariable=self.status).pack(side="left")
        self.label(footer, "建议现场复核后再决定是否采取防治措施", bg=BG, fg=MUTED).pack(side="right")
        self.show_message("等待选择照片",
                          "拍清叶片正面和叶背。识别害虫时，让可见虫体在照片中占足够面积。")
        self.charts.show(empty="运行识别后，这里将显示当前照片的模型图表。")

    def button(self, parent, text, command, *, primary=False):
        return tk.Button(parent, text=text, command=command, bg=GREEN if primary else PALE,
                         fg=WHITE if primary else GREEN, activebackground=DARK if primary else LINE,
                         activeforeground=WHITE if primary else INK, disabledforeground="#83988a",
                         relief="flat", font=(FONT, 10, "bold"), cursor="hand2",
                         padx=12, pady=8 if primary else 5)

    def choose(self):
        if self.busy:
            return
        name = filedialog.askopenfilename(
            title="选择农作物照片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if name:
            self.select(Path(name))

    def load_sample(self):
        title = self.sample_choice.get()
        path, mode = self.samples[title]
        self.select(path, mode, name=title)

    def select(self, path: Path, mode: str | None = None, *, name: str | None = None):
        try:
            image = read_image(path)
        except ValueError as exc:
            messagebox.showerror("无法导入照片", str(exc), parent=self.root)
            return
        self.load_image(image, name or path.name, mode)

    def paste(self):
        if self.busy:
            return "break"
        try:
            image = read_clipboard_image()
        except ValueError as exc:
            messagebox.showerror("无法粘贴图片", str(exc), parent=self.root)
            return "break"
        self.load_image(image, "剪贴板图片")
        return "break"

    def load_image(self, image: Image.Image, name: str, mode: str | None = None):
        self.image = image
        self.detections = ()
        if mode is not None:
            self.mode.set(mode)
        self.file_name.set(f"{name}  ·  {image.width} × {image.height} 像素")
        self.start_button.configure(state="normal")
        self.status.set("照片已就绪")
        self.draw_preview()
        self.tabs.select(0)
        self.clear_charts("运行识别后，这里将显示这张照片的图表。")
        self.show_message("照片已加载", "选择识别范围，再点击「开始识别」。")

    def draw_preview(self):
        self.preview.delete("all")
        width = self.preview.winfo_width()
        height = self.preview.winfo_height()
        if width < 5 or height < 5:
            return
        if self.image is None:
            self.preview.create_text(width / 2, height / 2 - 12, text="照片预览",
                                     font=(FONT, 17, "bold"), fill=GREEN)
            self.preview.create_text(width / 2, height / 2 + 19, text="JPG · PNG · WEBP · BMP",
                                     font=(FONT, 9), fill=MUTED)
            return
        scale = min(width / self.image.width, height / self.image.height)
        size = (max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale)))
        offset_x, offset_y = (width - size[0]) / 2, (height - size[1]) / 2
        image = self.image.resize(size, Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview.create_image(offset_x, offset_y, image=self.preview_image, anchor="nw")
        for index, detection in enumerate(self.detections, start=1):
            x1, y1, x2, y2 = detection.box
            x1, y1 = offset_x + x1 * scale, offset_y + y1 * scale
            x2, y2 = offset_x + x2 * scale, offset_y + y2 * scale
            self.preview.create_rectangle(x1, y1, x2, y2, outline="#91ffaf", width=3)
            label_y = min(y1, height - 22)
            label_x = min(x1, width - 24)
            self.preview.create_rectangle(label_x, label_y, label_x + 24, label_y + 22, fill=DARK, width=0)
            self.preview.create_text(label_x + 12, label_y + 11, text=str(index),
                                     fill=WHITE, font=(FONT, 9, "bold"))

    def start(self):
        if self.busy or self.image is None:
            return
        self.set_busy(True)
        self.detections = ()
        self.run_mode = self.mode.get()
        self.draw_preview()
        self.status.set("正在本地识别…")
        self.clear_charts("正在识别，图表会在分析结束后更新。")
        self.show_message("正在分析照片", "首次识别还需要加载所选模型。")
        self.executor.submit(self.analyze, self.image, self.run_mode)

    def set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        for button in (self.open_button, self.paste_button, self.start_button, *self.mode_buttons):
            button.configure(state=state)
        if self.samples:
            self.sample_button.configure(state=state)
            self.sample_choice.configure(state="disabled" if busy else "readonly")

    def clear_charts(self, message):
        self.chart_data = ()
        self.charts.show(empty=message)
        self.export_button.configure(state="disabled")

    def export_report(self):
        if not self.chart_data:
            return
        name = filedialog.asksaveasfilename(title="导出识别报告", defaultextension=".html",
                                           initialfile="田间识别报告.html",
                                           filetypes=[("HTML 报告", "*.html")])
        if not name:
            return
        try:
            write_report(Path(name), self.file_name.get(), MODES[self.run_mode],
                         self.report.get("1.0", "end-1c"), self.chart_data, self.sources)
        except OSError as exc:
            messagebox.showerror("报告保存失败", f"请选择有写入权限的目录。\n{exc}", parent=self.root)
            return
        self.status.set(f"已保存 {Path(name).name}")

    def analyze(self, image, mode):
        results = {}
        for key, model_class in (("disease", DiseaseModel), ("pest", PestModel)):
            if mode not in ("combined", key):
                continue
            try:
                if key not in self.models:
                    self.models[key] = model_class()
                results[key] = self.models[key].predict(image)
            except Exception as exc:
                results[key] = str(exc)
        self.finished.put(results)

    def poll(self):
        try:
            results = self.finished.get_nowait()
        except queue.Empty:
            pass
        else:
            self.set_busy(False)
            self.render(results)
            self.status.set("识别完成" if all(not isinstance(v, str) for v in results.values())
                            else "有模型未完成识别")
        self.root.after(75, self.poll)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def begin_report(self):
        self.sources.clear()
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        for tag in self.report.tag_names():
            if tag.startswith("source_"):
                self.report.tag_delete(tag)

    def end_report(self):
        self.report.configure(state="disabled")
        self.report.yview_moveto(0)

    def line(self, text="", tag=""):
        self.report.insert("end", text + "\n", tag)

    def show_message(self, title, body):
        self.begin_report()
        self.line(title, "heading")
        self.line(body, "muted")
        self.end_report()

    def guide(self, record):
        self.sources.append(record.source)
        self.line("现场核对与处理 · " + record.name, "strong")
        self.line(record.check)
        for i, step in enumerate(record.steps, start=1):
            self.line(f"{i}. {step}")
        link_tag = f"source_{self.report.index('end-1c').replace('.', '_')}"
        self.report.insert("end", "查看技术资料\n", ("link", link_tag))
        self.report.tag_bind(link_tag, "<Button-1>", lambda _event: webbrowser.open(record.source))
        self.report.tag_bind(link_tag, "<Enter>", lambda _event: self.report.configure(cursor="hand2"))
        self.report.tag_bind(link_tag, "<Leave>", lambda _event: self.report.configure(cursor="arrow"))

    def render(self, results):
        self.begin_report()
        if "disease" in results:
            self.line("叶片病害", "heading")
            result = results["disease"]
            if isinstance(result, DiseaseResult):
                self.render_disease(result)
            else:
                self.line("病害模型无法运行", "warning")
                self.line(result, "muted")
            self.line()
        if "pest" in results:
            self.line("可见害虫", "heading")
            result = results["pest"]
            if isinstance(result, tuple):
                self.detections = result
                self.render_pests(result)
            else:
                self.line("害虫模型无法运行", "warning")
                self.line(result, "muted")
        if any(not isinstance(value, str) for value in results.values()):
            self.line()
            self.line("模型得分供比较。病虫害持续扩展时，请联系当地农技或植保人员复核。", "muted")
        self.end_report()
        self.chart_data = charts_from_results(results)
        self.charts.show(self.chart_data)
        if any(not isinstance(value, str) for value in results.values()):
            self.export_button.configure(state="normal")
        self.draw_preview()

    def render_disease(self, result: DiseaseResult):
        title, description = D_STATUS[result.status]
        if result.status == "specific":
            title = "疑似" + disease_name(result.candidates[0].label)
        self.line(title, "strong" if result.status == "healthy" else "warning")
        self.line(description, "muted")
        health = "健康" if result.health.label == "healthy" else "病害"
        self.line(f"作物预测  {CROPS.get(result.crop.label, result.crop.label)}  {result.crop.score:.0%}"
                  f"     健康状态  {health}  {result.health.score:.0%}")
        self.line("细分类候选", "strong")
        for index, candidate in enumerate(result.candidates, start=1):
            self.line(f"{index}. {disease_name(candidate.label)}  {candidate.score:.0%}")
        if result.status == "specific":
            guide = DISEASES.get(result.candidates[0].label)
            if guide:
                self.guide(guide)
        else:
            self.line("复查建议", "strong")
            if result.status == "healthy":
                self.line("保持日常巡查。若肉眼看到斑点、畸形或卷叶，补拍并比较邻株。")
            else:
                self.line("补拍叶背、病斑边缘和整株。记录异常是否持续扩大，确认原因后再处理。")

    def render_pests(self, detections: tuple[Detection, ...]):
        if not detections:
            self.line("未检出达到显示阈值的害虫", "strong")
            self.line("查看叶背、嫩梢和心叶。若发现虫体或虫卵，可近距离补拍后再识别。", "muted")
            return
        self.line(f"检出 {len(detections)} 个疑似目标", "warning")
        for index, detection in enumerate(detections, start=1):
            prediction = detection.prediction
            self.line(f"{index}. {pest_name(prediction.label)}  {prediction.score:.0%}")
        for label in dict.fromkeys(detection.prediction.label for detection in detections):
            self.guide(pest_guide(label))


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
