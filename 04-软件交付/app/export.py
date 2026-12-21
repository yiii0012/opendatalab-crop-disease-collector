from datetime import datetime
from html import escape
from pathlib import Path

from charts import Chart


def write_report(path: Path, photo: str, mode: str, summary: str,
                 charts: tuple[Chart, ...], sources: list[str]) -> None:
    sections = []
    for chart in charts:
        bars = []
        for label, value in chart.bars:
            width = 100 * value / chart.maximum
            bars.append(
                f'<div class="bar-label"><span>{escape(label)}</span>'
                f'<strong>{chart.display(value)}</strong></div>'
                f'<div class="track"><div class="bar" style="width:{width:.4f}%"></div></div>'
            )
        content = "".join(bars) if bars else f"<p>{escape(chart.empty)}</p>"
        scale = f" · 范围 0–{chart.maximum}" if bars else ""
        sections.append(
            f"<section><h2>{escape(chart.title)}</h2>{content}"
            f'<p class="axis">{escape(chart.axis + scale)}</p></section>'
        )
    links = "".join(
        f'<li><a href="{escape(source, quote=True)}">{escape(source)}</a></li>'
        for source in dict.fromkeys(sources)
    )
    references = f"<h2>技术资料</h2><ul>{links}</ul>" if links else ""
    local_time = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>田间识别 · 识别记录</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; color: #192e25; background: #edf2ed; font: 16px/1.6 "Microsoft YaHei UI", sans-serif; }}
main {{ max-width: 850px; margin: 28px auto; padding: 24px; background: white; }}
h1, h2, a {{ color: #226344; }}
h1 {{ margin: 0 0 8px; }}
h2 {{ font-size: 19px; }}
dl {{ display: grid; grid-template-columns: 5em 1fr; gap: 4px; }}
dd {{ margin: 0; overflow-wrap: anywhere; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; font: inherit; }}
section {{ margin: 14px 0; padding: 0 16px 10px; border: 1px solid #d6e2d9; border-radius: 5px; break-inside: avoid; }}
.bar-label {{ display: flex; justify-content: space-between; gap: 12px; }}
.axis {{ color: #4c6659; font-size: 14px; }}
.track {{ background: #e5f1e6; margin: 3px 0 10px; }}
.bar {{ background: #226344; height: 10px; print-color-adjust: exact; }}
li {{ overflow-wrap: anywhere; }}
@media print {{ body, main {{ background: white; margin: 0; }} }}
</style></head>
<body><main><h1>田间识别 · 识别记录</h1>
<dl><dt>照片</dt><dd>{escape(photo)}</dd><dt>识别范围</dt><dd>{escape(mode)}</dd>
<dt>导出时间</dt><dd>{local_time}</dd></dl>
<h2>识别与处理建议</h2><pre>{escape(summary.rstrip())}</pre>
<h2>数据图表</h2>{''.join(sections)}{references}
</main></body></html>"""
    path.write_text(document, encoding="utf-8")
