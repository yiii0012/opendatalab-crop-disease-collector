"""一键运行指南二的 7 步数据流水线。"""

from __future__ import annotations

import argparse
import sys

from src import (
    step1_inventory, step2_clean, step3_integrate, step4_eda,
    step5_candidates, step6_select, step7_verify, build_report,
)

STEPS = [
    ("1 盘点原始数据", step1_inventory),
    ("2 质量检查与清洗", step2_clean),
    ("3 多源整合与核查", step3_integrate),
    ("4 探索性数据分析", step4_eda),
    ("5 候选数据集构建比较", step5_candidates),
    ("6 确定最终数据集", step6_select),
    ("7 保存并核验", step7_verify),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--from-step", type=int, default=1, help="从第几步开始（1-7）")
    parser.add_argument("--to-step", type=int, default=7)
    parser.add_argument("--report", action="store_true", help="结束后生成 HTML 报告")
    args = parser.parse_args()

    for i, (name, mod) in enumerate(STEPS, 1):
        if i < args.from_step or i > args.to_step:
            continue
        print(f"\n===== 第 {i} 步：{name} =====")
        mod.main(args.config)

    if args.report:
        print("\n===== 生成 HTML 数据集报告 =====")
        build_report.main(args.config)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
