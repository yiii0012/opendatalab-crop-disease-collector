# -*- coding: utf-8 -*-
"""传统机器学习建模实验（对应《机器学习实战项目指南三》分步要求 2-8）。

统一使用 ml_features.py 缓存的特征与官方 train/val/test 划分：
  1. 多数类基线 + 6 种 sklearn 模型初始对照（作物/健康/25类 三个输出）
  2. SVM 超参数网格调整
  3. 数据方案比较：特征组合、每类训练样本量（每次只改一项）
  4. 代表性案例导出（供报告分析）
  5. 改进：类别权重、软投票集成
  6. 稳定性：5 个种子重抽验证集，比较两套方案波动
  7. 合并 train+val 重训最终方案，在预留 test 上评估并保存模型

所有表格写入 outputs/ml/*.csv，图写入 outputs/ml/figs/*.png，
标量结果写入 outputs/ml/summary.json，避免报告中的数字手工填写。
"""
from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config as C

warnings.filterwarnings("ignore")

ML_DIR = C.OUTPUT_DIR / "ml"
FIG_DIR = ML_DIR / "figs"
CASE_DIR = ML_DIR / "cases"
PRED_DIR = ML_DIR / "predictions"
for d in (FIG_DIR, CASE_DIR, PRED_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
TASKS = {"crop": "y_crop", "health": "y_health", "full": "y_full"}


# ---------------------------------------------------------------- 数据
def load_features():
    z = np.load(ML_DIR / "features.npz", allow_pickle=True)
    data = {}
    for split in ("train", "val", "test"):
        data[split] = {
            "deep": z[f"X_deep_{split}"],
            "hsv": z[f"X_hsv_{split}"],
            "rid": z[f"rid_{split}"],
            "path": z[f"path_{split}"],
        }
        for t, key in TASKS.items():
            data[split][t] = z[f"{key}_{split}"]
    classes = {
        "crop": list(z["crop_classes"].astype(str)),
        "health": list(z["health_classes"].astype(str)),
        "full": list(z["full_classes"].astype(str)),
    }
    return data, classes


def scale_fit(Xtr, *others):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    return (Xtr_s,) + tuple(scaler.transform(X) for X in others) + (scaler,)


def metrics(y_true, y_pred):
    return {
        "acc": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }


def make_models():
    """初始参数：除保证收敛/并行的工程设置外，均为 sklearn 默认值。"""
    return {
        "MajorityBaseline": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
        "GaussianNB": GaussianNB(),
    }


def fit_eval(model, Xtr, ytr, Xva, yva):
    model.fit(Xtr, ytr)
    pred = model.predict(Xva)
    return pred, metrics(yva, pred)


def crop_prefix(label: str, crop_names):
    for c in sorted(crop_names, key=len, reverse=True):
        if label == c or label.startswith(c + " "):
            return c
    return label.split(" ")[0]


def is_healthy(full_label: str):
    return full_label.endswith("healthy")


# ---------------------------------------------------------------- 主流程
def main():
    data, classes = load_features()
    summary = {"seed": SEED, "n_train": len(data["train"]["deep"]),
               "n_val": len(data["val"]["deep"]), "n_test": len(data["test"]["deep"]),
               "n_full_classes": len(classes["full"])}

    # 保留原始特征：交叉验证/合并重训时必须在对应训练折上重新 fit 标准化器，
    # 不能对“已标准化数据”二次 fit 后再去变换原始 test 特征。
    Xtr_raw, Xva_raw, Xte_raw = (data["train"]["deep"], data["val"]["deep"],
                                 data["test"]["deep"])
    Xtr_d, Xva_d, Xte_d, scaler_d = scale_fit(Xtr_raw, Xva_raw, Xte_raw)
    Xtr_h, Xva_h, Xte_h, _ = scale_fit(
        data["train"]["hsv"], data["val"]["hsv"], data["test"]["hsv"])
    Xtr_c = np.hstack([Xtr_d, Xtr_h])
    Xva_c = np.hstack([Xva_d, Xva_h])
    Xte_c = np.hstack([Xte_d, Xte_h])

    # ========== 步骤2：基线 + 6 模型初始对照（三个任务） ==========
    rows = []
    initial_val_pred = {"rid": data["val"]["rid"]}
    for task in TASKS:
        ytr, yva = data["train"][task], data["val"][task]
        for name, model in make_models().items():
            pred, m = fit_eval(model, Xtr_d, ytr, Xva_d, yva)
            rows.append({"task": task, "model": name, **m})
            if task == "full":
                initial_val_pred[name] = pred
        print(f"[步骤2] {task} 初始对照完成")
    initial_df = pd.DataFrame(rows)
    initial_df.to_csv(ML_DIR / "step2_initial_compare.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(initial_val_pred).to_csv(PRED_DIR / "step2_val_predictions.csv",
                                         index=False, encoding="utf-8-sig")

    full_init = initial_df[initial_df.task == "full"].sort_values("macro_f1", ascending=False)
    summary["initial_full_best"] = full_init.iloc[0]["model"]
    summary["initial_full_table"] = full_init.to_dict("records")

    # ========== 步骤3：SVM 参数调整（full） ==========
    ytr_f, yva_f = data["train"]["full"], data["val"]["full"]
    tune_rows = []
    for C in [0.1, 1.0, 10.0, 100.0]:
        for gamma in ["scale", 0.01, 0.001]:
            svm = SVC(kernel="rbf", C=C, gamma=gamma, random_state=SEED)
            pred, m = fit_eval(svm, Xtr_d, ytr_f, Xva_d, yva_f)
            tune_rows.append({"C": C, "gamma": str(gamma), **m})
    tune_df = pd.DataFrame(tune_rows).sort_values("macro_f1", ascending=False)
    tune_df.to_csv(ML_DIR / "step3_svm_tuning.csv", index=False, encoding="utf-8-sig")
    best = tune_df.iloc[0]
    best_C, best_gamma = float(best["C"]), best["gamma"]
    best_gamma = float(best_gamma) if best_gamma not in ("scale", "auto") else best_gamma
    summary["tuning"] = {"best_C": best_C, "best_gamma": str(best_gamma),
                         "best_macro_f1": float(best["macro_f1"]),
                         "best_acc": float(best["acc"]),
                         "default_macro_f1": float(
                             tune_df[(tune_df.C == 1.0) & (tune_df.gamma == "scale")]["macro_f1"].iloc[0])}
    print(f"[步骤3] SVM 最优 C={best_C}, gamma={best_gamma}, "
          f"macroF1={best['macro_f1']}")

    tuned_svm = SVC(kernel="rbf", C=best_C, gamma=best_gamma, random_state=SEED)
    tuned_pred, tuned_m = fit_eval(tuned_svm, Xtr_d, ytr_f, Xva_d, yva_f)

    # ========== 步骤4：数据方案比较（固定 SVM 默认参数，单变量） ==========
    data_rows = []
    # 4a 特征组合
    feature_sets = {"HSV手工特征": (Xtr_h, Xva_h),
                    "深度特征": (Xtr_d, Xva_d),
                    "深度+HSV拼接": (Xtr_c, Xva_c)}
    for fname, (A, B) in feature_sets.items():
        _, m = fit_eval(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
                        A, ytr_f, B, yva_f)
        data_rows.append({"experiment": "特征组合", "setting": fname,
                          "n_train": len(A), **m})
    # 4b 每类训练样本量
    rng = np.random.RandomState(SEED)
    for n_per_class in [10, 20, 30]:
        idx = []
        for c in np.unique(ytr_f):
            c_idx = np.where(ytr_f == c)[0]
            if len(c_idx) > n_per_class:
                c_idx = rng.choice(c_idx, n_per_class, replace=False)
            idx.extend(c_idx.tolist())
        idx = np.array(idx)
        _, m = fit_eval(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
                        Xtr_d[idx], ytr_f[idx], Xva_d, yva_f)
        data_rows.append({"experiment": "每类样本量", "setting": f"每类{n_per_class}张",
                          "n_train": len(idx), **m})
    data_df = pd.DataFrame(data_rows)
    data_df.to_csv(ML_DIR / "step4_data_scheme.csv", index=False, encoding="utf-8-sig")
    print("[步骤4] 数据方案比较完成")

    # ========== 步骤5：代表性案例（基于调参后、改进前的 SVM） ==========
    proba_model = SVC(kernel="rbf", C=best_C, gamma=best_gamma,
                      probability=True, random_state=SEED)
    proba_model.fit(Xtr_d, ytr_f)
    va_proba = proba_model.predict_proba(Xva_d)
    va_pred = proba_model.predict(Xva_d)
    va_conf = va_proba.max(axis=1)
    full_names = classes["full"]
    crop_names = classes["crop"]

    val_detail = pd.DataFrame({
        "rid": data["val"]["rid"], "path": data["val"]["path"],
        "true": [full_names[i] for i in yva_f],
        "pred": [full_names[i] for i in va_pred],
        "conf": va_conf.round(4),
    })
    val_detail["true_crop"] = val_detail.true.map(lambda s: crop_prefix(s, crop_names))
    val_detail["pred_crop"] = val_detail.pred.map(lambda s: crop_prefix(s, crop_names))
    val_detail["true_healthy"] = val_detail.true.map(is_healthy)
    val_detail["pred_healthy"] = val_detail.pred.map(is_healthy)
    val_detail.to_csv(PRED_DIR / "step5_val_predictions_tuned.csv",
                      index=False, encoding="utf-8-sig")

    cases = []
    # 案例1：高置信正确（优先病害类，更有展示意义）
    correct = val_detail[(val_detail.true == val_detail.pred) &
                         (~val_detail.true_healthy)].sort_values("conf", ascending=False)
    if len(correct):
        cases.append(("correct", "高置信正确识别", correct.iloc[0]))
    # 案例2：健康/病害判定错误，且模型较自信
    herr = val_detail[val_detail.true_healthy != val_detail.pred_healthy].copy()
    herr = herr.sort_values("conf", ascending=False)
    if len(herr):
        cases.append(("health_error", "健康/病害混淆", herr.iloc[0]))
    # 案例3：同一作物下近缘病害子类混淆
    sib = val_detail[(val_detail.true != val_detail.pred) &
                     (val_detail.true_crop == val_detail.pred_crop) &
                     (val_detail.true_healthy == val_detail.pred_healthy)]
    if not len(sib):  # 放宽：同作物即可
        sib = val_detail[(val_detail.true != val_detail.pred) &
                         (val_detail.true_crop == val_detail.pred_crop)]
    sib = sib.sort_values("conf", ascending=False)
    if len(sib):
        cases.append(("sibling_confusion", "同作物近缘类别混淆", sib.iloc[0]))

    case_records = []
    for kind, title, row in cases:
        src = Path(row["path"])
        dst = CASE_DIR / f"{kind}_{row['rid']}.jpg"
        if src.exists():
            shutil.copy2(src, dst)
        case_records.append({
            "kind": kind, "title": title, "rid": row["rid"],
            "image": str(dst), "source_path": str(src),
            "true": row["true"], "pred": row["pred"], "conf": float(row["conf"]),
            "true_crop": row["true_crop"], "pred_crop": row["pred_crop"],
        })
    summary["cases"] = case_records
    print(f"[步骤5] 导出 {len(case_records)} 个案例")

    # ========== 步骤6：改进（类别权重 / 软投票集成） ==========
    imp_rows = [{"scheme": "调参SVM(改进前)", **tuned_m}]
    weighted = SVC(kernel="rbf", C=best_C, gamma=best_gamma,
                   class_weight="balanced", random_state=SEED)
    w_pred, w_m = fit_eval(weighted, Xtr_d, ytr_f, Xva_d, yva_f)
    imp_rows.append({"scheme": "类别权重balanced-SVM", **w_m})

    ensemble = VotingClassifier(estimators=[
        ("svm", SVC(kernel="rbf", C=best_C, gamma=best_gamma,
                    probability=True, random_state=SEED)),
        ("rf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
        ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
    ], voting="soft", n_jobs=-1)
    e_pred, e_m = fit_eval(ensemble, Xtr_d, ytr_f, Xva_d, yva_f)
    imp_rows.append({"scheme": "SVM+RF+LR软投票", **e_m})

    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(ML_DIR / "step6_improvement.csv", index=False, encoding="utf-8-sig")
    print("[步骤6] 改进比较：\n", imp_df.to_string(index=False))

    # 按 val macro-F1 选最终方案（若改进无提升则保留调参 SVM）
    best_imp = imp_df.sort_values("macro_f1", ascending=False).iloc[0]
    final_name = best_imp["scheme"]
    summary["improvement"] = imp_df.to_dict("records")
    summary["final_val_scheme"] = final_name

    def build_final_model(name):
        if name == "类别权重balanced-SVM":
            return SVC(kernel="rbf", C=best_C, gamma=best_gamma,
                       class_weight="balanced", random_state=SEED)
        if name == "SVM+RF+LR软投票":
            return VotingClassifier(estimators=[
                ("svm", SVC(kernel="rbf", C=best_C, gamma=best_gamma,
                            probability=True, random_state=SEED)),
                ("rf", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
            ], voting="soft", n_jobs=-1)
        return SVC(kernel="rbf", C=best_C, gamma=best_gamma, random_state=SEED)

    # ========== 步骤7：稳定性（5 轮重抽验证集，两套方案） ==========
    X_pool_raw = np.vstack([Xtr_raw, Xva_raw])
    y_pool = np.concatenate([ytr_f, yva_f])
    sss = StratifiedShuffleSplit(n_splits=5, test_size=len(yva_f), random_state=SEED)
    stab_rows = []
    for rnd, (tr_idx, va_idx) in enumerate(sss.split(X_pool_raw, y_pool), start=1):
        fold_scaler = StandardScaler().fit(X_pool_raw[tr_idx])
        Xf_tr = fold_scaler.transform(X_pool_raw[tr_idx])
        Xf_va = fold_scaler.transform(X_pool_raw[va_idx])
        for scheme_name, builder in [
            ("RF默认参数", lambda: RandomForestClassifier(
                n_estimators=100, random_state=SEED, n_jobs=-1)),
            (final_name, lambda: build_final_model(final_name)),
        ]:
            model = builder()
            _, m = fit_eval(model, Xf_tr, y_pool[tr_idx], Xf_va, y_pool[va_idx])
            stab_rows.append({"round": rnd, "scheme": scheme_name, **m})
        print(f"[步骤7] 稳定性第 {rnd}/5 轮完成")
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(ML_DIR / "step7_stability.csv", index=False, encoding="utf-8-sig")
    stab_summary = {}
    for name, g in stab_df.groupby("scheme"):
        stab_summary[name] = {
            "acc_mean": round(g.acc.mean(), 4), "acc_std": round(g.acc.std(ddof=0), 4),
            "macro_f1_mean": round(g.macro_f1.mean(), 4),
            "macro_f1_std": round(g.macro_f1.std(ddof=0), 4),
        }
    # 每轮优劣是否翻转
    pivot = stab_df.pivot(index="round", columns="scheme", values="macro_f1")
    cols = list(pivot.columns)
    wins = (pivot[cols[0]] > pivot[cols[1]]).sum()
    summary["stability"] = {"per_scheme": stab_summary,
                            "round_wins": {cols[0]: int(wins), cols[1]: int(5 - wins)}}

    # ========== 步骤8：合并 train+val 重训，test 最终评估 ==========
    X_trainval_raw = np.vstack([Xtr_raw, Xva_raw])
    y_trainval = np.concatenate([ytr_f, yva_f])
    scaler_final = StandardScaler().fit(X_trainval_raw)
    Xtv_s = scaler_final.transform(X_trainval_raw)
    Xte_s = scaler_final.transform(Xte_raw)

    final_model = build_final_model(final_name)
    final_model.fit(Xtv_s, y_trainval)
    te_pred = final_model.predict(Xte_s)
    if hasattr(final_model, "predict_proba"):
        te_conf = final_model.predict_proba(Xte_s).max(axis=1)
    else:
        te_conf = np.full(len(te_pred), np.nan)
    test_m = metrics(data["test"]["full"], te_pred)
    summary["test"] = test_m

    report = classification_report(data["test"]["full"], te_pred,
                                   target_names=full_names, digits=4, zero_division=0)
    (ML_DIR / "step8_test_classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame([{"task": "full", "scheme": final_name, **test_m}]).to_csv(
        ML_DIR / "step8_test_metrics.csv", index=False, encoding="utf-8-sig")

    test_detail = pd.DataFrame({
        "rid": data["test"]["rid"], "path": data["test"]["path"],
        "true": [full_names[i] for i in data["test"]["full"]],
        "pred": [full_names[i] for i in te_pred],
        "conf": np.round(te_conf, 4),
    })
    test_detail.to_csv(PRED_DIR / "step8_test_predictions.csv",
                       index=False, encoding="utf-8-sig")

    joblib.dump({
        "model": final_model,
        "scaler": scaler_final,
        "feature": "mobilenetv3_small_576d_imagenet",
        "classes": classes,
        "scheme": final_name,
        "best_svm_params": {"C": best_C, "gamma": str(best_gamma)},
    }, ML_DIR / "final_ml_model.joblib")

    # ========== 绘图（图内使用英文，避免中文字体缺失） ==========
    plot_all(initial_df, tune_df, data_df, imp_df, stab_df,
             data["test"]["full"], te_pred, full_names)

    with open(ML_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n[完成] 全部实验结果写入", ML_DIR)
    print(json.dumps({"test": test_m, "final_scheme": final_name},
                     ensure_ascii=False, indent=2))


def plot_all(initial_df, tune_df, data_df, imp_df, stab_df, yte, tep, names):
    # 图1 初始模型对比（full）
    g = initial_df[initial_df.task == "full"].sort_values("macro_f1", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.acc, 0.4, label="Accuracy")
    ax.bar(x + 0.2, g.macro_f1, 0.4, label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(g.model, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("Initial model comparison (25-class)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_initial_compare.png", dpi=160)
    plt.close(fig)

    # 图2 SVM 调参热力图
    pv = tune_df.copy()
    pv["gamma"] = pv["gamma"].astype(str)
    mat = pv.pivot(index="C", columns="gamma", values="macro_f1")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    im = ax.imshow(mat.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title("SVM tuning: validation Macro-F1")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:.3f}", ha="center", va="center",
                    color="white" if mat.values[i, j] > mat.values.max() * 0.7 else "black",
                    fontsize=8)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_tuning.png", dpi=160)
    plt.close(fig)

    # 图3 数据方案（两个子图）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, exp in zip(axes, ["特征组合", "每类样本量"]):
        sub = data_df[data_df.experiment == exp]
        ax.bar(range(len(sub)), sub.macro_f1, color="#4C78A8")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub.setting, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, max(0.8, sub.macro_f1.max() + 0.1))
        ax.set_ylabel("Macro-F1")
        ax.set_title(exp)
        for i, v in enumerate(sub.macro_f1):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_data_scheme.png", dpi=160)
    plt.close(fig)

    # 图4 改进
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(imp_df))
    ax.bar(x - 0.2, imp_df.acc, 0.4, label="Accuracy")
    ax.bar(x + 0.2, imp_df.macro_f1, 0.4, label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(imp_df.scheme, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Improvement comparison (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_improvement.png", dpi=160)
    plt.close(fig)

    # 图5 稳定性
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, g in stab_df.groupby("scheme"):
        ax.plot(g["round"], g.macro_f1, "-o", label=name)
    ax.set_xlabel("re-split round")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0, 1)
    ax.set_title("Stability across 5 re-sampled validation sets")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_stability.png", dpi=160)
    plt.close(fig)

    # 图6 test 混淆矩阵
    cm = confusion_matrix(yte, tep, labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test confusion matrix")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_test_confusion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
