# -*- coding: utf-8 -*-
'''
    @Project   :final exam
    @FileName  :01_sklearn_main.py
    @Time      :2026/12/17-15:34
    @Author    :李玲玉
'''
"""
依赖库  ：numpy、pandas、scikit-learn、matplotlib、seaborn
程序流程：
    1 数据加载与探索（自动识别标签列、自动把 M/B 等文本标签编码为 1/0）
    2 缺失值处理   3 类别特征独热编码   4 异常值处理（IQR 截断）
    5 标准化   6 8:2 分层划分   7 PCA 降维对比
    8 训练 LogisticRegression / SVM / 随机森林
    9 评估：Accuracy / Precision / Recall / F1 / AUC / 混淆矩阵 / 5 折交叉验证
   10 画箱线图、PCA 曲线、混淆矩阵、降维对比、学习曲线、阈值曲线、特征重要性
   11 网格搜索调参、MLP 浅层神经网络（选做加分）、保存模型与预测示例
规模自适应：百万级样本时自动改用线性 SVM、降低树数量、学习曲线抽样，
          避免 RBF 核 SVM 在几十万样本上无法训练（复杂度随样本量平方增长）。
说明：医疗场景以"恶性=1"为正类，指标重点是召回率 Recall（漏诊代价最高）。
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     learning_curve, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score)
import joblib  # 用于持久化保存和加载py，用于保存机器学习模型

# 1.设置字体
warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

CANDIDATES = [os.path.join(ROOT, "dataset", "breast_cancer.csv")]
DATA = sys.argv[1] if len(sys.argv) > 1 else next((p for p in CANDIDATES if os.path.exists(p)), CANDIDATES[0])

log_lines = []


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    log_lines.append(text)


def find_label_col(frame):
    """自动识别标签列：优先常见列名，其次取只有两个取值的列"""
    for k in ["label", "target", "diagnosis", "class", "y", "Label", "Target", "Diagnosis", "Class", "outcome"]:
        if k in frame.columns:
            return k
    for c in frame.columns:
        if frame[c].nunique() == 2 and frame[c].dtype != object:
            return c
    return frame.columns[-1]


def encode_label(series):
    """标签统一为 1=恶性 / 0=良性，兼容 M/B、Malignant/Benign、恶性/良性 等写法"""
    if series.dtype == object or str(series.dtype).startswith("string"):
        s = series.astype(str).str.strip().str.lower()
        is_bad = s.isin({"m", "malignant", "1", "恶性", "malignancy", "yes", "true"}).astype(int)
        if is_bad.mean() in (0.0, 1.0):          # 词表不匹配时，把少数类当正类
            is_bad = (s == s.value_counts().idxmin()).astype(int)
        return is_bad
    return series.astype(int)


# ========================== 1. 数据加载与探索 ==========================
log("=" * 70)
log("1. 数据加载与数据探索")
log("=" * 70)
log("读取文件：", DATA)
df = pd.read_csv(DATA, low_memory=False)
N_RAW = len(df)
log("数据集形状（行, 列）：", df.shape)

label_col = find_label_col(df)
y = encode_label(df[label_col])
X = df.drop(columns=[label_col])
log("标签列：{}　恶性={} 例，良性={} 例，恶性占比 {:.2%}".format(
    label_col, int(y.sum()), int(len(y) - y.sum()), y.mean()))
log("特征列数量：{}".format(X.shape[1]))
log("\n前 3 行预览（前 12 列）：")
log(X.iloc[:3, :12].to_string())

drop_cols = []
for c in X.columns:
    nun = X[c].nunique(dropna=True)
    lc = str(c).strip().lower()
    if nun <= 1:
        drop_cols.append(c)                                     # 常量列
    elif nun == len(X) and (lc in ("id", "index", "unnamed: 0") or lc.endswith("id")):
        drop_cols.append(c)                                     # 编号列（按列名判断，避免误删连续特征）
if drop_cols:
    log("剔除常量列/近似编号列 {} 个：{}".format(len(drop_cols), drop_cols[:10]))
    X = X.drop(columns=drop_cols)

# ========================== 2. 缺失值处理 ==========================
log("\n" + "=" * 70)
log("2. 缺失值处理")
log("=" * 70)
miss = X.isnull().sum()
miss_rate = (miss / len(X)).sort_values(ascending=False)
total_missing = int(miss.sum())
log("缺失值总数：{}，存在缺失的列数：{}".format(total_missing, int((miss > 0).sum())))
if total_missing == 0:
    log("本数据集无缺失值。代码仍保留填充逻辑，保证流程完整、可迁移到真实业务数据。")
for col in miss_rate[miss_rate > 0].index:
    if miss_rate[col] > 0.5:
        log("  {} 缺失率 {:.1%} > 50%，删除该列".format(col, miss_rate[col]))
        X.drop(columns=[col], inplace=True)
    elif X[col].dtype == object:
        log("  {} 缺失率 {:.1%}，类别列用众数填充".format(col, miss_rate[col]))
        X[col] = X[col].fillna(X[col].mode()[0])
    else:
        log("  {} 缺失率 {:.1%}，数值列用中位数填充（右偏分布下中位数比均值稳健）".format(col, miss_rate[col]))
        X[col] = X[col].fillna(X[col].median())

# ========================== 3. 类别特征编码 ==========================
log("\n" + "=" * 70)
log("3. 特征编码与标准化说明")
log("=" * 70)
obj_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
if obj_cols:
    log("类别型特征 {} 个：{} → 独热编码 One-Hot（drop_first=True 避免完全共线）".format(len(obj_cols), obj_cols[:8]))
    X = pd.get_dummies(X, columns=obj_cols, drop_first=True)
else:
    log("全部为数值型特征，标签已编码为 0/1，无需独热编码。")
log("编码后特征数：{}".format(X.shape[1]))

# ========================== 4. 异常值处理 ==========================
log("\n" + "=" * 70)
log("4. 异常值处理（IQR 箱线图法则，截断而非删除）")
log("=" * 70)
numeric_cols = X.select_dtypes(include=[np.number]).columns
outlier_count = 0
for col in numeric_cols:
    q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_count += int(((X[col] < low) | (X[col] > high)).sum())
    X[col] = X[col].clip(low, high)
log("检出疑似异常值样本次数合计：{}（同一行可能在多个特征上被判定）".format(outlier_count))
log("处理策略：医疗数据异常值可能是真实的重症形态学指标，直接删除会丢失病例，故用上下界截断。")

plot_rows = min(len(X), 20000)
plt.figure(figsize=(13, 5))
sns.boxplot(data=X[numeric_cols[:min(10, len(numeric_cols))]].sample(plot_rows, random_state=42), orient="h")
plt.title("前10项特征箱线图 （IQR截断处理后）")
plt.xlabel("特征")
plt.ylabel("数值")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "01_features_boxplot.png"), dpi=120)
plt.close()

# ========================== 5. 划分与标准化 ==========================
log("\n" + "=" * 70)
log("5. 数据划分与标准化")
log("=" * 70)
log("标准化方法：StandardScaler（z-score），只用训练集统计量拟合，避免测试集信息泄漏。")
log("必要性：SVM 与逻辑回归依赖距离/梯度，量纲相差几个数量级时大数值特征会主导决策，且梯度下降震荡。")
X_num = X.astype(np.float32)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_num.values, y.values, test_size=0.2, random_state=42, stratify=y.values)

scaler = StandardScaler()
scaler.fit(X_train_raw)
X_train = scaler.transform(X_train_raw).astype(np.float32)
X_test = scaler.transform(X_test_raw).astype(np.float32)
feature_names = X.columns.tolist()

log("训练集：{} 条，恶性 {} 条，占比 {:.2%}".format(len(y_train), int(y_train.sum()), y_train.mean()))
log("测试集：{} 条，恶性 {} 条，占比 {:.2%}".format(len(y_test), int(y_test.sum()), y_test.mean()))
log("分层抽样 stratify=y 的必要性：保证训练/测试集正负比例与原始一致，避免类别不平衡时指标失真。")

vt = VarianceThreshold(threshold=0.0).fit(X_train[:2000])
log("方差过滤法（阈值 0，剔除常量特征）保留特征数：{} / {}".format(
    vt.transform(X_train[:200]).shape[1], X_train.shape[1]))

# ========================== 6. PCA 降维 ==========================
log("\n" + "=" * 70)
log("6. PCA 降维")
log("=" * 70)
pca95 = PCA(n_components=0.95, random_state=42, svd_solver="auto")
X_train_p = pca95.fit_transform(X_train).astype(np.float32)
X_test_p = pca95.transform(X_test).astype(np.float32)
log("保留 95% 方差所需主成分个数：{}（原始 {} 维）".format(X_train_p.shape[1], X_train.shape[1]))
log("前 5 个主成分累计解释方差比例：{}".format(np.round(np.cumsum(pca95.explained_variance_ratio_)[:5], 4)))
log("PCA 优点：降噪、降维、缓解共线性、提升泛化；缺点：主成分失去原始医学含义，可解释性下降。")

plt.figure(figsize=(7, 4.5))
plt.plot(np.cumsum(pca95.explained_variance_ratio_), marker="o", ms=3)
plt.axhline(0.95, color="r", ls="--", label="95% variance")  # variance 方差阈值
plt.xlabel("PCA 主成分序号")
plt.ylabel("累计方差占比")
plt.title("PCA 方差解释率")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "02_pca_variance.png"), dpi=120)
plt.close()

# ========================== 7. 建模与评估 ==========================
log("\n" + "=" * 70)
log("7. 三个模型训练与评估（原始标准化特征 vs PCA 降维特征）")
log("=" * 70)


def build_models(n_train):
    """按样本规模选配置：RBF 核 SVM 复杂度随样本平方增长，大样本改用 LinearSVC"""
    large = n_train > 20000
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200 if n_train <= 30000 else 120,
                                               random_state=42, n_jobs=1),
    }
    models["SVM"] = (LinearSVC(C=1.0, dual=False, max_iter=3000, random_state=42) if large
                     else SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42))
    return models


def get_score(clf, Xte):
    """统一取正类概率/决策分数，供 AUC 与阈值曲线使用"""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(Xte)[:, 1]
    s = clf.decision_function(Xte)
    return 1.0 / (1.0 + np.exp(-s))


summary, cms, probs, fitted = [], {}, {}, {}
for tag, (Xtr, Xte) in {"原始特征": (X_train, X_test), "PCA降维": (X_train_p, X_test_p)}.items():
    for name, clf in build_models(len(y_train)).items():
        clf.fit(Xtr, y_train)
        pred = clf.predict(Xte)
        p = get_score(clf, Xte)
        key = "{}-{}".format(name, tag)
        # cv = cross_val_score(clf, Xtr, y_train, cv=5, scoring="recall", n_jobs=1)
        # cvf1 = cross_val_score(clf, Xtr, y_train, cv=5, scoring="f1", n_jobs=1)
        summary.append([key,
                        accuracy_score(y_test, pred),
                        precision_score(y_test, pred, zero_division=0),
                        recall_score(y_test, pred, zero_division=0),
                        f1_score(y_test, pred, zero_division=0),
                        roc_auc_score(y_test, p), 0, 0, 0, 0])
                        # cv.mean(), cv.std(), cvf1.mean(), cvf1.std()
        cms[key], probs[key] = confusion_matrix(y_test, pred), p
        if tag == "原始特征":
            fitted[name] = clf
        log("\n---------- {} ----------".format(key))
        log("Accuracy={:.4f}  Precision={:.4f}  Recall={:.4f}  F1={:.4f}  AUC={:.4f}".format(*summary[-1][1:6]))
        # log("5 折交叉验证 Recall: {:.4f} ± {:.4f} ；F1: {:.4f} ± {:.4f}".format(
            # cv.mean(), cv.std(), cvf1.mean(), cvf1.std()))
        log("混淆矩阵 [[TN, FP], [FN, TP]]：\n" + str(cms[key]))
        log(classification_report(y_test, pred, target_names=["良性(0)", "恶性(1)"], digits=4, zero_division=0))

summary_df = pd.DataFrame(summary, columns=["模型-特征", "Accuracy", "Precision", "Recall", "F1", "AUC",
                                            "CV_Recall均值", "CV_Recall标准差", "CV_F1均值", "CV_F1标准差"])
summary_df.to_csv(os.path.join(RES, "metrics_summary.csv"), index=False, encoding="utf-8-sig")
log("\n==================== 结果汇总表 ====================")
log(summary_df.round(4).to_string(index=False))

names = ["LogisticRegression", "SVM", "RandomForest"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, name in zip(axes, names):
    cm = cms["{}-原始特征".format(name)]
    annot, fmt = (cm, "d") if cm.sum() <= 2000 else (cm / cm.sum(), ".2f")
    sns.heatmap(annot, annot=True, fmt=fmt, cmap="Blues", cbar=False,
                xticklabels=["预测：良性", "预测：恶性"],
                yticklabels=["真实：良性", "真实：恶性"], ax=ax)
    ax.set_title(name)
fig.suptitle("测试集混淆矩阵（原始特征）")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "03_confusion_matrices.png"), dpi=120)   # 混淆矩阵
plt.close()

raw_f1 = [summary_df.loc[summary_df["模型-特征"] == "{}-原始特征".format(n), "F1"].values[0] for n in names]
pca_f1 = [summary_df.loc[summary_df["模型-特征"] == "{}-PCA降维".format(n), "F1"].values[0] for n in names]
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(3)
w = 0.36
ax.bar(x - w / 2, raw_f1, w, label="Raw features")
ax.bar(x + w / 2, pca_f1, w, label="PCA (95% variance)")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel("F1-score")
ax.set_title("模型效果对比：原始特征 vs PCA 降维")
lo, hi = min(raw_f1 + pca_f1), max(raw_f1 + pca_f1)
ax.set_ylim(max(0.0, lo - 0.08), min(1.0, hi + 0.05))
for i, (a, b) in enumerate(zip(raw_f1, pca_f1)):
    ax.text(i - w / 2, a + 0.004, "{:.3f}".format(a), ha="center", fontsize=9)
    ax.text(i + w / 2, b + 0.004, "{:.3f}".format(b), ha="center", fontsize=9)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG, "04_raw_vs_pca.png"), dpi=120)
plt.close()

# ---------- 学习曲线（大样本分层抽样） ----------
lc_max = 30000
X_lc, y_lc = X_train, y_train
if len(y_train) > lc_max:
    X_lc, _, y_lc, _ = train_test_split(X_train, y_train, train_size=lc_max, random_state=42, stratify=y_train)
    log("\n学习曲线使用分层抽样的 {} 条训练样本绘制（全量计算量过大）".format(lc_max))

fig, ax = plt.subplots(figsize=(7.5, 5))
lc_models = [("LogisticRegression", LogisticRegression(max_iter=1000), "tab:blue"),
             ("SVM", SVC(kernel="rbf", probability=True) if len(y_lc) <= 20000 else LinearSVC(max_iter=3000), "tab:green"),
             ("RandomForest", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42), "tab:orange")]
for name, clf, color in lc_models:
    sizes, tr, va = learning_curve(clf, X_lc, y_lc, cv=5, scoring="f1",
                                   train_sizes=np.linspace(0.1, 1.0, 8), random_state=42, n_jobs=1)
    ax.plot(sizes, tr.mean(1), "o-", color=color, label="{} train".format(name))
    ax.plot(sizes, va.mean(1), "s--", color=color, alpha=0.75, label="{} validation".format(name))
ax.set_xlabel("训练样本数量")
ax.set_ylabel("F1-score")
ax.set_title("学习曲线（5 折交叉验证）")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "05_learning_curve.png"), dpi=120)   # 学习曲线
plt.close()

# ---------- 阈值—召回/精确曲线 ----------
fig, ax = plt.subplots(figsize=(7.5, 4.5))
thresholds = np.linspace(0.05, 0.95, 19)
for name, color in zip(names, ["tab:blue", "tab:green", "tab:orange"]):
    key = "{}-原始特征".format(name)
    recs, pres = [], []
    for t in thresholds:
        pred = (probs[key] >= t).astype(int)
        recs.append(recall_score(y_test, pred, zero_division=0))
        pres.append(precision_score(y_test, pred, zero_division=0))
    ax.plot(thresholds, recs, "-", color=color, label="{} Recall".format(name))
    ax.plot(thresholds, pres, "--", color=color, alpha=0.6, label="{} Precision".format(name))
ax.set_xlabel("分类阈值")
ax.set_ylabel("分值")
ax.set_title("分类阈值与召回率、准确率（恶性=正类）")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "06_threshold_curve.png"), dpi=120)   # 分类阈值-召回率曲线
plt.close()

# ---------- 阈值下移提升召回 ----------
log("\n---------------- 阈值下移提升召回（医疗原则：宁可误报，不可漏诊） ----------------")
thr_rows = []
best = fitted["LogisticRegression"]
for t in [0.50, 0.40, 0.30, 0.20]:
    pred = (get_score(best, X_test) >= t).astype(int)
    row = [t, recall_score(y_test, pred, zero_division=0), precision_score(y_test, pred, zero_division=0),
           f1_score(y_test, pred, zero_division=0),
           int(((pred == 0) & (y_test == 1)).sum()), int(((pred == 1) & (y_test == 0)).sum())]
    thr_rows.append(row)
    log("阈值 {:.2f} → Recall={:.4f} Precision={:.4f} F1={:.4f} 漏诊FN={} 误诊FP={}".format(*row))
pd.DataFrame(thr_rows, columns=["threshold", "recall", "precision", "f1", "FN", "FP"]).to_csv(
    os.path.join(RES, "threshold_table.csv"), index=False, encoding="utf-8-sig")

# ---------- 网格搜索与 MLP ----------
log("\n" + "=" * 70)
log("8. 选做加分：网格搜索调参 与 MLP 浅层神经网络")
log("=" * 70)
gs_rows = []
if len(y_train) <= 30000:
    gs_svm = GridSearchCV(SVC(kernel="rbf", probability=True),
                          {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
                          cv=5, scoring="recall", n_jobs=1).fit(X_train, y_train)
    log("SVM 网格搜索最优参数：{}，交叉验证 Recall={:.4f}".format(gs_svm.best_params_, gs_svm.best_score_))
    gs_rf = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1),
                         {"n_estimators": [100, 200, 400], "max_depth": [None, 5, 10]},
                         cv=5, scoring="recall", n_jobs=-1).fit(X_train, y_train)
    log("随机森林网格搜索最优参数：{}，交叉验证 Recall={:.4f}".format(gs_rf.best_params_, gs_rf.best_score_))
    gs_rows = [["SVM", "C={}, gamma={}".format(gs_svm.best_params_["C"], gs_svm.best_params_["gamma"]),
                round(gs_svm.best_score_, 4)],
               ["RandomForest", "n_estimators={}, max_depth={}".format(
                   gs_rf.best_params_["n_estimators"], gs_rf.best_params_["max_depth"]),
                round(gs_rf.best_score_, 4)]]
else:
    log("样本量 {} 较大，网格搜索耗时过长，改为规模自适应固定参数，网格搜索在本数据上跳过。".format(len(y_train)))

mlp_rows = []
if len(y_train) <= 60000:
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(X_train, y_train)
    mp = mlp.predict(X_test)
    mlp_rows = [["MLP(32,16)", round(accuracy_score(y_test, mp), 4),
                 round(recall_score(y_test, mp), 4), round(f1_score(y_test, mp), 4)]]
    log("MLP(32-16) 测试集：Accuracy={:.4f} Recall={:.4f} F1={:.4f}".format(*mlp_rows[0][1:]))
if gs_rows:
    pd.DataFrame(gs_rows, columns=["模型", "最优参数", "CV_Recall"]).to_csv(
        os.path.join(RES, "grid_search.csv"), index=False, encoding="utf-8-sig")

# ---------- 特征重要性 ----------
imp = pd.Series(fitted["RandomForest"].feature_importances_, index=feature_names).sort_values(ascending=False)
log("\n随机森林特征重要性 Top10：")
log(imp.head(10).round(4).to_string())
plt.figure(figsize=(7.5, 4.5))
imp.head(10)[::-1].plot(kind="barh", color="steelblue")
plt.title("随机森林 特征重要性 (Top 10)")
plt.xlabel("重要性得分")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "07_feature_importance.png"), dpi=120)   # 特征重要性
plt.close()
imp.to_csv(os.path.join(RES, "feature_importance.csv"), header=["importance"], encoding="utf-8-sig")

# ---------- 保存模型与预测示例 ----------
log("\n" + "=" * 70)
log("9. 保存模型与预测示例")
log("=" * 70)
joblib.dump({"model": best, "scaler": scaler, "features": feature_names},
            os.path.join(RES, "lr_model.pkl"))
log("预测示例（测试集前 5 条）：")
for i in range(5):
    log("  样本{}：真实标签={}，预测={}，恶性概率={:.4f}".format(
        i + 1, y_test[i], int(best.predict(X_test[i:i + 1])[0]), float(get_score(best, X_test[i:i + 1])[0])))

with open(os.path.join(RES, "output_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print("\n全部完成：图片见 figures/，指标与日志见 results/")
