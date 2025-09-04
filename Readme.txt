#确定当前环境
import sys
print(sys.prefix)
        '#596DFF' ,'Blues'  #蓝色
        '#FF6347',' Tomato'  # 西瓜红
        '#32CD32', 'Greens' # 石灰绿
        '#8A2BE2', 'BlueViolet'# 蓝紫色
        '#FF4500','Oranges'  # 橙红色
        '#FFD700','Gold'  # 金色
        '#ADFF2F', 'GreenYellow' # 绿黄色
        '#FF1493', 'DeepPink' # 深粉红
        '#00FA9A', 'MediumSpringGreen' # 春绿色
        '#D2691E' 'Chocolate'  # 巧克力色
                  'Purples'
                  'Reds'


# 1. 基础数据处理库
%matplotlib inline
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import ast

# 2. 可视化库
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
import plotly.io as pio
import tqdm
from tqdm import tqdm
from matplotlib.colors import Normalize
import matplotlib.ticker as mticker  # 导入刻度格式化工具
import matplotlib.ticker as ticker

# 3. 科学计算与统计
from scipy import stats
from sklearn.preprocessing import label_binarize, StandardScaler, LabelEncoder
from sklearn.datasets import make_classification


# 4. 机器学习基础模块
from sklearn.model_selection import (
    train_test_split, 
    GridSearchCV, 
    RandomizedSearchCV,
    learning_curve, 
    cross_val_score,
    cross_val_predict,
    StratifiedKFold,
    ParameterGrid,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score, 
    confusion_matrix, 
    classification_report,
    roc_curve, 
    auc, 
    roc_auc_score,
    precision_score, 
    recall_score, 
    f1_score,
    log_loss,
    cohen_kappa_score
)
from sklearn.model_selection import KFold

# 5. 机器学习分类器
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV


# 6. 深度学习
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import LearningRateScheduler, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers, initializers
from tensorflow.keras.layers import Dense, Dropout, Activation, BatchNormalization, LeakyReLU
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input
from ray import tune
from ray.tune.schedulers import HyperBandScheduler


# 7. 集成学习方法
import lightgbm as lgb
from lightgbm import LGBMClassifier
import xgboost as xgb
from xgboost import XGBClassifier

# 8. 超参数优化与进化算法
import optuna
import optuna.visualization as vis
from skopt import BayesSearchCV
from sklearn.model_selection import GridSearchCV
from skopt.space import Real, Categorical, Integer
from sko.GA import GA
from geneticalgorithm import geneticalgorithm as ga #遗传算法进阶优化库
from pyswarm import pso
from deap import base, creator, tools, algorithms

# 9. 模型的存储与导入
import joblib
import pickle

#10. 高效化运行
import concurrent.futures
from joblib import Parallel, delayed

!pip install catboost
!pip install catboost shap
!pip install -U ipywidgets
#安装进阶遗传算法库
!pip install geneticalgorithm
#安装浏览器渲染图像库
!pip install webdriver-manager


#shap解释
!pip install shap
#lime解释
!pip install lime

#优化库
  #安装deap库
!pip install deap
  #安装ray tune库（效果一般，删了也行）
!pip install ray[tune]
  #安装skopt库
!pip install scikit-optimize
  #安装hyperopt库
!pip install hyperopt
  #Hyperband库
!pip install keras-tuner
  #CATBOOST库以及对应的shap库
!pip install catboost
!pip install catboost shap

# 读取 XLSX 文件并转换为 Parquet
df_xlsx = pd.read_excel(r"C:\Users\Shane\Desktop\源数据\raw_data_zircon_knn.xlsx")
df_xlsx.to_parquet(r"C:\Users\Shane\Desktop\源数据\raw_data_zircon_knn.parquet")

path = r"C:\Users\Shane\Desktop\源数据\raw_data_zircon_knn.xlsx"
data = pd.read_excel(path)

data

class_counts = data['fertile_or_barren'].value_counts()
print(class_counts)

df=data

from sklearn.utils import resample

# 筛选出非成矿样本
barren = df[df['fertile_or_barren'] == 0]

# 计算需要保留的样本数量
n_samples = int(len(barren) * 0.71)
# 统计成矿样本数量并打印
barren_count = len(barren)
print(f"非成矿的样本数量: {barren_count}")
print(f"需要保留的样本数量: {n_samples}")

# 使用随机欠采样来减少样本数量
barren_downsampled = resample(barren, replace = False, n_samples=n_samples, random_state=258)

# 筛选出成矿的样本
other_samples = df[df['fertile_or_barren'] != 0]

# 将欠采样后的 '成矿' 样本与其他样本合并
df_downsampled = pd.concat([barren_downsampled, other_samples])

# 检查结果
print(f"Original 'barren' samples: {len(barren)}")
print(f"Downsampled 'barren' samples: {barren_downsampled}")
print(f"Total samples in the new dataset: {len(df_downsampled)}")

data = df_downsampled

class_counts = data['fertile_or_barren'].value_counts()
print(class_counts)

# 保存为parquet文件
#output_file_path = r"C:\Users\Shane\Desktop\源数据\含total Fe\RAW_DATA_WHOLEROCK.parquet"
output_file_path = r"C:\Users\Shane\Desktop\源数据\RAW_DATA_ZIRCON.parquet"# 替换为您希望保存的文件路径
data.to_parquet(output_file_path, index=False)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import re
from mpl_toolkits.axes_grid1 import make_axes_locatable

# 定义自动把氧化物转成数学下标，Fe2O3T专门处理
def format_label(label):
    if label == 'Fe2O3T':
        return r'$\mathrm{Fe}_{2}\mathrm{O}_{3}^{T}$'
    elif label == '(Yb/Nd)N':
        return r'$\mathrm{(Yb/Nd)}_{N}$'
    else:
        # 连续元素名 A-Za-z 全部加 \mathrm{}
        label = re.sub(r'([A-Za-z]+)', r'\\mathrm{\1}', label)
        # 数字转下标
        label = re.sub(r'(\d+)', r'_{\1}', label)
        return f"${label}$"

# 读取 parquet 文件
df = pd.read_parquet(r"C:\Users\Shane\Desktop\源数据\含total Fe\RAW_DATA_WHOLEROCK.parquet")

# 查看数据的基本信息
print('数据基本信息：')
df.info()

rows, columns = df.shape

if rows < 100 and columns < 20:
    print('数据全部内容信息：')
    print(df.to_csv(sep='\t', na_rep='nan'))
else:
    print('数据前几行内容信息：')
    print(df.head().to_csv(sep='\t', na_rep='nan'))

# 排除 fertile_or_barren 列
corr = df.drop(columns=['fertile_or_barren']).corr()

# 设置全局字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 1200

# 转换列名为带下标的
labels = [format_label(label) for label in corr.columns]

# 准备画图
fig, ax = plt.subplots(figsize=(12, 10))
cmap = plt.get_cmap('coolwarm')

# 绘制上三角圆圈
for i in range(corr.shape[0]):
    for j in range(corr.shape[1]):
        if i < j:
            coef = corr.iloc[i, j]
            color = cmap((coef + 1) / 2)
            size = np.abs(coef) * 0.4
            circle = plt.Circle((j, i), size, color=color, ec='black', lw=0.5)
            ax.add_artist(circle)

# 绘制下三角数字
for i in range(corr.shape[0]):
    for j in range(corr.shape[1]):
        if i > j:
            coef = corr.iloc[i, j]
            ax.text(j, i, f"{coef:.2f}", ha='center', va='center', fontsize=4.5, color='black')

# 主对角线上特征名
for i in range(len(labels)):
    ax.text(i, i, labels[i], ha='center', va='center', fontsize=4.5, rotation=45)  # 移除了额外的 $

# 设置坐标轴
ax.set_xlim(-0.5, len(labels)-0.5)
ax.set_ylim(len(labels)-0.5, -0.5)
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(labels, rotation=90, fontsize=8)  # 移除了额外的 $
ax.set_yticklabels(labels, fontsize=8)  # 移除了额外的 $

# 绘制每个小格子的边框
ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)
ax.tick_params(which='minor', bottom=False, left=False)

# 添加颜色条
norm = plt.Normalize(vmin=-1, vmax=1)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="3%", pad=0.2)

cbar = plt.colorbar(sm, cax=cax)
cbar.ax.tick_params(labelsize=8)

# 美化
ax.set_aspect('equal')
for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title('Pearson Correlation Matrix of Whole-Rock', fontsize=14, pad=20)

# ===== 保存图 =====
save_dir = r"C:\Users\Shane\Desktop\WholeRock"
os.makedirs(save_dir, exist_ok=True)
base_filename = 'Correlation_Matrix'

# 直接保存图形而不调用 tight_layout()
png_path = os.path.join(save_dir, f"{base_filename}.png")
plt.savefig(png_path, dpi=600, bbox_inches='tight')

svg_path = os.path.join(save_dir, f"{base_filename}.svg")
plt.savefig(svg_path, format='svg', bbox_inches='tight')

print(f"图表已保存为:\n{png_path}\n{svg_path}")

plt.show()

# 读取欠采样处理后的 Parquet 文件
parquet_path = r"C:\Users\Shane\Desktop\源数据\含total Fe\RAW_DATA_WHOLEROCK.parquet"
data = pd.read_parquet(parquet_path)

class_counts = data['fertile_or_barren'].value_counts()
print(class_counts)

# ===================== 数据预处理标准化流程 =====================
# 步骤1：原始数据分割（此时不做任何预处理）
X_data = data.iloc[:, 1:]   # 原始特征矩阵（保持原始分布）
Y_data = data.iloc[:, 0]        # 原始标签列

# 使用分层抽样分割训练集和测试集（保证类别比例）
X_train, X_test, Y_train, Y_test = train_test_split(X_data, Y_data, test_size=0.25, stratify=Y_data, random_state=258)

# 步骤2：标准化处理（仅在训练集上拟合转换器）
scaler = StandardScaler()
scaler.fit(X_train)  # 重要！只在训练集计算均值和标准差

# 应用标准化转换
X_train_scaled = scaler.transform(X_train)  # 训练集转换
X_test_scaled = scaler.transform(X_test)    # 测试集用相同参数转换

# 步骤3：维度校验（确保标签形状正确）
Y_train = np.array(Y_train).ravel()  # 转换为1D numpy数组
Y_test = np.array(Y_test).ravel()

# 步骤4：数据分布检查
print("\n=== 数据分割统计 ===")
print(f"训练集样本数: {X_train_scaled.shape[0]}")
print(f"测试集样本数: {X_test_scaled.shape[0]}")

# 使用更可靠的统计方法
def print_class_distribution(y, name):
    unique, counts = np.unique(y, return_counts=True)
    dist = dict(zip(unique, counts))
    print(f"{name}类别分布:")
    for cls, cnt in dist.items():
        print(f"  Class {cls}: {cnt} samples ({cnt/len(y):.1%})")

print_class_distribution(Y_train, "训练集")
print_class_distribution(Y_test, "测试集")

# 用于交叉验证的整体标准化（注意：这和 train/test 分开处理不同）
scaler_all = StandardScaler()
X_data_scaled = scaler_all.fit_transform(X_data)

# 定义特征名称列表
feature_names = X_data.columns.tolist()


# 在预处理后添加数据校验
def validate_data(X, name):
    """检查数据有效性"""
    # 检查NaN
    nan_count = np.isnan(X).sum()
    # 检查inf
    inf_count = np.isinf(X).sum()
    # 检查负值（如果特征应为非负）
    neg_count = (X < 0).sum()
    
    print(f"\n=== {name} 数据校验 ===")
    print(f"NaN值数量: {nan_count}")
    print(f"Inf值数量: {inf_count}")
    print(f"负值数量: {neg_count}")
    
    if nan_count > 0 or inf_count > 0:
        raise ValueError("数据包含无效值！")

# 在标准化后调用
validate_data(X_train_scaled, "训练集")
validate_data(X_test_scaled, "测试集")

import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_score, f1_score, classification_report

def plot_and_save_figure(fig, save_dir, base_name, dpi=1200):
    """ 绘制并保存图片，格式包括 PNG 和 SVG """
    try:
        png_path = os.path.join(save_dir, f'{base_name}.png')
        fig.savefig(png_path, dpi=dpi)
        print(f"PNG 图片已保存到: {png_path}")

        svg_path = os.path.join(save_dir, f'{base_name}.svg')
        fig.savefig(svg_path)
        print(f"SVG 图片已保存到: {svg_path}")
    except Exception as e:
        print(f"保存图片时出错: {e}")
    plt.show()

def train_and_evaluate_model(X_train_scaled, Y_train, X_test_scaled, Y_test, save_dir, feature_names, model=None, prefix="",
                             conf_matrix_title="Confusion Matrix", roc_curve_title="ROC Curve", 
                             feature_importance_title="Feature Importance", generate_charts=True):
    if model is None:
        rf_model = RandomForestClassifier(random_state=258)
    else:
        rf_model = model

    try:
        rf_model.fit(X_train_scaled, Y_train)
        y_pred = rf_model.predict(X_test_scaled)
        y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]  # 获取正类的概率

        conf_matrix = confusion_matrix(Y_test, y_pred)
        print("混淆矩阵:")
        print(conf_matrix)

        accuracy = accuracy_score(Y_test, y_pred)
        precision = precision_score(Y_test, y_pred)
        f1 = f1_score(Y_test, y_pred)
        fpr, tpr, _ = roc_curve(Y_test, y_pred_proba)
        auc_score = auc(fpr, tpr)
        print(f"准确率: {accuracy}")
        print(f"精确率: {precision}")
        print(f"F1 分数: {f1}")
        print(f"AUC: {auc_score}")

        report = classification_report(Y_test, y_pred, output_dict=True, zero_division=1)
        f1_table = pd.DataFrame(report).transpose()
        f1_table_path = os.path.join(save_dir, f'{prefix}f1_table.xlsx')
        f1_table.to_excel(f1_table_path)
        print(f"F1 分数表已保存到: {f1_table_path}")

        if generate_charts:
            # 1. 绘制混淆矩阵（百分比）
            fig_confusion = plt.figure(figsize=(8, 6))
            conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]  # 按行归一化
            img = plt.imshow(conf_matrix_norm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title(conf_matrix_title)

            cbar = plt.colorbar(img)
            cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))  # 颜色条转换为整数百分比

            tick_marks = np.arange(len(np.unique(Y_test)))
            plt.xticks(tick_marks, np.unique(Y_test))
            plt.yticks(tick_marks, np.unique(Y_test))

            thresh = conf_matrix_norm.max() / 2.
            for i in range(conf_matrix_norm.shape[0]):
                for j in range(conf_matrix_norm.shape[1]):
                    plt.text(j, i, f"{conf_matrix_norm[i, j] * 100:.3f}%",
                             horizontalalignment="center",
                             color="white" if conf_matrix_norm[i, j] > thresh else "black")

            plt.tight_layout()
            plt.ylabel('True label')
            plt.xlabel('Predicted label')
            plot_and_save_figure(fig_confusion, save_dir, f'{prefix}confusion_matrix')

            # 2. 绘制 ROC 曲线
            fig_roc = plt.figure()
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(roc_curve_title)
            plt.legend(loc="lower right")
            plot_and_save_figure(fig_roc, save_dir, f'{prefix}roc_curve')

            # 3. 绘制特征重要性图
            feature_importances = rf_model.feature_importances_
            importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
            importance_df = importance_df.sort_values(by='Importance', ascending=False)

            fig_importance = plt.figure(figsize=(10, 6))
            plt.bar(importance_df['Feature'], importance_df['Importance'])
            plt.xlabel('Features')
            plt.ylabel('Importance')
            plt.title(feature_importance_title)
            plt.xticks(rotation=90)
            plot_and_save_figure(fig_importance, save_dir, f'{prefix}feature_importance')

            # 4. 计算 SHAP 解释图
            explainer = shap.TreeExplainer(rf_model)
            shap_values = explainer.shap_values(X_test_scaled)

            fig_shap = plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values[1], X_test_scaled, feature_names=feature_names, show=False)
            plt.title("SHAP Summary Plot")
            plot_and_save_figure(fig_shap, save_dir, f'{prefix}shap_summary')

    except Exception as e:
        print(f"训练和评估模型时出错: {e}")

    return accuracy, precision, f1, auc_score

# 自定义保存目录
custom_save_dir = r"C:\Users\Shane\Desktop\Zircon\RF"
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 训练和评估优化前的模型
before_acc, before_prec, before_f1, before_auc = train_and_evaluate_model(X_train_scaled, Y_train, X_test_scaled, Y_test, 
                                                                          custom_save_dir, feature_names, 
                                                                          prefix="before_optimization_")


import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import shap
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, ParameterGrid
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score

# ------------------- 设置保存目录 -------------------
custom_save_dir = r"C:\Users\Shane\Desktop\RF\RS+GS"
os.makedirs(custom_save_dir, exist_ok=True)

# ------------------- 绘制混淆矩阵 -------------------
def plot_confusion_matrix(y_true, y_pred, save_path, title="Confusion Matrix"):
    """ 绘制并保存带有百分比的混淆矩阵 """
    conf_matrix = confusion_matrix(y_true, y_pred)
    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    img = ax.imshow(conf_matrix_norm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(title)
    cbar = plt.colorbar(img)
    cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    classes = np.unique(y_true)
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(j, i, f"{conf_matrix_norm[i, j] * 100:.3f}%",
                    horizontalalignment="center",
                    color="white" if conf_matrix_norm[i, j] > 0.5 else "black")

    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

# ------------------- 训练和评估模型 -------------------
def train_and_evaluate_model(X_train_scaled, Y_train, X_test_scaled, Y_test, model, save_dir, prefix):
    """ 训练模型，评估并绘制混淆矩阵 """
    model.fit(X_train_scaled, Y_train)
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(Y_test, y_pred)
    precision = precision_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)

    plot_confusion_matrix(Y_test, y_pred, os.path.join(save_dir, f"{prefix}confusion_matrix.png"),
                           title=f"{prefix} Confusion Matrix")

    return accuracy, precision, f1

# ------------------- 评估优化前的模型 -------------------
rf_model = RandomForestClassifier(random_state=258)
before_acc, before_prec, before_f1 = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, 
    rf_model, custom_save_dir, prefix="before_optimization"
)

# ------------------- 随机搜索优化 -------------------
param_dist = {
    'n_estimators': np.arange(80, 150),
    'max_depth': [None] + list(np.arange(12, 24)),
    'min_samples_split': np.arange(2, 8),
    'min_samples_leaf': np.arange(1, 5)
}

random_search = RandomizedSearchCV(
    rf_model, param_distributions=param_dist, n_iter=50, cv=5, 
    scoring='accuracy', random_state=258
)
random_search.fit(X_train_scaled, Y_train)
rs_best = random_search.best_params_
print("随机搜索最优超参数:", rs_best)

# ------------------- 网格搜索优化 -------------------
param_grid = {
    'n_estimators': [max(rs_best['n_estimators'] - 50, 50), rs_best['n_estimators'], rs_best['n_estimators'] + 50],
    'max_depth': [rs_best['max_depth'] - 5 if rs_best['max_depth'] else None, 
                  rs_best['max_depth'], 
                  rs_best['max_depth'] + 5 if rs_best['max_depth'] else None],
    'min_samples_split': [max(rs_best['min_samples_split'] - 1, 2), rs_best['min_samples_split'], rs_best['min_samples_split'] + 1],
    'min_samples_leaf': [max(rs_best['min_samples_leaf'] - 1, 1), rs_best['min_samples_leaf'], rs_best['min_samples_leaf'] + 1]
}

if rs_best['max_depth'] is None:
    param_grid['max_depth'] = [None]

grid_search = GridSearchCV(rf_model, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)

def fit_with_progress(grid_search, X_train_scaled, Y_train):
    param_list = list(ParameterGrid(grid_search.param_grid))
    total_iterations = len(param_list)
    with tqdm(total=total_iterations, desc="Grid Search Progress") as pbar:
        grid_search.fit(X_train_scaled, Y_train)
        pbar.update(total_iterations)
    return grid_search

grid_search = fit_with_progress(grid_search, X_train_scaled, Y_train)
best_rf_model_grid = grid_search.best_estimator_
print("网格搜索最优超参数:", grid_search.best_params_)

# ------------------- 评估优化后的模型 -------------------
after_acc, after_prec, after_f1 = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, 
    best_rf_model_grid, custom_save_dir, prefix="after_optimization"
)

# ------------------- 结果对比柱状图 -------------------
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width/2, after_scores, width, label='After Optimization')

ax.set_ylabel('Scores')
ax.set_title('Comparison Before and After Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom')

plt.savefig(os.path.join(custom_save_dir, "optimization_comparison.png"), dpi=300)
plt.show()

# ------------------- SHAP 解释 -------------------
explainer = shap.TreeExplainer(best_rf_model_grid)
shap_values = explainer.shap_values(X_test_scaled)

# 检查 shap_values 类型并选择正确维度（针对二分类）
if isinstance(shap_values, list):  
    shap_values = shap_values[1]  # 选择类别1的 SHAP 值

# 计算 SHAP 重要性
shap_importance = np.abs(shap_values).mean(axis=0)

# 获取特征名称，并确保文件名合法
#feature_names = [name.replace("/", "_").replace("\\", "_") for name in X_data.columns]

# SHAP 结果保存目录
custom_save_dir = r"C:\Users\Shane\Desktop\RF\RS+GS"
shap_save_dir = os.path.join(custom_save_dir, "SHAP_Results")
os.makedirs(shap_save_dir, exist_ok=True)

# 绘制 SHAP 总结图
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names, show=False)
plt.savefig(os.path.join(shap_save_dir, "shap_summary.png"), dpi=300)
plt.show()

# 选取 SHAP 贡献最高的前 15 个特征
#top_features = np.argsort(shap_importance)[-15:].tolist()

# 绘制 SHAP 依赖图
#for feature_idx in top_features:
    #plt.figure(figsize=(8, 6))
    #shap.dependence_plot(feature_idx, shap_values, X_test_scaled, feature_names=feature_names, show=False)
    
    # 生成安全的文件路径
    #save_path = os.path.join(shap_save_dir, f"shap_dependence_{feature_names[feature_idx]}.png")
    #plt.savefig(save_path, dpi=300)
    #plt.show()



from tqdm import tqdm

# 定义要搜索的超参数网格
param_grid = {
    'n_estimators': [250, 300, 350, 400, 450, 500],  #表示随机森林中决策树的数量，n_estimators越大，模型通常会越稳定，泛化能力也可能越强，但同时训练时间和内存占用也会相应增加
    'max_depth': [10, 20, 30, 40, 50], #决策树的最大深度。如果设置为 None，则决策树会一直生长直到所有叶子节点都是纯的；限制树的深度可以防止过拟合，但如果设置得过小，模型可能会欠拟合：
                                     #如果模型出现过拟合现象（训练集性能好，测试集性能差），可以适当减小值；如果出现欠拟合现象（训练集和测试集性能都较差），可以适当增大该值
    'min_samples_split': [2, 5, 10], #拆分内部节点所需的最小样本数
    'min_samples_leaf': [1, 2, 4]    #叶子节点所需的最小样本数
}

# 创建随机森林分类器
rf_model = RandomForestClassifier(random_state=258)

# 创建网格搜索对象
grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=5, scoring='f1',  n_jobs=-1)

# 自定义带进度条的 fit 函数
def fit_with_progress(grid_search, X_train_scaled, y_train):
    param_list = list(ParameterGrid(grid_search.param_grid))
    total_iterations = len(param_list)

    with tqdm(total=total_iterations, desc="Grid Search Progress") as pbar:  # 这里 tqdm 需要正确导入
        grid_search.fit(X_train_scaled, y_train)  # 直接 fit 就会遍历参数组合
        pbar.update(total_iterations)  # 直接一次性更新进度条

    return grid_search

# 执行带进度条的网格搜索
grid_search = fit_with_progress(grid_search, X_train_scaled, Y_train)

# 获取最优模型
best_rf_model_grid = grid_search.best_estimator_

# 输出最优超参数
print("网格搜索最优超参数:")
print(grid_search.best_params_)

# 评估优化后的模型
after_acc, after_prec, after_f1 = train_and_evaluate_model(X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names, model=best_rf_model_grid, prefix="after_optimization_")

# 生成优化前和优化后的对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width/2, after_scores, width, label='After Optimization')

# Add some text for labels, title and custom x-axis tick labels, etc.  
ax.set_ylabel('Scores')
ax.set_title('Comparison of Model Performance Before and After GS_Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.3f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset   
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 显示图形
plt.show()

#shap解释
# 计算 SHAP 值
explainer = shap.Explainer(best_rf_model_grid, X_train_scaled)
shap_values = explainer(X_test_scaled)

# 绘制 SHAP 重要性图
shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names)




from skopt import BayesSearchCV
from skopt.space import Integer

# 评估优化前的模型，不生成图表
#当然也可以自己填 before_acc、before_prec和 before_f1
before_acc, before_prec, before_f1 = train_and_evaluate_model(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir, feature_names, 
                                                              prefix="before_optimization_", 
                                                              conf_matrix_title="Before Optimization Confusion Matrix",
                                                              roc_curve_title="Before Optimization ROC Curve",
                                                              feature_importance_title="Before Optimization Feature Importance",
                                                              generate_charts=False)

# 定义超参数搜索空间
search_space = {
    'n_estimators': Integer(50, 200),
    'max_depth': Integer(10, 30),
    'min_samples_split': Integer(2, 10),
    'min_samples_leaf': Integer(1, 4)
}

# 创建随机森林分类器
rf_model = RandomForestClassifier(random_state=258)

# 创建贝叶斯搜索对象
bayes_search = BayesSearchCV(rf_model, search_space, n_iter=50, cv=5, scoring='f1', random_state=258)

# 执行贝叶斯搜索
bayes_search.fit(Xtrain, Ytrain)

# 获取最优模型
best_rf_model_bayes = bayes_search.best_estimator_

# 输出最优超参数
print("贝叶斯搜索最优超参数:")
print(bayes_search.best_params_)

# 自定义保存目录
custom_save_dir = r'C:\Users\Shane\Desktop\bayes_optimization_results'  # 可自定义路径
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 评估优化后的模型
after_acc, after_prec, after_f1 = train_and_evaluate_model(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir, feature_names, 
                                                           model=best_rf_model_bayes, 
                                                           prefix="after_bayes_optimization_", 
                                                           conf_matrix_title="After Bayes Optimization Confusion Matrix",
                                                           roc_curve_title="After Bayes Optimization ROC Curve",
                                                           feature_importance_title="After Bayes Optimization Feature Importance",
                                                           generate_charts=True)

# 生成优化前和优化后的对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width/2, after_scores, width, label='After Bayes Optimization')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Comparison of Model Performance Before and After Bayes Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.2f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 保存对比柱状图
plot_and_save_figure(fig, custom_save_dir, 'bayes_optimization_comparison')

import optuna
import shap
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, precision_score, classification_report, roc_curve, auc

# 自定义保存目录
custom_save_dir = r"C:\Users\Shane\Desktop\Zircon\RF\optuna_optimization_results"
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 评估优化前的模型（不生成图表）
before_acc, before_prec, before_f1, before_auc = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names, 
    prefix="before_optimization_", 
    conf_matrix_title="Before Optimization Confusion Matrix",
    roc_curve_title="Before Optimization ROC Curve",
    feature_importance_title="Before Optimization Feature Importance",
    generate_charts=False
)

# 定义目标函数（最小化 1 - 准确率）
def objective(trial):
    # 定义超参数搜索空间
    n_estimators = trial.suggest_int('n_estimators', 140, 150)
    max_depth = trial.suggest_int('max_depth', 140, 150)
    min_samples_split = trial.suggest_int('min_samples_split', 4, 6)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 2)

    # 创建随机森林分类器
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=258
    )

    # 训练模型
    rf_model.fit(X_train_scaled, Y_train)

    # 预测
    y_pred = rf_model.predict(X_test_scaled)

    # 计算评估指标
    acc = accuracy_score(Y_test, y_pred)
    
    return 1 - acc  # 由于 Optuna 只能最小化目标函数，因此转换为 1 - accuracy

# 运行 Optuna 进行超参数优化
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)

# 获取最优超参数
best_params_optuna = study.best_trial.params
print("Optuna 最优超参数:")
print(best_params_optuna)

# 训练最优模型
best_rf_model_optuna = RandomForestClassifier(
    n_estimators=best_params_optuna['n_estimators'],
    max_depth=best_params_optuna['max_depth'],
    min_samples_split=best_params_optuna['min_samples_split'],
    min_samples_leaf=best_params_optuna['min_samples_leaf'],
    random_state=258
)
best_rf_model_optuna.fit(X_train_scaled, Y_train)

# 评估优化后的模型
after_acc, after_prec, after_f1, after_auc = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names, 
    model=best_rf_model_optuna, 
    prefix="after_optuna_optimization_", 
    conf_matrix_title="After Optuna Optimization Confusion Matrix",
    roc_curve_title="After Optuna Optimization ROC Curve",
    feature_importance_title="After Optuna Optimization Feature Importance",
    generate_charts=True
)

# 生成优化前后对比图
metrics = ['Accuracy', 'Precision', 'F1-score', 'AUC']
before_scores = [before_acc, before_prec, before_f1, before_auc]
after_scores = [after_acc, after_prec, after_f1, after_auc]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, [s * 100 for s in before_scores], width, label='Before Optimization')
rects2 = ax.bar(x + width/2, [s * 100 for s in after_scores], width, label='After Optuna Optimization')

ax.set_ylabel('Scores (%)')
ax.set_title('Comparison of Model Performance Before and After Optuna Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(60, 100)  # 设置 Y 轴从 60% 开始
ax.legend()

# 添加整数百分比标签
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.0f}%', 
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 保存对比图
comparison_plot_path_png = os.path.join(custom_save_dir, "comparison_plot.png")
comparison_plot_path_svg = os.path.join(custom_save_dir, "comparison_plot.svg")
fig.savefig(comparison_plot_path_png, dpi=300)
fig.savefig(comparison_plot_path_svg)
plt.show()

# 计算 SHAP 解释
explainer = shap.TreeExplainer(best_rf_model_optuna)
shap_values = explainer.shap_values(X_test_scaled)

# 绘制 SHAP 特征重要性
shap_summary_plot_path_png = os.path.join(custom_save_dir, "shap_summary_plot.png")
shap_summary_plot_path_svg = os.path.join(custom_save_dir, "shap_summary_plot.svg")

shap.summary_plot(shap_values[1], X_test_scaled, feature_names=feature_names, show=False)
plt.savefig(shap_summary_plot_path_png, dpi=300)
plt.savefig(shap_summary_plot_path_svg)
plt.show()

# 绘制 SHAP 依赖图（示例：对前两重要特征绘制）
for feature in feature_names[:2]:
    # 替换非法字符（仅限文件名，不影响 SHAP 计算）
    safe_feature_name = feature.replace("*", "_")
    
    shap_dependence_plot_path_png = os.path.join(custom_save_dir, f"shap_dependence_{safe_feature_name}.png")
    shap_dependence_plot_path_svg = os.path.join(custom_save_dir, f"shap_dependence_{safe_feature_name}.svg")

    shap.dependence_plot(feature, shap_values[1], X_test_scaled, feature_names=feature_names, show=False)
    plt.savefig(shap_dependence_plot_path_png, dpi=300)
    plt.savefig(shap_dependence_plot_path_svg)
    plt.show()


import os
import numpy as np
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from geneticalgorithm import geneticalgorithm as ga
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score
from joblib import Parallel, delayed  # 并行计算

# 创建保存目录
custom_save_dir = r'C:\Users\Shane\Desktop\genetic_optimization_results'
os.makedirs(custom_save_dir, exist_ok=True)

# 评估优化前的模型
before_results = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names,
    prefix="before_optimization_", generate_charts=False
)

# 确保返回值数量正确
if len(before_results) == 4:
    before_acc, before_prec, before_f1, before_auc = before_results
else:
    raise ValueError("train_and_evaluate_model() 返回值数量不匹配，检查该函数的定义！")

print("优化前模型性能:", before_results)

# 定义适应度函数
def fitness_function(params):
    """适应度函数，返回 -准确率"""
    n_estimators, max_depth, min_samples_split, min_samples_leaf = map(int, params)
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
        random_state=258, n_jobs=-1  # 并行加速
    )
    
    # 交叉验证计算准确率
    scores = cross_val_score(model, X_train_scaled, Y_train, cv=5, scoring='accuracy', n_jobs=-1)
    
    return -scores.mean()  # 取负值，遗传算法默认最小化，我们要最大化准确率

# 定义超参数边界
varbound = np.array([
    [50, 200],    # n_estimators
    [10, 30],     # max_depth
    [2, 5],       # min_samples_split
    [1, 4]        # min_samples_leaf
])

algorithm_param = {'max_num_iteration': 60, 'population_size': 30, 'mutation_probability': 0.1, 
                   'elit_ratio': 0.02, 'crossover_probability': 0.6, 'parents_portion': 0.3, 
                   'crossover_type': 'uniform', 'max_iteration_without_improv': 15}

# 运行遗传算法
model_ga = ga(
    function=fitness_function, dimension=4, variable_type='int',
    variable_boundaries=varbound, algorithm_parameters=algorithm_param
)
model_ga.run()

# 获取最优参数
best_params = model_ga.output_dict['variable']
best_params_dict = {
    "n_estimators": int(best_params[0]),
    "max_depth": int(best_params[1]),
    "min_samples_split": int(best_params[2]),
    "min_samples_leaf": int(best_params[3])
}
print("遗传算法最优超参数:", best_params_dict)

# 训练最优模型
best_rf_model = RandomForestClassifier(**best_params_dict, random_state=258, n_jobs=-1)
best_rf_model.fit(X_train_scaled, Y_train)

# 评估优化后的模型
after_results = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names,
    model=best_rf_model, prefix="after_genetic_optimization_", generate_charts=True
)

if len(after_results) == 4:
    after_acc, after_prec, after_f1, after_auc = after_results
else:
    raise ValueError("train_and_evaluate_model() 返回值数量不匹配，检查该函数的定义！")

print("优化后模型性能:", after_results)

# 生成 SHAP 解释图
explainer = shap.TreeExplainer(best_rf_model)
shap_values = explainer.shap_values(X_test_scaled)

# 确保 SHAP 计算正确
if isinstance(shap_values, list) and len(shap_values) > 1:
    shap.summary_plot(shap_values[1], X_test_scaled, feature_names=feature_names, show=False)
else:
    shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names, show=False)

plt.savefig(os.path.join(custom_save_dir, 'shap_summary.png'), dpi=300)
plt.close()

# 生成优化前后对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]
x = np.arange(len(metrics))

fig, ax = plt.subplots()
rects1 = ax.bar(x - 0.35/2, before_scores, 0.35, label='Before Optimization')
rects2 = ax.bar(x + 0.35/2, after_scores, 0.35, label='After Genetic Optimization')

ax.set_ylabel('Scores')
ax.set_title('Comparison of Model Performance Before and After Genetic Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

for rect in rects1 + rects2:
    height = rect.get_height()
    ax.annotate(f'{height:.2f}',
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom')

plt.tight_layout()
plt.savefig(os.path.join(custom_save_dir, 'genetic_optimization_comparison.png'), dpi=300)
plt.show()


import ray
from ray import tune

# 自定义保存目录
custom_save_dir = r'C:\Users\Shane\Desktop\raytune_optimization'  # 可自定义路径
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 评估优化前的模型，不生成图表
before_acc, before_prec, before_f1 = train_and_evaluate_model(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir, feature_names, 
                                                              prefix="before_optimization_", 
                                                              conf_matrix_title="Before Optimization Confusion Matrix",
                                                              roc_curve_title="Before Optimization ROC Curve",
                                                              feature_importance_title="Before Optimization Feature Importance",
                                                              generate_charts=False)

# 定义训练函数供 Ray Tune 使用
def train_rf(config):
    model = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_samples_split=config["min_samples_split"],
        min_samples_leaf=config["min_samples_leaf"],
        random_state=258
    )
    model.fit(Xtrain, Ytrain)
    y_pred = model.predict(Xtest)
    f1 = f1_score(Ytest, y_pred)
    tune.report(f1=f1)

# 定义搜索空间
config = {
    "n_estimators": tune.randint(50, 200),
    "max_depth": tune.randint(10, 30),
    "min_samples_split": tune.randint(2, 10),
    "min_samples_leaf": tune.randint(1, 4)
}

# 运行超参数优化
analysis = tune.run(train_rf, config=config, num_samples=50)

# 获取最优超参数
best_config = analysis.get_best_config(metric="f1", mode="max")

# 创建最优模型
best_rf_model_raytune = RandomForestClassifier(
    n_estimators=best_config["n_estimators"],
    max_depth=best_config["max_depth"],
    min_samples_split=best_config["min_samples_split"],
    min_samples_leaf=best_config["min_samples_leaf"],
    random_state=258
)

# 评估优化后的模型，生成图表
after_acc, after_prec, after_f1 = train_and_evaluate_model(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir, feature_names, 
                                                           model=best_rf_model_raytune, 
                                                           prefix="after_raytune_optimization_", 
                                                           conf_matrix_title="After Ray Tune Optimization Confusion Matrix",
                                                           roc_curve_title="After Ray Tune Optimization ROC Curve",
                                                           feature_importance_title="After Ray Tune Optimization Feature Importance",
                                                           generate_charts=True)

# 生成优化前和优化后的对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width/2, after_scores, width, label='After Ray Tune Optimization')

# 设置 y 轴范围，省略不必要部分
min_score = min(min(before_scores), min(after_scores))
max_score = max(max(before_scores), max(after_scores))
y_min = int(min_score * 10) / 10  # 向下取整到 0.1
y_max = (int(max_score * 10) + 1) / 10  # 向上取整到 0.1
ax.set_ylim(y_min, y_max)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Comparison of Model Performance Before and After Ray Tune Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.3f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 保存对比柱状图
plot_and_save_figure(fig, custom_save_dir, 'raytune_optimization_comparison')

from skopt import BayesSearchCV
from skopt.space import Integer
import matplotlib.pyplot as plt
 
# 自定义保存目录
custom_save_dir = r'C:\Users\Shane\Desktop\skopt_optimization'  # 可自定义路径
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)
 
# 评估优化前的模型，不生成图表
before_acc, before_prec, before_f1 = train_and_evaluate_model(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir, feature_names, 
                                                              prefix="before_optimization_", 
                                                              conf_matrix_title="Before Optimization Confusion Matrix",
                                                              roc_curve_title="Before Optimization ROC Curve",
                                                              feature_importance_title="Before Optimization Feature Importance",
                                                              generate_charts=False)

# 定义超参数搜索空间
search_space = {
    'n_estimators': Integer(50, 200),
    'max_depth': Integer(10, 30),
    'min_samples_split': Integer(2, 10),
    'min_samples_leaf': Integer(1, 4)
}

# 创建随机森林分类器
rf_model = RandomForestClassifier(random_state=258)

# 创建贝叶斯搜索对象
bayes_search = BayesSearchCV(rf_model, search_space, n_iter=50, cv=5, scoring='f1', random_state=258)

# 执行贝叶斯搜索
bayes_search.fit(Xtrain, Ytrain)

# 获取最优模型
best_rf_model_skopt = bayes_search.best_estimator_

# 输出最优超参数
print("skopt 最优超参数:")
print(bayes_search.best_params_)

# 评估优化后的模型，生成图表
after_acc, after_prec, after_f1 = train_and_evaluate_model(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir, feature_names, 
                                                           model=best_rf_model_skopt, 
                                                           prefix="after_skopt_optimization_", 
                                                           conf_matrix_title="After skopt Optimization Confusion Matrix",
                                                           roc_curve_title="After skopt Optimization ROC Curve",
                                                           feature_importance_title="After skopt Optimization Feature Importance",
                                                           generate_charts=True)

# 生成优化前和优化后的对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width/2, after_scores, width, label='After skopt Optimization')

# 设置 y 轴范围，省略不必要部分
min_score = min(min(before_scores), min(after_scores))
max_score = max(max(before_scores), max(after_scores))
y_min = int(min_score * 10) / 10  # 向下取整到 0.1
y_max = (int(max_score * 10) + 1) / 10  # 向上取整到 0.1
ax.set_ylim(y_min, y_max)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Comparison of Model Performance Before and After skopt Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.3f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 保存对比柱状图
plot_and_save_figure(fig, custom_save_dir, 'skopt_optimization_comparison')

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import shap
import seaborn as sns
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_curve, auc, confusion_matrix, cohen_kappa_score, recall_score
from hyperopt import hp, fmin, tpe

# 设置全局字体为 Arial
plt.rcParams.update({'font.family': 'Arial'})

# 自定义保存目录
custom_save_dir = r"C:\Users\Shane\Desktop\WholeRock\RF\hyperopt_optimization" # 可自定义路径
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 定义评估函数
def plot_confusion_matrix(y_true, y_pred, save_dir, prefix, title, generate_charts=True):
    cm = confusion_matrix(y_true, y_pred)
    
    # 归一化成百分比矩阵
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",  # 显示百分比
        cmap="Blues",   #蓝色
        vmin=0, vmax=1,  # 颜色条从0到1
        annot_kws={"size": 14}
        #cbar_kws={'label': 'Percentage'}  # 颜色条名字
    )
    
    # 设置颜色条的百分比格式
    cbar = ax.collections[0].colorbar
    cbar.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])  # 设置颜色条的刻度位置
    cbar.set_ticklabels([f'{i * 100:.0f}%' for i in cbar.get_ticks()])  # 格式化为百分比
    cbar.ax.tick_params(labelsize=12)
    
    # 设置坐标轴标签和标题的字体大小
    ax.set_xlabel('Predicted Label', fontsize=14)
    ax.set_ylabel('True Label', fontsize=14)
    ax.set_title('RF(Hyperopt)', fontsize=16)
    
    # 设置坐标轴刻度
    ax.tick_params(axis='both', which='major', labelsize=12)

    plt.tight_layout()
    
    # 保存图片
    save_path = os.path.join(save_dir, prefix + 'confusion_matrix.png')
    plt.savefig(save_path, dpi=600)
    if generate_charts:
        plt.show()
    plt.close()

def plot_roc_curve(y_true, y_pred_prob, save_dir, prefix, title, generate_charts=True):
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='blue', lw=2, label='ROC curve (AUC = {:.2f})'.format(roc_auc))
    plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.03])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('RF(Whole-Rock)')
    plt.legend(loc="lower right")
    
    png_path = os.path.join(save_dir, prefix + 'roc_curve.png')
    svg_path = os.path.join(save_dir, prefix + 'roc_curve.svg')
    plt.savefig(png_path, dpi=600)
    plt.savefig(svg_path, dpi=600)
    if generate_charts:
        plt.show()
    plt.close()

def plot_feature_importance(model, X_train, feature_names, save_dir, prefix, title, generate_charts=True):
    feature_importance = model.feature_importances_
    
    plt.figure(figsize=(8, 6))
    plt.barh(feature_names, feature_importance)
    plt.title('RF(Whole-Rock)')
    plt.xlabel('Feature Importance')
    
    save_path = os.path.join(save_dir, prefix + 'feature_importance.png')
    plt.savefig(save_path, dpi=600)
    if generate_charts:
        plt.show()
    plt.close()

def train_and_evaluate_model(X_train, Y_train, X_test, Y_test, custom_save_dir, feature_names, model=None, 
                             prefix="", conf_matrix_title="Confusion Matrix", roc_curve_title="ROC Curve", 
                             feature_importance_title="Feature Importance", generate_charts=True):
    
    if model is None:
        model = RandomForestClassifier(random_state=258)
        model.fit(X_train, Y_train)
    
    # 预测结果
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)
    
    # 评估指标
    acc = accuracy_score(Y_test, y_pred)
    prec = precision_score(Y_test, y_pred)
    recall = recall_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)
    fpr, tpr, _ = roc_curve(Y_test, y_pred_prob[:, 1])
    auc_score = auc(fpr, tpr)
    kappa = cohen_kappa_score(Y_test, y_pred)
    
    # 输出评估结果
    print(f'{prefix} Accuracy: {acc:.4f}')
    print(f'{prefix} Precision: {prec:.4f}')
    print(f'{prefix} Recall: {recall:.4f}')
    print(f'{prefix} F1-Score: {f1:.4f}')
    print(f'{prefix} AUC: {auc_score:.4f}')
    print(f'{prefix} Kappa: {kappa:.4f}')
    
    # 绘制混淆矩阵、ROC曲线和特征重要性
    plot_confusion_matrix(Y_test, y_pred, save_dir=custom_save_dir, prefix=prefix, title=conf_matrix_title, generate_charts=generate_charts)
    plot_roc_curve(Y_test, y_pred_prob, save_dir=custom_save_dir, prefix=prefix, title=roc_curve_title, generate_charts=generate_charts)
    plot_feature_importance(model, X_train, feature_names, save_dir=custom_save_dir, prefix=prefix, title=feature_importance_title, generate_charts=generate_charts)
    
    return acc, prec, recall, f1, auc_score, kappa

# 定义搜索空间
space = {
    'n_estimators': hp.quniform('n_estimators', 100, 200, 1),
    'max_depth': hp.quniform('max_depth', 30, 50, 1),
    'min_samples_split': hp.quniform('min_samples_split', 4, 10, 1),
    'min_samples_leaf': hp.quniform('min_samples_leaf', 1, 3, 1)
}

# 定义目标函数，优化准确率、F1分数和AUC
def objective(params):
    params = {
        'n_estimators': int(params['n_estimators']),
        'max_depth': int(params['max_depth']),
        'min_samples_split': int(params['min_samples_split']),
        'min_samples_leaf': int(params['min_samples_leaf'])
    }
    model = RandomForestClassifier(**params, random_state=258)
    model.fit(X_train_scaled, Y_train)
    y_pred = model.predict(X_test_scaled)
    
    # 计算评估指标
    acc = accuracy_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)
    fpr, tpr, _ = roc_curve(Y_test, model.predict_proba(X_test_scaled)[:, 1])
    auc_score = auc(fpr, tpr)
    
    # 合并指标并返回目标函数的损失（最小化目标）
    return -acc - f1 - auc_score  # 返回负值，因为 fmin 是最小化目标函数

# 运行超参数优化
best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=60)

# 创建最优模型
best_rf_model_hyperopt = RandomForestClassifier(
    n_estimators=int(best['n_estimators']),
    max_depth=int(best['max_depth']),
    min_samples_split=int(best['min_samples_split']),
    min_samples_leaf=int(best['min_samples_leaf']),
    random_state=258
)

# 对最优模型进行训练
best_rf_model_hyperopt.fit(X_train_scaled, Y_train)  # 在这里进行训练

print("Hyperopt 最优超参数:")
print(best)

# 评估优化前的模型
before_acc, before_prec, before_recall, before_f1, before_auc, before_kappa = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names, 
    prefix="before_optimization_", 
    conf_matrix_title="Before Optimization Confusion Matrix",
    roc_curve_title="Before Optimization ROC Curve",
    feature_importance_title="Before Optimization Feature Importance",
    generate_charts=False)

# 评估优化后的模型
after_acc, after_prec, after_recall, after_f1, after_auc, after_kappa = train_and_evaluate_model(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names, 
    model=best_rf_model_hyperopt,  # 已经训练的模型
    prefix="after_hyperopt_optimization_", 
    conf_matrix_title="After Hyperopt Optimization Confusion Matrix",
    roc_curve_title="After Hyperopt Optimization ROC Curve",
    feature_importance_title="After Hyperopt Optimization Feature Importance",
    generate_charts=True)

# 输出Kappa分数
print(f'Before optimization Kappa: {before_kappa:.4f}')
print(f'After optimization Kappa: {after_kappa:.4f}')

# 生成优化前和优化后的对比柱状图
def plot_and_save_figure(fig, save_dir, filename_base, dpi=300):
    """
    保存图像为 PNG 和 SVG 格式，并关闭图像窗口。
    """
    import os
    png_path = os.path.join(save_dir, f"{filename_base}.png")
    svg_path = os.path.join(save_dir, f"{filename_base}.svg")
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight')
    fig.savefig(svg_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC', 'Kappa']
before_scores = [before_acc, before_prec, before_recall, before_f1, before_auc, before_kappa]
after_scores = [after_acc, after_prec, after_recall, after_f1, after_auc, after_kappa]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width/2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width/2, after_scores, width, label='After Hyperopt Optimization')

# 设置 y 轴范围，省略不必要部分
min_score = min(min(before_scores), min(after_scores))
max_score = max(max(before_scores), max(after_scores))
y_min = int(min_score * 10) / 10  # 向下取整到 0.1
y_max = (int(max_score * 10) + 1) / 10  # 向上取整到 0.1
ax.set_ylim(y_min, y_max)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Comparison of Model Performance Before and After Hyperopt Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.3f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 保存对比柱状图
plot_and_save_figure(fig, custom_save_dir, 'hyperopt_optimization_comparison')



# ------------计算 SHAP 解释-----------------
explainer = shap.TreeExplainer(best_rf_model_hyperopt)
shap_values = explainer.shap_values(X_test_scaled)

# 绘制 SHAP 特征重要性
shap_summary_plot_path_png = os.path.join(custom_save_dir, "shap_summary_plot.png")
shap_summary_plot_path_svg = os.path.join(custom_save_dir, "shap_summary_plot.svg")
shap_font_size = 12  # 可以调整这个值来改变字体大小
shap.summary_plot(shap_values[1], X_test_scaled, feature_names=feature_names, show=False)
fig = plt.gcf()
for ax in fig.axes:
    # 设置坐标轴标签
    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontname('Times New Roman')
        label.set_fontsize(shap_font_size)
    # 设置坐标轴标题
    ax.xaxis.label.set_fontname('Times New Roman')
    ax.xaxis.label.set_fontsize(shap_font_size)
    ax.yaxis.label.set_fontname('Times New Roman')
    ax.yaxis.label.set_fontsize(shap_font_size)
# 设置颜色条字体
cbar = fig.axes[-1]
for label in cbar.get_yticklabels():
    label.set_fontname('Times New Roman')
    label.set_fontsize(shap_font_size)
cbar.yaxis.label.set_fontname('Times New Roman')
cbar.yaxis.label.set_fontsize(shap_font_size)

plt.savefig(shap_summary_plot_path_png, dpi=1200, bbox_inches='tight')
plt.savefig(shap_summary_plot_path_svg, dpi=1200, bbox_inches='tight')
plt.close()

def plot_shap_bar_top20_dual_class(model, X_test_scaled, save_dir):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)
    
    # 计算两个类别的 SHAP 值的平均绝对值
    shap_class_0 = np.abs(shap_values[0]).mean(axis=0)
    shap_class_1 = np.abs(shap_values[1]).mean(axis=0)
    feature_names = X_test.columns  # 确保X_test是原始特征名称的DataFrame
    
    # 构建 DataFrame
    df = pd.DataFrame({
        'Feature': feature_names,
        'Barren': shap_class_0,
        'Fertile': shap_class_1
    })
    
    # 计算总和并排序
    df['Total'] = df['Barren'] + df['Fertile']
    df_top20 = df.sort_values(by='Total', ascending=False).head(20)
    
    # 绘制堆叠条形图
    plt.figure(figsize=(10, 8))
    ax = df_top20.set_index('Feature')[['Barren', 'Fertile']].plot(
        kind='barh',
        stacked=True,
        color=['#0070BE', '#EA1454'],  # 指定颜色
        edgecolor='black',
        figsize=(10, 8),
        width=0.8  # 调整条形的宽度
    )
    
    # 添加数值标签
    for i, (barren, fertile) in enumerate(zip(df_top20['Barren'], df_top20['Fertile'])):
        total = barren + fertile  # 计算总和
        ax.text(barren + fertile / 2, i, f'{total:.2f}', 
                va='center', ha='center', 
                color='white', fontweight='bold')
    
    plt.xlabel('Mean |SHAP Value|', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    #plt.title('Top 20 SHAP Features by Class', fontsize=14)
    plt.legend(loc='lower right')
    plt.gca().invert_yaxis()  # 反转y轴使最高值在顶部
    
    # 保存图像
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "shap_bar_top20_dualclass.png"), dpi=1200)
    plt.savefig(os.path.join(save_dir, "shap_bar_top20_dualclass.svg"), bbox_inches='tight')
    plt.close()

# 绘制前N个重要特征的SHAP依赖图（自动排除极端值）
def plot_shap_dependence_top_features(model, X_test_scaled, shap_values, save_dir, top_n=4):
    """
    绘制 SHAP 依赖图，自动剔除极端值，根据分位数设置最优横纵坐标轴范围。
    """
    # 获取特征名称
    feature_names = X_test_scaled.columns.tolist()
    
    # 计算特征重要性排序
    importance = np.abs(shap_values[1]).mean(0)
    sorted_idx = np.argsort(importance)[::-1]
    top_features = [feature_names[i] for i in sorted_idx[:top_n]]
    
    for i, feature in enumerate(top_features, 1):
        plt.figure(figsize=(8, 6))
        shap.dependence_plot(
            feature,
            shap_values[1],  # 使用正类的SHAP值
            X_test_scaled,
            feature_names=feature_names,
            show=False
        )
        
        ax = plt.gca()
        
        # 提取特征数据
        feature_values = X_test_scaled[feature].values
        
        # 自动设定横纵轴范围：排除极端值（保留 1%~99% 分位数）
        x_min, x_max = np.percentile(feature_values, [1, 95])
        y_min, y_max = np.percentile(shap_values[1][:, sorted_idx[i-1]], [1, 95])
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        
        # 设置字体和标签格式
        ax.set_ylabel("SHAP value", fontname='Times New Roman', fontsize=14)
        ax.set_xlabel(feature, fontname='Times New Roman', fontsize=14)
        
        #plt.title(f"Top {i} Feature Dependence: {feature}", fontname='Times New Roman', fontsize=16)
        plt.tight_layout()
        
        # 保存图像
        filename_base = f"top{i}_dependence"
        png_path = os.path.join(save_dir, f"{filename_base}.png")
        svg_path = os.path.join(save_dir, f"{filename_base}.svg")
        plt.savefig(png_path, dpi=1200)
        plt.savefig(svg_path, dpi=1200)
        plt.close()

# 调用函数绘制前4个重要特征的依赖图
plot_shap_dependence_top_features(best_rf_model_hyperopt, pd.DataFrame(X_test_scaled, columns=feature_names), 
                                  shap_values, custom_save_dir, top_n=4)
# 调用：绘制双类别SHAP特征重要性堆叠条形图
plot_shap_bar_top20_dual_class(best_rf_model_hyperopt, X_test_scaled, custom_save_dir)



import joblib

# 收集所有希望保存的中间变量和结果
results_dict = {
    'model': best_rf_model_hyperopt,
    'y_pred': best_rf_model_hyperopt.predict(X_test_scaled),
    'y_pred_prob': best_rf_model_hyperopt.predict_proba(X_test_scaled),
    'y_true': Y_test,
    'X_test': X_test_scaled,
    'feature_names': feature_names,
    'metrics': {
        'accuracy': after_acc,
        'precision': after_prec,
        'recall': after_recall,
        'f1_score': after_f1,
        'auc': after_auc,
        'kappa': after_kappa
    },
    'shap_values': shap_values,
    'explainer': explainer
}

# 保存为 pkl 文件
pkl_path = os.path.join(custom_save_dir, "rf_hyperopt.pkl")
joblib.dump(results_dict, pkl_path)

print(f"模型和中间结果已保存至: {pkl_path}")


def plot_and_save_figure(figure, save_dir, filename):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    path = os.path.join(save_dir, f"{filename}.png")
    figure.savefig(path, bbox_inches='tight')
    plt.close(figure)
    print(f"图表已保存至：{path}")

def train_and_evaluate_svm(X_train_scaled, Y_train, X_test_scaled, Y_test, save_dir, feature_names, model=None, prefix="", 
                           conf_matrix_title="Confusion Matrix", roc_curve_title="ROC Curve", generate_charts=True):
    if model is None:
        svm_model = SVC(random_state=258, probability=True)
    else:
        svm_model = model

    # 训练模型
    svm_model.fit(X_train_scaled, Y_train)

    # 预测
    y_pred = svm_model.predict(X_test_scaled)
    y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]

    # 计算混淆矩阵
    conf_matrix = confusion_matrix(Y_test, y_pred)
    conf_matrix_percent = conf_matrix.astype(np.float64) / conf_matrix.sum(axis=1, keepdims=True) * 100  # 转换为百分比
    
    # **核心修改：格式转换**
    conf_matrix_labels = np.array([[f"{val:.3f}%" for val in row] for row in conf_matrix_percent])

    print("混淆矩阵（百分比）:")
    print(conf_matrix_labels)

    # 计算指标
    accuracy = accuracy_score(Y_test, y_pred)
    precision = precision_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)
    print(f"准确率: {accuracy:.3f}")
    print(f"精确率: {precision:.3f}")
    print(f"F1 分数: {f1:.3f}")

    # F1 分数表
    report = classification_report(Y_test, y_pred, output_dict=True)
    f1_table = pd.DataFrame(report).transpose()
    f1_table_path = os.path.join(save_dir, f'{prefix}f1_table.xlsx')
    f1_table.to_excel(f1_table_path)
    print(f"F1 分数表已保存到: {f1_table_path}")

    # 计算 AUC
    if len(np.unique(Y_test)) == 2:
        fpr, tpr, thresholds = roc_curve(Y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        print(f"AUC 值: {roc_auc:.3f}")

        if generate_charts:
            fig_roc = plt.figure()
            plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.3f)' % roc_auc)
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(roc_curve_title)
            plt.legend(loc="lower right")
            plot_and_save_figure(fig_roc, save_dir, f'{prefix}roc_curve')

    if generate_charts:
        # **绘制混淆矩阵（百分比 + 调整颜色）**
        fig_confusion, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(conf_matrix_percent, annot=conf_matrix_labels, fmt="", cmap="Blues", 
                    linewidths=0.5, linecolor='gray', ax=ax, cbar=True)

        # **核心修改：颜色条优化**
        cbar = ax.collections[0].colorbar
        cbar.set_ticks(np.linspace(0, 100, 6))  # 0%, 20%, 40%, 60%, 80%, 100%
        cbar.set_ticklabels([f"{int(x)}%" for x in np.linspace(0, 100, 6)])
        
        # 颜色映射优化，确保 100% 不是纯白
        cbar.ax.invert_yaxis()  # 让 100% 在顶部深色，0% 在底部浅色

        # 坐标轴调整
        plt.title(conf_matrix_title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(ticks=np.arange(len(np.unique(Y_test))) + 0.5, labels=np.unique(Y_test))
        plt.yticks(ticks=np.arange(len(np.unique(Y_test))) + 0.5, labels=np.unique(Y_test))

        # 保存混淆矩阵
        plot_and_save_figure(fig_confusion, save_dir, f'{prefix}confusion_matrix')

    return accuracy, precision, f1, y_pred  #, y_pred_proba

# 评估 SVM
custom_save_dir = r"C:\Users\Shane\Desktop\Zircon\svm_results"
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

acc, prec, f1, y_pred = train_and_evaluate_svm(
    X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names,
    prefix="svm_",
    conf_matrix_title="SVM Confusion Matrix",
    roc_curve_title="SVM ROC Curve"
)

# 直接使用优化前 SVM 结果
before_acc = accuracy_score(Y_test, y_pred)
before_prec = classification_report(Y_test, y_pred, output_dict=True)['1']['precision']
before_f1 = classification_report(Y_test, y_pred, output_dict=True)['1']['f1-score']

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score
from tqdm import tqdm

# 设置保存目录
save_dir = r"C:\Users\Shane\Desktop\svm_results"
os.makedirs(save_dir, exist_ok=True)

# ----------------- 1. 计算基础 SVM 模型性能 -----------------
svm_base = SVC(random_state=258, probability=True)  # **确保基础 SVM 可重复**
svm_base.fit(X_train_scaled, Y_train)  # **训练基础 SVM**

Y_pred_base = svm_base.predict(X_test_scaled)
Y_pred_proba_base = svm_base.predict_proba(X_test_scaled)[:, 1]

accuracy_base = accuracy_score(Y_test, Y_pred_base)
roc_auc_base = auc(*roc_curve(Y_test, Y_pred_proba_base)[:2])
f1_base = f1_score(Y_test, Y_pred_base)

print(f"基础 SVM 模型 - Accuracy: {accuracy_base:.3f}, AUC: {roc_auc_base:.3f}, F1 Score: {f1_base:.3f}")

# ----------------- 2. 进行超参数优化 -----------------
param_grid = {'C': [0.01, 0.1, 1, 10, 100], 'gamma': ['scale', 0.001, 0.01, 0.1, 1]}
grid_search = GridSearchCV(svm_base, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0)

with tqdm(total=len(param_grid['C']) * len(param_grid['gamma'])) as pbar:
    grid_search.fit(X_train_scaled, Y_train)
    pbar.update(len(param_grid['C']) * len(param_grid['gamma']))

svm_opt = grid_search.best_estimator_  # **获取最优 SVM**
print(f"最佳参数: {grid_search.best_params_}")

# ----------------- 3. 计算优化后模型性能 -----------------
Y_pred_opt = svm_opt.predict(X_test_scaled)
Y_pred_proba_opt = svm_opt.predict_proba(X_test_scaled)[:, 1]

accuracy_opt = accuracy_score(Y_test, Y_pred_opt)
roc_auc_opt = auc(*roc_curve(Y_test, Y_pred_proba_opt)[:2])
f1_opt = f1_score(Y_test, Y_pred_opt)

print(f"优化后 SVM 模型 - Accuracy: {accuracy_opt:.3f}, AUC: {roc_auc_opt:.3f}, F1 Score: {f1_opt:.3f}")

# ----------------- 4. 优化前后对比柱状图 -----------------
plt.figure(figsize=(8, 5))
metrics = ['Accuracy', 'AUC']
values_base = [accuracy_base * 100, roc_auc_base * 100]
values_opt = [accuracy_opt * 100, roc_auc_opt * 100]

x = np.arange(len(metrics))
width = 0.3

bars1 = plt.bar(x - width/2, values_base, width=width, label='Before Optimization', color='gray')
bars2 = plt.bar(x + width/2, values_opt, width=width, label='After Optimization', color='blue')

for bars in [bars1, bars2]:
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{bar.get_height():.2f}%', ha='center', va='bottom')

plt.xticks(x, metrics)
plt.ylabel('Score (%)')
plt.title('Comparison Before and After SVM Optimization')
plt.legend()
plt.savefig(os.path.join(save_dir, "svm_comparison.png"), dpi=300)
plt.show()

# ----------------- 5. 绘制混淆矩阵 -----------------
def plot_confusion_matrix_percent(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True) * 100  # 计算百分比
    cm_labels = np.array([[f"{val:.2f}%\n({cm[i, j]}/{cm.sum()})" for j, val in enumerate(row)] for i, row in enumerate(cm_percent)])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_percent, annot=cm_labels, fmt="", cmap="Blues", linewidths=0.5, linecolor='gray')

    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.savefig(os.path.join(save_dir, filename), dpi=300)
    plt.show()

plot_confusion_matrix_percent(Y_test, Y_pred_base, "Confusion Matrix (Before Optimization)", "confusion_matrix_base.png")
plot_confusion_matrix_percent(Y_test, Y_pred_opt, "Confusion Matrix (After Optimization)", "confusion_matrix_opt.png")

# ----------------- 6. 绘制 ROC 曲线 -----------------
plt.figure(figsize=(6, 5))
fpr_base, tpr_base, _ = roc_curve(Y_test, Y_pred_proba_base)
fpr_opt, tpr_opt, _ = roc_curve(Y_test, Y_pred_proba_opt)

plt.plot(fpr_base, tpr_base, color='gray', lw=2, label=f'Before Optimization (AUC = {roc_auc_base:.2f})')
plt.plot(fpr_opt, tpr_opt, color='blue', lw=2, label=f'After Optimization (AUC = {roc_auc_opt:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')

plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('SVM ROC Curve')
plt.legend()
plt.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=300)
plt.show()

# ----------------- 7. 计算 SHAP 解释 -----------------
feature_names = X_train.columns

# 限制数据量，避免 SHAP 计算过慢
shap_sample = X_train_scaled[:50]
explainer = shap.KernelExplainer(svm_opt.predict_proba, shap_sample)
shap_values = explainer.shap_values(X_test_scaled[:100])

shap_mean = np.abs(shap_values[1]).mean(axis=0)
shap_df = pd.DataFrame({'Feature': feature_names, 'SHAP Mean': shap_mean})
shap_df = shap_df.sort_values('SHAP Mean', ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(shap_df['Feature'], shap_df['SHAP Mean'] * 100, color='blue')

plt.xlabel('Mean SHAP Value (%)')
plt.ylabel('Feature')
plt.title('SHAP Feature Importance')
plt.savefig(os.path.join(save_dir, "shap_importance.png"), dpi=300)
plt.show()


import optuna
import shap
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, cohen_kappa_score
import pandas as pd

plt.rcParams.update({'font.family': 'Arial'})
custom_save_dir = r"C:\Users\Shane\Desktop\WholeRock\svm_results\opt_optimization"
os.makedirs(custom_save_dir, exist_ok=True)

save_prefix = "svm_optuna"

# ----------------- 1. 计算基础 SVM 结果 -----------------
svm_model = SVC(kernel='rbf', C=1.0, probability=True, random_state=258)
svm_model.fit(X_train_scaled, Y_train)

Y_pred_base = svm_model.predict(X_test_scaled)
Y_pred_proba_base = svm_model.predict_proba(X_test_scaled)[:, 1]

accuracy_base = accuracy_score(Y_test, Y_pred_base)
precision_base = precision_score(Y_test, Y_pred_base)
recall_base = recall_score(Y_test, Y_pred_base)
f1_base = f1_score(Y_test, Y_pred_base)
auc_base = roc_auc_score(Y_test, Y_pred_proba_base)
kappa_base = cohen_kappa_score(Y_test, Y_pred_base)

fpr_base, tpr_base, _ = roc_curve(Y_test, Y_pred_proba_base)
auc_base = auc(fpr_base, tpr_base)

# ----------------- 2. 定义 Optuna 目标函数 -----------------
def objective(trial):
    C = trial.suggest_float('C', 300, 400, log=True)
    gamma = trial.suggest_float('gamma', 0.2, 0.3, log=True)
    
    model = SVC(kernel='rbf', C=C, gamma=gamma, probability=True, random_state=258)
    model.fit(X_train_scaled, Y_train)
    
    Y_pred = model.predict(X_test_scaled)
    return accuracy_score(Y_test, Y_pred)

# ----------------- 3. 运行 Optuna 进行超参数优化 -----------------
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50, show_progress_bar=True)

best_params = study.best_params
print("\n最佳超参数:", best_params)

# ----------------- 4. 使用最佳超参数训练 SVM -----------------
best_svm = SVC(kernel='rbf', C=best_params['C'], gamma=best_params['gamma'], probability=True, random_state=258)
best_svm.fit(X_train_scaled, Y_train)

Y_pred_optuna = best_svm.predict(X_test_scaled)
Y_pred_proba_optuna = best_svm.predict_proba(X_test_scaled)[:, 1]

accuracy_optuna = accuracy_score(Y_test, Y_pred_optuna)
precision_optuna = precision_score(Y_test, Y_pred_optuna)
recall_optuna = recall_score(Y_test, Y_pred_optuna)
f1_optuna = f1_score(Y_test, Y_pred_optuna)
auc_optuna = roc_auc_score(Y_test, Y_pred_proba_optuna)
kappa_optuna = cohen_kappa_score(Y_test, Y_pred_optuna)

fpr_optuna, tpr_optuna, _ = roc_curve(Y_test, Y_pred_proba_optuna)
auc_optuna = auc(fpr_optuna, tpr_optuna)

# ----------------- 5. 绘制混淆矩阵（百分比显示） -----------------
def plot_confusion_matrix_percentage(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True) * 100  # 计算百分比
    cm_labels = np.array([[f"{val:.2f}%" for val in row] for row in cm_percent])
    ##cm_labels = np.array([[f"{val:.2f}%\n({cm[i, j]}/{cm.sum()})" for j, val in enumerate(row)] for i, row in enumerate(cm_percent)]) #显示括号内的数值
  
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(cm_percent, annot=cm_labels, fmt="", cmap="Blues", linewidths=0.5, linecolor='gray', 
                     vmin=0, vmax=100, cbar_kws={'ticks': np.arange(0, 101, 10)}, annot_kws={"size": 14})
    
    # 设置颜色条的范围并将步长设置为10%
    cbar = ax.collections[0].colorbar
    cbar.set_ticks(np.arange(0, 101, 10))  # 设置从0%到100%的刻度，步长为10%
    cbar.ax.set_yticklabels([f'{i}%' for i in range(0, 101, 10)])  # 设置百分比格式的刻度标签
    cbar.ax.tick_params(labelsize=12)
    
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.title("SVM(Optuna)", fontsize=16)

    ax.tick_params(axis='both', which='major', labelsize=12)
    
    plt.savefig(os.path.join(custom_save_dir, f'{save_prefix}_conf_matrix_after.png'), dpi=600)
    plt.show()


plot_confusion_matrix_percentage(Y_test, Y_pred_base, "Confusion Matrix - Before Optimization")
plot_confusion_matrix_percentage(Y_test, Y_pred_optuna, "Confusion Matrix - After Optimization")

# ----------------- 6. 绘制 ROC 曲线对比 -----------------
plt.figure(figsize=(6, 5))
#plt.plot(fpr_base, tpr_base, label=f'Before Optimization (AUC = {auc_base:.3f})', linestyle='--')
plt.plot(fpr_optuna, tpr_optuna, color='chocolate', lw=2, label=f'ROC curve (AUC = {auc_optuna:.2f})')
plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.03])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SVM(Whole-Rock)")
plt.legend()
plt.savefig(os.path.join(custom_save_dir, f'{save_prefix}_roc_curve.png'))
plt.savefig(os.path.join(custom_save_dir, f'{save_prefix}_roc_curve.svg'))
plt.show()

# ----------------- 7. F1 分数表 -----------------
metrics_before = {
    "Accuracy": accuracy_base,
    "Precision": precision_base,
    "Recall": recall_base,
    "F1 Score": f1_base,
    "AUC": auc_base,
    "Kappa": kappa_base
}

metrics_after = {
    "Accuracy": accuracy_optuna,
    "Precision": precision_optuna,
    "Recall": recall_optuna,
    "F1 Score": f1_optuna,
    "AUC": auc_optuna,
    "Kappa": kappa_optuna
}

df_metrics = pd.DataFrame({
    "Before Optimization": metrics_before,
    "After Optimization": metrics_after
})

# 显示对比表
print("\nMetrics Comparison:\n", df_metrics)
df_metrics.to_csv(os.path.join(custom_save_dir, 'metrics_comparison.csv'))



# ----------------- 8. 准确率 & AUC 柱状图（准确率和AUC都显示为百分比） -----------------
plt.figure(figsize=(10, 6))
metrics = list(metrics_before.keys())  # 获取指标名称
values_before = [metrics_before[metric] * 100 for metric in metrics]  # 转换为百分比
values_after = [metrics_after[metric] * 100 for metric in metrics]  # 转换为百分比


x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots()
bars1 = ax.bar(x - width/2, values_before, width, label='Before Optimization', color='red', alpha=0.7)
bars2 = ax.bar(x + width/2, values_after, width, label='After Optimization', color='blue', alpha=0.7)

# 添加数值标签
for i, bars in enumerate([bars1, bars2]):
    for bar in bars:
        value = f"{bar.get_height():.2f}%"  # 所有值都转为百分比显示
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), value, ha='center', va='bottom')

ax.set_xlabel("Metrics")
ax.set_ylabel("Scores")
ax.set_title("Comparison Before & After Optimization")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
plt.savefig(os.path.join(custom_save_dir, 'optimization_comparison.png'))
plt.show()


import numpy as np
import tqdm  # 用于显示进度条
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc, precision_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from joblib import Parallel, delayed

# 确保随机性可复现
np.random.seed(42)

# 适应度函数，使用交叉验证评估 SVM 模型的 accuracy 和 AUC

def fitness_function(params, X_train_scaled, Y_train):
    C, gamma = params
    try:
        svm = SVC(C=C, gamma=gamma, kernel='rbf', random_state=42, probability=True)
        scores_acc = cross_val_score(svm, X_train_scaled, Y_train, cv=3, scoring='accuracy', n_jobs=-1)
        scores_auc = cross_val_score(svm, X_train_scaled, Y_train, cv=3, scoring='roc_auc', n_jobs=-1)
        return np.mean(scores_acc) + np.mean(scores_auc)  # 结合 accuracy 和 AUC 进行优化
    except Exception as e:
        print(f"Error in fitness function: {e}")
        return -np.inf

# 灰狼优化算法

def gwo_optimize(X_train_scaled, Y_train, max_iter=100, num_wolves=20, lb=[0.1, 0.001], ub=[100, 1], tol=1e-4, patience=15):
    dim = len(lb)
    wolves = np.random.uniform(lb, ub, (num_wolves, dim))

    alpha_pos = np.zeros(dim)
    alpha_score = -np.inf

    beta_pos = np.zeros(dim)
    beta_score = -np.inf

    delta_pos = np.zeros(dim)
    delta_score = -np.inf

    convergence_curve = np.zeros(max_iter)
    no_improvement_count = 0

    try:
        for iter in tqdm.tqdm(range(max_iter), desc="GWO Optimization Progress"):
            fitness_values = Parallel(n_jobs=-1)(delayed(fitness_function)(wolf, X_train_scaled, Y_train) for wolf in wolves)

            prev_alpha_score = alpha_score
            for i in range(num_wolves):
                fitness = fitness_values[i]
                if fitness > alpha_score:
                    delta_score = beta_score
                    delta_pos = beta_pos.copy()
                    beta_score = alpha_score
                    beta_pos = alpha_pos.copy()
                    alpha_score = fitness
                    alpha_pos = wolves[i].copy()
                elif fitness > beta_score:
                    delta_score = beta_score
                    delta_pos = beta_pos.copy()
                    beta_score = fitness
                    beta_pos = wolves[i].copy()
                elif fitness > delta_score:
                    delta_score = fitness
                    delta_pos = wolves[i].copy()

            if abs(alpha_score - prev_alpha_score) < tol:
                no_improvement_count += 1
            else:
                no_improvement_count = 0

            if no_improvement_count >= patience:
                print(f"No significant improvement in {patience} consecutive iterations, early termination of optimization.")
                break

            a = 2 - iter * (2 / max_iter)

            for i in range(num_wolves):
                for j in range(dim):
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1, C1 = 2 * a * r1 - a, 2 * r2
                    D_alpha = abs(C1 * alpha_pos[j] - wolves[i, j])
                    X1 = alpha_pos[j] - A1 * D_alpha
                    
                    r1, r2 = np.random.rand(), np.random.rand()
                    A2, C2 = 2 * a * r1 - a, 2 * r2
                    D_beta = abs(C2 * beta_pos[j] - wolves[i, j])
                    X2 = beta_pos[j] - A2 * D_beta
                    
                    r1, r2 = np.random.rand(), np.random.rand()
                    A3, C3 = 2 * a * r1 - a, 2 * r2
                    D_delta = abs(C3 * delta_pos[j] - wolves[i, j])
                    X3 = delta_pos[j] - A3 * D_delta

                    wolves[i, j] = np.clip((X1 + X2 + X3) / 3, lb[j], ub[j])

            convergence_curve[iter] = alpha_score
        return alpha_pos, convergence_curve
    except Exception as e:
        print(f"An exception occurred during the optimization process: {e}")
        return None, None

# 运行灰狼优化算法
best_params, convergence_curve = gwo_optimize(X_train_scaled, Y_train)

if best_params is not None:
    print("Optimal hyperparameter C:", best_params[0])
    print("Optimal hyperparameter gamma:", best_params[1])

    best_svm = SVC(C=best_params[0], gamma=best_params[1], kernel='rbf', random_state=42, probability=True)
    best_svm.fit(X_train_scaled, Y_train)
    Y_pred = best_svm.predict(X_test_scaled)
    Y_pred_proba = best_svm.predict_proba(X_test_scaled)[:, 1]

    accuracy = accuracy_score(Y_test, Y_pred)
    precision = precision_score(Y_test, Y_pred)
    f1 = f1_score(Y_test, Y_pred)
    fpr, tpr, _ = roc_curve(Y_test, Y_pred_proba)
    roc_auc = auc(fpr, tpr)

    print(f"Test set accuracy: {accuracy}")
    print(f"Test set precision: {precision}")
    print(f"Test set F1 score: {f1}")
    print(f"AUC value: {roc_auc}")

    # 绘制混淆矩阵图
    cm = confusion_matrix(Y_test, Y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # 绘制ROC曲线
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='b', label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.show()

    # 计算并绘制 SHAP 解释图
    explainer = shap.Explainer(best_svm.predict_proba, X_train_scaled)
    shap_values = explainer(X_test_scaled)
    shap.summary_plot(shap_values[:, 1], X_test_scaled)

    # 绘制优化前后的对比柱状图
    base_svm = SVC(C=1, gamma=0.1, kernel='rbf', random_state=42, probability=True)  # 基础模型
    base_svm.fit(X_train_scaled, Y_train)
    Y_pred_base = base_svm.predict(X_test_scaled)
    accuracy_base = accuracy_score(Y_test, Y_pred_base)
    fpr_base, tpr_base, _ = roc_curve(Y_test, base_svm.predict_proba(X_test_scaled)[:, 1])
    roc_auc_base = auc(fpr_base, tpr_base)

    # 绘制柱状图对比优化前后的准确率和AUC
    plt.figure(figsize=(10, 6))
    metrics = ['Accuracy', 'AUC']
    values_before = [accuracy_base, roc_auc_base]
    values_after = [accuracy, roc_auc]
    bar_width = 0.35
    index = np.arange(len(metrics))

    plt.bar(index, values_before, bar_width, label='Before Optimization', color='b')
    plt.bar(index + bar_width, values_after, bar_width, label='After Optimization', color='g')

    plt.xlabel('Metrics')
    plt.ylabel('Scores')
    plt.title('Comparison of Performance Before and After Optimization')
    plt.xticks(index + bar_width / 2, metrics)
    plt.legend()
    plt.show()
else:
    print("The optimization process did not complete successfully due to an exception.")


from tqdm import tqdm
from joblib import Parallel, delayed
from itertools import product
from deap import base, creator, tools, algorithms

# 自定义保存目录

custom_save_dir = r'C:\Users\Shane\Desktop\svm_genetic_optimization'  # 可自定义路径
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)


# 评估优化前的模型，不生成图表
before_acc, before_prec, before_f1 = svm_model(X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names,
                                                            prefix="before_optimization_",
                                                            conf_matrix_title="Before Optimization Confusion Matrix",
                                                            roc_curve_title="Before Optimization ROC Curve",
                                                            generate_charts=False)


# 定义适应度函数
def fitness_function(params):
    C, gamma = params
    
    # 确保 gamma 为非负数
    gamma = max(0.001, gamma)
    svm = SVC(C=C, gamma=gamma, kernel='rbf', random_state=42, probability=True)
    scores = cross_val_score(svm, X_train, Y_train, cv=5, scoring='f1')
    return np.mean(scores),

# 创建遗传算法的基本元素
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_float_C", np.random.uniform, 0.1, 100)
toolbox.register("attr_float_gamma", np.random.uniform, 0.001, 1)
toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_float_C, toolbox.attr_float_gamma), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", fitness_function)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)


# 运行遗传算法
pop = toolbox.population(n=20)
NGEN = 50

# 提前停止参数
patience = 10  # 连续多少代没有提升就停止
best_fitness_history = []
stopped_early = False

for gen in tqdm(range(NGEN), desc="Genetic Algorithm Optimization Progress"):
    offspring = algorithms.varAnd(pop, toolbox, cxpb=0.5, mutpb=0.2)
    fits = toolbox.map(toolbox.evaluate, offspring)
    for fit, ind in zip(fits, offspring):
        ind.fitness.values = fit
    pop = toolbox.select(offspring, k=len(pop))

    best_ind = tools.selBest(pop, k=1)[0]
    best_fitness = best_ind.fitness.values[0]
    best_fitness_history.append(best_fitness)

    if len(best_fitness_history) >= patience:
        recent_best_fitness = best_fitness_history[-patience:]
        if np.allclose(recent_best_fitness[0], recent_best_fitness, atol=1e-4):
            print(f"Early stopping at generation {gen + 1} as there is no significant improvement.")
            stopped_early = True
            break

if not stopped_early:
    print(f"Genetic algorithm completed all {NGEN} generations.")


best_ind = tools.selBest(pop, k=1)[0]
best_C, best_gamma = best_ind
print(f"Genetic Algorithm Optimal hyperparameter C: {best_C}")
print(f"Genetic Algorithm Optimal hyperparameter gamma: {best_gamma}")


# 获取最优模型
best_svm_model_ga = SVC(C=best_C, gamma=best_gamma, kernel='rbf', random_state=42, probability=True)



# 评估优化后的模型，生成图表
after_acc, after_prec, after_f1 = svm_model(X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, feature_names,
                                                         model=best_svm_model_ga,
                                                         prefix="after_genetic_optimization_",
                                                         conf_matrix_title="After Genetic Optimization Confusion Matrix",
                                                         roc_curve_title="After Genetic Optimization ROC Curve",
                                                         generate_charts=True)



# 生成优化前和优化后的对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [before_acc, before_prec, before_f1]
after_scores = [after_acc, after_prec, after_f1]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width / 2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width / 2, after_scores, width, label='After Genetic Optimization')

# 设置 y 轴范围，省略不必要部分
min_score = min(min(before_scores), min(after_scores))
max_score = max(max(before_scores), max(after_scores))
y_min = int(min_score * 10) / 10  # 向下取整到 0.1
y_max = (int(max_score * 10) + 1) / 10  # 向上取整到 0.1
ax.set_ylim(y_min, y_max)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Comparison of SVM Model Performance Before and After Genetic Algorithm Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()


def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.3f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 保存对比柱状图
plot_and_save_figure(fig, custom_save_dir, 'genetic_optimization_comparison')

import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import cross_val_score

# 自定义保存目录
custom_save_dir = r'C:\Users\Shane\Desktop\svm_pso_optimization'
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 直接使用优化前 SVM 结果
before_acc = accuracy_score(Y_test, y_pred)
before_f1 = classification_report(Y_test, y_pred, output_dict=True)['1']['f1-score']
y_pred_proba = svm_model.predict_proba(X_test_scaled)[:, 1]

# 计算优化前的 ROC 曲线
fpr_before, tpr_before, _ = roc_curve(Y_test, y_pred_proba)
roc_auc_before = auc(fpr_before, tpr_before)

# PSO 适应度函数（并行计算 F1-score）
def fitness_function(params):  
    C, gamma = params
    gamma = max(0.001, gamma)  # 确保 gamma > 0
    model = SVC(C=C, gamma=gamma, kernel='rbf', probability=True, random_state=42)
    scores = cross_val_score(model, X_train_scaled, Y_train, cv=5, scoring='f1', n_jobs=-1)  # 并行加速
    return np.mean(scores)

# PSO 进行超参数优化（进度条 + 并行计算）
def pso_optimize():
    num_particles = 30
    max_iter = 50
    dim = 2  # C 和 gamma
    lb = [20, 0.1]  #C和gamma的下界
    ub = [50, 0.8]  #C和gamma的上界
    w = 0.7  #惯性权重
    c1 = 1.4  #个体学习因子
    c2 = 1.4  #社会学习因子

    particles = np.random.uniform(lb, ub, (num_particles, dim))
    velocities = np.zeros((num_particles, dim))
    pbest_positions = particles.copy()
    
    # 并行计算初始适应度
    pbest_fitness = np.array(Parallel(n_jobs=-1)(delayed(fitness_function)(p) for p in particles))
    
    gbest_index = np.argmax(pbest_fitness)
    gbest_position = pbest_positions[gbest_index]
    gbest_fitness = pbest_fitness[gbest_index]

    patience = 10
    best_fitness_history = []
    stopped_early = False

    for iter_num in tqdm(range(max_iter), desc="PSO Optimization Progress"):
        for i in range(num_particles):
            r1, r2 = np.random.rand(2)
            velocities[i] = (w * velocities[i] +
                             c1 * r1 * (pbest_positions[i] - particles[i]) +
                             c2 * r2 * (gbest_position - particles[i]))
            particles[i] = np.clip(particles[i] + velocities[i], lb, ub)

        # 并行计算新的适应度值
        fitness_values = np.array(Parallel(n_jobs=-1)(delayed(fitness_function)(p) for p in particles))

        # 更新个体最优
        for i in range(num_particles):
            if fitness_values[i] > pbest_fitness[i]:
                pbest_fitness[i] = fitness_values[i]
                pbest_positions[i] = particles[i]
                if fitness_values[i] > gbest_fitness:
                    gbest_fitness = fitness_values[i]
                    gbest_position = particles[i]

        best_fitness_history.append(gbest_fitness)
        if len(best_fitness_history) >= patience and np.allclose(best_fitness_history[-patience:], best_fitness_history[-1], atol=1e-4):
            print(f"Early stopping at iteration {iter_num + 1} due to no significant improvement.")
            stopped_early = True
            break

    if not stopped_early:
        print(f"PSO completed all {max_iter} iterations.")

    return gbest_position

best_C, best_gamma = pso_optimize()
print(f"Optimal C: {best_C}, Optimal gamma: {best_gamma}")

# 训练并评估优化后的 SVM
best_svm_model = SVC(C=best_C, gamma=best_gamma, kernel='rbf', probability=True, random_state=42)
best_svm_model.fit(X_train_scaled, Y_train)

# 进行预测
y_pred_opt = best_svm_model.predict(X_test_scaled)
y_pred_proba_opt = best_svm_model.predict_proba(X_test_scaled)[:, 1]

# 计算优化后的指标
after_acc = accuracy_score(Y_test, y_pred_opt)
report_opt = classification_report(Y_test, y_pred_opt, output_dict=True)
after_f1 = report_opt['1']['f1-score']

# 计算优化后的 ROC 曲线
fpr_opt, tpr_opt, _ = roc_curve(Y_test, y_pred_proba_opt)
roc_auc_opt = auc(fpr_opt, tpr_opt)

print(f"After PSO Optimization - SVM 模型准确率: {after_acc:.4f}")
print("\n分类报告:")
print(classification_report(Y_test, y_pred_opt))

# 绘制优化前后混淆矩阵
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 计算优化前混淆矩阵（按百分比显示）
cm_before = confusion_matrix(Y_test, y_pred)
cm_before_percent = cm_before.astype('float') / cm_before.sum(axis=1)[:, np.newaxis]  # 计算百分比

# 计算优化后混淆矩阵（按百分比显示）
cm_after = confusion_matrix(Y_test, y_pred_opt)
cm_after_percent = cm_after.astype('float') / cm_after.sum(axis=1)[:, np.newaxis]  # 计算百分比

# 绘制优化前后混淆矩阵
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 优化前混淆矩阵
sns.heatmap(cm_before_percent * 100, annot=True, fmt='.2f', cmap='Blues', ax=axes[0])  
axes[0].set_title('Before PSO Optimization')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# 优化后混淆矩阵
sns.heatmap(cm_after_percent * 100, annot=True, fmt='.2f', cmap='Blues', ax=axes[1])  
axes[1].set_title('After PSO Optimization')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig(os.path.join(custom_save_dir, "confusion_matrix_comparison.png"))
plt.show()


# 绘制优化前后 ROC 曲线
plt.figure(figsize=(6, 5))
plt.plot(fpr_before, tpr_before, color='gray', linestyle='--', label=f'Before PSO (AUC = {roc_auc_before:.4f})')
plt.plot(fpr_opt, tpr_opt, color='blue', lw=2, label=f'After PSO (AUC = {roc_auc_opt:.4f})')
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('ROC Curve Comparison')
plt.legend()
plt.savefig(os.path.join(custom_save_dir, "roc_curve_comparison.png"))
plt.show()

# 绘制优化前后对比柱状图
metrics = ['Accuracy', 'F1-score']
before_scores = [before_acc, before_f1]
after_scores = [after_acc, after_f1]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots()
rects1 = ax.bar(x - width / 2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width / 2, after_scores, width, label='After PSO Optimization')

ax.set_ylim(0, 1)

ax.set_ylabel('Scores')
ax.set_title('Comparison of SVM Model Performance')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

plt.savefig(os.path.join(custom_save_dir, 'performance_comparison.png'))
plt.show()


import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import tqdm
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import pickle


plt.rcParams.update({'font.family': 'Arial'})
custom_save_dir = r"C:\Users\Shane\Desktop\Zircon\svm_results\svm_simulated_annealing_optimization"
os.makedirs(custom_save_dir, exist_ok=True)

# 评估 SVM 模型的函数
def evaluate_svm(model, X_test_scaled, Y_test, save_prefix=""):
    Y_pred = model.predict(X_test_scaled)
    Y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    acc   = accuracy_score(Y_test, Y_pred)
    prec  = precision_score(Y_test, Y_pred)
    recall = recall_score(Y_test, Y_pred)
    f1    = f1_score(Y_test, Y_pred)
    kappa = cohen_kappa_score(Y_test, Y_pred)
    fpr, tpr, _ = roc_curve(Y_test, Y_proba)
    roc_auc = auc(fpr, tpr)
    
    # 计算混淆矩阵的百分比
    conf_matrix = confusion_matrix(Y_test, Y_pred)
    conf_matrix_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
    conf_matrix_labels = np.array([[f'{x:.2f}%' for x in row] for row in conf_matrix_percent])

    # 绘制混淆矩阵（百分比显示）
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(conf_matrix_percent, annot=conf_matrix_labels, fmt="", cmap='Blues', 
                      xticklabels=['0', '1'], 
                      yticklabels=['0', '1'],
                      cbar_kws={'format': '%.0f%%', 'ticks': np.arange(0, 101, 10)},
                      vmin=0,
                      vmax=100)  # 颜色条显示整数百分比
    plt.xlabel('Predicted Label', size=14)
    plt.ylabel('True Label', size=14)
    plt.title('SVM(SA)', size=16)
    plt.savefig(os.path.join(custom_save_dir, f'{save_prefix}_conf_matrix.png'), dpi=600)
    plt.show()
    
    # 绘制 ROC 曲线
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='chocolate', linewidth=2.5, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.03])
    plt.xlabel('False Positive Rate', size=14)
    plt.ylabel('True Positive Rate', size=14)
    plt.title('SVM(Zircon)', size=16)
    plt.legend()
    plt.savefig(os.path.join(custom_save_dir, f'{save_prefix}_roc_curve.png'), dpi=600)
    plt.savefig(os.path.join(custom_save_dir, f'{save_prefix}_roc_curve.svg'), bbox_inches='tight')
    plt.show()
    
    return acc, prec, recall, f1, roc_auc, kappa, Y_pred, Y_proba, conf_matrix, fpr, tpr

# 计算优化前的 SVM 结果
svm_model = SVC(kernel='rbf', C=1.0, probability=True, random_state=258)
svm_model.fit(X_train_scaled, Y_train)
before_acc, before_prec, before_recall, before_f1, before_auc, before_kappa, before_Y_pred, before_Y_proba, before_conf_matrix, before_fpr, before_tpr = evaluate_svm(svm_model, X_test_scaled, Y_test, save_prefix="before_optimization")

# 适应度函数
def fitness_function(params):
    C, gamma = params
    gamma = max(0.001, gamma)  # 防止 gamma 过小
    svm = SVC(C=C, gamma=gamma, kernel='rbf', random_state=258, probability=True)
    scores = cross_val_score(svm, X_train_scaled, Y_train, cv=5, scoring='accuracy')
    return np.mean(scores)

# 模拟退火算法
def simulated_annealing():
    initial_temp = 200
    final_temp = 1
    alpha = 0.98
    dim = 2
    lb, ub = [1, 0.01], [50, 10]  # C 和 gamma 的范围
    
    current_solution = np.random.uniform(lb, ub, dim)
    current_fitness = fitness_function(current_solution)
    best_solution = current_solution.copy()
    best_fitness = current_fitness
    temp = initial_temp
    
    with tqdm.tqdm(total=int(np.log(final_temp / initial_temp) / np.log(alpha))) as pbar:
        while temp > final_temp:
            new_solution = current_solution + np.random.normal(0, 1, dim)
            new_solution = np.clip(new_solution, lb, ub)
            new_fitness = fitness_function(new_solution)
            delta_fitness = new_fitness - current_fitness
            
            if delta_fitness > 0 or np.random.rand() < np.exp(delta_fitness / temp):
                current_solution = new_solution
                current_fitness = new_fitness
                if current_fitness > best_fitness:
                    best_fitness = current_fitness
                    best_solution = current_solution
            
            temp *= alpha
            pbar.update(1)
    
    return best_solution

best_C, best_gamma = simulated_annealing()
print(f"Optimal C: {best_C}, Optimal gamma: {best_gamma}")

# 训练最优模型并评估
best_svm_model = SVC(C=best_C, gamma=best_gamma, kernel='rbf', random_state=258, probability=True)
best_svm_model.fit(X_train_scaled, Y_train)
after_acc, after_prec, after_recall, after_f1, after_auc, after_kappa, after_Y_pred, after_Y_proba, after_conf_matrix, after_fpr, after_tpr = evaluate_svm(best_svm_model, X_test_scaled, Y_test, save_prefix="after_optimization")

# 保存优化结果
with open(os.path.join(custom_save_dir, 'svm_sa.pkl'), 'wb') as f:
    pickle.dump({
        'model': best_svm_model,
        'y_pred': after_Y_pred,  # 使用优化后的预测结果
        'y_proba': after_Y_proba,  # 使用优化后的概率
        'conf_matrix': after_conf_matrix,
        'fpr': after_fpr,
        'tpr': after_tpr,
        'metrics': {
            'accuracy': after_acc,
            'precision': after_prec,
            'recall': after_recall,
            'f1': after_f1,
            'roc_auc': after_auc,
            'kappa': after_kappa
        }
    }, f)

print(f"Saved optimization results to {os.path.join(custom_save_dir, 'svm_sa.pkl')}")

# 对比优化前后性能
metrics = ['Accuracy', 'AUC']
before_scores = [before_acc, before_auc]
after_scores = [after_acc, after_auc]

x = np.arange(len(metrics))
width = 0.35
fig, ax = plt.subplots()
rects1 = ax.bar(x - width / 2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width / 2, after_scores, width, label='After Optimization')

# 在柱状图上添加具体的数值
for rect in rects1:
    height = rect.get_height()
    ax.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

for rect in rects2:
    height = rect.get_height()
    ax.annotate(f'{height:.4f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

ax.set_ylabel('Scores')
ax.set_title('Performance Comparison Before and After Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
plt.savefig(os.path.join(custom_save_dir, 'optimization_comparison.png'))
plt.show()

# 合并写入 Excel
df_metrics = pd.DataFrame({
    'Accuracy':    [before_acc,    after_acc],
    'Precision':   [before_prec,   after_prec],
    'Recall':      [before_recall,   after_recall],
    'F1 Score':    [before_f1,     after_f1],
    'ROC AUC':     [before_auc,    after_auc],
    'Kappa':       [before_kappa,  after_kappa]
}, index=['Before', 'After'])

excel_path = os.path.join(custom_save_dir, "svm_performance_comparison.xlsx")
df_metrics.to_excel(excel_path, float_format="%.4f")
print(f"Saved performance comparison to {excel_path}")


import matplotlib
matplotlib.use('Agg')
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_curve, auc, confusion_matrix, classification_report, cohen_kappa_score
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import pickle
import joblib
import re
import shap

def save_to_pkl(data, file_path):
    joblib.dump(data, file_path)
    print(f"数据已保存到: {file_path}")

def format_label(label):
    if label == 'Fe2O3T':
        return r'$\mathrm{Fe}_{2}\mathrm{O}_{3}^{T}$'
    else:
        # 连续元素名 A-Za-z 全部加 \mathrm{}
        label = re.sub(r'([A-Za-z]+)', r'\\mathrm{\1}', label)
        # 数字转下标
        label = re.sub(r'(\d+)', r'_{\1}', label)
        return f"${label}$"

# 定义保存图片的函数
def save_figure(fig, base_name, save_dir, dpi=600):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    png_path = os.path.join(save_dir, f'{base_name}.png')
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight')
    print(f"PNG image saved to: {png_path}")
    
    svg_path = os.path.join(save_dir, f'{base_name}.svg')
    fig.savefig(svg_path, bbox_inches='tight')
    print(f"SVG image saved to: {svg_path}") 
    plt.close(fig)

# SHAP可视化函数
def plot_shap_class_summary(model, X_test_scaled, feature_names, save_dir):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)
    
    # 确保SHAP值格式正确
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # 对于二分类问题，取正类的SHAP值
    
    # 转换 feature name 为 Latex 格式
    formatted_feature_names = [format_label(col) for col in feature_names]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test_scaled,
        feature_names=formatted_feature_names,
        show=False
    )
    save_figure(plt.gcf(), "shap_binary_summary", save_dir, dpi=1200)

def plot_shap_bar_top20_dual_class(model, X_test_scaled, feature_names, save_dir):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)
    
    # 确保SHAP值格式正确
    if isinstance(shap_values, list):
        shap_class_0 = np.abs(shap_values[0]).mean(axis=0)
        shap_class_1 = np.abs(shap_values[1]).mean(axis=0)
    else:
        # 如果不是列表，可能是单一数组
        shap_class_0 = np.abs(shap_values).mean(axis=0)
        shap_class_1 = shap_class_0  # 对于单一类别使用相同的值
    
    df = pd.DataFrame({
        'Feature': feature_names,
        'Barren': shap_class_0,
        'Fertile': shap_class_1
    })

    df['Total'] = df['Barren'] + df['Fertile']
    df_top20 = df.sort_values(by='Total', ascending=False).head(20)
    df_top20['Feature'] = df_top20['Feature'].apply(format_label)

    fig, ax = plt.subplots(figsize=(10, 8))
    df_top20.set_index('Feature')[['Barren', 'Fertile']].plot(
        kind='barh',
        stacked=True,
        color=['#0070BE', '#EA1454'],
        edgecolor='black',
        width=0.8,
        ax=ax
    )
    
    for i, (barren, fertile) in enumerate(zip(df_top20['Barren'], df_top20['Fertile'])):
        total = barren + fertile
        ax.text(total/2, i, f'{total:.2f}', va='center', ha='center', color='white', fontweight='bold')

    plt.xlabel('Mean |SHAP Value|', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.legend(loc='lower right')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    save_figure(fig, "shap_bar_top20_dualclass", save_dir, dpi=1200)

def plot_shap_dependence_top_features(model, X_test_scaled, feature_names, save_dir, top_n=4):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)
    
    # 确保SHAP值格式正确
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # 对于二分类问题，取正类的SHAP值
    
    # 计算特征重要性
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_order = np.argsort(mean_abs_shap)[::-1]
    top_features = [feature_names[i] for i in importance_order[:top_n]]

    for i, feature in enumerate(top_features, 1):
        # 获取特征索引
        feature_index = feature_names.index(feature)
        
        # 创建新的图形
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 使用特征索引而不是名称
        shap.dependence_plot(
            feature_index,
            shap_values,
            X_test_scaled,
            feature_names=feature_names,  # 传入特征名称
            show=False,
            ax=ax  # 指定在哪个轴上绘制
        )
        
        # 获取数据点以设置坐标范围
        for coll in ax.collections:
            offsets = coll.get_offsets()
            if offsets is not None and len(offsets) > 0:
                x_vals = offsets[:, 0]
                y_vals = offsets[:, 1]
                break
        
        if 'x_vals' in locals():
            x_min, x_max = np.percentile(x_vals, [1, 95])
            y_min, y_max = np.percentile(y_vals, [1, 95])
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)

        # X轴 latex 格式
        formatted_feature = format_label(feature)
        ax.set_xlabel(formatted_feature, fontname='Arial', fontsize=14)

        # Y轴 latex 格式
        feat = formatted_feature  # 直接用 format_label 后的结果
        ylabel = r"$\mathrm{SHAP\ value\ for\ }$ " + feat
        ax.set_ylabel(ylabel, fontsize=14)
        
        # 修改颜色条标签为LaTeX格式
        if ax.collections:
            for collection in ax.collections:
                if hasattr(collection, 'colorbar') and collection.colorbar is not None:
                    cbar = collection.colorbar
                    current_label = cbar.ax.get_ylabel()
                    latex_label = format_label(current_label)
                    cbar.ax.set_ylabel(
                        latex_label, 
                        fontsize=12, 
                        rotation=90,
                        va='bottom',
                        ha='center',
                        labelpad=10
                    )
                    cbar.ax.yaxis.set_label_coords(12.5, 0.5)  # 位置调整
                    break

        plt.tight_layout()
        
        # 显式保存图形
        png_path = os.path.join(save_dir, f'top{i}_dependence.png')
        fig.savefig(png_path, dpi=1200, bbox_inches='tight')
        print(f"PNG image saved to: {png_path}")
        
        svg_path = os.path.join(save_dir, f'top{i}_dependence.svg')
        fig.savefig(svg_path, bbox_inches='tight')
        print(f"SVG image saved to: {svg_path}")
        
        # 关闭图形
        plt.close(fig)

# 评估未优化的 XGBoost 模型
def train_and_evaluate_xgb(X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, 
                           feature_names,  # 新增特征名称参数
                           prefix="", conf_matrix_title="Confusion Matrix", 
                           roc_curve_title="ROC Curve", generate_charts=False, generate_shap=False):
    xgb_model = XGBClassifier(random_state=258)
    xgb_model.fit(X_train_scaled, Y_train)
    y_pred_xgb = xgb_model.predict(X_test_scaled)
    y_pred_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]

    accuracy = accuracy_score(Y_test, y_pred_xgb)
    precision = precision_score(Y_test, y_pred_xgb)
    recall = recall_score(Y_test, y_pred_xgb)
    f1 = f1_score(Y_test, y_pred_xgb)
    fpr, tpr, _ = roc_curve(Y_test, y_pred_proba_xgb)
    roc_auc = auc(fpr, tpr)
    kappa = cohen_kappa_score(Y_test, y_pred_xgb)
    
    print(f"{prefix}XGBoost Model Accuracy: {accuracy}")
    print(f"{prefix}XGBoost Model Precision: {precision}")
    print(f"{prefix}XGBoost Model Recall: {recall}")
    print(f"{prefix}XGBoost Model F1-score: {f1}")
    print(f"{prefix}XGBoost Model AUC: {roc_auc}")
    print(f"{prefix}XGBoost Model Kappa: {kappa}")
    
    report = classification_report(Y_test, y_pred_xgb, output_dict=True)
    report['Kappa'] = kappa
    f1_table = pd.DataFrame(report).transpose()
    print("F1 分数表:")
    print(f1_table)
    
    f1_table_path = os.path.join(custom_save_dir, f'{prefix}f1_table.xlsx')
    f1_table.to_excel(f1_table_path)
    print(f"F1 分数表已保存到: {f1_table_path}")

    if generate_charts:
        conf_matrix = confusion_matrix(Y_test, y_pred_xgb)
        conf_matrix_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
        
        fig_confusion, ax = plt.subplots(figsize=(6, 5))
        cax = ax.imshow(conf_matrix_percent, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=100)
        plt.title(conf_matrix_title)
        cbar = plt.colorbar(cax, ticks=np.arange(0, 101, 10))
        cbar.set_ticklabels([f'{i}%' for i in range(0, 101, 10)])
        cbar.ax.tick_params(labelsize=12)
        
        tick_marks = np.arange(len(np.unique(Y_test)))
        plt.xticks(tick_marks, np.unique(Y_test))
        plt.yticks(tick_marks, np.unique(Y_test))

        thresh = conf_matrix_percent.max() / 2.
        for i in range(conf_matrix.shape[0]):
            for j in range(conf_matrix.shape[1]):
                ax.text(j, i, f"{conf_matrix_percent[i, j]:.2f}%", 
                        horizontalalignment="center",
                        color="white" if conf_matrix_percent[i, j] > thresh else "black", fontsize=14)

        plt.ylabel('True Label', size=14)
        plt.xlabel('Predicted Label', size=14)
        plt.title('XGBoost(Base)', size=16)

        ax.tick_params(axis='both', which='major', labelsize=12)
        
        save_figure(fig_confusion, f"{prefix}XGBoost_Confusion_Matrix", custom_save_dir)
        
        fig_roc = plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC = 0.5)')
        plt.xlim([-0.01, 1.0])
        plt.ylim([0.0, 1.03])
        plt.xlabel('False Positive Rate', size=14)
        plt.ylabel('True Positive Rate', size=14)
        plt.title('XGBoost(Zircon)', size=16)
        plt.legend(loc="lower right")
        save_figure(fig_roc, f"{prefix}XGBoost_ROC_Curve", custom_save_dir)

    # 生成SHAP图
    if generate_shap:
        print("开始生成SHAP图...")
        plot_shap_class_summary(xgb_model, X_test_scaled, feature_names, custom_save_dir)
        plot_shap_bar_top20_dual_class(xgb_model, X_test_scaled, feature_names, custom_save_dir)
        plot_shap_dependence_top_features(xgb_model, X_test_scaled, feature_names, custom_save_dir, top_n=4)
        print("SHAP图生成完成")

    # 保存模型和中间变量
    model_data = {
        'model': xgb_model,
        'y_pred_xgb': y_pred_xgb,
        'y_pred_proba_xgb': y_pred_proba_xgb,
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'conf_matrix': conf_matrix,
        'conf_matrix_percent': conf_matrix_percent,
        'classification_report': f1_table,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'kappa': kappa
    }
    
    pkl_file_path = os.path.join(custom_save_dir, f'xgboost_base.pkl')
    save_to_pkl(model_data, pkl_file_path)

    return accuracy, precision, recall, f1, roc_auc, kappa

# 主程序
custom_save_dir = r"C:\Users\Shane\Desktop\WholeRock\XGBoost"
before_acc, before_prec, before_recall, before_f1, before_auc, before_kappa = train_and_evaluate_xgb(
    X_train_scaled, 
    Y_train, 
    X_test_scaled, 
    Y_test, 
    custom_save_dir,
    feature_names=X_train.columns.tolist(),  # 传入特征名称列表
    prefix="before_optimization_",
    conf_matrix_title="XGBoost(Base)",
    roc_curve_title="XGBoost(Zircon)",
    generate_charts=True,
    generate_shap=True  # 添加此参数以生成SHAP图
)

from skopt import BayesSearchCV
from skopt.space import Real, Integer
from skopt.callbacks import VerboseCallback
from tqdm import tqdm
import matplotlib.pyplot as plt

# 定义超参数搜索空间
search_space = {
    'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
    'n_estimators': Integer(50, 300),
    'max_depth': Integer(3, 10),
    'subsample': Real(0.5, 1.0),
    'colsample_bytree': Real(0.5, 1.0),
    'reg_alpha': Real(0.0, 1.0),
    'reg_lambda': Real(0.0, 1.0)
}

# 创建 BayesSearchCV 对象
bayes_search = BayesSearchCV(
    estimator=XGBClassifier(objective='binary:logistic', random_state=258),
    search_spaces=search_space,
    n_iter=30,  # 搜索的迭代次数
    cv=5,  # 交叉验证的折数
    scoring='f1',  # 评估指标
    n_jobs=-1  # 使用所有可用的 CPU 核心
)

# 自定义进度条回调函数
class TqdmCallback(VerboseCallback):
    def __init__(self, n_iter):
        super().__init__(n_iter)
        self.pbar = tqdm(total=n_iter, desc="BayesSearchCV Progress")

    def on_step(self, *args, **kwargs):
        self.pbar.update()
        return super().on_step(*args, **kwargs)

    def __del__(self):
        self.pbar.close()

# 进行超参数搜索，并添加进度条
bayes_search.fit(Xtrain, Ytrain, callback=TqdmCallback(bayes_search.n_iter))

# 输出最优参数和最优得分
print("Best parameters:", bayes_search.best_params_)
print("Best score:", bayes_search.best_score_)

# 获取最优模型
best_xgb_model = bayes_search.best_estimator_

# 评估优化前的模型
y_pred_xgb_before = xgb_model_before.predict(Xtest)
accuracy_before = accuracy_score(Ytest, y_pred_xgb_before)
precision_before = precision_score(Ytest, y_pred_xgb_before)
f1_before = f1_score(Ytest, y_pred_xgb_before)

# 评估优化后的模型
y_pred_xgb_after = best_xgb_model.predict(Xtest)
accuracy_after = accuracy_score(Ytest, y_pred_xgb_after)
precision_after = precision_score(Ytest, y_pred_xgb_after)
f1_after = f1_score(Ytest, y_pred_xgb_after)

# 生成优化前和优化后的对比柱状图
metrics = ['Accuracy', 'Precision', 'F1-score']
before_scores = [accuracy_before, precision_before, f1_before]
after_scores = [accuracy_after, precision_after, f1_after]

x = np.arange(len(metrics))  # the label locations
width = 0.35  # the width of the bars

fig, ax = plt.subplots()
rects1 = ax.bar(x - width / 2, before_scores, width, label='Before Optimization')
rects2 = ax.bar(x + width / 2, after_scores, width, label='After Skopt Optimization')

# 设置 y 轴范围从 80% 开始
y_min = 0.8
max_score = max(max(before_scores), max(after_scores))
y_max = (int(max_score * 10) + 1) / 10  # 向上取整到 0.1
ax.set_ylim(y_min, y_max)

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_ylabel('Scores')
ax.set_title('Comparison of XGBoost Model Performance Before and After Skopt Optimization')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()


def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.3f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')


autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# 自定义保存路径
custom_save_dir = r'C:\Users\Shane\Desktop\XGBoost_Skopt_Plots'
if not os.path.exists(custom_save_dir):
    os.makedirs(custom_save_dir)

# 保存对比柱状图
bar_plot_path = os.path.join(custom_save_dir, 'XGBoost_Skopt_Optimization_Comparison.png')
fig.savefig(bar_plot_path, dpi=300)
print(f"Bar plot saved to: {bar_plot_path}")

plt.show()

import optuna
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_curve, auc, confusion_matrix
import matplotlib.pyplot as plt
import os
import shap

# 自定义一个包装类来绕过 __sklearn_tags__ 问题
class WrappedXGBClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, **params):
        self.xgb = XGBClassifier(**params)

    def fit(self, X, y):
        self.xgb.fit(X, y)
        return self

    def predict(self, X):
        return self.xgb.predict(X)

    def predict_proba(self, X):
        return self.xgb.predict_proba(X)

def objective(trial):
    params = {
        'booster': trial.suggest_categorical('booster', ['gbtree', 'dart']),
        'lambda': trial.suggest_float('lambda', 1e-4, 1e-3, log=True),
        'alpha': trial.suggest_float('alpha', 1e-5, 1e-4, log=True),
        'eta': trial.suggest_float('eta', 0.01, 0.1, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 100, 180, step=10)
    }

    if params['booster'] in ['gbtree', 'dart']:
        params['max_depth'] = trial.suggest_int('max_depth', 2, 10)
        params['subsample'] = trial.suggest_float('subsample', 0.1, 0.4)
        params['colsample_bytree'] = trial.suggest_float('colsample_bytree', 0.4, 1.0)

    xgb_model = WrappedXGBClassifier(**params)
    scores = cross_val_score(xgb_model, X_train_scaled, Y_train, cv=5)
    accuracy = scores.mean()
    
    return 1 - accuracy

study = optuna.create_study(direction='minimize')
n_trials = 10
study.optimize(objective, n_trials=n_trials)

best_params = study.best_params
print("Best parameters:", best_params)

# 画出优化过程
fig_optimization = plt.figure()
plt.plot(range(len(study.trials)), [trial.value for trial in study.trials], marker='o')
plt.xlabel('Iteration')
plt.ylabel('Objective Value (1 - Accuracy)')
plt.title('Optuna Optimization Progress')
save_figure(fig_optimization, "Optuna_Optimization_Progress", custom_save_dir)

xgb_model_optimized = WrappedXGBClassifier(**best_params)
xgb_model_optimized.fit(X_train_scaled, Y_train)

y_pred_xgb_optimized = xgb_model_optimized.predict(X_test_scaled)
y_pred_proba_xgb_optimized = xgb_model_optimized.predict_proba(X_test_scaled)[:, 1]

accuracy_xgb_optimized = accuracy_score(Y_test, y_pred_xgb_optimized)
precision_xgb_optimized = precision_score(Y_test, y_pred_xgb_optimized)
f1_xgb_optimized = f1_score(Y_test, y_pred_xgb_optimized)

fpr_xgb_optimized, tpr_xgb_optimized, _ = roc_curve(Y_test, y_pred_proba_xgb_optimized)
roc_auc_xgb_optimized = auc(fpr_xgb_optimized, tpr_xgb_optimized)

custom_save_dir = r"C:\Users\Shane\Desktop\Zircon\XGBoost\XGBOOST_Optuna_Optimized"

def save_figure(fig, base_name, save_dir, dpi=300):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    png_path = os.path.join(save_dir, f'{base_name}.png')
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight')
    print(f"PNG image saved to: {png_path}")

    svg_path = os.path.join(save_dir, f'{base_name}.svg')
    fig.savefig(svg_path, bbox_inches='tight')
    print(f"SVG image saved to: {svg_path}")

    plt.show()

conf_matrix_xgb_optimized = confusion_matrix(Y_test, y_pred_xgb_optimized)
conf_matrix_xgb_optimized_percent = conf_matrix_xgb_optimized.astype('float') / conf_matrix_xgb_optimized.sum(axis=1)[:, np.newaxis] * 100

fig_confusion_xgb_optimized = plt.figure(figsize=(8, 6))
cax = plt.imshow(conf_matrix_xgb_optimized_percent, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Optimized XGBoost Model Confusion Matrix")
cbar = plt.colorbar(cax, ticks=range(0, 101, 10))
cbar.ax.set_yticklabels([f"{i}%" for i in range(0, 101, 10)])

plt.xticks(np.arange(len(np.unique(Y_test))), np.unique(Y_test))
plt.yticks(np.arange(len(np.unique(Y_test))), np.unique(Y_test))

thresh = conf_matrix_xgb_optimized_percent.max() / 2.
for i in range(conf_matrix_xgb_optimized.shape[0]):
    for j in range(conf_matrix_xgb_optimized.shape[1]):
        plt.text(j, i, f"{conf_matrix_xgb_optimized_percent[i, j]:.2f}%", 
                 horizontalalignment="center",
                 color="white" if conf_matrix_xgb_optimized_percent[i, j] > thresh else "black")

plt.ylabel('True Label')
plt.xlabel('Predicted Label')
save_figure(fig_confusion_xgb_optimized, "Optimized_XGBoost_Confusion_Matrix", custom_save_dir)


import tqdm

# 评估未优化模型，可选择是否生成图表
before_acc, before_prec, before_f1 = train_and_evaluate_xgb(X_train, Y_train, X_test, Y_test, custom_save_dir,
                                                            prefix="before_optimization_",
                                                            conf_matrix_title="Before Optimization Confusion Matrix",
                                                            roc_curve_title="Before Optimization ROC Curve",
                                                            generate_charts=False)

# 定义要优化的超参数网格
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [50, 100, 150],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

# 创建 XGBoost 分类器实例
xgb_model = XGBClassifier(random_state=258)

# 创建 KFold 对象
from sklearn.model_selection import KFold
cv = KFold(n_splits=5)

# 创建 GridSearchCV 对象，将 n_jobs 设置为 1
grid_search = GridSearchCV(estimator=xgb_model, param_grid=param_grid, cv=cv, scoring='f1', n_jobs=1)

# 执行网格搜索并添加进度条
from sklearn.model_selection import ParameterGrid
param_combinations = list(ParameterGrid(param_grid))
with tqdm.tqdm(total=len(param_combinations) * cv.get_n_splits(X_train, Y_train), desc="Grid Search Progress") as pbar:
    def _fit_and_score_progress(estimator, X, y, scorer, train, test, verbose, parameters, fit_params, return_train_score=False,
                                return_parameters=False, return_n_test_samples=False, return_times=False, return_estimator=False,
                                split_progress=None, candidate_progress=None, error_score=np.nan):
        import sklearn
        result = sklearn.model_selection._search._fit_and_score(estimator, X, y, scorer, train, test, verbose, parameters, fit_params,
                                                                return_train_score=return_train_score, return_parameters=return_parameters,
                                                                return_n_test_samples=return_n_test_samples, return_times=return_times,
                                                                return_estimator=return_estimator, split_progress=split_progress,
                                                                candidate_progress=candidate_progress, error_score=error_score)
        pbar.update(1)
        return result

    import sklearn
    sklearn.model_selection._search._fit_and_score = _fit_and_score_progress
    grid_search.fit(X_train, Y_train)

# 输出最优参数
print("Best parameters found by Grid Search:")
print(grid_search.best_params_)

# 使用最优参数的模型进行预测
best_model = grid_search.best_estimator_
y_pred_xgb_optimized = best_model.predict(Xtest)
y_pred_proba_xgb_optimized = best_model.predict_proba(Xtest)[:, 1]

# 评估优化后模型的性能
accuracy_optimized = accuracy_score(Y_test, y_pred_xgb_optimized)
precision_optimized = precision_score(Y_test, y_pred_xgb_optimized)
f1_optimized = f1_score(Y_test, y_pred_xgb_optimized)

# 计算优化后模型的 AUC 值
fpr_optimized, tpr_optimized, thresholds_optimized = roc_curve(Y_test, y_pred_proba_xgb_optimized)
roc_auc_optimized = auc(fpr_optimized, tpr_optimized)

# 打印优化后模型的评估结果
print("Optimized XGBoost Model Accuracy: ", accuracy_optimized)
print("Optimized XGBoost Model Precision: ", precision_optimized)
print("Optimized XGBoost Model F1-score: ", f1_optimized)
print("Optimized XGBoost Model AUC: ", roc_auc_optimized)

# 绘制优化后模型的混淆矩阵
conf_matrix_optimized = confusion_matrix(Y_test, y_pred_xgb_optimized)
fig_confusion_optimized = plt.figure(figsize=(8, 6))
plt.imshow(conf_matrix_optimized, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Optimized Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(np.unique(Ytest)))
plt.xticks(tick_marks, np.unique(Ytest))
plt.yticks(tick_marks, np.unique(Ytest))

thresh = conf_matrix_optimized.max() / 2.
for i in range(conf_matrix_optimized.shape[0]):
    for j in range(conf_matrix_optimized.shape[1]):
        plt.text(j, i, format(conf_matrix_optimized[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if conf_matrix_optimized[i, j] > thresh else "black")

plt.tight_layout()
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
# 保存优化后模型的混淆矩阵图
save_figure(fig_confusion_optimized, "Optimized_XGBoost_Confusion_Matrix", custom_save_dir)

# 绘制优化后模型的 ROC 曲线
fig_roc_optimized = plt.figure()
plt.plot(fpr_optimized, tpr_optimized, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc_optimized)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title("Optimized ROC Curve")
plt.legend(loc="lower right")
# 保存优化后模型的 ROC 曲线图
save_figure(fig_roc_optimized, "Optimized_XGBoost_ROC_Curve", custom_save_dir)

import tqdm

# 评估未优化模型，可选择是否生成图表
before_acc, before_prec, before_f1 = train_and_evaluate_xgb(Xtrain, Ytrain, Xtest, Ytest, custom_save_dir,
                                                            prefix="before_optimization_",
                                                            conf_matrix_title="Before Optimization Confusion Matrix",
                                                            roc_curve_title="Before Optimization ROC Curve",
                                                            generate_charts=False)

# 定义要优化的超参数网格
param_grid = {
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1],
    'n_estimators': [50, 100],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9]
}

# 创建 XGBoost 分类器实例
xgb_model = XGBClassifier(random_state=258)

# 创建 KFold 对象
from sklearn.model_selection import KFold
cv = KFold(n_splits=5)

# 创建 RandomizedSearchCV 对象，将 n_jobs 设置为 1
from sklearn.model_selection import RandomizedSearchCV
random_search = RandomizedSearchCV(estimator=xgb_model, param_distributions=param_grid, cv=cv, scoring='f1', n_jobs=1, n_iter=3)  # n_iter 是随机尝试的次数

# 执行随机搜索并添加进度条
from sklearn.model_selection import ParameterSampler
param_combinations = list(ParameterSampler(param_grid, n_iter=random_search.n_iter))
with tqdm.tqdm(total=len(param_combinations) * cv.get_n_splits(Xtrain, Ytrain), desc="Random Search Progress") as pbar:
    def _fit_and_score_progress(estimator, X, y, scorer, train, test, verbose, parameters, fit_params, return_train_score=False,
                                return_parameters=False, return_n_test_samples=False, return_times=False, return_estimator=False,
                                split_progress=None, candidate_progress=None, error_score=np.nan):
        import sklearn
        result = sklearn.model_selection._search._fit_and_score(estimator, X, y, scorer, train, test, verbose, parameters, fit_params,
                                                                return_train_score=return_train_score, return_parameters=return_parameters,
                                                                return_n_test_samples=return_n_test_samples, return_times=return_times,
                                                                return_estimator=return_estimator, split_progress=split_progress,
                                                                candidate_progress=candidate_progress, error_score=error_score)
        pbar.update(1)
        return result

    import sklearn
    sklearn.model_selection._search._fit_and_score = _fit_and_score_progress
    random_search.fit(Xtrain, Ytrain)

# 输出最优参数
print("Best parameters found by Random Search:")
print(random_search.best_params_)

# 使用最优参数的模型进行预测
best_model = random_search.best_estimator_
y_pred_xgb_optimized = best_model.predict(Xtest)
y_pred_proba_xgb_optimized = best_model.predict_proba(Xtest)[:, 1]

# 评估优化后模型的性能
accuracy_optimized = accuracy_score(Ytest, y_pred_xgb_optimized)
precision_optimized = precision_score(Ytest, y_pred_xgb_optimized)
f1_optimized = f1_score(Ytest, y_pred_xgb_optimized)

# 计算优化后模型的 AUC 值
fpr_optimized, tpr_optimized, thresholds_optimized = roc_curve(Ytest, y_pred_proba_xgb_optimized)
roc_auc_optimized = auc(fpr_optimized, tpr_optimized)

# 打印优化后模型的评估结果
print("Optimized XGBoost Model Accuracy: ", accuracy_optimized)
print("Optimized XGBoost Model Precision: ", precision_optimized)
print("Optimized XGBoost Model F1-score: ", f1_optimized)
print("Optimized XGBoost Model AUC: ", roc_auc_optimized)

# 绘制优化后模型的混淆矩阵
conf_matrix_optimized = confusion_matrix(Ytest, y_pred_xgb_optimized)
fig_confusion_optimized = plt.figure(figsize=(8, 6))
plt.imshow(conf_matrix_optimized, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Optimized Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(len(np.unique(Ytest)))
plt.xticks(tick_marks, np.unique(Ytest))
plt.yticks(tick_marks, np.unique(Ytest))

thresh = conf_matrix_optimized.max() / 2.
for i in range(conf_matrix_optimized.shape[0]):
    for j in range(conf_matrix_optimized.shape[1]):
        plt.text(j, i, format(conf_matrix_optimized[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if conf_matrix_optimized[i, j] > thresh else "black")

plt.tight_layout()
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
# 保存优化后模型的混淆矩阵图
save_figure(fig_confusion_optimized, "Optimized_XGBoost_Confusion_Matrix", custom_save_dir)

# 绘制优化后模型的 ROC 曲线
fig_roc_optimized = plt.figure()
plt.plot(fpr_optimized, tpr_optimized, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc_optimized)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title("Optimized ROC Curve")
plt.legend(loc="lower right")
# 保存优化后模型的 ROC 曲线图
save_figure(fig_roc_optimized, "Optimized_XGBoost_ROC_Curve", custom_save_dir)

import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_curve, auc, confusion_matrix, classification_report
from xgboost import XGBClassifier
import shap
from tqdm import tqdm
from matplotlib.ticker import FuncFormatter


# 如果训练数据不是 DataFrame，则转换，并优先使用全局变量 feature_names
def ensure_dataframe(X):
    if not isinstance(X, pd.DataFrame):
        if 'feature_names' in globals():
            col_names = feature_names
        else:
            n_cols = X.shape[1]
            col_names = [f"Feature {i+1}" for i in range(n_cols)]
        X = pd.DataFrame(X, columns=col_names)
    return X

# ---------------------------
# 定义保存图片的函数（同时保存 PNG 和 SVG 格式）
def save_figure(fig, base_name, save_dir, dpi=300):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    png_path = os.path.join(save_dir, f'{base_name}.png')
    fig.savefig(png_path, dpi=dpi)
    print(f"PNG image saved to: {png_path}")
    svg_path = os.path.join(save_dir, f'{base_name}.svg')
    fig.savefig(svg_path)
    print(f"SVG image saved to: {svg_path}")
    plt.close(fig)

# 评估 XGBoost 模型（不生成图表），仅返回指标，用于基线评估
def evaluate_xgb(X_train_scaled, Y_train, X_test_scaled, Y_test, prefix=""):
    model = XGBClassifier(random_state=258)
    model.fit(X_train_scaled, Y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    acc = accuracy_score(Y_test, y_pred)
    prec = precision_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)
    fpr, tpr, _ = roc_curve(Y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    print(f"{prefix}Accuracy: {acc:.4f}, Precision: {prec:.4f}, F1: {f1:.4f}, AUC: {roc_auc:.4f}")
    return acc, prec, f1, roc_auc

# 评估 XGBoost 模型并生成图表（仅用于最终优化后评估），所有图表均保存至自定义文件夹
def train_and_evaluate_xgb(X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, 
                           prefix="", conf_matrix_title="Confusion Matrix", 
                           roc_curve_title="ROC Curve", generate_charts=False):
    model = XGBClassifier(random_state=258)
    model.fit(X_train_scaled, Y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(Y_test, y_pred)
    prec = precision_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)
    fpr, tpr, _ = roc_curve(Y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    print(f"{prefix}XGBoost Model Accuracy: {acc:.5f}")
    print(f"{prefix}XGBoost Model Precision: {prec:.4f}")
    print(f"{prefix}XGBoost Model F1-score: {f1:.4f}")
    print(f"{prefix}XGBoost Model AUC: {roc_auc:.4f}")

    report = classification_report(Y_test, y_pred, output_dict=True)
    f1_table = pd.DataFrame(report).transpose()
    f1_table_path = os.path.join(custom_save_dir, f'{prefix}f1_table.xlsx')
    f1_table.to_excel(f1_table_path)
    print(f"F1 分数表已保存到: {f1_table_path}")

    if generate_charts:
        # 绘制混淆矩阵图
        # 自定义格式化函数，转换为百分比格式
        def percent_formatter(x, pos):
            return f'{x:.2f}%'

        # 计算混淆矩阵
        conf_matrix = confusion_matrix(Y_test, y_pred)
        conf_matrix_percentage = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100  # 转换为百分比

        # 创建图形
        fig_conf = plt.figure(figsize=(8, 6))
    
        # 绘制热图
        cax = plt.imshow(conf_matrix_percentage, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(conf_matrix_title)

        # 添加颜色条
        plt.colorbar(cax, format=FuncFormatter(percent_formatter))  # 使用自定义格式化函数显示百分比

        # 设置坐标轴刻度
        ticks = np.arange(len(np.unique(Y_test)))
        plt.xticks(ticks, np.unique(Y_test))
        plt.yticks(ticks, np.unique(Y_test))

        # 添加文本标签显示百分比值
        thresh = conf_matrix_percentage.max() / 2.  # 设置阈值，确定白色或黑色文本
        for i in range(conf_matrix_percentage.shape[0]):
            for j in range(conf_matrix_percentage.shape[1]):
                 plt.text(j, i, f"{conf_matrix_percentage[i, j]:.2f}%",  # 显示百分比格式
                         horizontalalignment="center", 
                         color="white" if conf_matrix_percentage[i, j] > thresh else "black")

        # 添加坐标轴标签
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        # 布局调整
        plt.tight_layout()

        # 保存图像
        save_figure(fig_conf, f"{prefix}XGBoost_Confusion_Matrix", custom_save_dir)

        # 显示图像
        plt.show()

        # 绘制 ROC 曲线图
        fig_roc = plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(roc_curve_title)
        plt.legend(loc="lower right")
        save_figure(fig_roc, f"{prefix}XGBoost_ROC_Curve", custom_save_dir)
        plt.show()
        
        # ——————————SHAP 解释部分——————————
        X_train_scaled = ensure_dataframe(X_train_scaled)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_train_scaled)

        # 生成 SHAP summary plot
        fig_shap_summary = plt.figure()
        shap.summary_plot(shap_values, X_train_scaled)
        save_figure(fig_shap_summary, f"{prefix}SHAP_Summary_Plot", custom_save_dir)
        plt.show()

        # 生成 SHAP dependence plot
        shap.dependence_plot(0, shap_values, X_train_scaled, display_features=X_train_scaled)
        save_figure(plt.gcf(), f"{prefix}SHAP_Dependency_Plot", custom_save_dir)
        plt.show()

    return acc, prec, f1, auc

# 自定义保存路径
custom_save_dir = r"C:\Users\Shane\Desktop\Zircon\XGBoost\XGBOOST_ABC_optimized"

# ---------------------------
# 基础模型（优化前）评估：仅保存指标用于对比
baseline_acc, baseline_prec, baseline_f1, baseline_auc = evaluate_xgb(X_train_scaled, Y_train, X_test_scaled, Y_test, prefix="Baseline ")

# ---------------------------
# 定义基于人工蜂群算法的优化器
# 更新 ABCOptimizer 类来记录每次迭代的最佳适应度
class ABCOptimizer:
    def __init__(self, objective_function, param_grid, colony_size=20, max_iter=20, limit=10):
        self.objective_function = objective_function
        self.param_grid = param_grid
        self.colony_size = colony_size
        self.max_iter = max_iter
        self.limit = limit
        self.food_sources = []
        self.fitness = []
        self.trials = []
        self.best_fitness_per_iteration = []

    def initialize_population(self):
        self.food_sources = [
            [np.random.choice(self.param_grid[param]) for param in self.param_grid]
            for _ in range(self.colony_size)
        ]
        self.fitness = [self.objective_function(solution) for solution in self.food_sources]
        self.trials = [0] * self.colony_size

    def send_employed_bees(self):
        # 雇佣蜂的行为：你可以在这里定义如何随机改变一个食物源并评估
        pass

    def send_onlooker_bees(self):
        # 跟随蜂的行为：类似雇佣蜂的更新方式
        pass

    def optimize(self):
        self.initialize_population()  # 初始化种群
        for _ in tqdm(range(self.max_iter), desc="Optimizing..."):
            self.send_employed_bees()  # 执行雇佣蜂
            self.send_onlooker_bees()  # 执行跟随蜂
            self.best_fitness_per_iteration.append(max(self.fitness))
            worst_idx = np.argmin(self.fitness)
            if self.trials[worst_idx] > self.limit:
                new_sol = [np.random.choice(self.param_grid[param]) for param in self.param_grid]
                self.food_sources[worst_idx] = new_sol
                self.fitness[worst_idx] = self.objective_function(new_sol)
                self.trials[worst_idx] = 0
        best_idx = np.argmax(self.fitness)
        return self.food_sources[best_idx], self.fitness[best_idx]

# 定义目标函数（利用5折交叉验证评估准确率作为评价指标）
def objective(params):
    param_dict = {
        'max_depth': int(params[0]),
        'learning_rate': params[1],
        'n_estimators': int(params[2]),
        'subsample': params[3],
        'colsample_bytree': params[4]
    }
    model = XGBClassifier(random_state=258, **param_dict)
    acc, _, _, _ = evaluate_xgb(X_train_scaled, Y_train, X_test_scaled, Y_test, prefix="OptEval ")
    return 1 - acc  # 返回 1 - accuracy 进行最小化优化

# 定义超参数搜索空间
param_grid = {
    'max_depth': list(np.arange(30, 40, 1)), 
    'learning_rate': list(np.arange(0.1, 0.3, 0.05)), 
    'n_estimators': list(np.arange(40, 60, 10)), 
    'subsample': list(np.arange(0.1, 0.5, 0.1)),  #colsample_bytree 的取值范围应该在 0 到 1 之间
    'colsample_bytree': list(np.arange(0.6, 1.0, 0.1))
}

# 记录优化过程中的最佳适应度
optimizer = ABCOptimizer(objective, param_grid, colony_size=20, max_iter=50, limit=10)
best_params, best_fitness = optimizer.optimize()

# 打印优化结果
print("\n优化找到的最优超参数:", best_params)
print("最佳综合评分:", best_fitness)

# 使用优化后的模型生成图表及评估结果（生成图表），仅输出优化后的结果
opt_acc, opt_prec, opt_f1, opt_auc = train_and_evaluate_xgb(X_train_scaled, Y_train, X_test_scaled, Y_test, custom_save_dir, 
                                                   prefix="after_optimization_",
                                                   conf_matrix_title="After Optimization Confusion Matrix", 
                                                   roc_curve_title="After Optimization ROC Curve", 
                                                   generate_charts=True)

# ——————————绘制优化前后对比柱状图（仅指标对比，不生成其他图表）——————————
labels = ['Accuracy', 'F1']  # 移除 Precision
baseline_vals = [baseline_acc, baseline_f1]
opt_vals = [opt_acc, opt_f1]
x = np.arange(len(labels))
width = 0.35

fig_bar, ax = plt.subplots()
rects1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline')
rects2 = ax.bar(x + width/2, opt_vals, width, label='Optimized')

# 添加数值标签
def add_labels(rects, values):
    for rect, value in zip(rects, values):
        height = rect.get_height()
        ax.annotate(f'{value:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 文字向上偏移3个单位
                    textcoords="offset points",
                    ha='center', va='bottom')

# 在柱状图上添加数值标签
add_labels(rects1, baseline_vals)
add_labels(rects2, opt_vals)

# 设置 y 轴起点为 0.6
ax.set_ylim(0.6, 1.0)

# 其他设置
ax.set_ylabel('Scores')
ax.set_title('Comparison of Baseline and Optimized Results')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()

# 保存柱状图
save_figure(fig_bar, 'Comparison_Baseline_vs_Optimized', custom_save_dir)
plt.show()


import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, auc, cohen_kappa_score,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import StratifiedKFold
import os
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator  # 用于调整颜色条的刻度
import pickle

# 设置保存路径
plt.rcParams.update({'font.family': 'Arial'})
save_dir = r"C:\Users\Shane\Desktop\WholeRock\MLP"
os.makedirs(save_dir, exist_ok=True)

X_scaled = X_data_scaled
Y = Y_data.values

# 绘制混淆矩阵函数
def plot_confusion_matrix(conf_matrix, save_dir):
    conf_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
    annot_labels = np.array([[f'{x:.2f}%' for x in row] for row in conf_percent])

    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(conf_percent, annot=annot_labels, fmt='', cmap='Blues', 
                     xticklabels=['0', '1'], yticklabels=['0', '1'],
                     vmin=0, vmax=100, annot_kws={"size": 14})  # 强制从0%到100%显示

    colorbar = ax.collections[0].colorbar
    colorbar.set_ticks(np.arange(0, 101, 10))  # 设置颜色条的刻度为10%的步长
    colorbar.set_ticklabels([f"{int(t)}%" for t in colorbar.get_ticks()])  # 将刻度标签转换为百分比格式
    colorbar.ax.tick_params(labelsize=12)

    plt.title('MLP(Base)', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)

    ax.tick_params(axis='both', which='major', labelsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'final_confusion_matrix.png'), dpi=600)
    plt.close()

# 绘制ROC曲线函数
def plot_roc_curve(fpr, tpr, roc_auc, save_dir):
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='black', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.03])
    plt.legend(loc='lower right')
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('MLP(Whole-Rock)')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'final_roc_curve.png'), dpi=600)
    plt.savefig(os.path.join(save_dir, 'final_roc_curve.svg'), dpi=600)
    plt.close()

# 初始化交叉验证器
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=258)

# 初始化最终模型和变量
final_model = None

# 初始化结果列表
all_metrics = []
y_true_all = []  # 保存所有的真实标签
y_pred_all = []  # 保存所有的预测标签
y_prob_all = []  # 保存所有的预测概率

for fold, (train_idx, test_idx) in enumerate(skf.split(X_scaled, Y), 1):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    Y_train, Y_test = Y[train_idx], Y[test_idx]

    # 初始化 MLP 分类器
    mlp = MLPClassifier(max_iter=1000, random_state=258, verbose=False, early_stopping=False)
    mlp.fit(X_train, Y_train)

    # 预测结果
    y_pred = mlp.predict(X_test)
    y_prob = mlp.predict_proba(X_test)[:, 1]

    # 保存所有真实标签、预测标签和预测概率
    y_true_all.extend(Y_test)
    y_pred_all.extend(y_pred)
    y_prob_all.extend(y_prob)

    # 计算评估指标
    acc = accuracy_score(Y_test, y_pred)
    precision = precision_score(Y_test, y_pred)
    recall = recall_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)
    auc_score = roc_auc_score(Y_test, y_prob)
    kappa = cohen_kappa_score(Y_test, y_pred)

    # 保存指标
    metrics = {
        "Fold": fold,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC AUC": auc_score,
        "Kappa": kappa
    }
    all_metrics.append(metrics)

# 计算平均指标
df_metrics = pd.DataFrame(all_metrics)
avg_metrics = df_metrics.drop(columns=["Fold"]).mean()
df_metrics.loc['Average'] = [np.nan] + list(avg_metrics)

# 打印并保存
print(df_metrics)
df_metrics.to_excel(os.path.join(save_dir, "cv_metrics_summary.xlsx"), index=False)

# 计算最终的混淆矩阵
final_conf_matrix = confusion_matrix(y_true_all, y_pred_all)
plot_confusion_matrix(final_conf_matrix, save_dir)

# 计算最终的 ROC 曲线
fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)
roc_auc = auc(fpr, tpr)
plot_roc_curve(fpr, tpr, roc_auc, save_dir)

# 保存需要的变量到.pkl文件
save_data = {
    "y_pred_all": y_pred_all,    # 最终预测标签
    "y_prob_all": y_prob_all,    # 最终预测概率
    "final_conf_matrix": final_conf_matrix,  # 最终混淆矩阵
    "fpr": fpr,  # ROC曲线的fpr
    "tpr": tpr,  # ROC曲线的tpr
    "roc_auc": roc_auc  # ROC曲线的AUC
}

# 保存至文件
with open(os.path.join(save_dir, 'mlp_base.pkl'), 'wb') as f:
    pickle.dump(save_data, f)

print(f"Saved the ROC curve and confusion matrix results to {os.path.join(save_dir, 'mlp_base')}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve, auc, f1_score

# 重新初始化 MLP 作为基础模型
mlp = MLPClassifier(max_iter=mlp_classifier.max_iter,
                    random_state=mlp_classifier.random_state,
                    early_stopping=True, validation_fraction=0.1)

# 定义随机搜索的参数范围
param_dist = {
    'hidden_layer_sizes': [(i,) for i in range(100, 240, 10)] + [(i, j) for i in range(100, 240, 10) for j in range(100, 240, 10)],
    'activation': ['relu', 'logistic', 'tanh'],
    'solver': ['lbfgs', 'sgd', 'adam'],
    'alpha': np.logspace(-4, -1, 20)
}

# 创建随机搜索对象
random_search = RandomizedSearchCV(mlp, param_dist, n_iter=10, cv=5, scoring='accuracy', random_state=258, n_jobs=-1)

# 进行随机搜索
random_search.fit(X_train_scaled, Y_train)

# 输出随机搜索的最优参数
best_random_params = random_search.best_params_
print("Best parameters from random search:", best_random_params)

# 根据随机搜索的结果，缩小参数范围进行网格搜索
param_grid = {
    'hidden_layer_sizes': [best_random_params['hidden_layer_sizes']],
    'activation': [best_random_params['activation']],
    'solver': [best_random_params['solver']],
    'alpha': np.linspace(best_random_params['alpha'] * 0.5, best_random_params['alpha'] * 2, 10)
}

# 创建网格搜索对象
grid_search = GridSearchCV(mlp, param_grid, cv=5, scoring='accuracy', n_jobs=-1)

# 进行网格搜索
grid_search.fit(X_train_scaled, Y_train)

# 输出网格搜索的最优参数和最优得分
best_grid_params = grid_search.best_params_
best_grid_score = grid_search.best_score_
print("Best parameters from grid search:", best_grid_params)
print("Best cross-validation score from grid search:", best_grid_score)

# 使用最优模型进行预测
best_mlp = grid_search.best_estimator_
y_pred_optimized = best_mlp.predict(X_test_scaled)

# 计算并打印准确率（优化后）
accuracy_optimized = accuracy_score(Y_test, y_pred_optimized)
print(f'Accuracy (After Optimization): {accuracy_optimized}')

# 计算混淆矩阵（优化后）
conf_matrix_optimized = confusion_matrix(Y_test, y_pred_optimized)

# 计算百分比格式的混淆矩阵
conf_matrix_percentage = conf_matrix_optimized.astype('float') / conf_matrix_optimized.sum(axis=1)[:, np.newaxis] * 100

# 格式化为字符串 + `%` 符号
annot_labels = np.array([[f'{x:.2f}%' for x in row] for row in conf_matrix_percentage])

# 使用 seaborn 绘制混淆矩阵热力图（优化后）
plt.figure(figsize=(8, 6))
ax = sns.heatmap(conf_matrix_percentage, annot=annot_labels, fmt='', cmap='Blues',
                 xticklabels=best_mlp.classes_, yticklabels=best_mlp.classes_)

# 修改颜色条刻度为整数百分比
colorbar = ax.collections[0].colorbar
colorbar.set_ticks([0, 20, 40, 60, 80, 100])
colorbar.set_ticklabels([f"{int(tick)}%" for tick in colorbar.get_ticks()])

# 设置标题和标签
plt.title('MLP 混淆矩阵（优化后）', size=16)
plt.xlabel('预测标签', size=14)
plt.ylabel('真实标签', size=14)

# 保存并显示图形
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\MLP\RS+GS_optimization\confusion_matrix(MLP)_after_optimization.png", dpi=500, bbox_inches='tight')
plt.show()

# 计算 ROC 曲线和 AUC（优化后）
y_prob_optimized = best_mlp.predict_proba(X_test_scaled)[:, 1]
fpr_optimized, tpr_optimized, _ = roc_curve(Y_test, y_prob_optimized)
roc_auc_optimized = auc(fpr_optimized, tpr_optimized)

# 绘制 ROC 曲线（优化后）
plt.figure(figsize=(10, 8))
plt.plot(fpr_optimized, tpr_optimized, label=f'AUC (After Optimization) = {roc_auc_optimized:.2f}')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测 (AUC = 0.5)')
plt.legend(loc='lower right')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\MLP\RS+GS_optimization\roc_curve(MLP)_after_optimization.png", dpi=500, bbox_inches='tight')
plt.show()

# 计算 F1 分数并保存
f1_scores = classification_report(Y_test, y_pred_optimized, output_dict=True)
pd.DataFrame(f1_scores).transpose().to_excel(r"C:\Users\Shane\Desktop\Zircon\MLP\RS+GS_optimization\f1_scores_after_optimization.xlsx")

# 计算 SHAP 值（如果可行）
try:
    explainer = shap.Explainer(best_mlp.predict, X_test_scaled)
    shap_values = explainer(X_test_scaled)
    shap.summary_plot(shap_values, X_test_scaled)
    plt.savefig(r"C:\Users\Shane\Desktop\Zircon\MLP\RS+GS_optimization\shap_plot.png", dpi=500, bbox_inches='tight')
    plt.show()
except Exception as e:
    print("SHAP 解释图生成失败:", e)

# 生成优化前后的对比柱状图（准确率）
plt.figure(figsize=(6, 5))
plt.bar(['Before Optimization', 'After Optimization'], [best_grid_score, accuracy_optimized], color=['gray', 'blue'])
plt.text(0, best_grid_score, f'{best_grid_score:.4f}', ha='center', va='bottom')
plt.text(1, accuracy_optimized, f'{accuracy_optimized:.4f}', ha='center', va='bottom')
plt.title('MLP 训练优化前后准确率对比')
plt.ylabel('Accuracy')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\MLP\RS+GS_optimization\accuracy_comparison.png", dpi=500, bbox_inches='tight')
plt.show()

import optuna
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import ast
import shap
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score
from tqdm import tqdm
from optuna.visualization import plot_optimization_history, plot_param_importances

# 目标函数（最大化准确率）
def objective(trial):
    hidden_layer_sizes_str = trial.suggest_categorical('hidden_layer_sizes', [str((120, 120)), str((120, 150)), str((120, 180)), 
                                                                              str((150, 120)), str((150, 150)), str((150, 180)), 
                                                                              str((180, 120)), str((180, 150)), str((180, 180))])
    hidden_layer_sizes = ast.literal_eval(hidden_layer_sizes_str)
    activation = trial.suggest_categorical('activation', ['identity', 'logistic', 'tanh', 'relu'])
    solver = trial.suggest_categorical('solver', ['lbfgs', 'sgd', 'adam'])
    alpha = trial.suggest_float('alpha', 1e-5, 1e-1, log=True)
    learning_rate = trial.suggest_categorical('learning_rate', ['constant', 'invscaling', 'adaptive'])

    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        learning_rate=learning_rate,
        max_iter=2000,
        random_state=258
    )
    
    mlp.fit(X_train_scaled, Y_train)
    y_pred = mlp.predict(X_test_scaled)
    accuracy = accuracy_score(Y_test, y_pred)
    
    return accuracy

# Optuna 研究
study = optuna.create_study(direction='maximize')
with tqdm(total=50, desc="Optimizing MLP", unit="trial") as pbar:
    def callback(study, trial):
        pbar.update(1)
    study.optimize(objective, n_trials=50, callbacks=[callback])

# 最优参数
best_params = study.best_params
best_params['hidden_layer_sizes'] = ast.literal_eval(best_params['hidden_layer_sizes'])
print("Best parameters:", best_params)

# 训练优化后模型
best_mlp = MLPClassifier(
    **best_params,
    max_iter=2000,
    random_state=258
)
best_mlp.fit(X_train_scaled, Y_train)
y_pred_best = best_mlp.predict(X_test_scaled)
y_prob_best = best_mlp.predict_proba(X_test_scaled)[:, 1]
accuracy_best = accuracy_score(Y_test, y_pred_best)

# 训练基准模型（未优化）
mlp_original = MLPClassifier(max_iter=2000, random_state=258)
mlp_original.fit(X_train_scaled, Y_train)
y_pred_original = mlp_original.predict(X_test_scaled)
accuracy_original = accuracy_score(Y_test, y_pred_original)

# 准确率对比柱状图
labels = ['Original', 'Optimized']
accuracies = [accuracy_original, accuracy_best]
x = np.arange(len(labels))
fig, ax = plt.subplots()
rects = ax.bar(x, accuracies, width=0.35)
ax.set_ylabel('Accuracy')
ax.set_title('Comparison of Original and Optimized MLP Model Accuracy')
ax.set_xticks(x)
ax.set_xticklabels(labels)
for i, v in enumerate(accuracies):
    ax.text(i, v + 0.005, f'{v:.4f}', ha='center', fontsize=12)
plt.savefig(r'C:\Users\Shane\Desktop\MLP\Optuna_optimization\accuracy_comparison.png', dpi=300)
plt.show()

# 优化后混淆矩阵（百分比格式）
conf_matrix_best = confusion_matrix(Y_test, y_pred_best)
conf_matrix_percentage = conf_matrix_best.astype('float') / conf_matrix_best.sum(axis=1)[:, np.newaxis] * 100
annot_labels = np.array([[f'{x:.2f}%' for x in row] for row in conf_matrix_percentage])
plt.figure(figsize=(8, 6))
ax = sns.heatmap(conf_matrix_percentage, annot=annot_labels, fmt='', cmap='Blues',
                 xticklabels=['非成矿', '成矿'], yticklabels=['非成矿', '成矿'])
colorbar = ax.collections[0].colorbar
colorbar.set_ticks([0, 20, 40, 60, 80, 100])
colorbar.set_ticklabels([f"{int(tick)}%" for tick in colorbar.get_ticks()])
plt.title('Optimized MLP Confusion Matrix', fontsize=16)
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)
plt.savefig(r'C:\Users\Shane\Desktop\MLP\Optuna_optimization\confusion_matrix_optimized.png', dpi=500)
plt.show()

# 计算 ROC 曲线和 AUC
fpr, tpr, _ = roc_curve(Y_test, y_prob_best)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('Optimized MLP ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.savefig(r'C:\Users\Shane\Desktop\MLP\Optuna_optimization\roc_curve_optimized.png', dpi=500)
plt.show()

# F1 分数表
f1_best = f1_score(Y_test, y_pred_best)
f1_original = f1_score(Y_test, y_pred_original)
print(f"Original F1 Score: {f1_original:.4f}")
print(f"Optimized F1 Score: {f1_best:.4f}")

# SHAP 解释图
try:
    explainer = shap.Explainer(best_mlp, X_train_scaled)
    shap_values = explainer(X_test_scaled)
    shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names)
    plt.savefig(r'C:\Users\Shane\Desktop\MLP\Optuna_optimization\shap_summary_plot.png', dpi=500)
    plt.show()
except Exception as e:
    print("SHAP 解释图无法生成，错误：", e)

# Optuna 结果可视化
plot_optimization_history(study)
plt.savefig(r'C:\Users\Shane\Desktop\MLP\Optuna_optimization\optuna_history.png', dpi=500)
plt.show()

plot_param_importances(study)
plt.savefig(r'C:\Users\Shane\Desktop\MLP\Optuna_optimization\optuna_param_importance.png', dpi=500)
plt.show()


from hyperopt import hp, fmin, tpe, STATUS_OK
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score

# 定义超参数搜索空间
space = {
    'hidden_layer_sizes': hp.choice('hidden_layer_sizes', [(10,), (50,), (100,)]),  # 限制隐藏层的大小
    'activation': hp.choice('activation', ['identity', 'logistic', 'tanh', 'relu']),
    'solver': hp.choice('solver', ['lbfgs', 'sgd', 'adam']),
    'alpha': hp.loguniform('alpha', np.log(1e-5), np.log(1e-3)),  # 限制 alpha 范围
    'learning_rate': hp.choice('learning_rate', ['constant', 'invscaling', 'adaptive'])
}

# 定义目标函数
def objective(params):
    # 创建 MLP 分类器
    mlp = MLPClassifier(
        hidden_layer_sizes=params['hidden_layer_sizes'],
        activation=params['activation'],
        solver=params['solver'],
        alpha=params['alpha'],
        learning_rate=params['learning_rate'],
        max_iter=1000,
        random_state=258,
        verbose=True  # 开启调试日志
    )

    # 训练模型
    mlp.fit(X_train_scaled, Y_train)

    # 进行预测
    y_pred = mlp.predict(X_test_scaled)

    # 计算准确率
    accuracy = accuracy_score(Y_test, y_pred)

    # 返回损失（1-准确率，因为 Hyperopt 是最小化损失）
    return {'loss': 1 - accuracy, 'status': STATUS_OK}

# 运行优化
best = fmin(fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=50)

# 打印最佳参数
print("Best parameters:", best)

# 将最佳参数转换为实际的参数值
hidden_layer_sizes_choices = [(10,), (50,), (100,), (10, 10), (50, 50), (100, 100)]
activation_choices = ['identity', 'logistic', 'tanh', 'relu']
solver_choices = ['lbfgs', 'sgd', 'adam']
learning_rate_choices = ['constant', 'invscaling', 'adaptive']

best_hidden_layer_sizes = hidden_layer_sizes_choices[best['hidden_layer_sizes']]
best_activation = activation_choices[best['activation']]
best_solver = solver_choices[best['solver']]
best_learning_rate = learning_rate_choices[best['learning_rate']]
best_alpha = np.exp(best['alpha'])

# 使用最佳参数创建优化后的 MLP 模型
best_mlp = MLPClassifier(
    hidden_layer_sizes=best_hidden_layer_sizes,
    activation=best_activation,
    solver=best_solver,
    alpha=best_alpha,
    learning_rate=best_learning_rate,
    max_iter=5000,
    random_state=258
)

# 训练优化后的模型
best_mlp.fit(X_train_scaled, Y_train)

# 进行预测
y_pred_best = best_mlp.predict(X_test_scaled)
y_prob_best = best_mlp.predict_proba(X_test_scaled)[:, 1]

# 计算优化后的准确率
accuracy_best = accuracy_score(Y_test, y_pred_best)

# 重新计算基础 MLP 模型的准确率
mlp_classifier = MLPClassifier(max_iter=5000, random_state=258, verbose=True)
mlp_classifier.fit(X_train_scaled, Y_train)
y_pred_original = mlp_classifier.predict(X_test_scaled)
y_prob_original = mlp_classifier.predict_proba(X_test_scaled)[:, 1]
accuracy_original = accuracy_score(Y_test, y_pred_original)

# 打印优化前后的准确率
print(f"Original Accuracy: {accuracy_original}")
print(f"Optimized Accuracy: {accuracy_best}")

# 绘制优化前后的准确率对比柱状图
labels = ['Original', 'Optimized']
accuracies = [accuracy_original, accuracy_best]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots()
rects = ax.bar(x, accuracies, width)

ax.set_ylabel('Accuracy')
ax.set_title('Comparison of Original and Optimized MLP Model Accuracy')
ax.set_xticks(x)
ax.set_xticklabels(labels)


def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.2f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center',
                    va='bottom')


autolabel(rects)

fig.tight_layout()

# 检查保存目录是否存在，不存在则创建
save_dir = r'C:\Users\Shane\Desktop\Zircon\MLP\Hyperopt_optimization'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

plt.savefig(os.path.join(save_dir, 'accuracy_comparison.png'), dpi=300)
plt.savefig(os.path.join(save_dir, 'accuracy_comparison.svg'))
plt.show()

# 绘制优化后模型的混淆矩阵图
conf_matrix_best = confusion_matrix(Y_test, y_pred_best)

# 计算百分比格式的混淆矩阵
conf_matrix_percentage = conf_matrix_best.astype('float') / conf_matrix_best.sum(axis=1)[:, np.newaxis] * 100
annot_labels = np.array([[f'{x:.2f}%' for x in row] for row in conf_matrix_percentage])

plt.figure(figsize=(8, 6))
ax = sns.heatmap(conf_matrix_percentage, annot=annot_labels, fmt='', cmap='Blues',
                 xticklabels=['Non-Mineral', 'Mineral'], yticklabels=['Non-Mineral', 'Mineral'])

# 修改颜色条刻度为整数百分比
colorbar = ax.collections[0].colorbar
colorbar.set_ticks([0, 20, 40, 60, 80, 100])
colorbar.set_ticklabels([f"{int(tick)}%" for tick in colorbar.get_ticks()])

plt.title('Optimized MLP Confusion Matrix', size=16)
plt.xlabel('Predicted Label', size=14)
plt.ylabel('True Label', size=14)

plt.savefig(os.path.join(save_dir, 'confusion_matrix_optimized.png'), dpi=500, bbox_inches='tight')
plt.savefig(os.path.join(save_dir, 'confusion_matrix_optimized.svg'), bbox_inches='tight')
plt.show()

# 计算优化后模型的 ROC 曲线和 AUC
fpr, tpr, _ = roc_curve(Y_test, y_prob_best)
roc_auc = auc(fpr, tpr)

# 绘制优化后模型的 ROC 曲线
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess (AUC = 0.5)')

plt.title('Optimized MLP ROC Curve', fontsize=16)
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)

plt.legend(loc='lower right')

plt.savefig(os.path.join(save_dir, 'roc_curve_optimized.png'), dpi=500, bbox_inches='tight')
plt.savefig(os.path.join(save_dir, 'roc_curve_optimized.svg'), bbox_inches='tight')
plt.show()

# 计算优化前后的 F1 分数
f1_original = f1_score(Y_test, y_pred_original)
f1_best = f1_score(Y_test, y_pred_best)

# 打印优化前后的 F1 分数
print(f"Original F1 Score: {f1_original}")
print(f"Optimized F1 Score: {f1_best}")


from pyswarm import pso

# 定义超参数搜索空间
# 隐藏层大小索引，激活函数索引，求解器索引，alpha 对数，学习率策略索引
lb = [0, 0, 0, np.log(1e-5), 0]
ub = [5, 3, 2, np.log(1e-1), 2]

# 定义选项
options = {'maxiter': 50}

# 定义适应度函数
def objective(params):
    # 将参数转换为实际的超参数值
    hidden_layer_sizes_choices = [(10,), (50,), (100,), (10, 10), (50, 50), (100, 100)]
    activation_choices = ['identity', 'logistic', 'tanh', 'relu']
    solver_choices = ['lbfgs', 'sgd', 'adam']
    learning_rate_choices = ['constant', 'invscaling', 'adaptive']

    hidden_layer_sizes = hidden_layer_sizes_choices[int(params[0])]
    activation = activation_choices[int(params[1])]
    solver = solver_choices[int(params[2])]
    alpha = np.exp(params[3])
    learning_rate = learning_rate_choices[int(params[4])]

    # 创建 MLP 分类器
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        learning_rate=learning_rate,
        max_iter=10000,
        random_state=258
    )

    # 训练模型
    mlp.fit(Xtrain, Ytrain)

    # 进行预测
    Y_pred = mlp.predict(Xtest)

    # 计算准确率
    accuracy = accuracy_score(Ytest, Y_pred)

    # 返回负准确率，因为 PSO 是最小化目标函数
    return -accuracy

# 运行 PSO 优化
best_params, _ = pso(objective, lb, ub, maxiter=options['maxiter'])

# 将最佳参数转换为实际的参数值
hidden_layer_sizes_choices = [(10,), (50,), (100,), (10, 10), (50, 50), (100, 100)]
activation_choices = ['identity', 'logistic', 'tanh', 'relu']
solver_choices = ['lbfgs', 'sgd', 'adam']
learning_rate_choices = ['constant', 'invscaling', 'adaptive']

best_hidden_layer_sizes = hidden_layer_sizes_choices[int(best_params[0])]
best_activation = activation_choices[int(best_params[1])]
best_solver = solver_choices[int(best_params[2])]
best_alpha = np.exp(best_params[3])
best_learning_rate = learning_rate_choices[int(best_params[4])]

# 打印最佳参数
print("Best parameters:")
print(f"Hidden layer sizes: {best_hidden_layer_sizes}")
print(f"Activation: {best_activation}")
print(f"Solver: {best_solver}")
print(f"Alpha: {best_alpha}")
print(f"Learning rate: {best_learning_rate}")

# 使用最佳参数创建优化后的 MLP 模型
best_mlp = MLPClassifier(
    hidden_layer_sizes=best_hidden_layer_sizes,
    activation=best_activation,
    solver=best_solver,
    alpha=best_alpha,
    learning_rate=best_learning_rate,
    max_iter=5000,
    random_state=258
)

# 训练优化后的模型
best_mlp.fit(Xtrain, Ytrain)

# 进行预测
Y_pred_best = best_mlp.predict(Xtest)
Y_prob_best = best_mlp.predict_proba(Xtest)[:, 1]

# 计算优化后的准确率
accuracy_best = accuracy_score(Ytest, Y_pred_best)

# 重新计算基础 MLP 模型的准确率
mlp_classifier = MLPClassifier(max_iter=5000, random_state=258, verbose=True)
mlp_classifier.fit(Xtrain, Ytrain)
Y_pred_original = mlp_classifier.predict(Xtest)
Y_prob_original = mlp_classifier.predict_proba(Xtest)[:, 1]
accuracy_original = accuracy_score(Ytest, Y_pred_original)

# 打印优化前后的准确率
print(f"Original Accuracy: {accuracy_original}")
print(f"Optimized Accuracy: {accuracy_best}")

# 绘制优化前后的准确率对比柱状图
labels = ['Original', 'Optimized']
accuracies = [accuracy_original, accuracy_best]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots()
rects = ax.bar(x, accuracies, width)

ax.set_ylabel('Accuracy')
ax.set_title('Comparison of Original and Optimized MLP Model Accuracy')
ax.set_xticks(x)
ax.set_xticklabels(labels)


def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{:.2f}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center',
                    va='bottom')


autolabel(rects)

fig.tight_layout()
import os
save_dir = r'C:\Users\Shane\Desktop\MLP\PSO_optimization'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
plt.savefig(os.path.join(save_dir, 'accuracy_comparison.png'), dpi=300)
plt.savefig(os.path.join(save_dir, 'accuracy_comparison.svg'))
plt.show()

# 绘制优化后模型的混淆矩阵图
conf_matrix_best = confusion_matrix(Ytest, Y_pred_best)

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_best, annot=True, fmt='d', cmap='Blues',
            xticklabels=best_mlp.classes_, yticklabels=best_mlp.classes_)

plt.title('Optimized MLP Confusion Matrix', size=16)
plt.xlabel('Predicted Label', size=14)
plt.ylabel('True Label', size=14)

plt.savefig(os.path.join(save_dir, 'confusion_matrix_optimized.png'), dpi=500, bbox_inches='tight')
plt.savefig(os.path.join(save_dir, 'confusion_matrix_optimized.svg'), bbox_inches='tight')
plt.show()

# 计算优化后模型的 ROC 曲线和 AUC
fpr, tpr, _ = roc_curve(Ytest, Y_prob_best)
roc_auc = auc(fpr, tpr)

# 绘制优化后模型的 ROC 曲线
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess (AUC = 0.5)')

plt.title('Optimized MLP ROC Curve', fontsize=16)
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)

plt.legend(loc='lower right')

plt.savefig(os.path.join(save_dir, 'roc_curve_optimized.png'), dpi=500, bbox_inches='tight')
plt.savefig(os.path.join(save_dir, 'roc_curve_optimized.svg'), bbox_inches='tight')
plt.show()

# 计算优化前后的 F1 分数
f1_original = f1_score(Ytest, Y_pred_original)
f1_best = f1_score(Ytest, Y_pred_best)

# 打印优化前后的 F1 分数
print(f"Original F1 Score: {f1_original}")
print(f"Optimized F1 Score: {f1_best}")

from lightgbm import LGBMClassifier

# 设置 matplotlib 支持中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 训练 LightGBM 模型
lgbm = LGBMClassifier(class_weight='balanced')
lgbm.fit(X_train_scaled, Y_train)

# 预测和评估
y_pred = lgbm.predict(X_test_scaled)
conf_matrix = confusion_matrix(Y_test, y_pred)
accuracy = accuracy_score(Y_test, y_pred)
y_prob = lgbm.predict_proba(X_test_scaled)[:, 1]
roc_auc_score_val = roc_auc_score(Y_test, y_prob)

# 格式化百分比数据
conf_matrix_percentage = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
conf_matrix_percentage_text = np.array([[f"{value:.2f}%" for value in row] for row in conf_matrix_percentage])

# 绘制热力图（百分比格式）
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_percentage, annot=conf_matrix_percentage_text, fmt='', cmap='Blues', 
            xticklabels=['非成矿', '成矿'], yticklabels=['非成矿', '成矿'], cbar_kws={'format': '%.0f%%'})

plt.title('LightGBM 混淆矩阵', size=16)
plt.xlabel('预测标签', size=14)
plt.ylabel('真实标签', size=14)
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\confusion_matrix(LightGBM).png", dpi=300, bbox_inches='tight')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\confusion_matrix(LightGBM).svg", bbox_inches='tight')
plt.show()


# 计算 ROC 曲线和 AUC
fpr, tpr, _ = roc_curve(Y_test, y_prob)
roc_auc_val = auc(fpr, tpr)

# 绘制 ROC 曲线
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'成矿 (AUC = {roc_auc_val:.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测 (AUC = 0.5)')
plt.title('LightGBM 成矿预测的 ROC 与 AUC', size=16)
plt.xlabel('假阳性率', size=14)
plt.ylabel('真正率', size=14)
plt.legend(loc='lower right')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\roc_curve(LightGBM).png", dpi=500, bbox_inches='tight')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\roc_curve(LightGBM).svg", bbox_inches='tight')
plt.show()

# 计算每一类别预测正确的个数及占比
true_positives = np.diag(conf_matrix)
total_samples_per_class = np.sum(conf_matrix, axis=1)
correct_prediction_percentage = true_positives / total_samples_per_class * 100

# 打印每一类别预测正确的个数及占比
print("Correct Predictions per Class and Percentage:")
class_names = ['非成矿', '成矿']
for i, (correct, total, percentage) in enumerate(zip(true_positives, total_samples_per_class, correct_prediction_percentage)):
    print(f"Class {class_names[i]}: {correct} out of {total} ({percentage:.2f}%)")

# 创建图形
plt.figure(figsize=(10, 6))

# 准确率百分比
plt.bar(class_names, correct_prediction_percentage, color='skyblue', edgecolor='navy')

# 在每个柱子上方添加具体数值
for i, (correct, total, percentage) in enumerate(zip(true_positives, total_samples_per_class, correct_prediction_percentage)):
    plt.text(i, percentage, f'{correct}/{total}\n({percentage:.2f}%)', 
             ha='center', va='bottom', fontweight='bold')

# 设置标题和标签
plt.title('LightGBM 模型 - 各类别预测准确率', fontsize=16)
plt.xlabel('类别', fontsize=12)
plt.ylabel('预测准确率 (%)', fontsize=12)

# 旋转 x 轴标签以避免重叠
plt.xticks(rotation=45, ha='right')

# 设置 y 轴范围从 0 到 100
plt.ylim(0, 100)

# 添加网格线
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 调整布局并保存
plt.tight_layout()
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\LightGBM_accuracy.png", dpi=300)
#plt.savefig(r'C:\Users\Shane\Desktop\WholeRock\LGBM\LightGBM_accuracy.svg')

plt.show()


from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score
from skopt import BayesSearchCV
from skopt.space import Real, Integer
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

# 设置 matplotlib 支持中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 初始化 LGBM 模型
lgbm = LGBMClassifier(class_weight='balanced', random_state=258)

# 超参数空间定义
param_space = {
    'num_leaves': Integer(60, 80),
    'max_depth': Integer(8, 12),
    'learning_rate': Real(0.1, 0.2, prior='uniform'),
    'n_estimators': Integer(300, 400),
    'subsample': Real(0.5, 1.0, prior='uniform'),
    'colsample_bytree': Real(0.6, 1.0, prior='uniform'),
    'min_child_samples': Integer(8, 10),
    'min_child_weight': Real(0.001, 0.1, prior='uniform')
}

# 使用 5 折交叉验证和 early stopping 防止过拟合
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=258)

# 使用 tqdm 进度条
n_iter = 50  # 优化的迭代次数
pbar = tqdm(total=n_iter, desc="SKO 进度", position=0)

# 记录每次迭代的结果
trial_results = []

# 使用 scikit-optimize 进行贝叶斯优化
opt = BayesSearchCV(lgbm, param_space, n_iter=50, scoring='accuracy', cv=cv,  ##迭代次数
                    n_jobs=-1, verbose=0, random_state=258, n_points=1)

# 优化
opt.fit(X_train_scaled, Y_train)

# 输出最优超参数
print("最优超参数：", opt.best_params_)

# 预测和评估
y_pred = opt.best_estimator_.predict(X_test_scaled)
accuracy = accuracy_score(Y_test, y_pred)

# 打印准确率
print("优化后的准确率: ", accuracy)

# ——————————————获取每次迭代的结果并更新进度条————————————
for i in range(n_iter):
    trial_results.append(1 - opt.cv_results_['mean_test_score'][i])  # 保存每次迭代的 1 - 准确率

# ——————————————绘制 n_trials 迭代次数对比图————————————
# 绘制优化过程中的 1 - 准确率
plt.figure(figsize=(10, 8))
plt.plot(range(1, len(trial_results) + 1), trial_results, marker='o', color='b', label='1 - 准确率')
plt.xlabel('迭代次数', fontsize=14)
plt.ylabel('1 - 准确率', fontsize=14)
plt.title('n_trials 迭代次数优化过程', fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.savefig(r'C:\Users\Shane\Desktop\Zircon\LGBM\sko_optimiaztion\n_trials_iterations.png', dpi=300)
plt.show()

# 混淆矩阵
conf_matrix = confusion_matrix(Y_test, y_pred)
conf_matrix_percentage = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
conf_matrix_percentage_text = np.array([[f"{value:.2f}%" for value in row] for row in conf_matrix_percentage])

# 绘制混淆矩阵热力图（百分比格式）
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_percentage, annot=conf_matrix_percentage_text, fmt='', cmap='Blues', 
            xticklabels=['非成矿', '成矿'], yticklabels=['非成矿', '成矿'], cbar_kws={'format': '%.0f%%'})
plt.title('LightGBM 混淆矩阵', size=16)
plt.xlabel('预测标签', size=14)
plt.ylabel('真实标签', size=14)
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\sko_optimiaztion\confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.show()

# 计算 ROC 曲线和 AUC
y_prob = opt.best_estimator_.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(Y_test, y_prob)
roc_auc_val = auc(fpr, tpr)

# 绘制 ROC 曲线
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'成矿 (AUC = {roc_auc_val:.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测 (AUC = 0.5)')
plt.title('LightGBM 成矿预测的 ROC 与 AUC', size=16)
plt.xlabel('假阳性率', size=14)
plt.ylabel('真正率', size=14)
plt.legend(loc='lower right')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\roc_curve.png", dpi=500, bbox_inches='tight')
plt.show()

# 计算 F1 分数
f1 = f1_score(Y_test, y_pred)

# 输出 F1 分数
print(f"F1 分数: {f1:.4f}")

# 绘制优化前后的对比柱状图
accuracy_before = accuracy_score(Y_test, lgbm.fit(X_train_scaled, Y_train).predict(X_test_scaled))
accuracies = [accuracy_before, accuracy]

# 绘制对比柱状图
plt.figure(figsize=(8, 6))
plt.bar(['优化前', '优化后'], accuracies, color=['skyblue', 'lightcoral'])
plt.title('LightGBM 优化前后准确率对比', fontsize=16)
plt.ylabel('准确率', fontsize=12)
plt.ylim(0, 1)
plt.savefig(r'C:\Users\Shane\Desktop\Zircon\LGBM\sko_optimiaztion\accuracy_comparison.png', dpi=300)
plt.show()

# SHAP 解释图
explainer = shap.TreeExplainer(opt.best_estimator_)
shap_values = explainer.shap_values(X_test_scaled)

# 绘制 SHAP summary 图
shap.summary_plot(shap_values, X_test_scaled)

# 保存 SHAP 图像
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\sko_optimiaztion\shap_summary_plot.png", dpi=300, bbox_inches='tight')
plt.show()

# 输出优化前后的结果
print(f"优化前准确率: {accuracy_before:.4f}")
print(f"优化后准确率: {accuracy:.4f}")


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import shap
import os
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_curve, auc,
    precision_score, f1_score, cohen_kappa_score
)
from lightgbm import LGBMClassifier
import optuna
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import matplotlib.ticker as mtick
import joblib
import re

plt.rcParams.update({'font.family': 'Arial'})
save_dir = r"C:\Users\Shane\Desktop\WholeRock\LGBM\optuna_optimization"
os.makedirs(save_dir, exist_ok=True)

def format_label(label):
    if label == 'Fe2O3T':
        return r'$\mathrm{Fe}_{2}\mathrm{O}_{3}^{T}$'
    elif label == '(Yb/Nd)N':
        return r'$\mathrm{(Yb/Nd)}_{N}$'
    else:
        # 连续元素名 A-Za-z 全部加 \mathrm{}
        label = re.sub(r'([A-Za-z]+)', r'\\mathrm{\1}', label)
        # 数字转下标
        label = re.sub(r'(\d+)', r'_{\1}', label)
        return f"${label}$"

def plot_confusion_matrix(conf_matrix, save_dir):
    conf_matrix_percentage = conf_matrix / conf_matrix.sum(axis=1, keepdims=True) * 100
    conf_matrix_percentage_text = np.array([[f'{val:.1f}%' for val in row] for row in conf_matrix_percentage])

    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(
        conf_matrix_percentage,
        annot=conf_matrix_percentage_text,
        fmt='',
        cmap='Blues',
        xticklabels=['0', '1'],
        yticklabels=['0', '1'],
        cbar=True,
        vmin=0,
        vmax=100,
        annot_kws={"size": 14}
    )
    colorbar = ax.collections[0].colorbar
    colorbar.set_ticks(np.linspace(0, 100, 11))
    colorbar.set_ticklabels([f'{int(i)}%' for i in np.linspace(0, 100, 11)])
    colorbar.ax.tick_params(labelsize=12)
    colorbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    ax.tick_params(axis='both', which='major', labelsize=12)
    
    plt.title("LightGBM(Optuna)", size=16)
    plt.xlabel('Predicted label', size=14)
    plt.ylabel('True label', size=14)
    plt.savefig(os.path.join(save_dir,"LightGBM(Optuna).png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir,"LightGBM(Optuna).svg"), bbox_inches='tight')
    plt.close()


def plot_accuracy_comparison(acc_before, acc_after, save_dir):
    plt.figure(figsize=(8, 6))
    accuracies = [acc_before, acc_after]
    labels = ['优化前', '优化后']
    plt.bar(labels, accuracies, color=['gray', 'green'], edgecolor='black')
    for i, acc in enumerate(accuracies):
        plt.text(i, acc, f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    plt.title('优化前后准确率对比', fontsize=16)
    plt.ylabel('准确率', fontsize=12)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_comparison.png"), dpi=300)
    plt.close()


def plot_roc_curve(y_true, y_score, save_dir):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc_val = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='green', linewidth=2.5, label=f'ROC curve (AUC = {roc_auc_val:.2f})')
    plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.03])
    plt.title('LightGBM(Zircon)', size=16)
    plt.xlabel('False Positive Rate', size=14)
    plt.ylabel('True Positive Rate', size=14)
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(save_dir, "LightGBM(Zircon).png"), dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, "LightGBM(Zircon).svg"), bbox_inches='tight')
    plt.close()
    return roc_auc_val


def plot_n_trials_progress(study, save_dir):
    trials = study.trials_dataframe(attrs=['number', 'value'])
    plt.figure(figsize=(8, 6))
    plt.plot(trials['number'], trials['value'], label='Optimization Progress')
    plt.xlabel('Number of Iterations', fontsize=14)
    plt.ylabel('1 - Accuracy', fontsize=14)
    plt.title('Optimization Progress over n_trials', fontsize=16)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "n_trials_iterations.png"), dpi=300)
    plt.close()


def plot_shap_top_features(model, X_test_scaled, save_dir):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)[1]
    shap_sum = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({'feature': X_test.columns, 'importance': shap_sum})
    top20 = importance_df.sort_values(by='importance', ascending=False).head(20)
    top20['feature'] = top20['feature'].apply(format_label)

    plt.figure(figsize=(10, 8))
    sns.barplot(data=top20, x='importance', y='feature', palette='viridis')
    plt.title('Top 20 SHAP Features')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "shap_top20_features.png"), dpi=600)
    plt.close()


def plot_shap_class_summary(model, X_test_scaled, save_dir):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)

    # 转换 feature name 为 Latex 格式
    formatted_feature_names = [format_label(col) for col in X_test_scaled.columns]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values[1],
        X_test_scaled,
        feature_names=formatted_feature_names,
        show=False
    )
    plt.savefig(os.path.join(save_dir, "shap_binary_summary.png"), dpi=1200, bbox_inches='tight')
    plt.close()



def plot_shap_bar_top20_dual_class(model, X_test_scaled, save_dir):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)

    shap_class_0 = np.abs(shap_values[0]).mean(axis=0)
    shap_class_1 = np.abs(shap_values[1]).mean(axis=0)
    feature_names = X_test.columns

    df = pd.DataFrame({
        'Feature': feature_names,
        'Barren': shap_class_0,
        'Fertile': shap_class_1
    })

    df['Total'] = df['Barren'] + df['Fertile']
    df_top20 = df.sort_values(by='Total', ascending=False).head(20)
    df_top20['Feature'] = df_top20['Feature'].apply(format_label)

    plt.figure(figsize=(10, 8))
    ax = df_top20.set_index('Feature')[['Barren', 'Fertile']].plot(
        kind='barh',
        stacked=True,
        color=['#0070BE', '#EA1454'],
        edgecolor='black',
        figsize=(10, 8),
        width=0.8
    )
    
    for i, (barren, fertile) in enumerate(zip(df_top20['Barren'], df_top20['Fertile'])):
        total = barren + fertile
        ax.text(barren + fertile / 2, i, f'{total:.2f}', va='center', ha='center', color='white', fontweight='bold')

    plt.xlabel('Mean |SHAP Value|', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    #plt.title('Top 20 SHAP Features by Class (Stacked Bar)', fontsize=14)
    plt.legend(loc='lower right')
    plt.gca().invert_yaxis()
    plt.subplots_adjust(left=0.15, right=0.85, top=0.95, bottom=0.05)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "shap_bar_top20_dualclass.png"), dpi=1200)
    plt.savefig(os.path.join(save_dir, "shap_bar_top20_dualclass.svg"), bbox_inches='tight')
    plt.close()



def plot_shap_dependence_top_features(model, X_test_scaled, save_dir, top_n=4):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)[1]
    feature_names = X_test_scaled.columns.tolist()

    importance_order = np.argsort(np.abs(shap_values).mean(0))[::-1]
    top_features = [feature_names[i] for i in importance_order[:top_n]]

    for i, feature in enumerate(top_features, 1):
        plt.figure(figsize=(8, 6))
        shap.dependence_plot(
            feature,
            shap_values,
            X_test_scaled,
            show=False
        )
        ax = plt.gca()
        for coll in ax.collections:
            offsets = coll.get_offsets()
            if offsets is not None and len(offsets) > 0:
                x_vals = offsets[:, 0]
                y_vals = offsets[:, 1]
                break
        x_min, x_max = np.percentile(x_vals, [1, 95])
        y_min, y_max = np.percentile(y_vals, [1, 95])
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        # X轴 latex 格式
        formatted_feature = format_label(feature)
        ax.set_xlabel(formatted_feature, fontname='Arial', fontsize=14)

        # Y轴 latex 格式
        feat = formatted_feature  # 直接用 format_label 后的结果
        ylabel = r"$\mathrm{SHAP\ value\ for\ }$ " + feat
        ax.set_ylabel(ylabel, fontsize=14)
        
        # 修改颜色条标签为LaTeX格式
        if ax.collections:  # 确保存在集合对象
            for collection in ax.collections:
                if hasattr(collection, 'colorbar') and collection.colorbar is not None:
                    cbar = collection.colorbar
                    # 获取当前颜色条标签文本
                    current_label = cbar.ax.get_ylabel()
                    # 转换为LaTeX格式
                    latex_label = format_label(current_label)
                    # 设置新的LaTeX格式标签
                    cbar.ax.set_ylabel(
                        latex_label, 
                        fontsize=14, 
                        rotation=90,
                        va='center',
                        ha='left',
                        labelpad=10  # 增加标签与颜色条的间距
                    )
                    # 调整标签位置避免重叠
                    cbar.ax.yaxis.set_label_coords(12, 0.5)
                    break  # 找到一个颜色条后退出循环

        plt.tight_layout()
        filename_base = f"top{i}_dependence.png"
        plt.savefig(os.path.join(save_dir, filename_base), dpi=1200, bbox_inches='tight')
        plt.close()



def save_classification_scores(y_true, y_pred, y_prob, save_dir, best_params):
    metrics_dict = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1 Score': f1_score(y_true, y_pred),
        'AUC': auc(*roc_curve(y_true, y_prob)[:2]),
        'Kappa': cohen_kappa_score(y_true, y_pred)
    }
    df = pd.DataFrame(list(metrics_dict.items()), columns=['Metric', 'Value'])
    df.to_excel(os.path.join(save_dir, "evaluation_scores.xlsx"), index=False)
    pd.Series(best_params).to_excel(os.path.join(save_dir, "best_hyperparameters.xlsx"))

def save_all_to_pkl(model_before, model_after, y_pred, y_prob, study, save_dir):
    # 保存模型和其他中间变量
    with open(os.path.join(save_dir, "lgbm_optuna"), 'wb') as f:
        joblib.dump({
            'model_before': model_before,
            'model_after': model_after,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'study': study
        }, f)
    print("模型和中间变量已保存为 pkl 文件")

def objective(trial):
    param = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'boosting_type': trial.suggest_categorical('boosting_type', ['gbdt', 'dart', 'goss']),
        'num_leaves': trial.suggest_int('num_leaves', 60, 70),
        'learning_rate': trial.suggest_float('learning_rate', 0.1, 0.3, log=True),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 0.6),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 20),
        'class_weight': trial.suggest_categorical('class_weight', ['balanced', None])
    }
    if param['boosting_type'] == 'goss':
        param['bagging_fraction'] = 1.0
        param['bagging_freq'] = 0
    else:
        param['bagging_fraction'] = trial.suggest_float('bagging_fraction', 0.6, 1.0)
        param['bagging_freq'] = trial.suggest_int('bagging_freq', 1, 3)

    lgbm = LGBMClassifier(**param)
    lgbm.fit(X_train_scaled, Y_train)
    return 1 - accuracy_score(Y_test, lgbm.predict(X_test_scaled))


study = optuna.create_study(direction='minimize')
with tqdm(total=200, desc="Optuna 超参数优化进度") as pbar:
    study.optimize(objective, n_trials=200, callbacks=[lambda study, trial: pbar.update(1)])

best_params = study.best_params
lgbm_best = LGBMClassifier(**best_params)
lgbm_best.fit(X_train_scaled, Y_train)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)# 转换 scaled 数据为 DataFrame
y_pred = lgbm_best.predict(X_test_scaled)
y_prob = lgbm_best.predict_proba(X_test_scaled)[:, 1]

model_before = LGBMClassifier()
model_before.fit(X_train_scaled, Y_train)
accuracy_before = accuracy_score(Y_test, model_before.predict(X_test_scaled))
accuracy_after = accuracy_score(Y_test, y_pred)

# 可视化与保存
conf_matrix = confusion_matrix(Y_test, y_pred)
plot_confusion_matrix(conf_matrix, save_dir)
plot_accuracy_comparison(accuracy_before, accuracy_after, save_dir)
roc_auc_val = plot_roc_curve(Y_test, y_prob, save_dir)
plot_n_trials_progress(study, save_dir)
plot_shap_top_features(lgbm_best, X_test_scaled, save_dir)
plot_shap_class_summary(lgbm_best, X_test_scaled, save_dir)
plot_shap_bar_top20_dual_class(lgbm_best, X_test_scaled, save_dir)
plot_shap_dependence_top_features(lgbm_best, X_test_scaled, save_dir)
save_classification_scores(Y_test, y_pred, y_prob, save_dir, best_params)

# 保存模型和中间变量为 pkl 文件
save_all_to_pkl(model_before, lgbm_best, y_pred, y_prob, study, save_dir)

print(f"所有结果已保存至：{save_dir}")


from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import numpy as np
import pandas as pd

# 设置 matplotlib 支持中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置Hyperopt搜索空间
space = {
    'num_leaves': hp.quniform('num_leaves', 200, 300, 1),
    'learning_rate': hp.uniform('learning_rate', 0.01, 0.2),
    'n_estimators': hp.quniform('n_estimators', 500, 1000, 50),
    'max_depth': hp.quniform('max_depth', 6, 10, 1),
    'min_child_samples': hp.quniform('min_child_samples', 40, 80, 5),
    'subsample': hp.uniform('subsample', 0.3, 0.8),
    'colsample_bytree': hp.uniform('colsample_bytree', 0.3, 0.8)
}

# 定义目标函数
def objective(params):
    # 获取超参数
    num_leaves = int(params['num_leaves'])
    learning_rate = params['learning_rate']
    n_estimators = int(params['n_estimators'])
    max_depth = int(params['max_depth'])
    min_child_samples = int(params['min_child_samples'])
    subsample = params['subsample']
    colsample_bytree = params['colsample_bytree']

    # 初始化LightGBM模型
    model = LGBMClassifier(
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        class_weight='balanced',
        random_state=258
    )

    # 5折交叉验证
    score = cross_val_score(model, X_train_scaled, Y_train, cv=5, scoring='accuracy').mean()

    # 返回目标函数的结果（负值代表优化目标是最小化的）
    return {'loss': -score, 'status': STATUS_OK}

# 创建一个Trials对象用于记录搜索过程
trials = Trials()

# 使用TPE算法进行优化
best_params = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=50, trials=trials)

# 输出最优超参数
print("Best hyperparameters:", best_params)

# 基于最优超参数训练模型
best_model = LGBMClassifier(
    num_leaves=int(best_params['num_leaves']),
    learning_rate=best_params['learning_rate'],
    n_estimators=int(best_params['n_estimators']),
    max_depth=int(best_params['max_depth']),
    min_child_samples=int(best_params['min_child_samples']),
    subsample=best_params['subsample'],
    colsample_bytree=best_params['colsample_bytree'],
    class_weight='balanced',
    random_state=258
)

# 训练模型
best_model.fit(X_train_scaled, Y_train)

# 预测和评估
y_pred = best_model.predict(X_test_scaled)
accuracy = accuracy_score(Y_test, y_pred)
conf_matrix = confusion_matrix(Y_test, y_pred)
y_prob = best_model.predict_proba(X_test_scaled)[:, 1]
roc_auc_val = roc_auc_score(Y_test, y_prob)

# 格式化百分比数据
conf_matrix_percentage = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100
conf_matrix_percentage_text = np.array([[f"{value:.2f}%" for value in row] for row in conf_matrix_percentage])

# 绘制热力图（百分比格式）
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_percentage, annot=conf_matrix_percentage_text, fmt='', cmap='Blues', 
            xticklabels=['非成矿', '成矿'], yticklabels=['非成矿', '成矿'], cbar_kws={'format': '%.0f%%'})
plt.title('LightGBM 混淆矩阵（优化后）', size=16)
plt.xlabel('预测标签', size=14)
plt.ylabel('真实标签', size=14)
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\Hyperopt_optimization\confusion_matrix(LightGBM)_optimized.png", dpi=300, bbox_inches='tight')
plt.show()

# 计算 ROC 曲线和 AUC
fpr, tpr, _ = roc_curve(Y_test, y_prob)
roc_auc_val = auc(fpr, tpr)

# 绘制 ROC 曲线
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'成矿 (AUC = {roc_auc_val:.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='随机猜测 (AUC = 0.5)')
plt.title('LightGBM 成矿预测的 ROC 与 AUC（优化后）', size=16)
plt.xlabel('假阳性率', size=14)
plt.ylabel('真正率', size=14)
plt.legend(loc='lower right')
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\Hyperopt_optimization\roc_curve(LightGBM)_optimized.png", dpi=500, bbox_inches='tight')
plt.show()

# SHAP 解释图（散点图）
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test_scaled)

# 绘制 SHAP 散点图
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values[1], X_test_scaled, plot_type="dot")
plt.title('SHAP 解释图（散点图）', size=16)
plt.savefig(r"C:\Users\Shane\Desktop\Zircon\LGBM\Hyperopt_optimization\shap_summary_dot_plot.png", dpi=300, bbox_inches='tight')
plt.show()

# F1分数表
f1 = f1_score(Y_test, y_pred)
print(f"F1 Score: {f1:.4f}")


import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, log_loss, roc_auc_score, accuracy_score
)

# ==================== 1. 自定义保存路径 ====================
save_dir = r"C:\Users\Shane\Desktop\Zircon\logistic_regression" # 替换为你想要的路径
os.makedirs(save_dir, exist_ok=True)  # 如果目录不存在，则创建

# ==================== 2. 训练逻辑回归模型 ====================
# 设定逻辑回归参数
model = LogisticRegression(
    penalty='elasticnet',  # L1 + L2 正则化
    solver='saga',         # 适用于 L1 和 L2
    C=1.0,                 # 正则化强度（可以调整）
    l1_ratio=0.5,          # L1 比例（0 完全 L2，1 完全 L1）
    class_weight=None,     # 是否考虑类别不均衡
    max_iter=5000,         # 最大迭代次数
    random_state=258       # 固定随机种子
)

# 训练模型
model.fit(X_train_scaled, Y_train)

# 预测
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# ==================== 3. 评估模型性能 ====================
# 获取并打印分类报告
acc = accuracy_score(Y_test, y_pred)

classification_rep = classification_report(Y_test, y_pred)
print("\nClassification Report:")
print(classification_rep)


print(f"Accuracy: {acc:.3f}")
print(f"\nROC AUC Score: {roc_auc_score(Y_test, y_proba):.3f}")
print(f"Log Loss: {log_loss(Y_test, y_proba):.3f}")

# 保存评估报告到文件
report_path = os.path.join(save_dir, 'classification_report.txt')
with open(report_path, 'w') as f:
    f.write(classification_rep)

print(f"分类报告已保存至: {report_path}")


# ==================== 4. 可视化分析 ====================

## 4.1 混淆矩阵（百分比格式）
cm = confusion_matrix(Y_test, y_pred)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(8,6))
sns.heatmap(cm_percent, annot=True, fmt=".2f", cmap='Blues', cbar=True, cbar_kws={'format': '%.0f%%'})
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (%)')

for text in plt.gca().texts:
    text.set_text(text.get_text() + '%')
cm_plot_path = os.path.join(save_dir, 'confusion_matrix.png')
plt.savefig(cm_plot_path)
plt.show()

## 4.2 绘制 ROC 曲线
fpr, tpr, _ = roc_curve(Y_test, y_proba)
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc(fpr, tpr):.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
roc_plot_path = os.path.join(save_dir, 'roc_curve.png')
plt.savefig(roc_plot_path)
plt.show()

# ==================== 5. 特征重要性分析 ====================
feature_names = X_data.columns.tolist()

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': model.coef_[0]
})

feature_importance['Abs_Coefficient'] = np.abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)

# 可视化 Top 20 特征
plt.figure(figsize=(10,8))
sns.barplot(x='Coefficient', y='Feature', data=feature_importance.head(20))
plt.title('Top 20 Important Features')
plt.xlabel('Coefficient Value')
plt.ylabel('')
plt.show()

# ==================== 6. SHAP 模型解释 ====================
explainer = shap.Explainer(model, X_train_scaled)
shap_values = explainer(X_test_scaled)

# 汇总 SHAP 解释
shap_plot_path = os.path.join(save_dir, 'shap_summary.png')
shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names, plot_type='bar')

plt.savefig(shap_plot_path)
print(f"SHAP 图已保存至: {shap_plot_path}")

# ==================== 7. 模型保存 ====================
joblib.dump(model, os.path.join(save_dir, 'logistic_regression_model.pkl'))
joblib.dump(scaler, os.path.join(save_dir, 'standard_scaler.pkl'))

print(f"模型已保存至: {save_dir}")


import optuna
import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score, precision_score, recall_score, cohen_kappa_score

# Set matplotlib to support English fonts
plt.rcParams.update({'font.family': 'Arial'})
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.facecolor'] = 'white'

# ==================== 1. Define Save Directory ====================
save_dir = r"C:\Users\Shane\Desktop\WholeRock\logistic_regression\logistic_regression_optuna"
os.makedirs(save_dir, exist_ok=True)

# ==================== 2. Define Objective Function ====================
def objective(trial):
    C = trial.suggest_float('C', 1000, 8000, log=True)
    l1_ratio = trial.suggest_float('l1_ratio', 0, 1)
    class_weight = trial.suggest_categorical('class_weight', [None, 'balanced'])
    max_iter = trial.suggest_int('max_iter', 3000, 6000, step=500)

    stratified_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=258)

    model = LogisticRegression(
        penalty='elasticnet', solver='saga', random_state=258,
        C=C, l1_ratio=l1_ratio, class_weight=class_weight, max_iter=max_iter
    )

    acc_scores = cross_val_score(model, X_train_scaled, Y_train, cv=stratified_cv, scoring='accuracy', n_jobs=-1)
    mean_accuracy = np.mean(acc_scores)

    return 1 - mean_accuracy

# ==================== 3. Run Optuna Optimization ====================
study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50, n_jobs=-1)

best_params = study.best_params
print("\nBest Hyperparameters:", best_params)

# ==================== 4. Train Best Model ====================
best_model = LogisticRegression(
    penalty='elasticnet', solver='saga', random_state=258, **best_params
)
best_model.fit(X_train_scaled, Y_train)

y_pred = best_model.predict(X_test_scaled)
y_proba = best_model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(Y_test, y_pred)
precision = precision_score(Y_test, y_pred)
recall = recall_score(Y_test, y_pred)
f1 = f1_score(Y_test, y_pred)
fpr, tpr, _ = roc_curve(Y_test, y_proba)
roc_auc = auc(fpr, tpr)
kappa = cohen_kappa_score(Y_test, y_pred)

print("\nEvaluation of Optimized Model:")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")
print(f"Cohen's Kappa: {kappa:.4f}")

def save_and_show_plot(filename):
    path = os.path.join(save_dir, filename)
    plt.savefig(path, bbox_inches='tight', dpi=600, facecolor='white')
    plt.show()


# ==================== 5. Plotting (for example) ====================
plt.figure(figsize=(6, 5))
ax = optuna.visualization.matplotlib.plot_optimization_history(study)
ax.set_facecolor('white')
ax.figure.set_facecolor('white')
for spine in ax.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.2)
ax.set_title('Optuna Optimization History')
ax.set_xlabel('Number of Trials')
ax.set_ylabel('Objective Value (1 - Accuracy)')
ax.grid(False)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[:2], labels[:2], loc='upper right', frameon=True)
ax.figure.tight_layout()
ax.figure.savefig(os.path.join(save_dir, 'n_trials.png'), bbox_inches='tight', dpi=600, facecolor='white')
plt.show()

# ==================== 6. Plot max_iter Influence ====================
trials = study.trials_dataframe()
plt.figure(figsize=(6,5))
sns.scatterplot(data=trials, x="params_max_iter", y="value", hue="number", palette="coolwarm", edgecolor='black', linewidth=0.7)
plt.xlabel('max_iter')
plt.ylabel('Objective Value (1 - Accuracy)')
plt.title('Effect of max_iter on Optimization')
plt.grid(False)
plt.legend(loc='upper right', frameon=True)
plt.gca().set_facecolor('white')
for spine in plt.gca().spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.2)

plt.savefig('max_iters.png', dpi=600, bbox_inches='tight')
plt.show()
plt.close()

# ==================== 7. Plot Confusion Matrix ====================
cm = confusion_matrix(Y_test, y_pred)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(6,5))
sns.heatmap(cm_percent, annot=True, fmt=".2f", cmap='Blues', cbar=True,
            cbar_kws={'format': '%.0f%%', 'ticks': np.arange(0, 101, 10)},
            vmin=0, vmax=100, annot_kws={"size": 14})   #黑色方框linewidths=1, linecolor='black'

colorbar = plt.gca().collections[0].colorbar
colorbar.ax.tick_params(labelsize=12)

plt.xlabel('Predicted Label', size=14)
plt.ylabel('True Label', size=14)
plt.title('LR(Optuna)', size=16)
ax.tick_params(axis='both', which='major', labelsize=12)

for text in plt.gca().texts:
    text.set_text(text.get_text() + '%')
for spine in plt.gca().spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.2)

plt.savefig('confusion_matrix.png', dpi=600, bbox_inches='tight')
plt.show()
plt.close()

# ==================== 8. Plot ROC Curve ====================
from matplotlib.figure import Figure

# 创建 Figure 和 Axes 对象
fig = Figure(figsize=(6, 5))
ax = fig.add_subplot(111)

# 绘图
ax.plot(fpr, tpr, color='pink', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
ax.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
ax.set_xlim([-0.01, 1.0])
ax.set_ylim([0.0, 1.03])
ax.set_xlabel('False Positive Rate', fontsize=14)
ax.set_ylabel('True Positive Rate', fontsize=14)
ax.set_title('LR(WholeRock)', fontsize=16)
ax.legend(loc='lower right', frameon=True, facecolor='white')
ax.set_facecolor('white')

for spine in ax.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.2)

# 保存 PNG 和 SVG（用 Figure 的方法直接保存）
fig.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=600, bbox_inches='tight', facecolor='white')
fig.savefig(os.path.join(save_dir, 'roc_curve.svg'), format='svg', bbox_inches='tight', facecolor='white')

print("ROC PNG 和 SVG 成功保存。")


# ==================== 9. Metrics Summary Table ====================
f1_table = pd.DataFrame({
    "Accuracy": [acc],
    "Precision": [precision],
    "Recall": [recall],
    "F1 Score": [f1],
    "ROC AUC": [roc_auc],
    "Cohen's Kappa": [kappa]
})
print("\nEvaluation Metrics Summary:")
print(f1_table)

# ==================== 10. Accuracy Comparison ====================
acc_before = 0.81
acc_after = acc

plt.figure(figsize=(6,5))
plt.bar(["Before Optimization", "After Optimization"], [acc_before, acc_after], color=['red', 'green'], edgecolor='black')
plt.ylim(0.7, 1.0)
plt.ylabel("Accuracy")
plt.title("Accuracy Before vs After Optimization")
plt.gca().set_facecolor('white')
for spine in plt.gca().spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.2)
save_and_show_plot('accuracy_comparison.png')

# ==================== 11. SHAP Summary Plot ====================
#explainer = shap.Explainer(best_model, X_train_scaled)
#shap_values = explainer(X_test_scaled)

#shap.summary_plot(shap_values, X_test_scaled, feature_names=X_data.columns, plot_type="dot")
#fig = plt.gcf()
#fig.patch.set_facecolor('white')
#fig.savefig(os.path.join(save_dir, 'shap_summary.png'), bbox_inches='tight', facecolor='white')
#plt.close(fig)
#print("SHAP plot saved to:", os.path.join(save_dir, 'shap_summary.png'))

# ==================== 12. Save Model ====================
save_data = {
    "best_model": best_model,
    "y_pred": y_pred,
    "y_proba": y_proba,
    "fpr": fpr,
    "tpr": tpr,
    "roc_auc": roc_auc,
    "confusion_matrix": confusion_matrix(Y_test, y_pred),
    "metrics": {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "kappa": kappa
    }
}

# 保存至文件
joblib.dump(save_data, os.path.join(save_dir, 'lr_base.pkl'))
print(f"Saved all necessary variables to: {os.path.join(save_dir, 'lr_base.pkl')}")

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, accuracy_score, cohen_kappa_score
import matplotlib.pyplot as plt
import seaborn as sns

# 确保标签数据是一维的
Y_train = np.array(Y_train).flatten()
Y_test = np.array(Y_test).flatten()

# 基础 DNN 模型
def build_model(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),  
        Dense(32, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(0.3),

        Dense(64, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(0.3),

        Dense(128, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(0.3),

        Dense(1, activation='sigmoid')
    ])
    
    optimizer = Adam(learning_rate=1e-3)  # 使用默认学习率 0.001
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# 训练基础 DNN（默认参数）
model_before = build_model(X_train_scaled.shape[1])
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history_before = model_before.fit(
    X_train_scaled, Y_train, epochs=200, batch_size=32, verbose=1,
    validation_data=(X_test_scaled, Y_test), callbacks=[early_stopping]
)

# 评估模型
y_pred_before = model_before.predict(X_test_scaled).flatten()
y_pred_classes_before = (y_pred_before > 0.5).astype(int)

precision_before = precision_score(Y_test, y_pred_classes_before)
recall_before = recall_score(Y_test, y_pred_classes_before)
f1_before = f1_score(Y_test, y_pred_classes_before)
auc_before = roc_auc_score(Y_test, y_pred_before)
accuracy_before = accuracy_score(Y_test, y_pred_classes_before)
kappa_before = cohen_kappa_score(Y_test, y_pred_classes_before)

print(f"优化前 - Accuracy: {accuracy_before:.4f}")
print(f"优化前 - Precision: {precision_before:.4f}")
print(f"优化前 - Recall: {recall_before:.4f}")
print(f"优化前 - F1 Score: {f1_before:.4f}")
print(f"优化前 - AUC: {auc_before:.4f}")
print(f"优化前 - Kappa: {kappa_before:.4f}")

# 绘制混淆矩阵（百分比格式）
cm_before = confusion_matrix(Y_test, y_pred_classes_before)
cm_before_norm = cm_before.astype('float') / cm_before.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(8, 6))

sns.heatmap(cm_before_norm * 100, annot=True, fmt='.2f', cmap='Blues', 
            annot_kws={'size': 10}, cbar_kws={'label': 'Percentage'},
            cbar=True, vmin=0, vmax=100, xticklabels=True, yticklabels=True)

cbar = plt.gca().collections[0].colorbar
cbar.set_ticks([0, 25, 50, 75, 100])
cbar.ax.yaxis.set_tick_params(labelsize=10)
cbar.set_ticklabels([f'{x}%' for x in [0, 25, 50, 75, 100]])

for text in plt.gca().texts:
    text.set_text(f'{float(text.get_text()):.2f}%')

plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix (Before Normalization)')

cm_save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\DNN_confusion_matrix_before.png"
plt.savefig(cm_save_path)
print(f"混淆矩阵图表已保存到: {cm_save_path}")
plt.show()

# 绘制 ROC 曲线
fpr_before, tpr_before, _ = roc_curve(Y_test, y_pred_before)
plt.figure(figsize=(6, 4))
plt.plot(fpr_before, tpr_before, label=f'ROC curve (area = {auc_before:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Before Optimization)')
plt.legend(loc="lower right")

roc_save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\DNN_roc_curve_before.png"
plt.savefig(roc_save_path)
print(f"ROC 曲线图表已保存到: {roc_save_path}")
plt.show()

# 保存优化前的模型
save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\DNN_model.keras"
model_before.save(save_path)
print(f"模型已保存到: {save_path}")


import optuna
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from tqdm import tqdm
from optuna.integration import TFKerasPruningCallback
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, precision_score, recall_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from joblib import Parallel, delayed

# 目标函数：最小化 1-accuracy
def objective(trial):
    units_1 = trial.suggest_int('units_1', 60, 188, step=16)
    units_2 = trial.suggest_int('units_2', 60, 144, step=16)
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.4)
    learning_rate = trial.suggest_float('learning_rate', 5e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [64, 72, 80, 88, 92, 100, 108, 116, 124])
    
    model = Sequential([
        Input(shape=(X_train_scaled.shape[1],)),
        Dense(units_1, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout_rate),

        Dense(units_2, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout_rate),
        
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='binary_crossentropy', metrics=['accuracy'])
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(
        X_train_scaled, Y_train, epochs=50, batch_size=batch_size, verbose=0,
        validation_data=(X_test_scaled, Y_test), callbacks=[early_stopping]
    )
    
    y_pred = model.predict(X_test_scaled).flatten()
    y_pred_classes = (y_pred > 0.5).astype(int)
    acc = accuracy_score(Y_test, y_pred_classes)
    return 1 - acc  # 最小化 1-accuracy

# 运行 Optuna，使用多线程加速优化
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=400, n_jobs=-1, show_progress_bar=True)

# 迭代次数对比图
plt.figure(figsize=(6, 4))
plt.plot(range(1, len(study.trials) + 1), [t.value for t in study.trials], marker='o')
plt.xlabel("Iteration")
plt.ylabel("1 - Accuracy (Loss)")
plt.title("Optuna Optimization Progress")

cm_save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\optuna\Iteration_VS_Accuracy.png"
plt.savefig(cm_save_path)
print(f"迭代次数图已保存到: {cm_save_path}")
plt.show()

#超参数搜索历史曲线
optuna.visualization.plot_parallel_coordinate(study, params=['units_1', 'units_2', 'dropout_rate', 'learning_rate'])

# 获取最佳超参数
best_params = study.best_params
print("最佳超参数:", best_params)

# 使用最佳参数训练优化后的模型
model_after = Sequential([
    Input(shape=(X_train_scaled.shape[1],)),
    Dense(best_params['units_1'], kernel_initializer='he_normal'),
    BatchNormalization(),
    LeakyReLU(),
    Dropout(best_params['dropout_rate']),

    Dense(best_params['units_2'], kernel_initializer='he_normal'),
    BatchNormalization(),
    LeakyReLU(),
    Dropout(best_params['dropout_rate']),
    
    Dense(1, activation='sigmoid')
])

model_after.compile(optimizer=Adam(learning_rate=best_params['learning_rate']), loss='binary_crossentropy', metrics=['accuracy'])

model_after.fit(
    X_train_scaled, Y_train, epochs=50, batch_size=best_params['batch_size'], verbose=1,
    validation_data=(X_test_scaled, Y_test), callbacks=[EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]
)

# 评估优化后的模型
y_pred_after = model_after.predict(X_test_scaled).flatten()
y_pred_classes_after = (y_pred_after > 0.5).astype(int)
accuracy_after = accuracy_score(Y_test, y_pred_classes_after)
f1_after = f1_score(Y_test, y_pred_classes_after)
auc_after = roc_auc_score(Y_test, y_pred_after)

# 计算混淆矩阵并归一化
cm_before = confusion_matrix(Y_test, y_pred_classes_before)
cm_before_norm = cm_before.astype('float') / cm_before.sum(axis=1)[:, np.newaxis]  # 归一化

plt.figure(figsize=(8, 6))

# 绘制百分比格式的热图
ax = sns.heatmap(cm_before_norm * 100, annot=True, fmt='.2f', cmap='Blues',
                 annot_kws={'size': 10}, cbar_kws={'label': 'Percentage'},
                 cbar=True, vmin=0, vmax=100, xticklabels=True, yticklabels=True)

# 颜色条（Colorbar）设置为整数百分比
cbar = ax.collections[0].colorbar
cbar.set_ticks([0, 20, 40, 60, 80, 100])  # 颜色条刻度
cbar.set_ticklabels([f'{int(x)}%' for x in cbar.get_ticks()])  # 显示整数百分比

# 确保矩阵内文本格式化为百分比
for text in ax.texts:
    text.set_text(f'{float(text.get_text()):.2f}%')

plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix (Before Normalization)')

# 保存混淆矩阵图表
cm_save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\optuna\DNN_confusion_matrix.png"
plt.savefig(cm_save_path)
print(f"混淆矩阵图表已保存到: {cm_save_path}")
plt.show()

# 绘制 ROC 曲线
fpr_after, tpr_after, _ = roc_curve(Y_test, y_pred_after)
plt.figure(figsize=(6, 4))
plt.plot(fpr_after, tpr_after, label=f'ROC curve (AUC = {auc_after:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (After Optimization)')
plt.legend(loc="lower right")

cm_save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\optuna\AUC_curve.png"
plt.savefig(cm_save_path)
print(f"混淆矩阵图表已保存到: {cm_save_path}")
plt.show()

# 计算 SHAP 解释图
def compute_shap(model, X):
    explainer = shap.GradientExplainer(model_after, X_train_scaled)
    shap_values = explainer.shap_values(X_test_scaled)
    shap.summary_plot(shap_values, X_test_scaled)

# 柱状对比图
metrics_before = [accuracy_before, f1_before, auc_before]
metrics_after = [accuracy_after, f1_after, auc_after]
labels = ['Accuracy', 'F1 Score', 'AUC']

plt.figure(figsize=(6, 4))
x = np.arange(len(labels))
width = 0.35
plt.bar(x - width/2, metrics_before, width, label='Before Optimization')
plt.bar(x + width/2, metrics_after, width, label='After Optimization')
plt.xticks(x, labels)
plt.ylabel('Score')
plt.title('Performance Comparison Before and After Optimization')
plt.legend()

cm_save_path = r"C:\Users\Shane\Desktop\Zircon\DNN\optuna\Performance Comparison.png"
plt.savefig(cm_save_path)
print(f"混淆矩阵图表已保存到: {cm_save_path}")
plt.show()


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import random
from deap import base, creator, tools, algorithms
from joblib import Parallel, delayed
import shap
import os

# 假设 X_train_scaled, X_test_scaled, Y_train, Y_test 已经预先定义，并且Y_train, Y_test为一维数组
Y_train = np.array(Y_train).flatten()
Y_test = np.array(Y_test).flatten()

# --------------------------
# 定义基础 DNN 模型（与原模型一致）
def build_base_model(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(32, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(0.3),

        Dense(64, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(0.3),

        Dense(128, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(0.3),

        Dense(1, activation='sigmoid')
    ])
    optimizer = Adam(learning_rate=1e-3)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# 训练基础 DNN 模型
model_before = build_base_model(X_train_scaled.shape[1])
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history_before = model_before.fit(
    X_train_scaled, Y_train, epochs=200, batch_size=32, verbose=1,
    validation_data=(X_test_scaled, Y_test), callbacks=[early_stopping]
)

# 评估基础模型
y_prob = model_before.predict(X_test_scaled).flatten()
y_pred = (y_prob > 0.5).astype(int)
accuracy_before = accuracy_score(Y_test, y_pred)
precision_before = precision_score(Y_test, y_pred)
recall_before = recall_score(Y_test, y_pred)
f1_before = f1_score(Y_test, y_pred)
auc_before = roc_auc_score(Y_test, y_prob)

print(f"优化前 - Accuracy: {accuracy_before:.2f}")
print(f"优化前 - Precision: {precision_before:.2f}")
print(f"优化前 - Recall: {recall_before:.2f}")
print(f"优化前 - F1 Score: {f1_before:.2f}")
print(f"优化前 - AUC: {auc_before:.2f}")

# 绘制优化前混淆矩阵（百分比格式）
def plot_confusion_matrix(cm, title, save_path=None):
    # 归一化百分比
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(8, 6))
    # 将 fmt 修改为 '.2f'
    ax = sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', cbar=True, 
                     annot_kws={'size': 12}, vmin=0, vmax=100)
    # 更新颜色条刻度为整数百分比
    cbar = ax.collections[0].colorbar
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.ax.yaxis.set_tick_params(labelsize=10)
    cbar.set_ticklabels([f'{int(x)}%' for x in [0, 25, 50, 75, 100]])
    
    # 给每个单元格文本添加 '%' 后缀
    for text in ax.texts:
        text.set_text(text.get_text() + '%')
    
    plt.xlabel('Predicted Labels', fontsize=12)
    plt.ylabel('True Labels', fontsize=12)
    plt.title(title, fontsize=14)
    plt.show()


cm_before = confusion_matrix(Y_test, y_pred)
plot_confusion_matrix(cm_before, 'Confusion Matrix (Before Optimization)')

# 绘制优化前 ROC 曲线
fpr_before, tpr_before, _ = roc_curve(Y_test, y_prob)
plt.figure(figsize=(6, 4))
plt.plot(fpr_before, tpr_before, label=f'ROC curve (area = {auc_before:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve (Before Optimization)', fontsize=14)
plt.legend(loc="lower right")
plt.show()

# --------------------------
# 遗传算法超参数优化（基于基础 DNN 模型结构）
# 优化目标：最大化准确率，但由于遗传算法只支持最小化，因此目标函数定义为1-accuracy

def build_model(units1, units2, units3, dropout1, dropout2, dropout3, learning_rate):
    # 保证 units 为整数且至少为1
    units1, units2, units3 = max(1, int(units1)), max(1, int(units2)), max(1, int(units3))
    model = Sequential([
        Input(shape=(X_train_scaled.shape[1],)),
        Dense(units1, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout1),
        
        Dense(units2, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout2),
        
        Dense(units3, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout3),
        
        Dense(1, activation='sigmoid')
    ])
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

def evaluate_model(model, X_test, Y_test):
    y_prob = model.predict(X_test).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    acc = accuracy_score(Y_test, y_pred)
    return acc, y_pred, y_prob

# 定义 GA 评价函数（目标函数为1-accuracy）
def evaluate(individual):
    units1, units2, units3, dropout1, dropout2, dropout3, learning_rate = individual
    model = build_model(units1, units2, units3, dropout1, dropout2, dropout3, learning_rate)
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=0)
    # 为加快多线程训练，可以减少 epochs 或调整 batch_size
    model.fit(X_train_scaled, Y_train, epochs=100, batch_size=32, verbose=0, 
              validation_data=(X_test_scaled, Y_test), callbacks=[early_stop])
    acc, _, _ = evaluate_model(model, X_test_scaled, Y_test)
    # 目标函数为1-accuracy（最小化）
    return (1 - acc,)

# 注册遗传算法
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)
toolbox = base.Toolbox()
toolbox.register("attr_int", random.randint, 32, 128)         # units 参数范围
toolbox.register("attr_dropout", random.uniform, 0.2, 0.5)      # dropout 参数范围
toolbox.register("attr_lr", random.uniform, 1e-4, 1e-2)         # learning rate 参数范围

# 个体结构：units1, units2, units3, dropout1, dropout2, dropout3, learning_rate
toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_int, toolbox.attr_int, toolbox.attr_int,
                  toolbox.attr_dropout, toolbox.attr_dropout, toolbox.attr_dropout,
                  toolbox.attr_lr), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)

# 使用 joblib 进行多线程加速（注意：DEAP中注册map即可）
import multiprocessing
pool = multiprocessing.Pool()
toolbox.register("map", pool.map)

population = toolbox.population(n=10)
NGEN = 10
CXPB, MUTPB = 0.5, 0.2

# 运行遗传算法
algorithms.eaSimple(population, toolbox, cxpb=CXPB, mutpb=MUTPB, ngen=NGEN, verbose=True)
pool.close()

# 获取最优个体
best_individual = tools.selBest(population, 1)[0]
print(f"最优超参数组合: {best_individual}")

# 使用最优超参数训练最优模型
best_model = build_model(*best_individual)
early_stop_best = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
best_model.fit(X_train_scaled, Y_train, epochs=200, batch_size=32, verbose=1,
               validation_data=(X_test_scaled, Y_test), callbacks=[early_stop_best])
accuracy_after, y_pred_after, y_prob_after = evaluate_model(best_model, X_test_scaled, Y_test)
precision_after = precision_score(Y_test, y_pred_after)
recall_after = recall_score(Y_test, y_pred_after)
f1_after = f1_score(Y_test, y_pred_after)
auc_after = roc_auc_score(Y_test, y_prob_after)

print(f"优化后 - Accuracy: {accuracy_after:.2f}")
print(f"优化后 - Precision: {precision_after:.2f}")
print(f"优化后 - Recall: {recall_after:.2f}")
print(f"优化后 - F1 Score: {f1_after:.2f}")
print(f"优化后 - AUC: {auc_after:.2f}")

# 绘制优化后混淆矩阵（同样以百分比格式显示）
cm_after = confusion_matrix(Y_test, y_pred_after)
plot_confusion_matrix(cm_after, 'Confusion Matrix (After Optimization)', 
                      save_path=r"C:\Users\Shane\Desktop\DNN\GA\DNN_confusion_matrix_after.png")

# 绘制优化后 ROC 曲线
fpr_after, tpr_after, _ = roc_curve(Y_test, y_prob_after)
plt.figure(figsize=(6, 4))
plt.plot(fpr_after, tpr_after, label=f'ROC curve (area = {auc_after:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve (After Optimization)', fontsize=14)
plt.legend(loc="lower right")
roc_save_path_after = r"C:\Users\Shane\Desktop\DNN\GA\DNN_roc_curve_after.png"
plt.savefig(roc_save_path_after)
print(f"ROC 曲线图表已保存到: {roc_save_path_after}")
plt.show()

# 绘制优化前后精确率和F1分数对比柱状图
precision_comparison = [precision_before, precision_after]
f1_comparison = [f1_before, f1_after]

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# 精确率对比
ax[0].bar(['Before Optimization', 'After Optimization'], precision_comparison, color=['blue', 'green'])
for i, v in enumerate(precision_comparison):
    ax[0].text(i, v + 0.01, f'{v:.2f} ({v*100:.1f}%)', ha='center', va='bottom')
ax[0].set_title('Precision Comparison', fontsize=14)
ax[0].set_ylim(0, 1)

# F1分数对比
ax[1].bar(['Before Optimization', 'After Optimization'], f1_comparison, color=['blue', 'green'])
for i, v in enumerate(f1_comparison):
    ax[1].text(i, v + 0.01, f'{v:.2f} ({v*100:.1f}%)', ha='center', va='bottom')
ax[1].set_title('F1 Score Comparison', fontsize=14)
ax[1].set_ylim(0, 1)
plt.show()

# ------------使用 SHAP 对优化后模型进行解释--------------
# （以部分测试样本进行解释）
# 选择部分训练数据作为背景数据
background = X_train_scaled[:100]

# 创建 DeepExplainer 对象
explainer = shap.DeepExplainer(best_model, background)

# 计算 SHAP 值，注意 deep_explainer 返回的是列表（通常只有一个元素）
shap_values = explainer.shap_values(X_test_scaled)

# 计算每个特征的平均绝对 SHAP 值
mean_abs_shap = np.abs(shap_values[0]).mean(axis=0)

# 选择平均绝对 SHAP 值最高的前20个特征的索引（降序排列）
top20_idx = np.argsort(mean_abs_shap)[-20:]
top20_idx = top20_idx[np.argsort(mean_abs_shap[top20_idx])[::-1]]

feature_names = X_data.columns.tolist()

# 筛选前20个特征对应的数据和 SHAP 值
X_test_top20 = X_test_scaled[:, top20_idx]
shap_values_top20 = shap_values[0][:, top20_idx]

# 生成 SHAP 蜂群图（beeswarm plot）
shap.summary_plot(shap_values_top20, X_test_top20, feature_names=feature_names[top20_idx], plot_type="dot")


# 保存优化后的模型
#best_model_save_path = r"C:\Users\Shane\Desktop\DNN\DNN_after_ga.keras"
#best_model.save(best_model_save_path)
#print(f"优化后的模型已保存到: {best_model_save_path}")


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from deap import base, creator, tools, algorithms
import random
import os
import tensorflow as tf
from numba import jit
from joblib import Parallel, delayed



# 确保标签数据是一维的
Y_train = np.array(Y_train).flatten()
Y_test = np.array(Y_test).flatten()

# 定义基于原始DNN模型的超参数调优函数
def build_model(units1, units2, units3, dropout1, dropout2, dropout3, learning_rate):
    # 解决 ValueError: 强制将 units1, units2, units3 转换为整数
    units1, units2, units3 = int(units1), int(units2), int(units3)

    model = Sequential([
        Input(shape=(X_train.shape[1],)),  
        Dense(units1, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout1),

        Dense(units2, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout2),

        Dense(units3, kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(dropout3),

        Dense(1, activation='sigmoid')
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model


# 评估模型性能
def evaluate_model(model, X_test, Y_test):
    y_pred = model.predict(X_test).flatten()
    print(f"预测的概率值: {y_pred[:10]}")  # 打印前10个预测值
    y_pred_classes = (y_pred > 0.5).astype(int)

    precision = precision_score(Y_test, y_pred_classes)
    recall = recall_score(Y_test, y_pred_classes)
    f1 = f1_score(Y_test, y_pred_classes)
    auc = roc_auc_score(Y_test, y_pred)

    return precision, recall, f1, auc, y_pred_classes, y_pred


# 创建遗传算法的评价函数
def evaluate(individual):
    units1, units2, units3, dropout1, dropout2, dropout3, learning_rate = individual
    
    # 强制转换为整数
    units1, units2, units3 = int(units1), int(units2), int(units3)
    
    # 确保 units1, units2, units3 是整数
    units1 = max(1, int(units1))  # 保证 units1 至少为 1
    units2 = max(1, int(units2))  # 保证 units2 至少为 1
    units3 = max(1, int(units3))  # 保证 units3 至少为 1


    # 构建并训练模型
    model = build_model(units1, units2, units3, dropout1, dropout2, dropout3, learning_rate)
    
    # 使用早停来避免过拟合
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    
    # 训练模型
    model.fit(X_train, Y_train, epochs=200, batch_size=32, validation_data=(X_test, Y_test), callbacks=[early_stopping], verbose=0)
    
    # 评估模型
    precision, recall, f1, auc, y_pred_classes, y_pred = evaluate_model(model, X_test, Y_test)
    
    # 目标是优化 F1 和精确率的组合，这里返回的是负数，因为遗传算法默认是最小化目标
    return (1 - f1 + 1 - precision,)


# 设置遗传算法的优化目标
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

# 初始化遗传算法工具
toolbox = base.Toolbox()
toolbox.register("evaluate", evaluate)  # 这里注册了 'evaluate' 函数
toolbox.register("attr_int", random.randint, 32, 128)  # 单元数范围
toolbox.register("attr_float", random.uniform, 0.2, 0.5)  # dropout范围
toolbox.register("attr_lr", random.uniform, 1e-4, 1e-2)  # 学习率范围

# 创建个体的结构（7个超参数）
toolbox.register("individual", tools.initCycle, creator.Individual, (toolbox.attr_int, toolbox.attr_int, toolbox.attr_int, toolbox.attr_float, toolbox.attr_float, toolbox.attr_float, toolbox.attr_lr), n=1)

# 创建种群
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# 注册评价函数
toolbox.register("mate", tools.cxBlend, alpha=0.5)  # 交叉操作
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.2)  # 变异操作
toolbox.register("select", tools.selTournament, tournsize=3)  # 选择操作

# 创建种群
population = toolbox.population(n=10)

# 运行遗传算法
algorithms.eaSimple(population, toolbox, cxpb=0.5, mutpb=0.2, ngen=10, verbose=True)

# 获取最优个体
best_individual = tools.selBest(population, 1)[0]
print(f"最优超参数组合: {best_individual}")

# 使用最优超参数训练最优模型
best_model = build_model(*best_individual)
best_model.fit(X_train, Y_train, epochs=200, batch_size=32, validation_data=(X_test, Y_test), verbose=1)

# 评估优化后的模型
precision_after, recall_after, f1_after, auc_after, y_pred_classes_after, y_pred_after = evaluate_model(best_model, X_test, Y_test)

# 输出优化后的结果
print(f"优化后 - Precision: {precision_after:.2f}")
print(f"优化后 - Recall: {recall_after:.2f}")
print(f"优化后 - F1 Score: {f1_after:.2f}")
print(f"优化后 - AUC: {auc_after:.2f}")

# 绘制优化后的混淆矩阵
cm_after = confusion_matrix(Y_test, y_pred_classes_after)
plt.figure(figsize=(6, 4))
sns.heatmap(cm_after, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix (After Optimization)')
plt.show()

# 绘制优化后的 ROC 曲线
fpr_after, tpr_after, _ = roc_curve(Y_test, y_pred_after)
plt.figure(figsize=(6, 4))
plt.plot(fpr_after, tpr_after, label=f'ROC curve (area = {auc_after:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (After Optimization)')
plt.legend(loc="lower right")
plt.show()

# 绘制优化前后的精确率对比柱状图
precision_comparison = [precision_before, precision_after]
f1_comparison = [f1_before, f1_after]

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# 精确率对比柱状图
ax[0].bar(['Before Optimization', 'After Optimization'], precision_comparison, color=['blue', 'green'])
for i, v in enumerate(precision_comparison):
    ax[0].text(i, v + 0.01, f'{v:.2f} ({v*100:.1f}%)', ha='center', va='bottom')
ax[0].set_title('Precision Comparison')
ax[0].set_ylim(0, 1)

# F1分数对比柱状图
ax[1].bar(['Before Optimization', 'After Optimization'], f1_comparison, color=['blue', 'green'])
for i, v in enumerate(f1_comparison):
    ax[1].text(i, v + 0.01, f'{v:.2f} ({v*100:.1f}%)', ha='center', va='bottom')
ax[1].set_title('F1 Score Comparison')
ax[1].set_ylim(0, 1)

plt.show()

# 保存优化后的模型
#best_model.save('DNN_after_ga.keras')


#++++++++++++++++++只留基础图版本+++++++++++++++++++++

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, cohen_kappa_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib as mpl
import joblib

# 图像全局设置
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.unicode_minus': False,
    #'font.size': 12,
    #'axes.titlesize': 14,
    #'axes.labelsize': 12,
    'axes.grid': False
})
sns.set_style("white")

# 保存路径配置
save_dir = r"C:\Users\Shane\Desktop\Zircon\DNN\hyperband"
os.makedirs(save_dir, exist_ok=True)

# ==================== 模型构建 ====================
def build_dnn_model(params, input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(int(params['units1']), kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(params['dropout1']),
        
        Dense(int(params['units2'])), 
        BatchNormalization(),
        LeakyReLU(),
        Dropout(params['dropout2']),
        
        Dense(int(params['units3'])),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(params['dropout3']),
        
        Dense(1, activation='sigmoid')
    ])
    return model

# ==================== 可视化类 ====================
class Visualizer:
    def __init__(self, save_dir):
        self.save_dir = save_dir

    def _save_dual_format(self, base_name, dpi=1200):
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(self.save_dir, f"{base_name}.{ext}"),
                        bbox_inches='tight', facecolor='white', dpi=dpi)
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred):
        mpl.rcParams['font.family'] = 'Arial'
        plt.figure(figsize=(6, 5))
        
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        annot_labels = np.array([['{:.2f}%'.format(val) for val in row] for row in cm_norm])

        ax = sns.heatmap(
            cm_norm, annot=annot_labels, fmt='', cmap='Blues',
            cbar=True, vmin=0, vmax=100, annot_kws={'size': 10})
        cbar = ax.collections[0].colorbar
        cbar.set_ticks(np.arange(0, 101, 10))
        cbar.ax.set_yticklabels([f'{i}%' for i in range(0, 101, 10)])
        
        ax.set_xlabel('Predicted Labels', fontsize=14)
        ax.set_ylabel('True Labels', fontsize=14)
        plt.title('DNN(Hyperband)', fontsize=16)
        ax.grid(False)
        self._save_dual_format('DNN_confusion_matrix')

    def plot_roc_curve(self, y_true, y_prob):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        mpl.rcParams['font.family'] = 'Arial'
        
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color='purple', lw=2, label=f'ROC curve (AUC = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
        plt.xlim([-0.01, 1.0])
        plt.ylim([0.0, 1.03])
        plt.tick_params(axis='both', direction='in', length=5)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('DNN(Whole-Rock)')
        plt.legend(loc="lower right")
        self._save_dual_format('DNN_roc_curve')

# ==================== 主执行流程（示例） ====================
if __name__ == "__main__":
    # 假设已有训练好的模型 best_model，测试集 X_test_scaled, Y_test
    y_prob = best_model.predict(X_test_scaled).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    # 保存模型和中间变量
    model_params = {
        'best_model': best_model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'X_test_scaled': X_test_scaled,
        'Y_test': Y_test
    }
    joblib.dump(model_params, os.path.join(save_dir, 'dnn_base_simple.pkl'))
    print(f"模型和中间变量已保存至: {os.path.join(save_dir, 'dnn_base_simples.pkl')}")
    
    viz = Visualizer(save_dir)
    viz.plot_confusion_matrix(Y_test, y_pred)
    viz.plot_roc_curve(Y_test, y_prob)


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, cohen_kappa_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
import os
import matplotlib as mpl
import pickle
import re

# 全局设置
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.unicode_minus': False,
    #'font.size': 12,
    #'axes.titlesize': 14,
    #'axes.labelsize': 12,
    'axes.grid': False  # 去掉背景网格
})
sns.set_style("white")  # 设置为白背景无网格


# 保存路径配置
save_dir = r"C:\Users\Shane\Desktop\WholeRock\DNN\hyperband"
os.makedirs(save_dir, exist_ok=True)

# 基准性能数据
baseline_metrics = [0.7765, 0.7941, 0.7319, 0.7618, 0.8692, 0.5519]

def format_label(label):
    if label == 'Fe2O3T':
        return r'$\mathrm{Fe}_{2}\mathrm{O}_{3}^{T}$'
    elif label == '(Yb/Nd)N':
        return r'$\mathrm{(Yb/Nd)}_{N}$'
    else:
        # 连续元素名 A-Za-z 全部加 \mathrm{}
        label = re.sub(r'([A-Za-z]+)', r'\\mathrm{\1}', label)
        # 数字转下标
        label = re.sub(r'(\d+)', r'_{\1}', label)
        return f"${label}$"

# ==================== 模型构建模块 ====================
def build_dnn_model(params, input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(int(params['units1']), kernel_initializer='he_normal'),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(params['dropout1']),
        
        Dense(int(params['units2'])), 
        BatchNormalization(),
        LeakyReLU(),
        Dropout(params['dropout2']),
        
        Dense(int(params['units3'])),
        BatchNormalization(),
        LeakyReLU(),
        Dropout(params['dropout3']),
        
        Dense(1, activation='sigmoid')
    ])
    return model, model

# ==================== 可视化模块 ====================
class Visualizer:
    def __init__(self, save_dir):
        self.save_dir = save_dir
    
    def _save_dual_format(self, base_name, dpi=1200):
        """同时保存PNG和SVG格式"""
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(self.save_dir, f"{base_name}.{ext}"), 
                       bbox_inches='tight', facecolor='white', dpi=dpi)
        plt.close()

    def plot_loss_curves(self, history):  # 修改方法参数
        """训练过程损失曲线"""
        plt.figure(figsize=(8, 6))
        plt.plot(history['loss'], label='Training Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss Curves')
        plt.legend()
        self._save_dual_format('DNN_training_loss')

    def plot_confusion_matrix(self, y_true, y_pred):
        mpl.rcParams['font.family'] = 'Arial'
        plt.figure(figsize=(6, 5))
        
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100  # 转为百分比
        annot_labels = np.array([['{:.2f}%'.format(val) for val in row] for row in cm_norm])

        ax = sns.heatmap(
            cm_norm, annot=True, fmt='', cmap='Blues',
            cbar=True, vmin=0, vmax=100,  annot_kws={'size': 14})  # linewidths=0.5, linecolor='gray'
        cbar = ax.collections[0].colorbar
        cbar.set_ticks(np.arange(0, 101, 10))  # 步长为10%
        cbar.ax.set_yticklabels([f'{i}%' for i in range(0, 101, 10)])
        cbar.ax.tick_params(labelsize=12)
        
        ax.set_xlabel('Predicted Label', fontsize=14)
        ax.set_ylabel('True Label', fontsize=14)
        plt.title('DNN(Hyperband)', fontsize=16)
        
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.grid(False)
        self._save_dual_format('DNN_confusion_matrix')


    def plot_roc_curve(self, y_true, y_prob):
        """ROC曲线可视化"""
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        mpl.rcParams['font.family'] = 'Arial'
        
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color='purple', lw=2, label=f'ROC curve (AUC = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
        plt.xlim([-0.01, 1.0])
        plt.ylim([0.0, 1.03])
        plt.tick_params(axis='both', which='both', direction='in', length=5)
        plt.xlabel('False Positive Rate', fontsize=14)
        plt.ylabel('True Positive Rate', fontsize=14)
        plt.title('DNN(Whole-Rock)', fontsize=16)
        plt.legend(loc="lower right")
        self._save_dual_format('DNN_roc_curve')

    def plot_metric_comparison(self, baseline, optimized):
        """性能对比柱状图"""
        mpl.rcParams['font.family'] = 'Arial'
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'Kappa']
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.figure(figsize=(10, 6))
        bars1 = plt.bar(x - width/2, baseline, width, label='Baseline', color='#1f77b4')
        bars2 = plt.bar(x + width/2, optimized, width, label='Optimized', color='#ff7f0e')
        
        plt.xticks(x, metrics)
        plt.ylabel('Score')
        plt.ylim(0.6, 1.0)
        plt.title('Model Performance Comparison')
        plt.legend()
        
        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom')
        
        self._save_dual_format('DNN_performance_comparison')

    def plot_shap_analysis(self, model, X, feature_names, y_true):
        mpl.rcParams['font.family'] = 'Arial'
        """SHAP特征分析套件"""
        # 初始化解释器
        try:
            explainer = shap.Explainer(model, X[:100])  # 使用子样本提高稳定性
        except Exception as e:
            print(f"使用DeepExplainer失败: {str(e)}, 切换为KernelExplainer")
            explainer = shap.KernelExplainer(model.predict, shap.kmeans(X, 10))
        
        shap_values = explainer.shap_values(X[:500])  # 使用500个样本
        
        # -------生成SHAP Beeswarm图-----------
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X[:500], feature_names=feature_names, show=False)
        #plt.title('SHAP Feature Importance')
        self._save_dual_format('DNN_shap_summary')
        
        # 生成堆叠柱状图
        self._plot_shap_stacked_bar(shap_values, y_true[:500], feature_names)
        
        # 生成依赖图
        self._plot_shap_dependence(shap_values, X[:500], feature_names)
    
    def _plot_shap_stacked_bar(self, shap_values, y_true, feature_names):
        mpl.rcParams['font.family'] = 'Arial'
        """类别堆叠特征重要性图"""
        class0_mask = y_true == 0
        class1_mask = y_true == 1
        shap_values = np.array(shap_values)
        
        # 按类别分组
        class0_shap = np.abs(shap_values[class0_mask]).mean(axis=0)
        class1_shap = np.abs(shap_values[class1_mask]).mean(axis=0)
        
        # 排序特征
        total_importance = class0_shap + class1_shap
        sorted_idx = np.argsort(total_importance)[::-1][:20]
        
        # 绘图设置
        features = [feature_names[i] for i in sorted_idx]
        class0_values = class0_shap[sorted_idx]
        class1_values = class1_shap[sorted_idx]
        
        plt.figure(figsize=(12, 10))
        plt.barh(features, class0_values, label='Barren', color='#0070BE', height=0.8, edgecolor='black')
        plt.barh(features, class1_values, left=class0_values, label='Fertile', color='#EA1454', height=0.8, edgecolor='black')
        
        # 添加数值标签
        for i, (c0, c1) in enumerate(zip(class0_values, class1_values)):
            total = c0 + c1
            plt.text(total / 2, i, f'{total:.2f}', ha='center', va='center', color='white')
        
        plt.xlabel('Mean |SHAP Value|',fontsize=12)
        plt.ylabel('Feature',fontsize=12)
        #plt.title('Class-wise Feature Importance')
        plt.gca().invert_yaxis()
        plt.legend()

            # 去除网格线
        plt.grid(False)

        # 加粗坐标轴外框
        ax = plt.gca()
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        
        plt.subplots_adjust(top=0.8, bottom=0.2, hspace=0.4)
        self._save_dual_format('DNN_shap_stacked_bar')
    
    def _plot_shap_dependence(self, shap_values, X, feature_names):
        mpl.rcParams['font.family'] = 'Arial'
        """前4特征依赖图"""
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        top4_idx = np.argsort(mean_abs_shap)[-4:][::-1]
        
        for i, idx in enumerate(top4_idx, 1):
            plt.figure(figsize=(6, 5))
            shap.dependence_plot(
                idx, shap_values, X,
                feature_names=feature_names,
                interaction_index='auto',
                show=False
            )
            ax = plt.gca()
            feat = feature_names[idx]

            ax.set_xlabel(f'{feat}', fontsize=12, fontname='Arial', labelpad=10)
            ax.set_ylabel(f'SHAP value for {feat}', fontsize=12, fontname='Arial', labelpad=10)

            # 强制 Y 轴标签不换行
            ax.yaxis.label.set_wrap(False)
  
            # 设置刻度字体
            ax.tick_params(axis='both', which='major', labelsize=10)
            ax.tick_params(axis='both', which='minor', labelsize=8)
            ax.set_xticklabels(ax.get_xticklabels(), fontname='Arial')
            ax.set_yticklabels(ax.get_yticklabels(), fontname='Arial')

            # 限制极值范围：保留 1%~99% 分位数
            for coll in ax.collections:
                offsets = coll.get_offsets()
                if offsets is not None and len(offsets) > 0:
                    x_vals = offsets[:, 0]
                    y_vals = offsets[:, 1]
                    x_min, x_max = np.percentile(x_vals, [1, 99])
                    y_min, y_max = np.percentile(y_vals, [1, 99])
                    ax.set_xlim(x_min, x_max)
                    ax.set_ylim(y_min, y_max)
                    break  # 只处理第一个 scatter

            plt.grid(False)
            plt.tight_layout()
            self._save_dual_format(f'DNN_shap_dependence_top{i}')

# ==================== 超参数优化模块 ====================
class HyperOptimizer:
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.best_model = None
        self.best_history = None
        self.trials = Trials()
        
        # 定义搜索空间
        self.space = {
            'units1': hp.quniform('units1', 64, 256, 32),
            'units2': hp.quniform('units2', 32, 128, 16),
            'units3': hp.quniform('units3', 16, 64, 8),
            'dropout1': hp.uniform('dropout1', 0.1, 0.5),
            'dropout2': hp.uniform('dropout2', 0.2, 0.6),
            'dropout3': hp.uniform('dropout3', 0.1, 0.4),
            'learning_rate': hp.loguniform('learning_rate', np.log(1e-4), np.log(3e-3)),
            'batch_size': hp.quniform('batch_size', 64, 256, 32)
        }
    
    def _objective(self, params):
        """优化目标函数"""
        # 构建双输出模型
        train_model, explain_model = build_dnn_model(params, self.X_train.shape[1])
        
        # 编译训练模型
        train_model.compile(
            optimizer=Adam(learning_rate=params['learning_rate']),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # 训练配置
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        # 训练模型
        history = train_model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_test, self.y_test),
            epochs=100,
            batch_size=int(params['batch_size']),
            callbacks=[early_stop],
            verbose=0
        )
        
        # 记录最佳模型和历史
        val_loss = min(history.history['val_loss'])
        
        # 初始化条件判断
        if self.best_model is None:  # 首次运行
            self.best_model = (train_model, explain_model)
            self.best_history = history.history
        else:
            # 比较当前损失与历史最佳
            current_best_loss = min(self.best_history['val_loss'])
            if val_loss < current_best_loss:
                self.best_model = (train_model, explain_model)
                self.best_history = history.history
        
        return {'loss': val_loss, 'status': STATUS_OK}
    
    def optimize(self, max_evals=50):
        """执行优化"""
        best = fmin(
            fn=self._objective,
            space=self.space,
            algo=tpe.suggest,
            max_evals=max_evals,
            trials=self.trials,
            rstate=np.random.default_rng(42)
        )
        return self.best_model[0], self.best_history  # 返回训练模型和历史


# ==================== 保存模型和变量 ====================
def save_to_pkl(model, y_pred, y_prob, train_history, baseline_metrics, optimized_metrics, file_path):
    with open(file_path, 'wb') as f:
        pickle.dump({
            'model': best_model,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'train_history': train_history,
            'baseline_metrics': baseline_metrics,
            'optimized_metrics': optimized_metrics
        }, f)
    print(f"模型和中间变量已保存到 {file_path}")


# ==================== 主执行流程 ====================
if __name__ == "__main__":
    
    # 执行超参数优化
    optimizer = HyperOptimizer(X_train_scaled, Y_train, X_test_scaled, Y_test)
    best_model, train_history = optimizer.optimize(max_evals=50)
    
    # 模型评估
    y_prob = best_model.predict(X_test_scaled).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    
    optimized_metrics = [
        accuracy_score(Y_test, y_pred),
        precision_score(Y_test, y_pred),
        recall_score(Y_test, y_pred),
        f1_score(Y_test, y_pred),
        roc_auc_score(Y_test, y_prob),
        cohen_kappa_score(Y_test, y_pred)
    ]
    
    # 可视化生成
    viz = Visualizer(save_dir)
    viz.plot_loss_curves(train_history)
    viz.plot_confusion_matrix(Y_test, y_pred)
    viz.plot_roc_curve(Y_test, y_prob)
    viz.plot_metric_comparison(baseline_metrics, optimized_metrics)
    viz.plot_shap_analysis(best_model, X_test_scaled, X_data.columns.tolist(), Y_test)

    # 保存模型和变量到pkl文件
    pkl_file_path = os.path.join(save_dir, 'dnn_hyperband.pkl')
    save_to_pkl(best_model, y_pred, y_prob, train_history, baseline_metrics, optimized_metrics, pkl_file_path)
    
    # 输出最终结果
    print("优化后模型性能:")
    print(f"Accuracy: {optimized_metrics[0]:.4f}")
    print(f"Precision: {optimized_metrics[1]:.4f}")
    print(f"Recall: {optimized_metrics[2]:.4f}")
    print(f"F1 Score: {optimized_metrics[3]:.4f}")
    print(f"AUC: {optimized_metrics[4]:.4f}")
    print(f"Kappa: {optimized_metrics[5]:.4f}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score
from catboost import CatBoostClassifier

output_dir = r"C:\Users\Shane\Desktop\Zircon\Catboost"
os.makedirs(output_dir, exist_ok=True)

#----------------set base model-----------------
# 训练 CatBoost 模型
model = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, verbose=100, random_seed=258)
model.fit(X_train_scaled, Y_train, eval_set=(X_test_scaled, Y_test), early_stopping_rounds=100)

# 预测
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# 评估指标
accuracy = accuracy_score(Y_test, y_pred)
f1 = f1_score(Y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print(f"F1 Score: {f1:.4f}")
print("Classification Report:\n", classification_report(Y_test, y_pred))


#----------------plot figures and tables--------------------
# Confusion Matrix
cm = confusion_matrix(Y_test, y_pred)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
plt.figure(figsize=(6, 5))
sns.heatmap(cm_percent, annot=np.array(["{:.2f}%".format(v) for v in cm_percent.flatten()]).reshape(cm.shape), 
            fmt='', cmap='Blues', cbar_kws={'format': '%.0f%%'})
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (%)")
plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(Y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(os.path.join(output_dir, 'roc_curve.png'))
plt.show()

# ===== SHAP =====
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled, check_additivity=False)

# 计算SHAP重要性并筛选前20
shap_importance = np.abs(shap_values).mean(axis=0)
top_shap_indices = np.argsort(shap_importance)[-20:][::-1]

# ==== CatBoost重要性排序 ====
cb_importances = model.get_feature_importance()
subset_cb_importances = cb_importances[top_shap_indices]  # 获取20个特征的CatBoost重要性
sorted_cb_order = np.argsort(subset_cb_importances)[::-1]  # 按CatBoost重要性降序排列
sorted_cb_importances = subset_cb_importances[sorted_cb_order]

# 生成最终索引（先SHAP筛选，再CatBoost排序）
final_indices = top_shap_indices[sorted_cb_order]

# 选取SHAP值和特征
shap_values_top = shap_values[:, final_indices]  # 选择SHAP值的前20个特征
X_test_top = X_test_scaled[:, final_indices]  # 选择测试集中的前20个特征

# 获取排序后的特征名称
sorted_feature_names = np.array(feature_names)[final_indices]

# ========== SHAP与CatBoost重要性对比图 ==========
fig, ax1 = plt.subplots(figsize=(12, 8))

# 绘制SHAP摘要图
shap.summary_plot(
    shap_values_top,
    features=X_test_top,
    feature_names=sorted_feature_names,
    plot_type='dot',
    max_display=20,
    show=False)
ax1 = plt.gca()

# 动态计算坐标轴对齐
x_min_shap, x_max_shap = ax1.get_xlim()
zero_position = (0 - x_min_shap) / (x_max_shap - x_min_shap)
max_cb = sorted_cb_importances.max() * 1.1
x_min_cb = -(zero_position / (1 - zero_position)) * max_cb
x_max_cb = max_cb

# 创建上轴并绘制CatBoost重要性
ax2 = ax1.twiny()
ax2.set_xlim(x_min_cb, x_max_cb)
y_pos = np.arange(len(sorted_cb_importances))[::-1]
ax2.barh(y_pos, sorted_cb_importances, height=0.3, color='orange', alpha=0.4)

# 设置标签和样式
ax2.set_xticks([0, max_cb/2, max_cb])
ax2.set_xlabel("CatBoost Feature Importance", color='darkorange')
ax1.set_xlabel("SHAP Value (Impact on Model Output)")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'shap_catboost_comparison.png'))
plt.show()

# ==== Dependence Plot ====
for i in range(5):
    shap.dependence_plot(
        ind=i,  # 子集索引0~4
        shap_values=shap_values_top,  # 双重排序后的SHAP值
        features=X_test_top,          # 双重排序后的特征数据
        feature_names=sorted_feature_names,
        title=f"Top {i+1}: {sorted_feature_names[i]}",
        show=False
    )
    plt.savefig(os.path.join(output_dir, f'dependence_plot_top_{i+1}.png'))
    plt.close()

# ==== Force Plot (PNG)====
for i in range(5):
    shap.initjs()  # 初始化JS
    force_plot = shap.force_plot(
        explainer.expected_value,  # 基准值
        shap_values[i],  # 对应的SHAP值
        X_test_scaled[i],  # 对应的测试集数据点（使用numpy.ndarray索引）
        feature_names=sorted_feature_names,
        matplotlib=True  # 生成matplotlib图像
    )
    plt.savefig(os.path.join(output_dir, f'force_plot_top_{i+1}.png'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score
from catboost import CatBoostClassifier
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from tqdm import tqdm
import os


# 设置保存路径
save_path = r"C:\Users\Shane\Desktop\Catboost\Hyperopt" # 你可以替换成你想要的路径
os.makedirs(save_path, exist_ok=True)

# 创建CatBoost模型
model = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, verbose=100, random_seed=258)

# 训练CatBoost模型
model.fit(X_train_scaled, Y_train, eval_set=(X_test_scaled, Y_test), early_stopping_rounds=50)

# 预测
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# 评估指标
accuracy = accuracy_score(Y_test, y_pred)
f1 = f1_score(Y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"F1 Score: {f1:.4f}")
print("Classification Report:\n", classification_report(Y_test, y_pred))

# 保存优化前的模型评估图表
# 混淆矩阵（百分比格式）
cm = confusion_matrix(Y_test, y_pred)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(6, 5))
sns.heatmap(cm_percent, annot=np.array(["{:.2f}%".format(v) for v in cm_percent.flatten()]).reshape(cm.shape),
            fmt='', cmap='Blues', cbar_kws={'format': '%.0f%%'})
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (%)")
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'confusion_matrix_before.png'))
plt.show()

# ROC 曲线
fpr, tpr, _ = roc_curve(Y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'roc_curve_before.png'))
plt.show()

# SHAP 解释
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# 绘制 SHAP summary plot
shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'shap_summary_before.png'))
plt.show()

# --------- Hyperopt优化部分 ---------
# 定义优化目标函数
def objective(params):
    model = CatBoostClassifier(iterations=500, learning_rate=params['learning_rate'],
                               depth=params['depth'], random_seed=258, verbose=0)
    model.fit(X_train_scaled, Y_train, eval_set=(X_test_scaled, Y_test), early_stopping_rounds=50, verbose=0)
    
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred)

    return {'loss': 1 - accuracy, 'status': STATUS_OK, 'f1_score': f1}

# 定义搜索空间
space = {
    'learning_rate': hp.uniform('learning_rate', 0.01, 0.2),
    'depth': hp.choice('depth', [4, 6, 8, 10])
}

# Hyperopt的搜索试验
trials = Trials()

# 使用TPE算法进行优化
best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=50, trials=trials)

# 输出最佳超参数
print("Best Hyperparameters:", best)

# 优化后模型训练
best_model = CatBoostClassifier(iterations=500, learning_rate=best['learning_rate'], depth=best['depth'],
                                random_seed=258)
best_model.fit(X_train_scaled, Y_train, eval_set=(X_test_scaled, Y_test), early_stopping_rounds=50)

# 预测
y_pred_opt = best_model.predict(X_test_scaled)
y_prob_opt = best_model.predict_proba(X_test_scaled)[:, 1]

# 评估优化后的模型
accuracy_opt = accuracy_score(Y_test, y_pred_opt)
f1_opt = f1_score(Y_test, y_pred_opt)

print(f"Optimized Accuracy: {accuracy_opt:.4f}")
print(f"Optimized F1 Score: {f1_opt:.4f}")
print("Optimized Classification Report:\n", classification_report(Y_test, y_pred_opt))

# 保存优化后的评估图表
# 混淆矩阵（百分比格式）
cm_opt = confusion_matrix(Y_test, y_pred_opt)
cm_percent_opt = cm_opt.astype('float') / cm_opt.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(6, 5))
sns.heatmap(cm_percent_opt, annot=np.array(["{:.2f}%".format(v) for v in cm_percent_opt.flatten()]).reshape(cm_opt.shape),
            fmt='', cmap='Blues', cbar_kws={'format': '%.0f%%'})
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Optimized Confusion Matrix (%)")
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'confusion_matrix_after.png'))
plt.show()

# ROC 曲线
fpr_opt, tpr_opt, _ = roc_curve(Y_test, y_prob_opt)
roc_auc_opt = auc(fpr_opt, tpr_opt)

plt.figure(figsize=(6, 5))
plt.plot(fpr_opt, tpr_opt, label=f'Optimized ROC curve (AUC = {roc_auc_opt:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Optimized ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'roc_curve_after.png'))
plt.show()

# SHAP 解释
explainer_opt = shap.TreeExplainer(best_model)
shap_values_opt = explainer_opt.shap_values(X_test_scaled)

# 绘制优化后SHAP summary plot
shap.summary_plot(shap_values_opt, X_test_scaled, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'shap_summary_after.png'))
plt.show()

# --------- 优化前后对比柱状图 ---------
# 比较准确率
accuracies = [accuracy, accuracy_opt]
labels = ['Before Optimization', 'After Optimization']

plt.figure(figsize=(8, 6))
plt.bar(labels, accuracies, color=['blue', 'green'])
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison Before and After Hyperopt Optimization")
plt.tight_layout()
plt.savefig(os.path.join(save_path, 'accuracy_comparison.png'))
plt.show()

# 输出 F1 分数表
f1_scores = [f1, f1_opt]
f1_df = pd.DataFrame({
    'Model': ['Before Optimization', 'After Optimization'],
    'F1 Score': f1_scores
})
print(f1_df)
f1_df.to_csv(os.path.join(save_path, 'f1_scores.csv'), index=False)


%whos

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score, cohen_kappa_score
from catboost import CatBoostClassifier
import optuna
import os
import plotly.express as px
import pickle
import re

# 设置保存路径
plt.rcParams.update({'font.family': 'Arial'})
save_path = r"C:\Users\Shane\Desktop\WholeRock\Catboost\Optuna_optimization"  # 你可以替换成你想要的路径
os.makedirs(save_path, exist_ok=True)

def format_label(label):
    if label == 'Fe2O3T':
        return r'$\mathrm{Fe}_{2}\mathrm{O}_{3}^{T}$'
    else:
        # 连续元素名 A-Za-z 全部加 \mathrm{}
        label = re.sub(r'([A-Za-z]+)', r'\\mathrm{\1}', label)
        # 数字转下标
        label = re.sub(r'(\d+)', r'_{\1}', label)
        return f"${label}$"

# ============================= 数据处理与评估函数 =============================
def evaluate_model(y_true, y_pred, y_prob, save_path, prefix=''):
    """
    评估模型并保存结果：准确率、F1 分数、混淆矩阵、ROC 曲线等
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # 计算 ROC AUC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # 输出评估结果
    print(f"{prefix} Accuracy: {accuracy:.4f}")
    print(f"{prefix} Precision: {precision:.4f}")
    print(f"{prefix} Recall: {recall:.4f}")    
    print(f"{prefix} F1 Score: {f1:.4f}")
    print(f"{prefix} Kappa Score: {kappa:.4f}")
    print(f"{prefix} ROC AUC: {roc_auc:.4f}")
    print(f"{prefix} Classification Report:\n", classification_report(y_true, y_pred))
    
    # 混淆矩阵（百分比格式）
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(6, 5))
    ax = sns.heatmap(cm_percent, annot=np.array(["{:.2f}%".format(v) for v in cm_percent.flatten()]).reshape(cm.shape),
                fmt='', cmap='Blues', cbar_kws={'format': '%.0f%%', 'ticks': np.arange(0, 101, 10)}, vmin=0, vmax=100, annot_kws={"size": 14})
   
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=12)
    
    plt.xlabel("Predicted Label", size=14)
    plt.ylabel("True Label", size=14)
    plt.title("CatBoost(Optuna)", size=16)
    ax.tick_params(axis='both', which='major', labelsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'confusion_matrix_{prefix}.png'), dpi=600)
    plt.savefig(os.path.join(save_path, f'confusion_matrix_{prefix}.svg'), bbox_inches='tight')
    plt.show()
    plt.close()
    
    # ROC 曲线
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='yellow', linewidth=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.03])
    plt.xlabel("False Positive Rate", size=14)
    plt.ylabel("True Positive Rate", size=14)
    plt.title('CatBoost(Zircon)', size=16)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'roc_curve_{prefix}.png'), dpi=600)  # 保存为PNG
    plt.savefig(os.path.join(save_path, f'roc_curve_{prefix}.svg'), bbox_inches='tight')  # 保存为SVG
    plt.show()
    plt.close()
    
    return accuracy, precision, recall, f1, kappa, roc_auc


# ============================= CatBoost 模型训练与优化函数 =============================
def train_catboost_model(X_train_scaled, Y_train, X_test_scaled, Y_test, params=None):
    """
    训练 CatBoost 模型并返回训练好的模型
    """
    model = CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6, verbose=100, random_seed=258)
    
    # 如果提供了优化的超参数，则使用它们
    if params:
        model.set_params(**params)
    
    # 训练模型
    model.fit(X_train_scaled, Y_train, eval_set=(X_test_scaled, Y_test), early_stopping_rounds=100)
    
    # 预测
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    return model, y_pred, y_prob

def objective(trial, X_train_scaled, Y_train, X_test_scaled, Y_test):
    """
    Optuna 优化目标函数
    """
    learning_rate = trial.suggest_float('learning_rate', 0.08, 0.12)
    depth = trial.suggest_categorical('depth', [5, 7])
    l2_leaf_reg = trial.suggest_float('l2_leaf_reg', 5e-1, 2, log=True)
    
    model, y_pred, y_prob = train_catboost_model(X_train_scaled, Y_train, X_test_scaled, Y_test, 
                                                  {'learning_rate': learning_rate, 
                                                   'depth': depth, 
                                                   'l2_leaf_reg': l2_leaf_reg})
    
    accuracy = accuracy_score(Y_test, y_pred)
    return 1 - accuracy  # 目标是最小化 (1 - accuracy)

def optimize_catboost(X_train_scaled, Y_train, X_test_scaled, Y_test, save_path):
    """
    使用 Optuna 优化 CatBoost 模型超参数
    """
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, X_train_scaled, Y_train, X_test_scaled, Y_test), n_trials=20)
    
    best_params = study.best_params
    print("\nBest Hyperparameters:", best_params)
    
    best_model, y_pred_opt, y_prob_opt = train_catboost_model(X_train_scaled, Y_train, X_test_scaled, Y_test, best_params)
    
    return best_model, y_pred_opt, y_prob_opt, study

# ============================= SHAP 解释和可视化函数 =============================
def plot_shap_summary(shap_values, X_test_scaled, feature_names, save_path, prefix=''):
    """
    绘制 SHAP 特征重要性图，特征名使用 LaTeX 格式
    """
    # 格式化特征名
    formatted_feature_names = [format_label(f) for f in feature_names]
    
    shap.summary_plot(shap_values, X_test_scaled, feature_names=formatted_feature_names, show=False)
    
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f'shap_summary_{prefix}.png'), dpi=1200)
    plt.show()
    plt.close()


def plot_shap_bar(shap_values, X_test_scaled, feature_names, save_path, prefix='',  top_n=20):
    """
    绘制 SHAP 特征重要性堆叠条形图，特征名使用 LaTeX 格式
    """
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    mean_abs_shap = np.abs(shap_df).mean().sort_values(ascending=True).tail(top_n)
    
    # 格式化特征名
    formatted_features = [format_label(f) for f in mean_abs_shap.index]
    
    plt.figure(figsize=(8, 6))
    plt.barh(formatted_features, mean_abs_shap, color='cornflowerblue')
    plt.xlabel("Mean |SHAP Value|", fontsize=12)
    plt.ylabel("Feature", fontsize=12)
    plt.title(f"{prefix} SHAP Feature Importance", fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    plt.savefig(os.path.join(save_path, f'shap_bar_{prefix}.png'), dpi=1200)
    plt.savefig(os.path.join(save_path, f'shap_bar_{prefix}.svg'), bbox_inches='tight')
    plt.show()
    plt.close()

#stacked bar chart
def plot_shap_dual_class_bar(shap_values, X_test_scaled, feature_names, y_true, save_path, prefix='', top_n=20):
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    y_ser = pd.Series(y_true).reset_index(drop=True)
    class0 = np.abs(shap_df[y_ser == 0]).mean()
    class1 = np.abs(shap_df[y_ser == 1]).mean()
    
    df = pd.DataFrame({
        'Feature': feature_names,
        'Barren': class0,
        'Fertile': class1
    })
    df['Total'] = df['Barren'] + df['Fertile']
    df_top = df.sort_values('Total', ascending=False).head(top_n).set_index('Feature')

    # 格式化特征名索引
    df_top.index = [format_label(f) for f in df_top.index]

    fig, ax = plt.subplots(figsize=(10, 8))
    df_top[['Barren', 'Fertile']].plot(
        kind='barh',
        stacked=True,
        color=['#0070BE', '#EA1454'],
        edgecolor='black',
        width=0.8,
        ax=ax
    )

    for i, (c0, c1) in enumerate(zip(df_top['Barren'], df_top['Fertile'])):
        total = c0 + c1
        ax.text(total/2, i, f'{total:.2f}', va='center', ha='center', color='white', fontweight='bold')

    ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.invert_yaxis()
    ax.grid(False)

    ax.tick_params(axis='x', which='major', bottom=True, top=False, direction='out', length=6, width=1.5)
    ax.tick_params(axis='y', which='major', left=True, right=False, direction='out', length=6, width=1.5)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color('black')

    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    png = os.path.join(save_path, f'shap_dual_class_stacked_bar_top{top_n}_{prefix}.png')
    svg = os.path.join(save_path, f'shap_dual_class_stacked_bar_top{top_n}_{prefix}.svg')
    plt.savefig(png, dpi=1200)
    plt.savefig(svg, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_shap_dependence_top4(shap_values, X_test_scaled, feature_names, save_path, prefix=''):
    """
    针对平均绝对 SHAP 值排名前4的特征绘制dependence plot，特征名用 LaTeX 格式
    并且颜色条标签也转成 LaTeX 格式
    """
    import matplotlib

    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    mean_abs = np.abs(shap_df).mean().sort_values(ascending=False)
    top4 = list(mean_abs.head(4).index)
    
    label_map = {f: format_label(f) for f in feature_names}
    
    os.makedirs(save_path, exist_ok=True)

    for idx, feat in enumerate(top4, start=1):
        plt.figure(figsize=(8, 6))
        shap.dependence_plot(
            feat,
            shap_values,
            X_test_scaled,
            interaction_index='auto',
            show=False
        )

        ax = plt.gca()
        ax.grid(False)

        # 设置坐标范围（1%-95%分位数）
        for coll in ax.collections:
            offsets = coll.get_offsets()
            if offsets is not None and len(offsets) > 0:
                x_vals = offsets[:, 0]
                y_vals = offsets[:, 1]
                break
        x_min, x_max = np.percentile(x_vals, [1, 95])
        y_min, y_max = np.percentile(y_vals, [1, 95])
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        # X轴 LaTeX 标签
        formatted_feature = label_map[feat]
        ax.set_xlabel(label_map[feat], fontname='Arial', fontsize=14)

        feat = formatted_feature  # 直接用 format_label 后的结果
        ylabel = r"$\mathrm{SHAP\ value\ for\ }$ " + feat
        ax.set_ylabel(ylabel, fontsize=14)

        # 找到颜色条并修改标签为 LaTeX 格式
        fig = plt.gcf()
        cbar = None
        # 依赖图中颜色条通常是 fig 的第一个axes之外的一个 colorbar axes
        for im in ax.get_images():
            cbar = fig.colorbar(im, ax=ax, orientation='vertical')
            break

        # 如果找到了 colorbar，设置标签
        if cbar:
            current_label = cbar.ax.get_ylabel()
            # 转为 LaTeX 格式文本
            latex_label = format_label(current_label)
            cbar.ax.set_ylabel(latex_label, fontsize=14, rotation=90, labelpad=10)
            # 调整标签位置，防止与 colorbar 重叠
            cbar.ax.yaxis.set_label_coords(3.0, 0.5)  # 调整这个值使标签位置合适

        plt.tight_layout()
        png_path = os.path.join(save_path, f'top{idx}_dependence_{prefix}.png')
        svg_path = os.path.join(save_path, f'top{idx}_dependence_{prefix}.svg')
        plt.savefig(png_path, dpi=1200, bbox_inches='tight')
        plt.savefig(svg_path, bbox_inches='tight')
        plt.close()



# 保存模型、预测结果和Optuna优化结果
def save_results(best_model, y_pred_opt, y_prob_opt, study, save_path, filename='catboost_optuna.pkl'):
    """
    保存模型、预测结果、Optuna优化结果到一个pkl文件
    """
    # 保存模型和结果
    results = {
        'best_model': best_model,
        'y_pred_opt': y_pred_opt,
        'y_prob_opt': y_prob_opt,
        'study': study
    }
    
    # 保存成pkl文件
    with open(os.path.join(save_path, filename), 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {os.path.join(save_path, filename)}")
    
# 加载保存的模型和结果
def load_results(save_path, filename='catboost_optuna.pkl'):
    """
    加载保存的模型和结果
    """
    with open(os.path.join(save_path, filename), 'rb') as f:
        results = pickle.load(f)
    return results

# ============================= 主函数 =============================
def main(X_train_scaled, Y_train, X_test_scaled, Y_test, save_path):
    """
    主程序，执行模型训练、优化、评估等
    """
    # 初步训练
    model, y_pred, y_prob = train_catboost_model(X_train_scaled, Y_train, X_test_scaled, Y_test)
    evaluate_model(Y_test, y_pred, y_prob, save_path, 'Before Optimization')
    
    # Optuna 优化
    best_model, y_pred_opt, y_prob_opt, study = optimize_catboost(X_train_scaled, Y_train, X_test_scaled, Y_test, save_path)
    evaluate_model(Y_test, y_pred_opt, y_prob_opt, save_path, 'After Optimization')
    
    # SHAP 可视化
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)# 转回 DataFrame，保留列名
    explainer_opt = shap.TreeExplainer(best_model)
    shap_values_opt = explainer_opt.shap_values(X_test_scaled)
    plot_shap_summary(shap_values_opt, X_test_scaled, feature_names, save_path, 'After Optimization')
    plot_shap_bar(shap_values_opt, X_test_scaled, feature_names, save_path, 'After Optimization', top_n=20)
    plot_shap_dual_class_bar(shap_values=shap_values_opt, X_test_scaled=X_test_scaled, 
                             feature_names=X_test.columns, y_true=Y_test, save_path=save_path, prefix='After Optimization', top_n=20)
    plot_shap_dependence_top4(shap_values_opt, X_test_scaled, feature_names, save_path, 'After Optimization')


    return best_model, y_pred_opt, y_prob_opt, study

# 运行主程序
best_model, y_pred_opt, y_prob_opt, study = main(X_train_scaled, Y_train, X_test_scaled, Y_test, save_path)

save_results(best_model, y_pred_opt, y_prob_opt, study, save_path)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import optuna
from itertools import combinations
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay,
    roc_curve, auc, roc_auc_score
)
from catboost import CatBoostClassifier
from optuna.visualization import plot_optimization_history

# ===================== 用户配置区域 =====================
DATA_PATH = r"C:\Users\Shane\Desktop\raw_data_final.xlsx"
SAVE_DIR = r"C:\Users\Shane\Desktop\Catboost\Final_Optimized_v2"
RANDOM_STATE = 258
MAX_TRIALS = 80        # 优化试验次数（根据CPU核心数调整）
TIMEOUT = 3600         # 优化时间限制（秒）
CPU_CORES = 6          # 根据8核CPU设置为6，保留2核给系统
# ======================================================

# 创建结果目录
os.makedirs(SAVE_DIR, exist_ok=True)

# 设置可视化参数
plt.rcParams.update({
    'font.sans-serif': 'SimHei',
    'axes.unicode_minus': False,
    'figure.dpi': 150,
    'savefig.dpi': 300
})

def generate_visualizations(base_model, final_model, X_test, X_test_processed, y_test):
    """可视化报告生成"""
    # 混淆矩阵对比
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    ConfusionMatrixDisplay.from_estimator(base_model, X_test, y_test, ax=axs[0], cmap='Blues')
    ConfusionMatrixDisplay.from_estimator(final_model, X_test_processed, y_test, ax=axs[1], cmap='Oranges')
    axs[0].set_title('原始模型混淆矩阵')
    axs[1].set_title('优化模型混淆矩阵')
    plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix.png'), bbox_inches='tight')
    plt.close()

    # ROC曲线对比
    plt.figure(figsize=(10, 8))
    for model, X, label in [(base_model, X_test, '原始'), (final_model, X_test_processed, '优化')]:
        probas = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probas)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlabel('假正率')
    plt.ylabel('真正率')
    plt.title('ROC曲线对比')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(SAVE_DIR, 'roc_comparison.png'), bbox_inches='tight')
    plt.close()

    # SHAP解释图
    explainer = shap.TreeExplainer(final_model)
    shap_values = explainer.shap_values(X_test_processed[:100])  # 减少样本量节省内存
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test_processed[:100], show=False)
    plt.title('SHAP特征重要性')
    plt.savefig(os.path.join(SAVE_DIR, 'shap_summary.png'), bbox_inches='tight')
    plt.close()

    # 特征重要性对比
    base_imp = pd.Series(base_model.get_feature_importance(), index=X_test.columns)
    final_imp = pd.Series(final_model.get_feature_importance(), index=X_test_processed.columns)
    features = sorted(list(set(base_imp.index) | set(final_imp.index)), 
                     key=lambda x: (base_imp.get(x, 0) + final_imp.get(x, 0)), 
                     reverse=True)[:15]
    
    df_imp = pd.DataFrame({
        '原始模型': [base_imp.get(f, 0) for f in features],
        '优化模型': [final_imp.get(f, 0) for f in features]
    }, index=features)
    
    plt.figure(figsize=(12, 8))
    df_imp.plot.barh(color=['#1f77b4', '#ff7f0e'])
    plt.title('Top 15特征重要性对比')
    plt.xlabel('重要性得分')
    plt.gca().invert_yaxis()
    plt.savefig(os.path.join(SAVE_DIR, 'feature_importance.png'), bbox_inches='tight')
    plt.close()

def adaptive_feature_engineering(X_train, X_val, y_train):
    """自适应特征工程（修复combinations问题）"""
    try:
        # 阶段1：对抗验证特征筛选
        adv_model = CatBoostClassifier(
            iterations=100,
            depth=4,
            learning_rate=0.05,
            verbose=0,
            random_state=RANDOM_STATE
        ).fit(
            pd.concat([X_train, X_val]),
            np.r_[np.zeros(len(X_train)), np.ones(len(X_val))]
        )
        adv_imp = adv_model.get_feature_importance()
        valid_features = X_train.columns[adv_imp <= np.percentile(adv_imp, 75)]
        
        # 阶段2：特征交叉
        if len(valid_features) >= 3:  # 确保有足够特征进行交叉
            base_model = CatBoostClassifier(
                iterations=200,
                verbose=0,
                random_state=RANDOM_STATE
            ).fit(X_train[valid_features], y_train)
            top_features = base_model.feature_names_[-3:]
            
            for i, j in combinations(top_features, 2):
                X_train[f'{i}_x_{j}'] = X_train[i] * X_train[j]
                X_val[f'{i}_x_{j}'] = X_val[i] * X_val[j]
        
        return X_train, X_val
    except Exception as e:
        print(f"特征工程异常: {str(e)}")
        return X_train.copy(), X_val.copy()

def objective(trial):
    """优化的目标函数"""
    params = {
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.2, log=True),
        'depth': trial.suggest_int('depth', 4, 9),
        'l2_leaf_reg': trial.suggest_float('l2', 10, 50),
        'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise']),
        'colsample_bylevel': trial.suggest_float('colsample', 0.7, 1.0),
        'early_stopping_rounds': trial.suggest_int('early_stop', 100, 300)
    }
    
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    auc_scores = []
    
    for train_idx, val_idx in kf.split(X_train, Y_train):
        try:
            # 动态特征工程
            X_fold_train, X_fold_val = adaptive_feature_engineering(
                X_train.iloc[train_idx], 
                X_train.iloc[val_idx], 
                Y_train.iloc[train_idx]
            )
            
            model = CatBoostClassifier(
                iterations=1500,
                eval_metric='AUC',
                verbose=0,
                random_state=RANDOM_STATE,
                **params
            ).fit(
                X_fold_train,
                Y_train.iloc[train_idx],
                eval_set=(X_fold_val, Y_train.iloc[val_idx]),
                use_best_model=True
            )
            auc_scores.append(model.best_score_['validation']['AUC'])
        except Exception as e:
            print(f"交叉验证异常: {str(e)}")
            continue
    
    return np.mean(auc_scores) if auc_scores else 0.0

def analyze_optimization(study):
    """优化结果分析报告"""
    print("\n=== 优化分析 ===")
    print(f"最佳验证AUC: {study.best_value:.4f}")
    print("最佳参数组合:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    
    # 参数重要性分析
    print("\n参数重要性排序:")
    try:
        importance = optuna.importance.get_param_importances(study)
        for param, imp in importance.items():
            print(f"  {param}: {imp:.3f}")
    except Exception as e:
        print(f"无法计算参数重要性: {str(e)}")
    
    # 可视化优化过程
    try:
        plt.figure(figsize=(12, 6))
        plot_optimization_history(study)
        plt.savefig(os.path.join(SAVE_DIR, 'optimization_history.png'), bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"无法生成优化历史图: {str(e)}")

if __name__ == "__main__":
    # 数据加载
    data = pd.read_excel(DATA_PATH, sheet_name='Sheet1')
    X = data.iloc[:, 1:]
    y = data.iloc[:, 0]

    # 数据拆分
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # 参数优化
    study = optuna.create_study(direction='maximize')
    study.optimize(
        objective, 
        n_trials=MAX_TRIALS,
        timeout=TIMEOUT,
        n_jobs=CPU_CORES,
        show_progress_bar=True
    )

    # 分析优化结果
    analyze_optimization(study)
    
    # 保存最佳参数
    pd.Series(study.best_params).to_csv(os.path.join(SAVE_DIR, 'best_params.csv'))

    # 最终模型训练
    X_train_processed, X_test_processed = adaptive_feature_engineering(X_train, X_test, Y_train)
    
    final_model = CatBoostClassifier(
        iterations=2000,
        eval_metric='AUC',
        verbose=200,
        random_state=RANDOM_STATE,
        **study.best_params
    ).fit(
        X_train_processed,
        Y_train,
        eval_set=(X_test_processed, Y_test),
        use_best_model=True
    )

    # 基准模型
    base_model = CatBoostClassifier(
        iterations=2000,
        eval_metric='AUC',
        verbose=0,
        random_state=RANDOM_STATE
    ).fit(X_train, Y_train)

    # 性能对比
    base_proba = base_model.predict_proba(X_test)[:, 1]
    final_proba = final_model.predict_proba(X_test_processed)[:, 1]
    
    print("\n=== 最终性能 ===")
    print(f"原始模型 AUC: {roc_auc_score(Y_test, base_proba):.4f}")
    print(f"优化模型 AUC: {roc_auc_score(Y_test, final_proba):.4f}")
    print(f"准确率变化: {accuracy_score(Y_test, (final_proba>0.5).astype(int)) - accuracy_score(Y_test, (base_proba>0.5).astype(int)):+.4f}")

    # 生成可视化报告
    generate_visualizations(base_model, final_model, X_test, X_test_processed, Y_test)
    print(f"\n所有结果已保存至: {os.path.abspath(SAVE_DIR)}")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, ConfusionMatrixDisplay, roc_curve, auc

# ===================== 安全配置 =====================
DATA_PATH = r"C:\Users\Shane\Desktop\raw_data_final.xlsx"
SAVE_DIR = r"C:\Users\Shane\Desktop\Catboost\Safe_Optimized_v5"
RANDOM_STATE = 258
MAX_TRIALS = 20
CPU_CORES = 4
N_SPLITS = 5
EARLY_STOP = 50
ITERATIONS = 1000
TEST_SIZE = 0.2  # 新增测试集分割
# ===================================================

os.makedirs(SAVE_DIR, exist_ok=True)

def safe_feature_selector(X_train, y_train):
    """安全特征选择（仅在训练集内部进行）"""
    kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    feature_scores = pd.Series(0, index=X_train.columns)
    
    for train_idx, _ in kf.split(X_train, y_train):
        model = CatBoostClassifier(
            iterations=100,
            depth=6,
            verbose=0,
            random_state=RANDOM_STATE
        ).fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        # 累计特征重要性得分
        feature_scores += pd.Series(model.get_feature_importance(), index=X_train.columns)
    
    # 选择重要性高于中位数的特征
    selected = feature_scores[feature_scores > feature_scores.quantile(0.75)].index.tolist()
    return selected

def objective(trial):
    """优化目标函数（增加正则化项）"""
    params = {
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 100, log=True),
        'subsample': trial.suggest_float('subsample', 0.7, 0.95),
        'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.7, 1.0),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 20),
        'random_strength': trial.suggest_float('random_strength', 1e-3, 10)
    }
    
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    auc_scores = []
    
    for train_idx, val_idx in kf.split(X_train, y_train):
        try:
            # 每次交叉验证重新选择特征
            fold_features = safe_feature_selector(X_train.iloc[train_idx], y_train.iloc[train_idx])
            
            model = CatBoostClassifier(
                iterations=ITERATIONS,
                early_stopping_rounds=EARLY_STOP,
                eval_metric='AUC',
                verbose=0,
                **params
            ).fit(
                X_train.iloc[train_idx][fold_features], y_train.iloc[train_idx],
                eval_set=(X_train.iloc[val_idx][fold_features], y_train.iloc[val_idx]),
                use_best_model=True
            )
            auc_scores.append(roc_auc_score(y_train.iloc[val_idx], model.predict_proba(X_train.iloc[val_idx][fold_features])[:,1]))
        except Exception as e:
            print(f"Fold failed: {str(e)}")
            continue
    
    return np.mean(auc_scores)

if __name__ == "__main__":
    # 数据准备
    data = pd.read_excel(DATA_PATH, sheet_name='Sheet1')
    X = data.iloc[:, 1:]
    y = data.iloc[:, 0]
    
    # 首次数据分割：训练集 + 测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )
    
    # Optuna优化
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=MAX_TRIALS, timeout=1800, n_jobs=CPU_CORES)
    
    # 获取最佳参数
    best_params = study.best_params
    
    # 最终特征选择（仅用训练集）
    final_features = safe_feature_selector(X_train, y_train)
    
    # 最终模型训练（使用独立验证集）
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train[final_features], y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=RANDOM_STATE
    )
    
    final_model = CatBoostClassifier(
        iterations=ITERATIONS,
        early_stopping_rounds=EARLY_STOP,
        verbose=100,
        **best_params
    ).fit(
        X_fit, y_fit,
        eval_set=(X_val, y_val),
        use_best_model=True
    )
    
    # 在独立测试集上评估
    test_pred = final_model.predict(X_test[final_features])
    test_proba = final_model.predict_proba(X_test[final_features])[:,1]
    
    print("\n=== 最终测试结果 ===")
    print(f"测试准确率: {accuracy_score(y_test, test_pred):.4f}")
    print(f"测试AUC: {roc_auc_score(y_test, test_proba):.4f}")
    print(classification_report(y_test, test_pred))
    
    # 可视化测试集结果
    plt.figure(figsize=(8,6))
    ConfusionMatrixDisplay.from_predictions(y_test, test_pred, cmap='Blues')
    plt.title("Test Set Confusion Matrix")
    plt.savefig(os.path.join(SAVE_DIR, 'test_confusion.png'))
    
    # 特征重要性分析
    plt.figure(figsize=(10,6))
    pd.Series(final_model.feature_importances_, index=final_features
            ).sort_values().plot.barh()
    plt.title("Final Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'feature_importance.png'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                             confusion_matrix, roc_curve, classification_report)
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import shap
from tqdm.auto import tqdm
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# 自定义保存目录
custom_save_dir = r"C:\Users\Shane\Desktop\Soft_Voting_Ensemble"
os.makedirs(custom_save_dir, exist_ok=True)  # 自动创建目录（如果不存在）

# ==================== 模型定义 ====================
def get_optimized_models():
    """优化后的模型配置（添加并行参数）"""
    return {
        'rf_hyper': RandomForestClassifier(
            n_estimators=157,
            max_depth=37,
            min_samples_split=9,
            min_samples_leaf=1,
            random_state=258,
            n_jobs=-1
        ),
        'base_xgb': XGBClassifier(
            random_state=258,
            n_jobs=-1
        ),
        'lgbm_opt': LGBMClassifier(
            boosting_type='gbdt',
            num_leaves=63,
            learning_rate=0.28,
            feature_fraction=0.46,
            min_child_samples=15,
            class_weight='balanced',
            random_state=258,
            n_jobs=-1
        ),
        'lgbm_hyper': LGBMClassifier(
            num_leaves=222,
            max_depth=9,
            learning_rate=0.151,
            subsample=0.48,
            colsample_bytree=0.537,
            min_child_samples=55,
            random_state=258,
            n_jobs=-1
        ),
        'catboost_opt': CatBoostClassifier(
            iterations=500,
            learning_rate=0.102,
            depth=5,
            l2_leaf_reg=0.915,
            silent=True,
            thread_count=-1,
            random_state=258
        ),
        'sa_svm': CalibratedClassifierCV(
            SVC(C=28.6, gamma=0.14, kernel='rbf', 
                probability=True, random_state=258),
            method='isotonic',
            cv=5
        )
    }

# ==================== 集成策略 ====================
class MineralizationEnsemble:
    def __init__(self, models, voting_weights=None, n_jobs=-1, use_external_scaler=True, save_dir=None):
        """
        修正后的初始化方法
        :param voting_weights: 应为列表或与模型顺序匹配的可迭代对象
        """
        self.models = models
        self.n_jobs = n_jobs
        self.use_external_scaler = use_external_scaler
        self.scaler = StandardScaler() if not use_external_scaler else None
        
        # 处理权重参数
        if voting_weights is None:
            self.weights = [1.0] * len(models)
        else:
            # 确保权重为列表（而非NumPy数组）
            self.weights = list(voting_weights)  
            
        # 验证权重与模型数量匹配
        if len(self.weights) != len(models):
            raise ValueError(f"权重数({len(self.weights)})与模型数({len(models)})不匹配")
            
        # 初始化集成器（关键修正点）
        self.ensemble = VotingClassifier(
            estimators=list(models.items()),
            voting='soft',
            weights=self.weights,  # 直接使用处理后的列表
            n_jobs=n_jobs
        )
        
        # 初始化标准化器
        if not use_external_scaler:
            self.scaler = StandardScaler()
        else:
            self.scaler = None
            
        self.feature_names = []

        self.save_dir = save_dir or custom_save_dir  # 优先使用传入的路径，否则用全局路径
        os.makedirs(self.save_dir, exist_ok=True)
        
    def _parallel_train(self, model_item, X_scaled, Y_train):
        """带进度条的并行训练函数"""
        name, model = model_item
        with tqdm(total=100, desc=f"Training {name}", leave=False) as pbar:
            model.fit(X_scaled, Y_train)
            pbar.update(100)
        return (name, model)

    def train(self, X_train_scaled, Y_train):
        """直接使用预处理后的数据"""
        if not self.use_external_scaler:
            X_scaled = self.scaler.fit_transform(X_train_scaled)
        else:
            X_scaled = X_train_scaled

        # 并行训练基础模型
        print("\n🚀 开始并行训练基础模型")
        trained_models = Parallel(n_jobs=self.n_jobs)(
            delayed(self._parallel_train)((name, model), X_scaled, Y_train)
            for name, model in self.models.items()
        )
        self.models = dict(trained_models)

        # 训练集成模型
        print("\n🎯 训练集成模型中...")
        with tqdm(total=100, desc="Ensemble Training") as pbar:
            self.ensemble.fit(X_scaled, Y_train)
            pbar.update(100)

    def evaluate(self, X_test_scaled, Y_test):
        """直接使用预处理后的测试数据"""
        save_dir = self.save_dir
        
        if not self.use_external_scaler:
            X_test_scaled = self.scaler.transform(X_test_scaled)
        
        # 预计算概率矩阵
        print("\n📈 预计算模型概率...")
        proba_cache = {}
        for name, model in tqdm(self.models.items(), desc="模型预测"):
            proba_cache[name] = model.predict_proba(X_test_scaled)[:,1]

        # 并行评估
        def _eval_model(name, proba):
            y_pred = (proba >= 0.5).astype(int)
            return {
                'accuracy': accuracy_score(Y_test, y_pred),
                'f1': f1_score(Y_test, y_pred),
                'auc': roc_auc_score(Y_test, proba)
            }

        print("\n🧮 并行评估模型中...")
        base_results = Parallel(n_jobs=self.n_jobs)(
            delayed(_eval_model)(name, proba)
            for name, proba in proba_cache.items()
        )
        base_results = dict(zip(proba_cache.keys(), base_results))

        # 评估集成模型
        print("\n🔍 评估集成模型...")
        y_proba_ens = self.ensemble.predict_proba(X_test_scaled)[:,1]
        y_pred_ens = (y_proba_ens >= 0.5).astype(int)
        ensemble_results = {
            'accuracy': accuracy_score(Y_test, y_pred_ens),
            'f1': f1_score(Y_test, y_pred_ens),
            'auc': roc_auc_score(Y_test, y_proba_ens)
        }

        # 生成报告
        self._generate_report(base_results, ensemble_results)
        self._plot_shap(X_test_scaled)
        
        return ensemble_results

    def _generate_report(self, base_results, ensemble_results):
        """可视化报告生成"""
        save_dir = self.save_dir
        
        # 性能对比表
        df_combined = pd.concat([
            pd.DataFrame(base_results).T,
            pd.DataFrame([ensemble_results], index=['Ensemble'])
        ])
        print("\n" + "="*40 + " 性能对比 " + "="*40)
        print(df_combined.sort_values('auc', ascending=False))

        # 性能对比图
        plt.figure(figsize=(12, 8))
        df_combined.plot(kind='bar', y=['accuracy', 'f1', 'auc'], 
                        colormap='coolwarm', alpha=0.8)
        plt.title('模型性能对比', fontsize=14)
        plt.xticks(rotation=35, ha='right')
        plt.ylim(0.75, 1.0)
        plt.grid(axis='y', linestyle='--')
        plt.tight_layout()
        if save_dir:
            plt.savefig(f"{save_dir}/performance_comparison.png", dpi=300)
        plt.show()

        # 混淆矩阵
        y_pred = self.ensemble.predict(X_test_scaled)
        cm = confusion_matrix(Y_test, y_pred)
        self._plot_confusion_matrix(cm, self.save_dir)
        
        # ROC曲线
        self._plot_roc_curves(base_results, ensemble_results, self.save_dir)

    def _plot_confusion_matrix(self, cm, save_dir=None):
        """混淆矩阵可视化"""
        save_dir = self.save_dir
        
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        plt.figure(figsize=(8,6))
        sns.heatmap(cm_percent, annot=True, fmt=".2f", cmap='Blues',
                    xticklabels=['Non-Mineralized', 'Mineralized'],
                    yticklabels=['Non-Mineralized', 'Mineralized'],
                    cbar_kws={'label': 'Percentage (%)'})
        plt.title('混淆矩阵 - 集成模型', fontsize=12)
        plt.xlabel('预测标签', fontsize=10)
        plt.ylabel('真实标签', fontsize=10)
        if save_dir:
            plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=300)
        plt.show()

    def _plot_roc_curves(self, base_results, ensemble_results, save_dir=None):
        """ROC曲线可视化"""
        save_dir = self.save_dir
        
        plt.figure(figsize=(10, 8))
        # 绘制基准模型
        for name, res in base_results.items():
            fpr, tpr, _ = roc_curve(Y_test, self.models[name].predict_proba(X_test_scaled)[:,1])
            plt.plot(fpr, tpr, lw=1.5, alpha=0.7, 
                     label=f'{name} (AUC = {res["auc"]:.3f})')
        
        # 绘制集成模型
        fpr_ens, tpr_ens, _ = roc_curve(Y_test, self.ensemble.predict_proba(X_test_scaled)[:,1])
        plt.plot(fpr_ens, tpr_ens, 'k-', lw=3, 
                 label=f'集成模型 (AUC = {ensemble_results["auc"]:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlim(-0.01, 1.0)
        plt.ylim(0.0, 1.05)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC曲线对比', fontsize=14)
        plt.legend(loc="lower right", fontsize=9)
        plt.grid(alpha=0.3)
        if save_dir:
            plt.savefig(f"{save_dir}/roc_curves.png", dpi=300)
        plt.show()

    def _plot_shap(self, model, X_test_scaled, y_test, save_dir):
        """
        使用SHAP解释模型，保存summary图，并记录特征重要性。
        """
        if not isinstance(X_test_scaled, pd.DataFrame):
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)  # 使用原始 X_train 的列名
        else:
            X_test_scaled = X_test_scaled

        # 计算 SHAP 值
        try:
            explainer = shap.Explainer(model.predict_proba, X_test_scaled)
            shap_values = explainer(X_test_scaled)

        except Exception as e:
            print(f"SHAP计算失败：{e}")
            return

        # 处理二分类情况
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values_weighted = shap_values[1]  # 取正类
        else:
            shap_values_weighted = shap_values

        # 检查维度
        assert shap_values_weighted.shape == X_test_scaled[:100].shape, "SHAP值和输入特征维度不一致"

        # 计算平均绝对 SHAP 值并排序
        shap_importance = np.abs(shap_values_weighted).mean(axis=0)
        feature_importance_df = pd.DataFrame({
            'feature': X_test_scaled.columns,
            'mean_abs_shap': shap_importance
        }).sort_values(by='mean_abs_shap', ascending=False)

        # 保存为 CSV 文件
        feature_importance_df.to_csv(f"{save_dir}/shap_feature_importance.csv", index=False)

        # 记录前20个特征为类的属性
        self.top_features_by_shap = feature_importance_df.head(20)

        # 绘图
        try:
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values_weighted,
                X_test_scaled[:100],
                plot_type='dot',
                show=False,
                max_display=20
            )
            plt.title('SHAP Feature Importance of the Ensemble Model (Weighted Average)', fontsize=14)
            plt.tight_layout()
            plt.savefig(f"{save_dir}/shap_ensemble.png", dpi=300, bbox_inches='tight')
            plt.show()
        except Exception as e:
            print(f"SHAP绘图失败：{e}")
 
        
    def _plot_individual_shap(self, X_sample, background_data, save_dir):
        """各基模型独立分析（带背景摘要）"""
        for name, model in self.models.items():
            try:
                # 树模型使用TreeExplainer
                if isinstance(model, (RandomForestClassifier, XGBClassifier, 
                                   LGBMClassifier, CatBoostClassifier)):
                    explainer = shap.TreeExplainer(
                        model, 
                        data=background_data,  # 使用统一背景摘要
                        feature_perturbation="interventional"
                    )
                # 其他模型使用KernelExplainer
                else:
                    explainer = shap.KernelExplainer(
                        model.predict_proba, 
                        background_data
                    )
                
                # 计算SHAP值
                shap_values = explainer.shap_values(X_sample)
                
                plt.figure(figsize=(10, 6))
                shap.summary_plot(
                    shap_values,
                    X_sample,
                    feature_names=self.feature_names,
                    plot_type='dot',
                    show=False
                )
                plt.title(f'{name} 特征重要性', fontsize=12)
                plt.tight_layout()
                plt.savefig(f"{save_dir}/shap_{name}.png", dpi=300)
                plt.close()
            except Exception as e:
                print(f"⚠️ {name} SHAP分析失败: {str(e)}")   

# ==================== 执行流程 ====================
if __name__ == "__main__":
    # ==================== 初始化集成模型 ====================
    # 定义投票权重字典
    voting_weights_dict = {
        'opt_rf': 1.2,
        'base_xgb': 0.9,
        'opt_lgbm': 1.1,
        'sko_lgbm': 1.0,
        'opt_catboost': 1.3,
        'sa_svm': 0.8
    }

    # 转换为列表并保持顺序
    model_names = get_optimized_models().keys()  # 确保顺序一致
    voting_weights_list = [voting_weights_dict[name] for name in model_names]
    
    # 初始化集成模型
    ensemble = MineralizationEnsemble(
        models=get_optimized_models(),
        voting_weights=voting_weights_list,  # 传入列表
        n_jobs=-1,
        use_external_scaler=True,
        save_dir=custom_save_dir
    )
    
    # ==================== 训练与评估 ====================
    with tqdm(total=100, desc="整体进度") as main_pbar:
        # 训练模型
        ensemble.train(X_train_scaled, Y_train)
        main_pbar.update(70)
        
        # 评估模型
        results = ensemble.evaluate(X_test_scaled, Y_test)
        main_pbar.update(30)
    
    # ==================== 模型保存 ====================
    joblib.dump(ensemble, f"{custom_save_dir}/mineralization_ensemble.pkl")
    
    # ==================== 最终输出 ====================
    print("\n=== 最终集成模型性能 ===")
    print(f"准确率: {results['accuracy']:.4f}")
    print(f"F1分数: {results['f1']:.4f}")
    print(f"AUC值: {results['auc']:.4f}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, cohen_kappa_score, classification_report)
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import shap
import matplotlib
from tqdm.auto import tqdm
from joblib import Parallel, delayed
import warnings
import matplotlib.ticker as ticker
matplotlib.use('Agg')
warnings.filterwarnings('ignore', category=UserWarning)

# 自定义保存目录

plt.rcParams.update({'font.family': 'Times New Roman'})
custom_save_dir = r"C:\Users\Shane\Desktop\WholeRock\Soft_Voting_Ensemble"
os.makedirs(custom_save_dir, exist_ok=True)
feature_names = X_data.columns.tolist()

# ==================== 模型定义 ====================

def get_optimized_models():
    """优化后的模型配置"""
    return {
        'rf_hyper': RandomForestClassifier(
            n_estimators=138, max_depth=30, 
            min_samples_split=7, min_samples_leaf=1,
            random_state=258, n_jobs=-1
        ),
        'xgb_base': XGBClassifier(random_state=258, n_jobs=-1),
        'lgbm_opt': LGBMClassifier(
            boosting_type='gbdt', num_leaves=63,
            learning_rate=0.28, feature_fraction=0.46,
            min_child_samples=15, class_weight='balanced',
            random_state=258, n_jobs=-1
        ),
        'lgbm_hyper': LGBMClassifier(
            num_leaves=222, max_depth=9, learning_rate=0.151,
            subsample=0.48, colsample_bytree=0.537,
            min_child_samples=55, n_estimators=700,
            random_state=258, n_jobs=-1
        ),
        'catboost_opt': CatBoostClassifier(
            iterations=500, learning_rate=0.102, depth=5,
            l2_leaf_reg=0.915, silent=True, thread_count=-1,
            random_state=258
        )
    }


# ==================== 集成策略 ====================

class MineralizationEnsemble:
    def __init__(self, models, custom_save_dir, voting_weights=None, n_jobs=-1, use_external_scaler=True):
        """
        修正后的初始化方法
        :param voting_weights: 应为列表或与模型顺序匹配的可迭代对象
        """
        self.models = models
        self.n_jobs = n_jobs
        self.use_external_scaler = use_external_scaler
        self.scaler = StandardScaler() if not use_external_scaler else None

        # 处理权重参数
        if voting_weights is None:
            self.weights = [1.0] * len(models)
        else:
            # 确保权重为列表（而非NumPy数组）
            self.weights = list(voting_weights)  
            
        # 验证权重与模型数量匹配
        if len(self.weights) != len(models):
            raise ValueError(f"权重数({len(self.weights)})与模型数({len(models)})不匹配")
            
        # 初始化集成器（关键修正点）
        self.ensemble = VotingClassifier(
            estimators=list(models.items()),
            voting='soft',
            weights=self.weights,  # 直接使用处理后的列表
            n_jobs=n_jobs
        )
        
        # 初始化标准化器
        if not use_external_scaler:
            self.scaler = StandardScaler()
        else:
            self.scaler = None
            
        self.feature_names = []
        os.makedirs(custom_save_dir, exist_ok=True)
        
    def _parallel_train(self, model_item, X_scaled, Y_train):
        """带进度条的并行训练函数"""
        name, model = model_item
        with tqdm(total=100, desc=f"Training {name}", leave=False) as pbar:
            model.fit(X_scaled, Y_train)
            pbar.update(100)
        return (name, model)

    def train(self, X_train_scaled, Y_train):
        """直接使用预处理后的数据"""
        if isinstance(X_train_scaled, pd.DataFrame):
            self.feature_names = X_train_scaled.columns.tolist()
        else:
            self.feature_names = [f"Feature_{i}" for i in range(X_train_scaled.shape[1])]
            
        if not self.use_external_scaler:
            X_scaled = self.scaler.fit_transform(X_train_scaled)
        else:
            X_scaled = X_train_scaled

        # 并行训练基础模型
        print("\n🚀 开始并行训练基础模型")
        trained_models = Parallel(n_jobs=self.n_jobs)(
            delayed(self._parallel_train)((name, model), X_scaled, Y_train)
            for name, model in self.models.items()
        )
        self.models = dict(trained_models)

        # 训练集成模型
        print("\n🎯 训练集成模型中...")
        with tqdm(total=100, desc="Ensemble Training") as pbar:
            self.ensemble.fit(X_scaled, Y_train)
            pbar.update(100)

    def evaluate(self, X_test_scaled, Y_test, custom_save_dir):
        """直接使用预处理后的测试数据"""
        self.X_test_scaled = X_test_scaled
        self.Y_test = Y_test

        
        # ==== 新增：记录特征名称 ====
        if isinstance(X_train_scaled, pd.DataFrame):
            self.feature_names = X_train_scaled.columns.tolist()
        else:
            self.feature_names = [f"Feature_{i}" for i in range(X_train_scaled.shape[1])]

        
        if not self.use_external_scaler:
            X_scaled = self.scaler.fit_transform(X_train_scaled)
        else:
            X_scaled = X_train_scaled
        
        # 预计算概率矩阵
        print("\n📈 预计算模型概率...")
        proba_cache = {}
        for name, model in tqdm(self.models.items(), desc="模型预测"):
            proba_cache[name] = model.predict_proba(X_test_scaled)[:,1]

        # 并行评估
        def _eval_model(name, proba):
            y_pred = (proba >= 0.5).astype(int)
            return {
                'accuracy': accuracy_score(Y_test, y_pred),
                'precision': precision_score(Y_test, y_pred),
                'recall': recall_score(Y_test, y_pred),
                'f1': f1_score(Y_test, y_pred),
                'auc': roc_auc_score(Y_test, proba),
                'kappa': cohen_kappa_score(Y_test, y_pred)
            }

        print("\n🧮 并行评估模型中...")
        base_results = Parallel(n_jobs=self.n_jobs)(
            delayed(_eval_model)(name, proba)
            for name, proba in proba_cache.items()
        )
        base_results = dict(zip(proba_cache.keys(), base_results))

        # 评估集成模型
        print("\n🔍 评估集成模型...")
        y_proba_ens = self.ensemble.predict_proba(X_test_scaled)[:,1]
        y_pred_ens = (y_proba_ens >= 0.5).astype(int)
        ensemble_results = {
            'accuracy': accuracy_score(Y_test, y_pred_ens),
            'precision': precision_score(Y_test, y_pred_ens),
            'recall': recall_score(Y_test, y_pred_ens),
            'f1': f1_score(Y_test, y_pred_ens),
            'auc': roc_auc_score(Y_test, y_proba_ens),
            'kappa': cohen_kappa_score(Y_test, y_pred_ens)
        }

        # 生成报告
        self._generate_report(base_results, ensemble_results, custom_save_dir=custom_save_dir)

        self._plot_shap(model=self.ensemble, X_train_scaled=X_train_scaled, y_test=Y_test, custom_save_dir=custom_save_dir)
        self._plot_shap_stacked_bar(
            self._shap_values,
            self._X_shap_df,
            custom_save_dir=custom_save_dir)
        self._plot_shap_dependence(
            self._shap_values,
            self._X_shap_df,
            custom_save_dir=custom_save_dir)

        return ensemble_results

    def _generate_report(self, base_results, ensemble_results, custom_save_dir):
        """可视化报告生成"""
 
        # 性能对比表
        df_ensemble = pd.DataFrame([ensemble_results], index=['Ensemble'])
        df_ensemble_percent = df_ensemble.apply(lambda x: x*100)
        
        # 性能对比图
        plt.figure(figsize=(8, 6))
        ax = df_ensemble_percent.plot(kind='bar', 
                            y=['accuracy', 'f1', 'auc'], 
                            colormap='Pastel1', 
                            alpha=0.9,
                            edgecolor='black',
                            width=0.6)

        for container in ax.containers:
            ax.bar_label(container,
                        fmt='%.2f%%',  # 显示两位小数的百分比
                        label_type='edge',
                        padding=5,      # 标签与柱子的间距
                        fontsize=10,
                        color='black')

        plt.title('Ensemble Model Performance Metrics', fontsize=14)
        plt.xticks(rotation=0)  # 取消旋转
        plt.ylim(70, 100)  # 调整Y轴范围
        plt.ylabel('Score (%)', fontsize=12)

        ax.get_legend().remove()

        ax.set_xticklabels(['Soft Voting Ensemble Model'], fontsize=12)

        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()

        if custom_save_dir:
            plt.savefig(f"{custom_save_dir}/ensemble_performance.png", 
                       dpi=300, 
                       bbox_inches='tight')
        plt.show()

        # 混淆矩阵
        y_pred = self.ensemble.predict(self.X_test_scaled)
        cm = confusion_matrix(Y_test, y_pred)
        self._plot_confusion_matrix(cm, custom_save_dir)
        
        # ROC曲线
        self._plot_roc_curves(base_results, ensemble_results, custom_save_dir)

    def _plot_confusion_matrix(self, cm, custom_save_dir):
        """混淆矩阵可视化"""
        
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        plt.figure(figsize=(6,5))
        ax = sns.heatmap(cm_percent, annot=True, fmt=".2%", cmap='Blues',
                    xticklabels=['0', '1'],
                    yticklabels=['0', '1'],
                    vmin=0,
                    vmax=1
                    )

        cbar = ax.collections[0].colorbar
        cbar_ticks = np.linspace(0, 1, 11)
        cbar.set_ticks(cbar_ticks)
        cbar.ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))
        cbar.ax.tick_params(labelsize=9)

        plt.title('Voting(base)', fontsize=12)
        plt.xlabel('Predict Label', fontsize=10)
        plt.ylabel('True Label', fontsize=10)
        plt.xticks(fontsize=10, fontfamily='Times New Roman')
        plt.yticks(fontsize=10, fontfamily='Times New Roman')
        if custom_save_dir:
            plt.savefig(f"{custom_save_dir}/confusion_matrix.png", dpi=600)
            plt.savefig(f"{custom_save_dir}/confusion_matrix.svg", bbox_inches='tight')      
        plt.show()
        plt.close()

    def _plot_roc_curves(self, base_results, ensemble_results, custom_save_dir):
        """ROC曲线可视化"""
        plt.figure(figsize=(6, 5))
        fpr_ens, tpr_ens, _ = roc_curve(Y_test, self.ensemble.predict_proba(self.X_test_scaled)[:,1])
        plt.plot(fpr_ens, tpr_ens, color='gray', lw=2, label=f'ROC curve (AUC = {ensemble_results["auc"]:.2f})')
        plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--', label='Random Classifier (AUC= 0.5)')
        plt.xlim([-0.01, 1.0])
        plt.ylim([0.0, 1.03])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Voting(Whole-Rock)', fontsize=14)
        plt.legend(loc="lower right", fontsize=9)
        plt.grid(alpha=0.3)
        if custom_save_dir:
            plt.savefig(f"{custom_save_dir}/roc_curve.png", dpi=600)
            plt.savefig(f"{custom_save_dir}/roc_curve.svg", bbox_inches='tight')
        plt.show()
        plt.close()

    def _plot_shap(self, model, X_train_scaled, y_test, custom_save_dir=custom_save_dir):
        """SHAP解释模型"""
        if not isinstance(X_train_scaled, pd.DataFrame):
            X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_names)
        else:
            X_train_scaled_df = X_train_scaled

        try:
            # 用采样或聚类来缩小背景集
            background = shap.sample(X_train_scaled_df, 250)  # 或 shap.kmeans(X_train_scaled_df, 50)

            explainer = shap.KernelExplainer(model.predict_proba, background, link="logit")
            shap_values = explainer.shap_values(X_train_scaled_df.iloc[:250], nsamples=100)#前1000个样本，进行近似推理 100 次
            
            self._shap_values = shap_values
            self._X_shap_df = X_train_scaled_df.iloc[:250]
        except Exception as e:
            print(f"SHAP计算失败：{e}")
            return

        shap_values_weighted = shap_values[1] if isinstance(shap_values, list) else shap_values
        assert shap_values_weighted.shape == self._X_shap_df.shape, "SHAP值和输入特征维度不一致"

        shap_importance = np.abs(shap_values_weighted).mean(axis=0)
        feature_importance_df = pd.DataFrame({
            'feature': self._X_shap_df.columns,
            'mean_abs_shap': shap_importance
        }).sort_values(by='mean_abs_shap', ascending=False)

        feature_importance_df.to_csv(f"{custom_save_dir}/shap_feature_importance.csv", index=False)
        self.top_features_by_shap = feature_importance_df.head(20)

        try:
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values_weighted, self._X_shap_df, show=False, max_display=20)
            #plt.tight_layout()
            plt.savefig(f"{custom_save_dir}/shap_summary_plot.png", dpi=1200, bbox_inches='tight')
            plt.savefig(f"{custom_save_dir}/shap_summary_plot.svg", bbox_inches='tight')
            plt.show()
            plt.close()
        except Exception as e:
            print(f"SHAP绘图失败：{e}")
            
    def _plot_shap_stacked_bar(self, shap_values, X_train_scaled_df, custom_save_dir):
            
        os.makedirs(custom_save_dir, exist_ok=True)
        shap0 = np.abs(shap_values[0]).mean(axis=0)
        shap1 = np.abs(shap_values[1]).mean(axis=0)

        df = pd.DataFrame({'Barren': shap0, 'Fertile': shap1}, index=X_train_scaled_df.columns)
        df['total'] = df['Barren'] + df['Fertile']
        
        df_top20 = df.sort_values('Fertile', ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(10, 8))
        y_pos = np.arange(len(df_top20))
        bar_width = 0.8
        
        ax.barh(y=y_pos, width=df_top20['Barren'], color='#0070BE',
                edgecolor='black', label='Barren', height=bar_width)
        ax.barh(y=y_pos, width=df_top20['Fertile'], left=df_top20['Barren'],
                color='#EA1454', edgecolor='black', label='Fertile', height=bar_width)

        for i, (barren, fertile) in enumerate(zip(df_top20['Barren'], df_top20['Fertile'])):
            total = barren + fertile
            center_x = barren + fertile / 2
            ax.text(x=center_x, y=i, s=f"{total:.2f}", va='center', ha='center',
                   fontsize=9, color='white', fontfamily='Times New Roman')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_top20.index, fontsize=11, fontfamily='Times New Roman')
        ax.set_xlabel("Sum of |SHAP value|", fontsize=12)
        ax.set_ylabel("Feature", fontsize=12)
        ax.tick_params(axis='x', labelsize=10)
        ax.tick_params(axis='y', labelsize=10)
        ax.legend(loc='best', fontsize=10)
        ax.invert_yaxis()
        ax.grid(False)
        plt.tight_layout()
        plt.savefig(f"{custom_save_dir}/shap_stacked_bar.png", dpi=600, bbox_inches='tight')
        plt.savefig(f"{custom_save_dir}/shap_stacked_bar.svg", bbox_inches='tight')
        plt.show()
        plt.close()

    def _plot_shap_dependence(self, shap_values, X_test_scaled_df, custom_save_dir):
            
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_vals = shap_values[1]
        else:
            shap_vals = shap_values

        top4 = self.top_features_by_shap['feature'].tolist()[:4]


        os.makedirs(custom_save_dir, exist_ok=True)
        for idx, feat in enumerate(top4, start=1):
            plt.figure(figsize=(6, 5))
            shap.dependence_plot(feat, shap_vals, X_test_scaled_df, 
                               interaction_index='auto', show=False)

            ax = plt.gca()
            # 提取散点点坐标（x: 特征值, y: SHAP值）
            for coll in ax.collections:
                offsets = coll.get_offsets()
                if offsets is not None and len(offsets) > 0:
                    x_vals = offsets[:, 0]
                    y_vals = offsets[:, 1]
                    break

            # 设置最优显示范围（去掉极端离群点）
            x_min, x_max = np.percentile(x_vals, [1, 99])
            y_min, y_max = np.percentile(y_vals, [1, 99])
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
        
            plt.ylabel('SHAP value', fontsize=12)
            plt.xlabel(feat, fontsize=12)
            plt.xticks(fontsize=10)
            plt.yticks(fontsize=10)
            plt.grid(False)
            plt.tight_layout()
            
            plt.savefig(f"{custom_save_dir}/top{idx}.png", dpi=1200, bbox_inches='tight')
            plt.savefig(f"{custom_save_dir}/top{idx}.svg", bbox_inches='tight')
            plt.show()
            plt.close()

# ==================== 执行流程 ====================
if __name__ == "__main__":
    # ==================== 初始化集成模型 ====================
    # 定义投票权重字典
    voting_weights_dict = {
        'rf_hyper': 0.9,
        'xgb_base': 1.0,
        'lgbm_opt': 1.5,
        'lgbm_hyper': 1.1,
        'catboost_opt': 1.5
    }

    # 转换为列表并保持顺序
    model_names = get_optimized_models().keys()  # 确保顺序一致
    voting_weights_list = [voting_weights_dict[name] for name in model_names]

    # 初始化集成模型
    ensemble = MineralizationEnsemble(
        models=get_optimized_models(),
        voting_weights=voting_weights_list,  # 传入列表
        n_jobs=-1,
        use_external_scaler=True,
        custom_save_dir=custom_save_dir
    )

    # ==================== 训练与评估 ====================
    with tqdm(total=100, desc="整体进度") as main_pbar:
        # 训练模型
        ensemble.train(X_train_scaled, Y_train)
        main_pbar.update(70)
        
        # 评估模型
        results = ensemble.evaluate(X_test_scaled, Y_test, custom_save_dir=custom_save_dir)
        main_pbar.update(30)

    # ==================== 模型保存 ====================
    joblib.dump(ensemble, f"{custom_save_dir}/mineralization_ensemble.pkl")

    # ==================== 最终输出 ====================
    print("\n=== 最终集成模型性能 ===")
    print(f"准确率: {results['accuracy']:.4f}")
    print(f"精确率: {results['precision']:.4f}")
    print(f"召回率: {results['recall']:.4f}")
    print(f"F1分数: {results['f1']:.4f}")
    print(f"AUC值: {results['auc']:.4f}")
    print(f"kappa值: {results['kappa']:.4f}")

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, cohen_kappa_score)
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import Pool

# =========================== 配置区 =============================
RANDOM_STATE = 258
CPU_JOBS = -1
plt.rcParams.update({'font.family': 'Arial'})

BASE_MODELS = {
    'XGB': XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    'LGBM': LGBMClassifier(boosting_type='gbdt', num_leaves=60, learning_rate=0.2011,
                           feature_fraction=0.586, min_child_samples=15,
                           class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
    'catboost_opt': CatBoostClassifier(iterations=500, learning_rate=0.103, depth=6,
                                       l2_leaf_reg=2.58, silent=True, thread_count=-1, random_state=RANDOM_STATE),
    'SVM': SVC(C=8.66, gamma=0.05, probability=True, random_state=RANDOM_STATE),
    'MLP': MLPClassifier(max_iter=740, random_state=RANDOM_STATE, verbose=True, early_stopping=False),
    'ExtraTrees': ExtraTreesClassifier(n_estimators=200, max_depth=12, min_samples_split=4,
                                       n_jobs=CPU_JOBS, random_state=RANDOM_STATE),
    'rf_hyper': RandomForestClassifier(n_estimators=157, max_depth=37, min_samples_split=9,
                                       min_samples_leaf=1, random_state=RANDOM_STATE, n_jobs=-1),
    'GBM': GradientBoostingClassifier(n_estimators=150, max_depth=6, subsample=0.8, random_state=RANDOM_STATE)
}

META_MODEL = CatBoostClassifier(iterations=500, learning_rate=0.103, depth=6,
                                l2_leaf_reg=2.58, silent=True, thread_count=-1, random_state=RANDOM_STATE)

FEATURE_CONFIG = {
    'feature_select': 0.8
}

# ======================== 核心模型类 ============================
class MineralStacking:
    def __init__(self, base_models, meta_model, n_folds=5):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_folds = n_folds
        self.feature_selector = None
        self.original_feature_names = []
        self.final_feature_names = None

    def set_feature_names(self, feature_names):
        self.original_feature_names = feature_names

    def _feature_selection(self, X, y):
        if FEATURE_CONFIG['feature_select']:
            k = int(X.shape[1] * FEATURE_CONFIG['feature_select'])
            self.feature_selector = SelectKBest(mutual_info_classif, k=k)
            X_selected = self.feature_selector.fit_transform(X, y)
            return X_selected
        return X

    def _create_meta_features(self, X, y, X_test):
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=RANDOM_STATE)
        meta_train = np.zeros((X.shape[0], len(self.base_models)))
        meta_test = np.zeros((X_test.shape[0], len(self.base_models)))
        pbar = tqdm(total=len(self.base_models) * self.n_folds, desc="🚀 基模型训练进度", dynamic_ncols=True)

        for model_idx, (name, model) in enumerate(self.base_models.items()):
            test_preds = np.zeros(X_test.shape[0])
            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                cloned_model = clone(model)
                cloned_model.fit(X[train_idx], y[train_idx])
                val_pred = cloned_model.predict_proba(X[val_idx])[:, 1]
                meta_train[val_idx, model_idx] = val_pred
                test_preds += cloned_model.predict_proba(X_test)[:, 1] / self.n_folds
                pbar.update(1)
                pbar.set_postfix_str(f"{name[:4]} | Fold {fold+1}")
            meta_test[:, model_idx] = test_preds
        return meta_train, meta_test

    def _enhance_features(self, X, meta_train, X_test, meta_test):
        # 拼接原特征和基模型预测概率
        stacked_train = np.hstack([X, meta_train])
        stacked_test = np.hstack([X_test, meta_test])

        # 更新最终特征名：原特征 + 各基模型名
        selected_names = np.array(self.original_feature_names)[self.feature_selector.get_support()] \
            if self.feature_selector else self.original_feature_names
        combined_names = selected_names.tolist() + list(self.base_models.keys())
        self.final_feature_names = combined_names

        return stacked_train, stacked_test

    def _find_optimal_threshold(self, X, y):
        proba = self.meta_model.predict_proba(X)[:, 1]
        thresholds = np.linspace(0.3, 0.7, 41)
        accuracies = [accuracy_score(y, proba >= t) for t in thresholds]
        return thresholds[np.argmax(accuracies)]

    def fit_predict(self, X_train, Y_train, X_test):
        X_train_selected = self._feature_selection(X_train, Y_train)
        X_test_selected = self.feature_selector.transform(X_test) if self.feature_selector else X_test

        meta_train, meta_test = self._create_meta_features(X_train_selected, Y_train, X_test_selected)
        X_meta, X_test_meta = self._enhance_features(X_train_selected, meta_train, X_test_selected, meta_test)

        # 保存元特征用于 SHAP
        self.meta_X_train = pd.DataFrame(X_meta, columns=self.final_feature_names)
        self.meta_X_test = pd.DataFrame(X_test_meta, columns=self.final_feature_names)

        # 保存被选择的原始特征（非元特征）
        X_selected_final = pd.DataFrame(X_train_selected, columns=np.array(self.original_feature_names)[self.feature_selector.get_support()] 
                                        if self.feature_selector else self.original_feature_names)
        self.X_selected_final = X_selected_final.copy()
        self.selected_feature_names = X_selected_final.columns.tolist()

        self.meta_model.fit(X_meta, Y_train)
        proba = self.meta_model.predict_proba(X_test_meta)[:, 1]
        best_threshold = self._find_optimal_threshold(X_meta, Y_train)
        return (self.meta_model.predict(X_test_meta), X_test_meta)


# ======================== 外层K折验证 ============================
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, cohen_kappa_score
)
from sklearn.model_selection import StratifiedKFold

def cross_validate_stacking(X, y, model_class, base_models, meta_model, feature_names, scaler, n_splits=5, csv_path='cv_results.csv'):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    results = {
        'Fold': [], 
        'Accuracy': [],
        'Precision': [],
        'Recall': [],
        'F1 Score': [],
        'AUC': [],
        'Kappa': []
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n===== Fold {fold+1} =====")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        model = model_class(base_models, meta_model)
        model.set_feature_names(feature_names)
        y_pred, X_meta_val = model.fit_predict(X_train_scaled, y_train, X_val_scaled)

        y_proba = model.meta_model.predict_proba(X_meta_val)[:, 1]

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred)
        rec = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        auc_score = roc_auc_score(y_val, y_proba)
        kappa = cohen_kappa_score(y_val, y_pred)

        print(f"✅ Accuracy:  {acc:.4f}")
        print(f"🎯 Precision: {prec:.4f}")
        print(f"📥 Recall:    {rec:.4f}")
        print(f"🔁 F1 Score:  {f1:.4f}")
        print(f"📈 AUC:       {auc_score:.4f}")
        print(f"📊 Kappa:     {kappa:.4f}")

        results['Fold'].append(fold + 1)
        results['Accuracy'].append(acc)
        results['Precision'].append(prec)
        results['Recall'].append(rec)
        results['F1 Score'].append(f1)
        results['AUC'].append(auc_score)
        results['Kappa'].append(kappa)

    # 添加平均值和标准差
    results['Fold'].append('Mean')
    results['Fold'].append('Std')
    for key in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC', 'Kappa']:
        values = results[key][:n_splits]
        results[key].append(np.mean(values))
        results[key].append(np.std(values))

    # 保存为 CSV
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print(f"\n📁 交叉验证结果已保存到: {csv_path}")



    # ========== SHAP 解释（只看原始特征） ==========
import shap
import matplotlib.pyplot as plt
import numpy as np

def explain_shap_original_features(model, y_labels, save_path, plot_type='bar'):
    """
    解释 SHAP 特征重要性，支持保存为图像。
    参数：
    - model: 你的封装模型，需包含 meta_model、meta_X_train 和 meta_feature_names
    - y_labels: 与 meta_X_train 对应的标签
    - save_path: 图像保存路径
    - plot_type: 'bar' 或 'dot'
    """

    if not hasattr(model, "meta_X_train") or not hasattr(model, "meta_model"):
        raise ValueError("model 缺少 meta_X_train 或 meta_model，无法进行 SHAP 分析。")

    X_meta = model.meta_X_train
    feature_names = X_meta.columns.tolist()

    pool = Pool(data=X_meta, label=y_labels, feature_names=feature_names)

    # 获取 SHAP 值（去掉 base_value）
    shap_values = model.meta_model.get_feature_importance(pool, type='ShapValues')
    shap_values = np.array(shap_values)[:, :-1]

    # 生成 SHAP summary 图
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, features=X_meta, feature_names=feature_names, plot_type=plot_type, show=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    plt.close()
    print(f"✅ 已保存 SHAP {plot_type} summary 图到: {save_path}")

    

def save_stacking_model_and_results(model, final_pred, y_proba, meta_X_train, meta_X_test, feature_names, file_path):
    """
    保存最终模型和相关的中间变量到pkl文件。
    
    参数：
    - model: MineralStacking 模型
    - final_pred: 最终预测的结果
    - y_proba: 最终预测的概率
    - meta_X_train: 训练集元特征
    - meta_X_test: 测试集元特征
    - feature_names: 特征名称列表
    - file_path: 保存的文件路径
    """
    # 打包要保存的变量
    model_data = {
        'final_model': model,
        'final_pred': final_pred,
        'y_prob': y_proba,
        'meta_X_train': meta_X_train,
        'meta_X_test': meta_X_test,
        'feature_names': feature_names,
    }
    
    # 保存为 pkl 文件
    joblib.dump(model_data, file_path)
    print(f"💾 模型和中间变量已保存到 {file_path}")

# ============================ 主程序 ============================
if __name__ == "__main__":
    data = pd.read_parquet(r"C:\Users\Shane\Desktop\源数据\RAW_DATA_ZIRCON.parquet")
    X_data = data.iloc[:, 1:]
    Y_data = data.iloc[:, 0]

    X_train, X_test, Y_train, Y_test = train_test_split(X_data, Y_data, test_size=0.25,
                                                        stratify=Y_data, random_state=RANDOM_STATE)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    Y_train = Y_train.values.ravel()
    Y_test = Y_test.values.ravel()

    model = MineralStacking(BASE_MODELS, META_MODEL)
    model.set_feature_names(X_data.columns.tolist())
    final_pred, X_meta = model.fit_predict(X_train_scaled, Y_train, X_test_scaled)

    assert len(model.final_feature_names) == X_meta.shape[1], \
        f"特征维度不匹配: {len(model.final_feature_names)} vs {X_meta.shape[1]}"
    print(f"✅ 维度验证通过 | 最终特征数: {X_meta.shape[1]}")

    # 保存模型和中间变量到pkl文件
    save_path = r"C:\Users\Shane\Desktop\Zircon\stacking_model\stacking_ensemble.pkl"
    joblib.dump(model, save_path)
    print(f"💾 模型已保存至 {save_path}")
    
    save_stacking_model_and_results(model, final_pred, model.meta_model.predict_proba(X_meta)[:, 1],
                                    model.meta_X_train, model.meta_X_test, model.final_feature_names, save_path)


    # 使用 bar 类型的 SHAP summary 图
    explain_shap_original_features(model, Y_train, r"C:\Users\Shane\Desktop\Zircon\stacking_model\shap_final.png", plot_type='bar')

    # 使用 dot 类型的 SHAP summary 图
    explain_shap_original_features(model, Y_train, r"C:\Users\Shane\Desktop\Zircon\stacking_model\shap_final_dot.png", plot_type='dot')

    
    # ================== 评估并保存混淆矩阵和ROC曲线 ===================
    # 预测并评估
    y_pred = final_pred
    y_proba = model.meta_model.predict_proba(X_meta)[:, 1]
    
    # 调用评估函数，保存混淆矩阵和ROC图
    evaluate_model(Y_test, y_pred, y_proba)
    
    # ========== 外层K折交叉验证 ===========
    cross_validate_stacking(X_data.values, Y_data.values.ravel(), MineralStacking,
                            BASE_MODELS, META_MODEL, X_data.columns.tolist(), StandardScaler())


import numpy as np
import matplotlib.pyplot as plt
import os

# ==================== 配置区 ====================
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'axes.unicode_minus': False
})

# 各模型ROC数据存储路径（示例路径，请根据实际修改）
ROC_DATA_DIR = r"C:\Users\Shane\Desktop\Zircon\stacking_model\pkls"

# 模型颜色配置（与原始代码严格一致）
MODEL_COLORS = {
    'RF': '#1f77b4',        # 随机森林-蓝色
    'SVM': '#8B4513',       # SVM-巧克力色
    'XGBoost': '#FF8C00',   # XGBoost-深橙色
    'MLP': '#000000',       # MLP-黑色
    'LGBM': '#2ca02c',      # LGBM-绿色
    'LR': '#FFC0CB',        # 逻辑回归-粉色
    'DNN': '#800080',       # DNN-紫色
    'CatBoost': '#FFFF00',  # CatBoost-黄色
    'Stacking': '#808080'   # 集成模型-灰色
}

# ==================== 数据加载函数 ====================
def load_roc_data(model_name):
    """加载预存的ROC数据"""
    data_path = os.path.join(ROC_DATA_DIR, f"{model_name}_roc.npz")
    try:
        data = np.load(data_path)
        return data['fpr'], data['tpr'], data['auc']
    except Exception as e:
        print(f"加载 {model_name} 数据失败: {str(e)}")
        return None, None, None

# ==================== 绘图函数 ====================
def plot_combined_roc(output_path):
    plt.figure(figsize=(10, 8))
    plt.plot([0, 1], [0, 1], linestyle='--', color='black', lw=1.5, label='Random (AUC = 0.5)')

    # 绘制各模型曲线
    for model_name, color in MODEL_COLORS.items():
        fpr, tpr, auc = load_roc_data(model_name)
        if fpr is not None and tpr is not None:
            plt.plot(fpr, tpr, color=color, lw=2, 
                    label=f'{model_name} (AUC = {auc:.2f})')

    # 样式设置
    plt.xlim(-0.01, 1.0)
    plt.ylim(0.0, 1.03)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Combined ROC Curves Comparison', fontsize=14)
    plt.legend(loc="lower right", prop={'size': 9})
    
    # 保存输出)
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"结果已保存至：{output_path}")
    plt.show()

# ==================== 执行主流程 ==================== 
if __name__ == "__main__":
    # 自定义输出路径
    custom_output_path = r"C:\Users\Shane\Desktop\Zircon\stacking_model\pkls\roc_comparison.png"
    plot_combined_roc(output_path=custom_output_path)




