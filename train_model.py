"""
=============================================================
HDI PREDICTOR - Model Training Script
=============================================================
Performs EDA, trains multiple regression models,
selects the best by R² score, saves model + scaler + metrics.

Usage:
    python train_model.py
=============================================================
"""

import os
import sys
import json

# Force UTF-8 output on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # Non-interactive backend (no GUI)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
)
import joblib

warnings.filterwarnings('ignore')

# ── Optional XGBoost ──────────────────────────────────────────
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("  [INFO] XGBoost not installed – skipping.")

# =============================================================
# PATHS
# =============================================================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET     = os.path.join(BASE_DIR, 'dataset', 'hdi_dataset.csv')
MODEL_DIR   = os.path.join(BASE_DIR, 'model')
IMAGES_DIR  = os.path.join(BASE_DIR, 'static', 'images')
METRICS_FILE = os.path.join(MODEL_DIR, 'metrics.json')

for d in (MODEL_DIR, IMAGES_DIR):
    os.makedirs(d, exist_ok=True)

# =============================================================
# CONSTANTS
# =============================================================
FEATURES = [
    'Life_Expectancy',
    'Mean_Years_Schooling',
    'Expected_Years_Schooling',
    'GNI_Per_Capita',
]
TARGET   = 'HDI_Value'

CATEGORY_COLORS = {
    'Very High': '#06d6a0',
    'High':      '#00d4ff',
    'Medium':    '#ffd166',
    'Low':       '#ff6b6b',
}
CATEGORY_ORDER = ['Very High', 'High', 'Medium', 'Low']


def get_category(v: float) -> str:
    """Convert HDI value to UNDP category label."""
    if v >= 0.800:
        return 'Very High'
    elif v >= 0.700:
        return 'High'
    elif v >= 0.550:
        return 'Medium'
    return 'Low'


# =============================================================
# PLOT STYLE HELPERS
# =============================================================
DARK_BG   = '#0d1117'
CARD_BG   = '#161b22'
TEXT_CLR  = '#e6edf3'
MUTED_CLR = '#8b949e'

def _fig_style(fig, axes=None):
    """Apply dark background to a figure and optional axes list."""
    fig.patch.set_facecolor(DARK_BG)
    if axes is None:
        return
    for ax in (axes if hasattr(axes, '__iter__') else [axes]):
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT_CLR, labelsize=10)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        if ax.get_title():
            ax.title.set_color(TEXT_CLR)
        for spine in ax.spines.values():
            spine.set_edgecolor('#21262d')

def _save(name: str):
    path = os.path.join(IMAGES_DIR, name)
    plt.savefig(path, dpi=110, bbox_inches='tight', facecolor=DARK_BG)
    plt.close()
    print(f"    [OK] {name}")


# =============================================================
# STEP 1 – LOAD & CLEAN DATA
# =============================================================
print("=" * 62)
print("  HDI PREDICTOR - MODEL TRAINING")
print("=" * 62)
print("\n[1/6] Loading dataset...")

df = pd.read_csv(DATASET)
print(f"  Shape : {df.shape}")
print(f"  Nulls :\n{df.isnull().sum().to_string()}")

df.dropna(subset=FEATURES + [TARGET], inplace=True)
df['GNI_Per_Capita'] = df['GNI_Per_Capita'].clip(lower=100)
df['HDI_Category']   = df[TARGET].apply(get_category)

cat_dist = df['HDI_Category'].value_counts().to_dict()
print(f"\n  After cleaning: {df.shape}")
print(f"  Category counts: {cat_dist}")


# =============================================================
# STEP 2 – EDA PLOTS
# =============================================================
print("\n[2/6] Generating EDA plots...")

plt.style.use('dark_background')
sns.set_palette('husl')

feature_labels = {
    'Life_Expectancy':          'Life Expectancy (yrs)',
    'Mean_Years_Schooling':     'Mean Yrs Schooling',
    'Expected_Years_Schooling': 'Expected Yrs Schooling',
    'GNI_Per_Capita':           'GNI per Capita (PPP $)',
}

# ── Plot 1 : HDI Distribution histogram ──────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df['HDI_Value'], bins=28, color='#00d4ff', edgecolor=DARK_BG, alpha=0.85)
for threshold, color, label in [
    (0.800, '#06d6a0', 'Very High ≥ 0.800'),
    (0.700, '#7b61ff', 'High ≥ 0.700'),
    (0.550, '#ffd166', 'Medium ≥ 0.550'),
]:
    ax.axvline(threshold, color=color, linestyle='--', linewidth=2, label=label)
ax.set_xlabel('HDI Value', fontsize=12)
ax.set_ylabel('Number of Countries', fontsize=12)
ax.set_title('Global HDI Distribution', fontsize=15, fontweight='bold')
ax.legend(fontsize=10, facecolor=CARD_BG, labelcolor=TEXT_CLR)
_fig_style(fig, ax)
_save('hdi_distribution.png')

# ── Plot 2 : Category distribution (bar + pie) ───────────────
cat_counts = df['HDI_Category'].value_counts().reindex(CATEGORY_ORDER).fillna(0)
c_colors   = [CATEGORY_COLORS[c] for c in CATEGORY_ORDER]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
bars = ax1.bar(CATEGORY_ORDER, cat_counts.values, color=c_colors, edgecolor=DARK_BG, alpha=0.85)
for bar, v in zip(bars, cat_counts.values):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
             str(int(v)), ha='center', color=TEXT_CLR, fontsize=12, fontweight='bold')
ax1.set_title('Countries per HDI Category', fontsize=13, fontweight='bold')
ax1.set_xlabel('Category', fontsize=11)
ax1.set_ylabel('Count', fontsize=11)
_fig_style(fig, ax1)

ax2.pie(cat_counts.values, labels=CATEGORY_ORDER, colors=c_colors,
        autopct='%1.1f%%', startangle=90,
        textprops={'color': TEXT_CLR, 'fontsize': 11},
        wedgeprops={'edgecolor': DARK_BG, 'linewidth': 2})
ax2.set_title('HDI Category Share', fontsize=13, fontweight='bold')
ax2.set_facecolor(CARD_BG)
fig.patch.set_facecolor(DARK_BG)
_save('category_distribution.png')

# ── Plot 3 : Correlation heatmap ─────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
            linewidths=0.5, linecolor=DARK_BG,
            annot_kws={'size': 12, 'color': TEXT_CLR})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
_fig_style(fig, ax)
ax.tick_params(colors=TEXT_CLR, labelsize=10)
plt.xticks(rotation=25, ha='right')
_save('correlation_heatmap.png')

# ── Plot 4 : Scatter plots — each feature vs HDI ─────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
sc_colors = [CATEGORY_COLORS.get(c, '#cccccc') for c in df['HDI_Category']]

for i, feat in enumerate(FEATURES):
    axes[i].scatter(df[feat], df['HDI_Value'],
                    c=sc_colors, alpha=0.72, s=45, edgecolors='white', linewidth=0.25)
    z  = np.polyfit(df[feat], df['HDI_Value'], 1)
    xl = np.linspace(df[feat].min(), df[feat].max(), 120)
    axes[i].plot(xl, np.poly1d(z)(xl), '--', color='white', alpha=0.55, linewidth=1.5)
    axes[i].set_xlabel(feature_labels[feat], fontsize=10)
    axes[i].set_ylabel('HDI Value', fontsize=10)
    axes[i].set_title(f'{feature_labels[feat]} vs HDI', fontsize=11, fontweight='bold')

from matplotlib.patches import Patch
legend_els = [Patch(facecolor=v, label=k, edgecolor='white') for k, v in CATEGORY_COLORS.items()]
fig.legend(handles=legend_els, loc='lower center', ncol=4, fontsize=10,
           facecolor=CARD_BG, labelcolor=TEXT_CLR, framealpha=0.9)
fig.suptitle('Feature vs HDI Scatter Plots', fontsize=14, fontweight='bold', color=TEXT_CLR, y=1.01)
_fig_style(fig, list(axes))
plt.tight_layout()
_save('scatter_plots.png')

# ── Plot 5 : Boxplots by category ────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for i, feat in enumerate(FEATURES):
    sns.boxplot(x='HDI_Category', y=feat, data=df,
                order=CATEGORY_ORDER, palette=CATEGORY_COLORS,
                ax=axes[i], linewidth=1.2)
    axes[i].set_title(f'{feature_labels[feat]} by Category', fontsize=11, fontweight='bold')
    axes[i].set_xlabel('HDI Category', fontsize=10)
    axes[i].set_ylabel(feature_labels[feat], fontsize=10)
fig.suptitle('Feature Distribution by HDI Category', fontsize=14, fontweight='bold', color=TEXT_CLR, y=1.01)
_fig_style(fig, list(axes))
plt.tight_layout()
_save('boxplots.png')

# ── Plot 6 : Overlapping histograms per category ─────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
for i, feat in enumerate(FEATURES):
    for cat in CATEGORY_ORDER:
        axes[i].hist(df[df['HDI_Category'] == cat][feat],
                     bins=14, alpha=0.55, label=cat,
                     color=CATEGORY_COLORS[cat], edgecolor='white', linewidth=0.2)
    axes[i].set_title(f'Distribution of {feature_labels[feat]}', fontsize=11, fontweight='bold')
    axes[i].set_xlabel(feature_labels[feat], fontsize=10)
    axes[i].set_ylabel('Count', fontsize=10)
    axes[i].legend(fontsize=9, facecolor=CARD_BG, labelcolor=TEXT_CLR)
fig.suptitle('Feature Distributions by HDI Category', fontsize=14, fontweight='bold', color=TEXT_CLR, y=1.01)
_fig_style(fig, list(axes))
plt.tight_layout()
_save('distributions.png')


# =============================================================
# STEP 3 – PREPARE TRAINING DATA
# =============================================================
print("\n[3/6] Preparing training data...")

X = df[FEATURES].copy()
y = df[TARGET].copy()

# Log-transform GNI to reduce right skewness
X['GNI_Per_Capita'] = np.log1p(X['GNI_Per_Capita'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df['HDI_Category']
)

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)

print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")


# =============================================================
# STEP 4 – TRAIN MODELS
# =============================================================
print("\n[4/6] Training models...")

models: dict = {
    'Linear Regression': LinearRegression(),
    'Random Forest':     RandomForestRegressor(n_estimators=300, random_state=42,
                                               max_depth=12, min_samples_leaf=1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.04,
                                                    max_depth=5, random_state=42),
}
if XGBOOST_AVAILABLE:
    models['XGBoost'] = XGBRegressor(n_estimators=300, learning_rate=0.04,
                                     max_depth=6, random_state=42, verbosity=0)

results: dict = {}
for name, mdl in models.items():
    mdl.fit(X_train_sc, y_train)
    y_pred = mdl.predict(X_test_sc)

    mae  = float(mean_absolute_error(y_test, y_pred))
    mse  = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2   = float(r2_score(y_test, y_pred))

    y_pred_cat = [get_category(v) for v in y_pred]
    y_test_cat = [get_category(v) for v in y_test]
    acc = float(accuracy_score(y_test_cat, y_pred_cat))

    results[name] = dict(model=mdl, MAE=round(mae,4), MSE=round(mse,4),
                         RMSE=round(rmse,4), R2=round(r2,4), Accuracy=round(acc,4))
    print(f"  {name:<22} R²={r2:.4f}  MAE={mae:.4f}  Acc={acc:.4f}")


# =============================================================
# STEP 5 – SELECT BEST & GENERATE REMAINING PLOTS
# =============================================================
best_name  = max(results, key=lambda k: results[k]['R2'])
best_model = results[best_name]['model']
print(f"\n[5/6] Best Model: {best_name} (R2={results[best_name]['R2']})")

y_pred_best  = best_model.predict(X_test_sc)
y_pred_cats  = [get_category(v) for v in y_pred_best]
y_test_cats  = [get_category(v) for v in y_test]

acc       = float(accuracy_score(y_test_cats, y_pred_cats))
precision = float(precision_score(y_test_cats, y_pred_cats,
                                   labels=CATEGORY_ORDER, average='weighted', zero_division=0))
recall    = float(recall_score(y_test_cats, y_pred_cats,
                                labels=CATEGORY_ORDER, average='weighted', zero_division=0))
f1        = float(f1_score(y_test_cats, y_pred_cats,
                            labels=CATEGORY_ORDER, average='weighted', zero_division=0))

# ── Feature importance ───────────────────────────────────────
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    importances = np.abs(best_model.coef_)
else:
    importances = np.ones(len(FEATURES)) / len(FEATURES)

imp_df = pd.DataFrame({'Feature': FEATURES, 'Importance': importances}) \
           .sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 5))
bar_cols = ['#ff6b6b', '#ffd166', '#00d4ff', '#06d6a0'][:len(FEATURES)]
h_bars   = ax.barh(imp_df['Feature'], imp_df['Importance'],
                   color=bar_cols, edgecolor=DARK_BG, alpha=0.88)
for bar in h_bars:
    w = bar.get_width()
    ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{w:.4f}', va='center', color=TEXT_CLR, fontsize=11)
ax.set_xlabel('Feature Importance', fontsize=12)
ax.set_title(f'Feature Importance  ({best_name})', fontsize=14, fontweight='bold')
_fig_style(fig, ax)
_save('feature_importance.png')

# ── Model comparison chart ───────────────────────────────────
m_names    = list(results.keys())
r2_vals    = [results[m]['R2']       for m in m_names]
acc_vals   = [results[m]['Accuracy'] for m in m_names]
bar_colors = ['#06d6a0' if m == best_name else '#00d4ff' for m in m_names]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
for ax, vals, title, ylabel in [
    (ax1, r2_vals,  'R² Score Comparison',       'R² Score'),
    (ax2, acc_vals, 'Category Accuracy Comparison','Accuracy'),
]:
    bars = ax.bar(m_names, vals, color=bar_colors, edgecolor=DARK_BG, alpha=0.88)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', color=TEXT_CLR, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, 1.12)
    plt.setp(ax.get_xticklabels(), rotation=18, ha='right', fontsize=10)
fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold', color=TEXT_CLR, y=1.01)
_fig_style(fig, [ax1, ax2])
_save('model_comparison.png')

# ── Confusion matrix ─────────────────────────────────────────
cm = confusion_matrix(y_test_cats, y_pred_cats, labels=CATEGORY_ORDER)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=CATEGORY_ORDER, yticklabels=CATEGORY_ORDER,
            linewidths=0.5, linecolor=DARK_BG, annot_kws={'size': 14})
ax.set_title('Confusion Matrix (Category Prediction)', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted', fontsize=11)
ax.set_ylabel('Actual', fontsize=11)
_fig_style(fig, ax)
_save('confusion_matrix.png')


# =============================================================
# STEP 6 – SAVE MODEL, SCALER & METRICS
# =============================================================
print("\n[6/6] Saving artifacts...")

joblib.dump(best_model, os.path.join(MODEL_DIR, 'hdi_model.pkl'))
joblib.dump(scaler,     os.path.join(MODEL_DIR, 'scaler.pkl'))

# Build metrics dict (strip model objects)
all_models_metrics = {
    name: {k: v for k, v in vals.items() if k != 'model'}
    for name, vals in results.items()
}

metrics = {
    'best_model': best_name,
    'dataset_info': {
        'total_countries': int(len(df)),
        'features': FEATURES,
        'target': TARGET,
        'category_distribution': {k: int(v) for k, v in cat_dist.items()},
    },
    'regression_metrics': {
        'MAE':  round(float(mean_absolute_error(y_test, y_pred_best)), 4),
        'MSE':  round(float(mean_squared_error(y_test, y_pred_best)), 4),
        'RMSE': round(float(np.sqrt(mean_squared_error(y_test, y_pred_best))), 4),
        'R2':   round(float(r2_score(y_test, y_pred_best)), 4),
    },
    'classification_metrics': {
        'Accuracy':  round(acc, 4),
        'Precision': round(precision, 4),
        'Recall':    round(recall, 4),
        'F1_Score':  round(f1, 4),
    },
    'all_models': all_models_metrics,
    'feature_importance': {
        feat: round(float(imp), 6)
        for feat, imp in zip(FEATURES, importances)
    },
}

with open(METRICS_FILE, 'w') as fh:
    json.dump(metrics, fh, indent=2)

print("    ✓ hdi_model.pkl")
print("    ✓ scaler.pkl")
print("    ✓ metrics.json")

print("\n" + "=" * 62)
print(f"  TRAINING COMPLETE!")
print(f"  Best Model : {best_name}")
print(f"  R2 Score   : {results[best_name]['R2']}")
print(f"  Accuracy   : {results[best_name]['Accuracy']}")
print(f"  EDA plots  : {IMAGES_DIR}")
print("=" * 62)
