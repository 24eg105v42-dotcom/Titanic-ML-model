# ============================================================
#   Predictive Modeling Using Machine Learning
#   Dataset: Titanic Survival Prediction
#   Models: Logistic Regression, Decision Tree, Random Forest
#   Author: Gayatri
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 120

# ── 1. GENERATE DATASET ──────────────────────────────────────
print("=" * 55)
print("  PREDICTIVE MODELING — TITANIC SURVIVAL")
print("=" * 55)

np.random.seed(42)
n = 891

pclass = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
sex    = np.random.choice([0, 1], n, p=[0.65, 0.35])   # 0=male, 1=female
age    = np.clip(np.where(pclass==1, np.random.normal(38,14,n),
                 np.where(pclass==2, np.random.normal(30,12,n),
                          np.random.normal(25,12,n))), 0.5, 80)
fare   = np.where(pclass==1, np.random.exponential(80,n),
         np.where(pclass==2, np.random.exponential(20,n),
                  np.random.exponential(12,n)))
sibsp  = np.random.choice([0,1,2,3], n, p=[0.68,0.23,0.06,0.03])
parch  = np.random.choice([0,1,2,3], n, p=[0.76,0.13,0.08,0.03])

surv_prob = np.clip(
    0.10 + 0.45*(sex==1) + 0.25*(pclass==1) +
    0.05*(pclass==2) - 0.10*(pclass==3), 0, 1)
survived = (np.random.rand(n) < surv_prob).astype(int)

df = pd.DataFrame({
    'pclass': pclass, 'sex': sex, 'age': age,
    'sibsp': sibsp,   'parch': parch, 'fare': fare,
    'survived': survived
})

print(f"\n📌 Dataset Shape : {df.shape}")
print(f"📌 Survived      : {survived.sum()} ({survived.mean()*100:.1f}%)")
print(f"📌 Not Survived  : {n-survived.sum()} ({(1-survived.mean())*100:.1f}%)")

# ── 2. PREPARE DATA ──────────────────────────────────────────
X = df.drop('survived', axis=1)
y = df['survived']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

print(f"\n📊 Training set  : {X_train.shape[0]} samples")
print(f"📊 Testing set   : {X_test.shape[0]} samples")

# ── 3. TRAIN MODELS ──────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
print("\n" + "=" * 55)
print("  MODEL TRAINING & EVALUATION")
print("=" * 55)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    cm      = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    results[name] = {
        'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
        'accuracy': acc, 'cm': cm, 'fpr': fpr,
        'tpr': tpr,      'auc': roc_auc
    }
    print(f"\n✅ {name}")
    print(f"   Accuracy : {acc*100:.2f}%")
    print(f"   AUC      : {roc_auc:.4f}")
    print(f"   Report:\n{classification_report(y_test, y_pred, target_names=['Died','Survived'])}")

# ── 4. CONFUSION MATRICES ────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight='bold')

for ax, (name, res) in zip(axes, results.items()):
    sns.heatmap(res['cm'], annot=True, fmt='d', cmap='Blues',
                ax=ax, linewidths=1,
                xticklabels=['Died','Survived'],
                yticklabels=['Died','Survived'])
    ax.set_title(f"{name}\nAccuracy: {res['accuracy']*100:.1f}%")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/01_confusion_matrices.png", bbox_inches='tight')
print("\n✅ Saved: outputs/01_confusion_matrices.png")
plt.close()

# ── 5. ROC CURVES ────────────────────────────────────────────
colors = ['#3498db', '#e74c3c', '#2ecc71']
plt.figure(figsize=(8, 6))
plt.plot([0,1],[0,1],'k--', label='Random Classifier (AUC = 0.50)')

for (name, res), color in zip(results.items(), colors):
    plt.plot(res['fpr'], res['tpr'], color=color, lw=2,
             label=f"{name} (AUC = {res['auc']:.2f})")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison", fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/02_roc_curves.png", bbox_inches='tight')
print("✅ Saved: outputs/02_roc_curves.png")
plt.close()

# ── 6. MODEL ACCURACY COMPARISON ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Performance Comparison", fontsize=14, fontweight='bold')

names  = list(results.keys())
accs   = [r['accuracy']*100 for r in results.values()]
aucs   = [r['auc'] for r in results.values()]

bars = axes[0].bar(names, accs, color=['#3498db','#e74c3c','#2ecc71'],
                   edgecolor='white', width=0.4)
axes[0].set_title("Accuracy Comparison (%)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(0, 100)
axes[0].tick_params(axis='x', rotation=15)
for bar, acc in zip(bars, accs):
    axes[0].annotate(f"{acc:.1f}%",
                     (bar.get_x()+0.1, bar.get_height()+0.5))

bars2 = axes[1].bar(names, aucs, color=['#3498db','#e74c3c','#2ecc71'],
                    edgecolor='white', width=0.4)
axes[1].set_title("AUC Score Comparison")
axes[1].set_ylabel("AUC Score")
axes[1].set_ylim(0, 1)
axes[1].tick_params(axis='x', rotation=15)
for bar, a in zip(bars2, aucs):
    axes[1].annotate(f"{a:.3f}",
                     (bar.get_x()+0.08, a+0.005))

plt.tight_layout()
plt.savefig("outputs/03_model_comparison.png", bbox_inches='tight')
print("✅ Saved: outputs/03_model_comparison.png")
plt.close()

# ── 7. FEATURE IMPORTANCE (Random Forest) ────────────────────
rf_model   = results['Random Forest']['model']
feat_names = ['Pclass','Sex','Age','SibSp','Parch','Fare']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8, 5))
bars = plt.bar(range(len(feat_names)),
               importances[indices],
               color='#9b59b6', edgecolor='white')
plt.xticks(range(len(feat_names)),
           [feat_names[i] for i in indices])
plt.title("Feature Importance — Random Forest", fontweight='bold')
plt.ylabel("Importance Score")
for bar, imp in zip(bars, importances[indices]):
    plt.annotate(f"{imp:.3f}", (bar.get_x()+0.1, imp+0.002))
plt.tight_layout()
plt.savefig("outputs/04_feature_importance.png", bbox_inches='tight')
print("✅ Saved: outputs/04_feature_importance.png")
plt.close()

# ── 8. SUMMARY ───────────────────────────────────────────────
best = max(results, key=lambda x: results[x]['accuracy'])
print("\n" + "=" * 55)
print("  FINAL SUMMARY")
print("=" * 55)
for name, res in results.items():
    print(f"  {name:25s} → Acc: {res['accuracy']*100:.2f}%  AUC: {res['auc']:.4f}")
print(f"\n🏆 Best Model: {best} ({results[best]['accuracy']*100:.2f}%)")
print("\n✅ All outputs saved in 'outputs/' folder")
print("=" * 55)
