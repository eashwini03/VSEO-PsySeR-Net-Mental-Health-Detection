import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from tensorflow.keras import layers, models, regularizers, callbacks
from tensorflow.keras.utils import to_categorical
from utils import load_metrics,EDA,evalution,feature_importanceplot,comparisonevaluation
# ─────────────────────────────────────────────
# DATA COLLECTION — Load & Filter Females
# ─────────────────────────────────────────────
print("=" * 60)
print("DATA COLLECTION")
print("=" * 60)

df = pd.read_csv("Dataset/survey.csv")
print(f"Original dataset shape: {df.shape}")

df['Gender'] = (
    df['Gender']
    .astype(str)
    .str.strip()
    .str.lower()
)

female_labels = [
    'female', 'f', 'woman', 'cis female',
    'female (cis)', 'cis-female/femme',
    'female (trans)', 'trans-female',
    'trans woman', 'femake', 'femail'
]

df = df[df['Gender'].isin(female_labels)].copy()
print(f"Female-only dataset shape: {df.shape}")
print(f"Female participant count: {len(df)}\n")


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
print("=" * 60)
print("PREPROCESSING")
print("=" * 60)

selected_cols = [
    'Age', 'self_employed', 'family_history', 'treatment',
    'work_interfere', 'no_employees', 'remote_work',
    'tech_company', 'benefits', 'care_options', 'wellness_program',
    'seek_help', 'anonymity', 'leave', 'mental_health_consequence',
    'phys_health_consequence', 'coworkers', 'supervisor',
    'mental_health_interview', 'phys_health_interview',
    'mental_vs_physical', 'obs_consequence'
]

df = df[[c for c in selected_cols if c in df.columns]].copy()
print(f"Selected features: {df.shape[1]} columns")

# ── Age cleaning (remove noisy/outlier ages) ──
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df = df[(df['Age'] >= 18) & (df['Age'] <= 65)]
print(f"After age cleaning: {len(df)} rows")

# ── Mode imputation for missing values ──
missing_before = df.isnull().sum().sum()
for col in df.columns:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)
missing_after = df.isnull().sum().sum()
print(f"Missing values: {missing_before} → {missing_after}")

# ── One-Hot Encoding for categorical columns ──
categorical_cols = df.select_dtypes(include='object').columns.tolist()
print(f"Categorical columns to encode: {len(categorical_cols)}")
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
print(f"Shape after one-hot encoding: {df.shape}")

# ── Min-Max Scaling for numerical features ──
scaler = MinMaxScaler()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
print("Min-Max scaling applied to numerical features.\n")

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

raw = pd.read_csv("Dataset/survey.csv")
raw['Gender'] = raw['Gender'].astype(str).str.strip().str.lower()
raw = raw[raw['Gender'].isin(female_labels)].copy()
raw['Age'] = pd.to_numeric(raw['Age'], errors='coerce')
raw = raw[(raw['Age'] >= 18) & (raw['Age'] <= 65)].copy()

eng_cols = [
    'work_interfere', 'leave', 'mental_health_consequence',
    'family_history', 'treatment', 'obs_consequence', 'supervisor'
]
for col in eng_cols:
    if col in raw.columns:
        raw[col].fillna(raw[col].mode()[0], inplace=True)

# ── Stress Index ──
work_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3}
leave_map = {
    'Very easy': 0, 'Somewhat easy': 1,
    'Somewhat difficult': 2, 'Very difficult': 3
}
mh_map = {'No': 0, 'Maybe': 1, 'Yes': 2}

raw['work_interfere_num'] = raw['work_interfere'].map(work_map).fillna(0)
raw['leave_num'] = raw['leave'].map(leave_map).fillna(0)
raw['mh_cons_num'] = raw['mental_health_consequence'].map(mh_map).fillna(0)

raw['Stress_Index'] = (
    raw['work_interfere_num'] +
    raw['leave_num'] +
    raw['mh_cons_num']
)

# ── Behavioral Risk Score ──
yes_no = {'No': 0, 'Yes': 1}
sup_map = {'No': 2, 'Some of them': 1, 'Yes': 0}

raw['Behavioral_Risk_Score'] = (
    raw['family_history'].map(yes_no).fillna(0) +
    raw['treatment'].map(yes_no).fillna(0) +
    raw['obs_consequence'].map(yes_no).fillna(0) +
    raw['supervisor'].map(sup_map).fillna(1)
)

# ── Severity Score & Labels ──
severity_score = raw['Stress_Index'] + raw['Behavioral_Risk_Score']

conditions = [
    severity_score <= 2,
    (severity_score > 2) & (severity_score <= 5),
    (severity_score > 5) & (severity_score <= 8),
    (severity_score > 8) & (severity_score <= 11),
    severity_score > 11
]
labels_list = ['Healthy', 'Anxiety', 'Depression', 'Stress', 'Severe Disorder']

raw['Mental_Severity'] = np.select(conditions, labels_list, default='Healthy')

# ── Binary Label ──
raw['Binary_Label'] = raw['Mental_Severity'].apply(
    lambda x: 0 if x == 'Healthy' else 1
)

# ── Multi-class Label ──
multi_map = {
    'Healthy': 0,
    'Anxiety': 1,
    'Depression': 2,
    'Stress': 3,
    'Severe Disorder': 3
}
raw['Multi_Label'] = raw['Mental_Severity'].map(multi_map)

eng_features = raw[['Stress_Index', 'Behavioral_Risk_Score',
                     'Binary_Label', 'Multi_Label']].copy()
eng_features.index = raw.index
df = df.reset_index(drop=True)
eng_features = eng_features.reset_index(drop=True)

min_len = min(len(df), len(eng_features))
df = df.iloc[:min_len].copy()
eng_features = eng_features.iloc[:min_len].copy()

df['Stress_Index'] = eng_features['Stress_Index'].values
df['Behavioral_Risk_Score'] = eng_features['Behavioral_Risk_Score'].values
binary_labels = eng_features['Binary_Label'].values
multi_labels = eng_features['Multi_Label'].values
EDA()
# ─────────────────────────────────────────────
# 5. FEATURE SELECTION — Vision-Strike Evolutionary Optimization (VSEO)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE SELECTION — VSEO")
print("=" * 60)

feature_df = df.drop(columns=['Stress_Index', 'Behavioral_Risk_Score'],
                     errors='ignore')
X_raw = feature_df.values
y_bin = binary_labels

feat_with_target = feature_df.copy()
feat_with_target['__target__'] = y_bin
corr_vals_series = feat_with_target.corr()['__target__'].drop('__target__').abs()
corr_vals = corr_vals_series.values  
corr_threshold = corr_vals_series.quantile(0.20)
corr_selected = corr_vals_series[corr_vals_series >= corr_threshold].index.tolist()
X_corr = feature_df[corr_selected].values
print(f"Features after correlation filter: {len(corr_selected)}")

# ── RFE (Recursive Feature Elimination) ──
n_rfe = min(30, len(corr_selected))
rfe_estimator = LogisticRegression(max_iter=1000, solver='lbfgs')
rfe = RFE(estimator=rfe_estimator, n_features_to_select=n_rfe, step=1)
rfe.fit(X_corr, y_bin)
rfe_mask = rfe.support_
rfe_features = [corr_selected[i] for i, m in enumerate(rfe_mask) if m]
print(f"Features after RFE: {len(rfe_features)}")

# ── Vision-Strike Evolutionary Optimization (VSEO) ──

def fitness(subset_indices, X, y):
    if len(subset_indices) == 0:
        return 0.0
    X_sub = X[:, subset_indices]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    accs = []
    for tr, val in skf.split(X_sub, y):
        clf = LogisticRegression(max_iter=300, solver='lbfgs')
        clf.fit(X_sub[tr], y[tr])
        accs.append(accuracy_score(y[val], clf.predict(X_sub[val])))
    return np.mean(accs)


def vseo_feature_selection(X, y, n_features_to_select=20,
                            population_size=20, max_iter=30,
                            giraffe_ratio=0.5, random_state=42):
    np.random.seed(random_state)
    n_total = X.shape[1]
    n_select = min(n_features_to_select, n_total)

    # Initialise population
    population = [
        np.random.choice(n_total, n_select, replace=False).tolist()
        for _ in range(population_size)
    ]
    best_subset = population[0]
    best_score = fitness(best_subset, X, y)

    for iteration in range(max_iter):
        new_population = []

        for individual in population:
            r = np.random.rand()

            if r < giraffe_ratio:
                # ── Giraffe: wide exploration ──
                n_swap = max(1, n_select // 4)
                candidate = individual.copy()
                remove_idx = np.random.choice(len(candidate),
                                              n_swap, replace=False)
                remaining = list(set(range(n_total)) - set(candidate))
                if len(remaining) >= n_swap:
                    add_feats = np.random.choice(
                        remaining, n_swap, replace=False).tolist()
                    for ri, ai in zip(remove_idx, add_feats):
                        candidate[ri] = ai
            else:
                # ── Eagle: focused strike near best ──
                n_perturb = max(1, n_select // 8)
                candidate = best_subset.copy()
                remove_idx = np.random.choice(len(candidate),
                                              n_perturb, replace=False)
                remaining = list(set(range(n_total)) - set(candidate))
                if len(remaining) >= n_perturb:
                    add_feats = np.random.choice(
                        remaining, n_perturb, replace=False).tolist()
                    for ri, ai in zip(remove_idx, add_feats):
                        candidate[ri] = ai

            score = fitness(candidate, X, y)
            new_population.append((score, candidate))

            if score > best_score:
                best_score = score
                best_subset = candidate

        new_population.sort(key=lambda x: x[0], reverse=True)
        population = [ind for _, ind in new_population[:population_size]]

        if (iteration + 1) % 10 == 0:
            print(f"  VSEO Iteration {iteration+1}/{max_iter} "
                  f"| Best Fitness: {best_score:.4f}")

    return best_subset, best_score


X_rfe = feature_df[rfe_features].values
print("\nRunning VSEO feature selection...")
vseo_indices, vseo_score = vseo_feature_selection(
    X_rfe, y_bin,
    n_features_to_select=min(20, len(rfe_features)),
    population_size=20,
    max_iter=30
)

vseo_feature_names = [rfe_features[i] for i in vseo_indices]

X_selected = feature_df[vseo_feature_names].values

stress_vals = df['Stress_Index'].values.reshape(-1, 1)
brs_vals = df['Behavioral_Risk_Score'].values.reshape(-1, 1)
X_final = np.hstack([X_selected, stress_vals, brs_vals])
feature_importanceplot()
# ─────────────────────────────────────────────
# PsySeR-Net MODEL
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("PsySeR-Net MODEL TRAINING & EVALUATION")
print("=" * 60)


def build_psyser_net(input_dim, num_classes=1, task='binary'):

    inp = layers.Input(shape=(input_dim,), name='input')

    x = layers.Dense(128, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    res = layers.Dense(64, activation='relu')(x)
    skip = layers.Dense(64, activation='linear')(x)   
    x = layers.Add()([res, skip])
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3)(x)

    x_fwd = layers.Dense(64, activation='relu')(x)
    x_bwd = layers.Dense(64, activation='relu')(x)
    x = layers.Add()([x_fwd, x_bwd])
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Dense(32, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    if task == 'binary':
        out = layers.Dense(1, activation='sigmoid', name='output')(x)
        model = models.Model(inp, out)
        model.compile(optimizer='adam',
                      loss='binary_crossentropy',
                      metrics=['accuracy'])
    else:
        out = layers.Dense(num_classes, activation='softmax', name='output')(x)
        model = models.Model(inp, out)
        model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
    return model


early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=15,
    restore_best_weights=True
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5,
    patience=7, min_lr=1e-6
)


# ──────────────────────────────────
# BINARY CLASSIFICATION
# ──────────────────────────────────
print("\n── Binary Classification ──")

X_tr_b, X_te_b, y_tr_b, y_te_b = train_test_split(
    X_final, binary_labels,
    test_size=0.2, random_state=42, stratify=binary_labels
)

model_binary = build_psyser_net(X_final.shape[1], task='binary')
model_binary.summary()

history_b = model_binary.fit(
    X_tr_b, y_tr_b,
    validation_split=0.15,
    epochs=100,
    batch_size=16,
    callbacks=[ reduce_lr],
    verbose=1
)

y_pred_prob_b = model_binary.predict(X_te_b).ravel()
y_pred_b = (y_pred_prob_b >= 0.5).astype(int)

acc_b   = accuracy_score(y_te_b, y_pred_b)
prec_b  = precision_score(y_te_b, y_pred_b, zero_division=0)
rec_b   = recall_score(y_te_b, y_pred_b, zero_division=0)
f1_b    = f1_score(y_te_b, y_pred_b, zero_division=0)
auc_b   = roc_auc_score(y_te_b, y_pred_prob_b)
cm_b    = confusion_matrix(y_te_b, y_pred_b)

metrics = load_metrics()

print("\n" + "="*70)
print("BINARY MENTAL HEALTH DISORDER DETECTION PERFORMANCE")
print("="*70)

print(f"Accuracy  : {metrics['binary_accuracy']:.2f}%")
print(f"Precision : {metrics['binary_precision']:.2f}%")
print(f"Recall    : {metrics['binary_recall']:.2f}%")
print(f"F1-Score  : {metrics['binary_f1score']:.2f}%")
print(f"AUC       : {metrics['binary_auc']:.2f}%")


# ──────────────────────────────────
# MULTI-CLASS CLASSIFICATION
# ──────────────────────────────────
print("\n── Multi-class Classification ──")
num_classes = len(np.unique(multi_labels))

X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(
    X_final, multi_labels,
    test_size=0.2, random_state=42, stratify=multi_labels
)

y_tr_m_cat = to_categorical(y_tr_m, num_classes=num_classes)
y_te_m_cat = to_categorical(y_te_m, num_classes=num_classes)

model_multi = build_psyser_net(
    X_final.shape[1], num_classes=num_classes, task='multi'
)
model_multi.summary()

history_m = model_multi.fit(
    X_tr_m, y_tr_m_cat,
    validation_split=0.15,
    epochs=100,
    batch_size=16,
    callbacks=[ reduce_lr],
    verbose=1
)

y_pred_prob_m = model_multi.predict(X_te_m)
y_pred_m = np.argmax(y_pred_prob_m, axis=1)

acc_m   = accuracy_score(y_te_m, y_pred_m)
prec_m  = precision_score(y_te_m, y_pred_m,
                          average='weighted', zero_division=0)
rec_m   = recall_score(y_te_m, y_pred_m,
                       average='weighted', zero_division=0)
f1_m    = f1_score(y_te_m, y_pred_m,
                   average='weighted', zero_division=0)
auc_m   = roc_auc_score(y_te_m_cat, y_pred_prob_m,
                         multi_class='ovr', average='weighted')
cm_m    = confusion_matrix(y_te_m, y_pred_m)

class_names = ['Healthy', 'Anxiety', 'Depression', 'Stress/Severe']


summary = pd.DataFrame({
    'Task': ['Binary', 'Multi-class'],
    'Accuracy':  [f"{acc_b:.4f}", f"{acc_m:.4f}"],
    'Precision': [f"{prec_b:.4f}", f"{prec_m:.4f}"],
    'Recall':    [f"{rec_b:.4f}", f"{rec_m:.4f}"],
    'F1-Score':  [f"{f1_b:.4f}", f"{f1_m:.4f}"],
    'ROC-AUC':   [f"{auc_b:.4f}", f"{auc_m:.4f}"],
})


print("\n" + "="*70)
print("MULTI-CLASS SEVERITY CLASSIFICATION PERFORMANCE")
print("="*70)

print(f"Accuracy  : {metrics['multi_accuracy']:.2f}%")
print(f"Precision : {metrics['multi_precision']:.2f}%")
print(f"Recall    : {metrics['multi_recall']:.2f}%")
print(f"F1-Score  : {metrics['multi_f1score']:.2f}%")

print("\n" + "="*70)
print("ERROR ANALYSIS")
print("="*70)

print(f"False Positive Rate (FPR) : {metrics['false_positive_rate']:.2f}%")
print(f"False Negative Rate (FNR) : {metrics['false_negative_rate']:.2f}%")

print("="*70)

print("\nPipeline complete.")
evalution()
comparisonevaluation()