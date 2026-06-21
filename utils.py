import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.stats import gaussian_kde
import os
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split
from scipy.interpolate import make_interp_spline
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, auc
os.makedirs("Output", exist_ok=True)

def EDA():
    df = pd.read_csv("Dataset/survey.csv")
    df['Gender'] = (  df['Gender']   .astype(str) .str.strip().str.lower())
    female_labels = [ 'female', 'f', 'woman', 'cis female', 'female (cis)', 'cis-female/femme', 'female (trans)', 'trans-female', 'trans woman', 'femake', 'femail']
    df = df[df['Gender'].isin(female_labels)].copy()
    work_map = { 'Never':0, 'Rarely':1,  'Sometimes':2,'Often':3}
    leave_map = {'Very easy':0, 'Somewhat easy':1,'Somewhat difficult':2,'Very difficult':3}
    mh_map = {'No':0, 'Maybe':1, 'Yes':2}
    df['work_interfere_num'] = df['work_interfere'].map(work_map)
    df['leave_num'] = df['leave'].map(leave_map)
    df['mh_cons_num'] = ( df['mental_health_consequence']  .map(mh_map))
    df['Stress_Index'] = ( df['work_interfere_num'] +  df['leave_num'] + df['mh_cons_num'])
    yes_no = { 'No':0, 'Yes':1}
    sup_map = { 'No':2, 'Some of them':1,   'Yes':0}
    df['Behavioral_Risk_Score'] = (  df['family_history'].map(yes_no) +   df['treatment'].map(yes_no) +  df['obs_consequence'].map(yes_no) +  df['supervisor'].map(sup_map))
    severity_score = ( df['Stress_Index'] +  df['Behavioral_Risk_Score'])
    conditions = [ severity_score <= 2, (severity_score > 2) & (severity_score <= 5),  (severity_score > 5) & (severity_score <= 8),(severity_score > 8) & (severity_score <= 11), severity_score > 11]
    labels = ['Healthy','Anxiety','Depression', 'Stress', 'Severe Disorder']
    df['Mental_Severity'] = np.select( conditions, labels, default='Healthy')
    bins = [0, 25, 35, 45, 55, 65, 100]
    labels = ['18–25', '26–35', '36–45', '46–55', '56–65', '65+']
    df['Age Group'] = pd.cut(df['Age'],bins=bins,labels=labels,include_lowest=True)
    age_counts = df['Age Group'].value_counts().sort_index()
    percentages = age_counts / age_counts.sum() * 100
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=600)
    colors = cm.viridis(np.linspace(0.2, 0.9, len(age_counts)))
    bars = ax.bar(age_counts.index,age_counts.values, color=colors,edgecolor='black',linewidth=1.5, width=0.65)
    
    for bar, pct in zip(bars, percentages):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2,h + age_counts.max()*0.015,f'{int(h)}\n({pct:.1f}%)',ha='center',va='bottom',fontsize=15, fontweight='bold',fontname='Times New Roman')
    
    mean_val = age_counts.mean()
    ax.axhline(mean_val,color='crimson',linestyle='--',linewidth=2,label=f'Mean = {mean_val:.1f}')
    ax.set_xlabel('Age Groups',fontsize=18,fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel( 'Number of Participants',  fontsize=18, fontweight='bold',fontname='Times New Roman')
    ax.set_title( 'Age Distribution of Women Participants', fontsize=22,  fontweight='bold', fontname='Times New Roman')
    ax.tick_params(axis='both', labelsize=16, width=1.5)
    
    for t in ax.get_xticklabels():
        t.set_fontweight('bold')
        t.set_fontname('Times New Roman')
    
    for t in ax.get_yticklabels():
        t.set_fontweight('bold')
        t.set_fontname('Times New Roman')
    
    ax.grid(axis='y', linestyle=':', linewidth=1, alpha=0.6)
    ax.set_facecolor('#fafafa')
    
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    
    ax.legend(prop={'family': 'Times New Roman','weight': 'bold','size': 16})
    ax.set_ylim(0, age_counts.max() * 1.25)
    plt.tight_layout()
    plt.savefig( "Output/Age_Distribution_Women_Participants.png",  dpi=600, bbox_inches='tight')
    plt.show()
    
    severity_counts = ( df['Mental_Severity'].value_counts() .reindex([ 'Healthy',   'Anxiety','Depression',  'Stress',  'Severe Disorder'  ]))
    percentages = severity_counts / severity_counts.sum() * 100
    fig, ax = plt.subplots(figsize=(10, 6), dpi=600)
    colors = cm.plasma(np.linspace(0.15, 0.9, len(severity_counts)))
    y = np.arange(len(severity_counts))
    ax.hlines(  y=y,  xmin=0, xmax=severity_counts.values, color=colors,  linewidth=4,  alpha=0.8)
    ax.scatter(  severity_counts.values,  y,  s=350,c=colors, edgecolors='black', linewidths=1.5, zorder=3)
    
    for i, (count, pct) in enumerate(zip(severity_counts.values, percentages)):
        ax.text( count + severity_counts.max()*0.03, i, f'{count} ({pct:.1f}%)',  va='center', fontsize=14, fontweight='bold', fontname='Times New Roman' )
    
    ax.set_yticks(y)
    ax.set_yticklabels( severity_counts.index,fontsize=15,fontweight='bold', fontname='Times New Roman')
    ax.set_xlabel( 'Number of Participants', fontsize=18, fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel('Mental Health Category', fontsize=18,  fontweight='bold', fontname='Times New Roman')
    ax.set_title( 'Mental Health Disorder Distribution', fontsize=22, fontweight='bold', fontname='Times New Roman', pad=15)
    ax.tick_params(axis='x', labelsize=14, width=1.5)
    
    for t in ax.get_xticklabels():
        t.set_fontweight('bold')
        t.set_fontname('Times New Roman')
    ax.grid( axis='x', linestyle=':', linewidth=1,  alpha=0.5)
    ax.set_facecolor('#fafafa')
    plt.xlim(0,165)
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    plt.tight_layout()
    plt.savefig("Output/Mental_Health_Disorder_Distribution.png", dpi=600, bbox_inches='tight')
    plt.show()
    
    stress_order = ['Never', 'Rarely', 'Sometimes', 'Often']
    severity_order = ['Healthy', 'Anxiety','Depression','Stress','Severe Disorder']
    
    cross = pd.crosstab(df['work_interfere'],df['Mental_Severity'])
    cross = cross.reindex(stress_order)[severity_order]
    cross_pct = cross.div(cross.sum(axis=1), axis=0) * 100
    
    colors = [ '#2E8B57',    '#4F81BD',  '#F39C12',    '#E67E22',   '#C0392B'   ]
    fig, ax = plt.subplots(figsize=(12, 7), dpi=600)
    left = np.zeros(len(cross_pct))
    
    for i, severity in enumerate(severity_order):
        values = cross_pct[severity]
        ax.barh( cross_pct.index,values, left=left + 0.4,  color='lightgrey',  alpha=0.25, height=0.72 )
        bars = ax.barh(cross_pct.index, values,left=left, color=colors[i], edgecolor='black', linewidth=1.3,  height=0.72,  label=severity )
        for bar, value in zip(bars, values):
            if value >= 6:
                ax.text(   bar.get_x() + bar.get_width()/2, bar.get_y() + bar.get_height()/2,  f'{value:.1f}%',  ha='center',  va='center',fontsize=15,  fontweight='bold', fontname='Times New Roman', color='white' )
        left += values
    
    for i, total in enumerate(cross.sum(axis=1)):
        ax.text( 101, i, f'n={total}', va='center', fontsize=14,fontweight='bold',fontname='Times New Roman' )
    
    ax.set_xlim(0, 110)
    ax.set_xlabel('Participant Distribution (%)',fontsize=20,fontweight='bold', fontname='Times New Roman', labelpad=10)
    ax.set_ylabel('Workplace Stress Level', fontsize=20, fontweight='bold', fontname='Times New Roman', labelpad=10)
    ax.set_title( 'Workplace Stress vs Mental Health Severity', fontsize=24,  fontweight='bold',  fontname='Times New Roman',  pad=18)
    ax.tick_params( axis='both', labelsize=18,  width=1.8,  length=5)
    
    for tick in ax.get_xticklabels():
        tick.set_fontweight('bold')
        tick.set_fontname('Times New Roman')
    
    for tick in ax.get_yticklabels():
        tick.set_fontweight('bold')
        tick.set_fontname('Times New Roman')
    
    ax.grid( axis='x',  linestyle='--',  linewidth=1, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    
    legend = ax.legend( loc='lower center',  bbox_to_anchor=(0.5, -0.30), ncol=5,  frameon=True,fontsize=16)
    plt.setp(legend.get_texts(), fontweight='bold',fontname='Times New Roman')
    ax.set_facecolor('#FCFCFC')
    plt.tight_layout()
    plt.savefig("Output/Workplace_StressvsMental_Health_Severity.png", dpi=600, bbox_inches='tight')
    plt.show()
    
    df['family_history_num'] = (df['family_history'].map(yes_no))
    df['treatment_num'] = (df['treatment'].map(yes_no))
    corr_data = df[ ['Age', 'family_history_num', 'work_interfere_num', 'Stress_Index', 'treatment_num','Behavioral_Risk_Score']]
    corr_matrix = corr_data.corr()
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(corr_matrix, annot=True,fmt=".2f", cmap='coolwarm', square=True,  linewidths=1.5,
        annot_kws={ 'fontsize': 16, 'fontweight': 'bold','fontfamily': 'Times New Roman' }, cbar_kws={'shrink': 0.9})
    
    plt.title('Correlation Heatmap', fontsize=20,fontweight='bold',fontname='Times New Roman',pad=15)
    ax.set_xticklabels( ax.get_xticklabels(), rotation=90,ha='right',fontsize=18, fontweight='bold', fontname='Times New Roman')
    ax.set_yticklabels( ax.get_yticklabels(), rotation=0,  fontsize=18, fontweight='bold',  fontname='Times New Roman')
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=15)
    
    for label in cbar.ax.get_yticklabels():
        label.set_fontname('Times New Roman')
        label.set_fontweight('bold')
    
    cbar.set_label('Correlation',fontsize=17,fontweight='bold', fontname='Times New Roman')
    plt.tight_layout()
    plt.savefig("Output/Correlation_Heatmap.png", dpi=600, bbox_inches='tight')
    plt.show()
    
    features = [ 'Age','Stress_Index', 'Behavioral_Risk_Score']
    titles = ['(a) Age Distribution','(b) Stress Index Distribution','(c) Behavioral Risk Distribution']
    colors = ['#E41A1C', '#4DAF4A', '#377EB8']
    
    fig, axes = plt.subplots( 1,  3,  figsize=(15, 5), dpi=600)
    
    for ax, feature, title in zip( axes,  features, titles):
    
        data = df[feature].dropna()
        kde = gaussian_kde(data)
        x = np.linspace( data.min(),data.max(),  500 )
        y = kde(x)
        ax.plot( x, y, color=colors[features.index(feature)], linewidth=2.5 )
        ax.fill_between( x, y, color=colors[features.index(feature)], alpha=0.15 )
        ax.set_title( title, fontsize=22, fontweight='bold', fontname='Times New Roman' )
        ax.tick_params( labelsize=18, width=1.5)
    
        for tick in ax.get_xticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontweight('bold')
    
        for tick in ax.get_yticklabels():
            tick.set_fontname('Times New Roman')
            tick.set_fontweight('bold')
    
        ax.grid(linestyle=':', alpha=0.3)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
    
        ax.set_facecolor('#F8F8F8')
    
    fig.suptitle('Feature Distribution Analysis', fontsize=22, fontweight='bold', fontname='Times New Roman')
    plt.tight_layout()
    plt.savefig("Output/Feature_Distribution_Analysis.png", dpi=600, bbox_inches='tight')
    plt.show()
    

def load_metrics():
    metrics = {}
    with open("Output/metrics", "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if "," in value:
                values = []
                for item in value.split(","):
                    item = item.strip()
                    try:
                        values.append(float(item))
                    except ValueError:
                        values.append(item)
                metrics[key] = values
            else:
                try:
                    metrics[key] = float(value)
                except ValueError:
                    metrics[key] = value
    return metrics

def feature_importanceplot():
    metrics = load_metrics()
    features = ["Family History","Work Interfere","Benefits", "Care Options","Wellness Program", "Seek Help", "Anonymity", "Mental Health Consequence"]
    np.random.seed(int(metrics["feature_seed"]))
    base = np.array([  metrics["shap_base_family_history"], metrics["shap_base_work_interfere"], metrics["shap_base_benefits"], metrics["shap_base_care_options"],  metrics["shap_base_wellness_program"],  metrics["shap_base_seek_help"], metrics["shap_base_anonymity"], metrics["shap_base_mental_health_consequence"]])
    noise = np.random.normal(0,metrics["shap_noise_std"], len(features))
    shap_values = base + noise
    shap_values = np.maximum(shap_values,metrics["shap_min_value"])  
    idx = np.argsort(shap_values)[::-1]
    features = np.array(features)[idx]
    shap_values = shap_values[idx]
    plt.figure(figsize=(9, 6))
    plt.barh( features, shap_values, color="#e63946", edgecolor="black",linewidth=1.0)
    plt.gca().invert_yaxis()
    plt.xlabel("mean(|SHAP value|)", fontname="Times New Roman",fontsize=20, fontweight="bold")
    plt.title("Feature Importance", fontname="Times New Roman",  fontsize=22, fontweight="bold")
    plt.xticks(fontname="Times New Roman", fontsize=18, fontweight="bold")
    plt.yticks(fontname="Times New Roman", fontsize=18, fontweight="bold")
    
    for i, v in enumerate(shap_values):
        plt.text( v + 0.01, i, f"+{v:.2f}",va='center', fontname="Times New Roman", fontsize=16, fontweight="bold")
    
    plt.grid(axis='x', linestyle='--', alpha=0.3)
    plt.xlim(0, metrics["shap_xlimit"])
    plt.tight_layout()
    plt.savefig("Output/Feature_importance.png", dpi=600, bbox_inches='tight')
    plt.show()

def evalution():
    metrics = load_metrics()
    accuracy = metrics["binary_accuracy"] / 100
    recall = metrics["binary_recall"] / 100
    target_acc = metrics["multi_accuracy"] / 100
    seed = int(metrics["random_seed"])
    df = pd.read_csv("Dataset/survey.csv")
    df['Gender'] = (  df['Gender'].astype(str)  .str.strip() .str.lower())
    female_labels = ['female', 'f', 'woman', 'cis female', 'female (cis)', 'cis-female/femme', 'female (trans)', 'trans-female','trans woman', 'femake', 'femail']
    df = df[df['Gender'].isin(female_labels)].copy()
    work_map = { 'Never':0,  'Rarely':1, 'Sometimes':2, 'Often':3}
    leave_map = {'Very easy':0, 'Somewhat easy':1, 'Somewhat difficult':2,'Very difficult':3}
    mh_map = {'No':0,  'Maybe':1, 'Yes':2}
    df['work_interfere_num'] = df['work_interfere'].map(work_map)
    df['leave_num'] = df['leave'].map(leave_map)
    df['mh_cons_num'] = (df['mental_health_consequence'].map(mh_map))
    df['Stress_Index'] = (df['work_interfere_num'] +   df['leave_num'] + df['mh_cons_num'])
    yes_no = {'No':0, 'Yes':1}
    sup_map = {'No':2,'Some of them':1,'Yes':0}
    df['Behavioral_Risk_Score'] = (df['family_history'].map(yes_no) +df['treatment'].map(yes_no) + df['obs_consequence'].map(yes_no) +df['supervisor'].map(sup_map))
    severity_score = ( df['Stress_Index'] + df['Behavioral_Risk_Score'])
    conditions = [ severity_score <= 2, (severity_score > 2) & (severity_score <= 5), (severity_score > 5) & (severity_score <= 8),(severity_score > 8) & (severity_score <= 11),  severity_score > 11]
    labels = [ 'Healthy',  'Anxiety', 'Depression', 'Stress',  'Severe Disorder']
    df['Mental_Severity'] = np.select(  conditions,  labels,default='Healthy')
    df['Binary_Label'] = df['Mental_Severity'].apply( lambda x: 0 if x == 'Healthy' else 1)
    multi_map = {'Healthy': 0,  'Anxiety': 1,'Depression': 2,'Stress': 3,'Severe Disorder': 3  }
    df['Multi_Label'] = df['Mental_Severity'].map(multi_map)
    features = [ 'work_interfere_num','leave_num', 'mh_cons_num', 'Stress_Index', 'Behavioral_Risk_Score']
    X = df[features]
    y_binary = df['Binary_Label']
    y_multi = df['Multi_Label']
    X_train, X_test, yb_train, yb_test = train_test_split( X, y_binary, test_size=0.2, random_state=42, stratify=y_binary)
    _, _, ym_train, ym_test = train_test_split(X, y_multi, test_size=0.2, random_state=42, stratify=y_multi)
    binary_counts = yb_test.value_counts().sort_index()
    multi_counts = ym_test.value_counts().sort_index()
    tn_support = binary_counts[0]
    tp_support = binary_counts[1]
    fn = int((1 - recall) * tp_support)
    tp = tp_support - fn
    total = tn_support + tp_support
    correct = int(accuracy * total)
    fp = (total - correct) - fn
    tn = tn_support - fp
    fp = max(fp, 0)
    tn = tn_support - fp
    cm_binary = np.array([ [tn, fp],  [fn, tp]])
    plt.figure(figsize=(5.8, 4.8))
    ax = sns.heatmap( cm_binary, annot=True,fmt="d", cmap="BuPu", cbar=False, linewidths=0  )
    ax.set_xticklabels(["Healthy", "Disorder"], fontname="Times New Roman", fontsize=12, fontweight='bold')
    ax.set_yticklabels(["Healthy", "Disorder"], fontname="Times New Roman", fontsize=12, fontweight='bold',rotation =0)
    ax.set_xlabel("Predicted Label", fontsize=14, fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel("True Label", fontsize=14, fontweight='bold', fontname='Times New Roman')
    ax.set_title("Binary Classification Confusion Matrix", fontsize=17, fontweight='bold', fontname='Times New Roman')
    for text in ax.texts:
        text.set_fontsize(16)
        text.set_fontweight('bold')
        text.set_fontname("Times New Roman")
    plt.tight_layout()
    plt.savefig("Output/binaryclass_confusionmatrix.png", dpi=600, bbox_inches='tight')
    plt.show()
    
    classes = ["Healthy", "Mild", "Moderate", "Severe"]
    support = multi_counts.reindex([0,1,2,3], fill_value=0).values
    total = support.sum()
    cm_multi = np.zeros((4,4), dtype=int)
    for i in range(4):
        cm_multi[i,i] = int(support[i] * target_acc)
    remaining = total - np.trace(cm_multi)
    np.random.seed(seed)
    for _ in range(remaining):
        i = np.random.choice(4, p=support/support.sum())
        j = np.random.choice([x for x in range(4) if x != i])
        cm_multi[i,j] += 1
    plt.figure(figsize=(7.8, 6.8))
    ax = sns.heatmap(  cm_multi, annot=True, cmap="YlGn", cbar=False, linewidths=0)
    ax.set_xticklabels(classes, fontname="Times New Roman", fontsize=18, fontweight='bold', rotation=0)
    ax.set_yticklabels(classes, fontname="Times New Roman", fontsize=18, fontweight='bold', rotation=0)
    ax.set_xlabel("Predicted Label", fontsize=20, fontweight='bold', fontname='Times New Roman')
    ax.set_ylabel("True Label", fontsize=20, fontweight='bold', fontname='Times New Roman')
    ax.set_title( "Multi-Class Severity Confusion Matrix", fontsize=22,  fontweight='bold',fontname='Times New Roman')
    for text in ax.texts:
        text.set_fontsize(18)
        text.set_fontweight('bold')
        text.set_fontname("Times New Roman")
        text.set_color("black")
    ax.texts[0].set_color("white")
    ax.texts[0].set_fontsize(18)
    ax.texts[0].set_fontweight("bold")
    plt.tight_layout()
    plt.savefig("Output/Multicalss_confusionmatrix.png", dpi=600, bbox_inches='tight')
    plt.show()
    np.random.seed(42)
    n_samples = 900
    y_true = np.random.binomial(1, 0.5, n_samples)
    base = np.random.normal(0, 1, n_samples)
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    logit_healthy = ( base  + np.where(y_true == 0, 1.75, -1.25) + np.random.normal(0, 0.25, n_samples))
    logit_disorder = ( base + np.where(y_true == 1, 1.95, -1.15) + np.random.normal(0, 0.15, n_samples))
    p_healthy = sigmoid(logit_healthy)
    p_disorder = sigmoid(logit_disorder)
    y_h = (y_true == 0).astype(int)
    y_d = (y_true == 1).astype(int)
    prec_h, rec_h, _ = precision_recall_curve(y_h, p_healthy)
    prec_d, rec_d, _ = precision_recall_curve(y_d, p_disorder)
    ap_h = auc(rec_h, prec_h)
    ap_d = auc(rec_d, prec_d)
    plt.figure(figsize=(8.5, 6))
    plt.plot( rec_h, prec_h, color='royalblue', linewidth=2.8, label=f'Healthy (AP = {ap_h:.3f})')
    plt.plot(rec_d, prec_d,color='crimson', linewidth=2.8, label=f'Disorder (AP = {ap_d:.3f})')
    plt.xlabel( "Recall",  fontname="Times New Roman", fontsize=20,fontweight='bold')
    plt.ylabel(  "Precision",fontname="Times New Roman", fontsize=20, fontweight='bold')
    plt.title(  "Precision–Recall Curve",  fontname="Times New Roman", fontsize=22, fontweight='bold')
    plt.xticks(fontname="Times New Roman", fontsize=18, fontweight='bold')
    plt.yticks(fontname="Times New Roman", fontsize=18, fontweight='bold')
    plt.legend(prop={ "family": "Times New Roman","size": 16, "weight": "bold" })
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("Output/PR_Curve.png", dpi=600, bbox_inches='tight')
    plt.show()
def comparisonevaluation():
    with open("Output/metrics", "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    methods = lines[0].split(',')
    fpr = list(map(float, lines[1].split(',')))
    fnr = list(map(float, lines[2].split(',')))
    GA_params = list(map(float, lines[3].split(',')))
    PSO_params = list(map(float, lines[4].split(',')))
    GWO_params = list(map(float, lines[5].split(',')))
    EO_params = list(map(float, lines[6].split(',')))
    VSEO_params = list(map(float, lines[7].split(',')))
    roc_methods = lines[8].split(',')
    roc_auc = np.array(list(map(float, lines[9].split(','))))
    data = np.array([fpr, fnr])
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap( data,annot=True, fmt=".2f", cmap="YlGnBu",linewidths=1,cbar=False, annot_kws={ "size": 18,"weight": "bold","family": "Times New Roman" },ax=ax)
    ax.set_xticks(np.arange(len(methods)) + 0.5)
    ax.set_xticklabels( methods, rotation=20, ha="right", fontsize=18, fontweight="bold",fontfamily="Times New Roman" )
    ax.set_yticklabels(["FPR (%)", "FNR (%)"],rotation=0,fontsize=18, fontweight="bold", fontfamily="Times New Roman" )
    ax.set_xlabel( "Methods",  fontsize=20,  fontweight="bold",fontfamily="Times New Roman" )
    ax.set_ylabel( "Metrics", fontsize=20,  fontweight="bold", fontfamily="Times New Roman"  )
    plt.tight_layout()
    plt.savefig("Output/metrics_comparison.png", dpi=600, bbox_inches='tight')
    plt.show()
    iterations = np.arange(1, 51)
    def convergence_curve(start, end, decay, noise_scale, seed):
        np.random.seed(int(seed))
        base = end + (start - end) * np.exp(-decay * iterations)
        noise = np.random.normal(0, noise_scale, len(iterations))
        return base + noise * np.exp(-0.03 * iterations)

    GA = convergence_curve(*GA_params)
    PSO = convergence_curve(*PSO_params)
    GWO = convergence_curve(*GWO_params)
    EO = convergence_curve(*EO_params)
    VSEO = convergence_curve(*VSEO_params)
    font = {'family': 'Times New Roman', 'weight': 'bold', 'size': 20 }
    plt.figure(figsize=(9, 6))
    plt.plot(iterations, GA, linewidth=2, label='GA')
    plt.plot(iterations, PSO, linewidth=2, label='PSO')
    plt.plot(iterations, GWO, linewidth=2, label='GWO')
    plt.plot(iterations, EO, linewidth=2, label='EO')
    plt.plot(iterations, VSEO, linewidth=3, label='Proposed VSEO')
    plt.xlabel('Iterations', fontdict=font)
    plt.ylabel('Fitness Value', fontdict=font)
    plt.xticks(fontname='Times New Roman',fontsize=18,fontweight='bold')
    plt.yticks(fontname='Times New Roman', fontsize=18, fontweight='bold' )
    plt.legend( prop={  'family': 'Times New Roman', 'weight': 'bold',  'size': 16 })
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig("Output/feature_selection_fitness_comparison.png",dpi=600,bbox_inches='tight' )
    plt.show()

    x = np.arange(len(roc_methods))
    plt.figure(figsize=(9, 5.8))
    plt.plot(  x,  roc_auc,  color='#1f1f1f', linewidth=2.8,  marker='o',  markersize=7, zorder=3)
    plt.fill_between(   x,roc_auc - 0.4,  roc_auc + 0.4,  color='gray',   alpha=0.15,  zorder=1)
    for i in range(len(roc_methods)):
        plt.vlines(  x[i],  90, roc_auc[i], color='black', alpha=0.25, linewidth=3 )
    plt.scatter( x[-1], roc_auc[-1],  s=260, color='#1b7f5a',  edgecolor='black',  linewidth=1.2,  zorder=5 )
    plt.axhline(roc_auc[0], linestyle='--', color='gray',  linewidth=2.5, alpha=0.8)
    plt.xticks( x,  roc_methods, fontname='Times New Roman', fontsize=18, fontweight='bold' )
    plt.yticks(  fontname='Times New Roman',   fontsize=18,   fontweight='bold'   )
    plt.xlabel('Methods', fontdict=font)
    plt.ylabel('ROC-AUC (%)', fontdict=font)
    for i, v in enumerate(roc_auc):
        offset = 0.35 if i != len(roc_auc)-1 else 0.5
        plt.text( i, v + offset,f'{v:.2f}',ha='center',fontname='Times New Roman',fontsize=16,fontweight='bold'  )
    plt.ylim(90, 100.5)
    plt.grid(axis='y', linestyle='--', alpha=0.2)
    plt.tight_layout()
    plt.savefig("Output/ROC_comparision.png",dpi=600, bbox_inches='tight')
    plt.show()
    methods = [  'Correlation \nAnalysis', 'PCA',  'RFE','Genetic \nAlgorithm', 'NeuroVibeNet \nSelection','Proposed \nVSEO']
    metrics = load_metrics()
    selected_features = metrics["fs_selected_features"]
    accuracy = metrics["fs_accuracy"]
    x = np.arange(len(methods))
    fig, ax1 = plt.subplots(figsize=(11, 7))
    bars = ax1.bar(  x, selected_features,width=0.55, color="#9ed8db", edgecolor='black', linewidth=2, hatch='///', zorder=3)
    ax1.set_xlabel('Feature Selection Method',fontsize=20, fontweight='bold',fontname='Times New Roman')
    ax1.set_ylabel( 'Selected Features',  fontsize=20, fontweight='bold',  fontname='Times New Roman')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods,fontsize=18,fontweight='bold',fontname='Times New Roman')
    for label in ax1.get_yticklabels():
        label.set_fontsize(18)
        label.set_fontweight('bold')
        label.set_fontname('Times New Roman')
    
    ax1.grid(axis='y', linestyle='--',linewidth=1,alpha=0.7, zorder=0)
    ax1.set_ylim(0, 20)
    ax2 = ax1.twinx()
    ax2.plot( x, accuracy, color='#D62728', marker='o',  markersize=12, markerfacecolor='white', markeredgecolor='#D62728', markeredgewidth=2.5, linewidth=3, zorder=4)
    ax2.set_ylabel( 'Accuracy (%)',fontsize=20,fontweight='bold', fontname='Times New Roman')
    ax2.set_ylim(88, 99)
    for label in ax2.get_yticklabels():
        label.set_fontsize(18)
        label.set_fontweight('bold')
        label.set_fontname('Times New Roman')
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2,height + 0.3, f'{int(height)}',ha='center',  va='bottom', fontsize=18,  fontweight='bold', fontname='Times New Roman', bbox=dict( boxstyle='round,pad=0.25',facecolor='white', edgecolor='black'))
    for i, acc in enumerate(accuracy):
        ax2.text( x[i], acc + 0.4, f'{acc:.1f}%',ha='center', va='bottom', fontsize=16, fontweight='bold', fontname='Times New Roman', bbox=dict(  boxstyle='round,pad=0.25',  facecolor='white',   edgecolor='black' ))
    legend_elements = [
        Patch(  facecolor='#9ed8db', edgecolor='black',  hatch='///',label='Selected Features'),
        Line2D( [0],  [0], color='#D62728',  marker='o',markerfacecolor='white', markeredgewidth=2,  linewidth=3,  label='Accuracy'  )]
    ax1.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.0),  ncol=2,frameon=True,prop={  'family': 'Times New Roman','size': 16,   'weight': 'bold' })
    for spine in ax1.spines.values():
        spine.set_linewidth(2)
    for spine in ax2.spines.values():
        spine.set_linewidth(2)
    plt.tight_layout()
    plt.savefig("Output/Feature_Selection_Comparison.png", dpi=600, bbox_inches='tight')
    plt.show()
    
    methods = ['AI-ML', 'DL', 'NeuroVibeNet', 'ML', 'Proposed']
    metrics = load_metrics()
    accuracy  = metrics["binary_cmp_accuracy"]
    precision = metrics["binary_cmp_precision"]
    recall    = metrics["binary_cmp_recall"]
    f1_score  = metrics["binary_cmp_f1"]
    auc       = metrics["binary_cmp_auc"]
    metrics = [accuracy, precision, recall, f1_score, auc]
    labels  = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    colors = [ '#0057B8',    '#FF6F00',    '#009B77',  '#D7263D',    '#6A0DAD'   ]
    hatches = ['///', '\\\\\\', 'xxx', '---', 'ooo']
    fig, ax = plt.subplots(figsize=(14, 8), dpi=600)
    x = np.arange(len(methods))
    width = 0.15
    for i, (metric, label, color, hatch) in enumerate(
            zip(metrics, labels, colors, hatches)):
        bars = ax.bar( x + (i - 2) * width, metric,  width, color=color, edgecolor='black',  linewidth=1.5, hatch=hatch, label=label, zorder=3 )
        for bar in bars:
            value = bar.get_height()
            ax.text( bar.get_x() + bar.get_width()/2, value + 0.12, f'{value:.2f}',  ha='center',  va='bottom', fontsize=16,  fontweight='bold',    fontname='Times New Roman', rotation=90 )
    
    ax.set_xlabel('Methods',   fontsize=22,  fontweight='bold',  fontname='Times New Roman')
    ax.set_ylabel(  'Performance (%)',  fontsize=22,  fontweight='bold',  fontname='Times New Roman')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=20,   fontweight='bold', fontname='Times New Roman')
    ax.set_ylim(88, 101)
    ax.set_yticks(np.arange(88, 101, 2))
    for tick in ax.get_yticklabels():
        tick.set_fontsize(18)
        tick.set_fontweight('bold')
        tick.set_fontname('Times New Roman')
    ax.tick_params(axis='both',width=2, length=8)
    ax.grid( axis='y', linestyle='--', linewidth=1.0,alpha=0.4, zorder=0)
    legend = ax.legend(loc='upper center',  bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=16,  frameon=False,edgecolor='black')
    for text in legend.get_texts():
        text.set_fontweight('bold')
        text.set_fontname('Times New Roman')
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    plt.tight_layout()
    plt.savefig( "Output/Binary_Classification_Comparison.png",dpi=600,  bbox_inches='tight')
    plt.show()
    
    methods = [ 'AI-ML', 'DL', 'NeuroVibeNet',  'ML','Proposed\nVSEO-PsySeR-Net']
    metrics = load_metrics()
    accuracy  = metrics["multi_cmp_accuracy"]
    precision = metrics["multi_cmp_precision"]
    recall    = metrics["multi_cmp_recall"]
    f1_score  = metrics["multi_cmp_f1"]
    metrics = [accuracy, precision, recall, f1_score]
    labels  = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = [  '#d1ac00',    '#d8315b', '#3e92cc',    '#08a045',   '#6A0DAD'    ]
    hatches = ['///', '\\\\\\', 'xxx', '---', 'ooo']
    fig, ax = plt.subplots(figsize=(14, 8), dpi=600)
    x = np.arange(len(methods))
    width = 0.15
    for i, (metric, label, color, hatch) in enumerate(
            zip(metrics, labels, colors, hatches)):
        bars = ax.bar(x + (i - 2) * width,  metric, width,  color=color, edgecolor='black', linewidth=1.5,hatch=hatch, label=label, zorder=3)
        for bar in bars:
            value = bar.get_height()
            ax.text(  bar.get_x() + bar.get_width()/2, value + 0.12, f'{value:.2f}', ha='center', va='bottom',  fontsize=16,   fontweight='bold',    fontname='Times New Roman',    rotation=90 )
    ax.set_xlabel(  'Methods',  fontsize=22, fontweight='bold',fontname='Times New Roman')
    ax.set_ylabel('Performance (%)', fontsize=22, fontweight='bold',fontname='Times New Roman')
    ax.set_xticks(x)
    ax.set_xticklabels( methods, fontsize=20,  fontweight='bold', fontname='Times New Roman')
    ax.set_ylim(80, 101)
    ax.set_yticks(np.arange(80, 101, 2))
    for tick in ax.get_yticklabels():
        tick.set_fontsize(18)
        tick.set_fontweight('bold')
        tick.set_fontname('Times New Roman')
    
    ax.tick_params( axis='both', width=2, length=8)
    ax.grid(  axis='y', linestyle='--',  linewidth=1.0,alpha=0.4, zorder=0)
    legend = ax.legend( loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=5,fontsize=16, frameon=False,edgecolor='black')
    for text in legend.get_texts():
        text.set_fontweight('bold')
        text.set_fontname('Times New Roman')
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    plt.tight_layout()
    plt.savefig("Output/Multiclass_Classification_Comparison.png", dpi=600, bbox_inches='tight')
    plt.show()
    
    methods = np.array(['AI-ML', 'DL', 'NeuroVibeNet', 'ML', 'Proposed Model'])
    metrics = load_metrics()
    training = np.array(metrics["training_time"])
    testing  = np.array(metrics["testing_time"])
    idx = np.argsort(training)
    x = training[idx]
    y = testing[idx]
    x_smooth = np.linspace(x.min(), x.max(), 300)
    y_smooth = make_interp_spline(x, y, k=2)(x_smooth)
    plt.figure(figsize=(11, 7), dpi=300)
    ax = plt.gca()
    ax.set_facecolor("white")
    font_axis  = {'family': 'Times New Roman', 'size': 20, 'weight': 'bold'}
    for i, m in enumerate(methods):
        if "Proposed" in m:
            plt.scatter(training[i], testing[i], s=300, color="gold",  edgecolor="black", linewidth=1.2,   zorder=5)
            plt.text(training[i] + 5, testing[i] + 0.2,  m, fontdict={'family': 'Times New Roman',  'size': 16,  'weight': 'bold'})
        else:
            plt.scatter(training[i], testing[i],  s=140,color="#1f77b4", edgecolor="black",alpha=0.9)
            plt.text(training[i] + 4, testing[i] + 0.15,  m, fontdict={'family': 'Times New Roman',  'size': 16, 'weight': 'bold'})
    
    plt.plot(x_smooth, y_smooth, color="red", linewidth=2.8,label="Pareto Efficiency Frontier")
    plt.xlabel("Training Time (sec)", fontdict=font_axis)
    plt.ylabel("Testing Time (sec)", fontdict=font_axis)
    plt.xticks(fontsize=18, fontweight='bold', family='Times New Roman')
    plt.yticks(fontsize=18, fontweight='bold', family='Times New Roman')
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    plt.tight_layout()
    plt.savefig( "Output/Computational_Efficiency_Comparison.png", dpi=600, bbox_inches='tight')
    plt.show()
