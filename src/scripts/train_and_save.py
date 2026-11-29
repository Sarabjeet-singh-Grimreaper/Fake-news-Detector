import os
import json
import pickle
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss
)
from src.pipeline import NewsCredibilityPipeline
from src.models import get_models

def train_and_save_all(sample_size=None):
    """
    Trains and evaluates production classifiers with:
    - Zero train/test leakage (split before fitting)
    - Full deduplication on text and title
    - Stratified train/test partitioning
    - Rigorous metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier Calibration
    - Headline-only vs Full-article evaluation
    """
    processed_path = "data/processed/combined_news.csv"
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Combined data missing at {processed_path}. Please run --preprocess first.")
        
    print("[V2.0 Train] Loading combined dataset...")
    df = pd.read_csv(processed_path)
    
    # 1. Clean missing values
    df['text'] = df['text'].fillna('').astype(str).str.strip()
    df['title'] = df['title'].fillna('').astype(str).str.strip()
    df['label'] = df['label'].fillna(0).astype(int)
    
    # Drop rows where text is too trivial
    df = df[df['text'].str.len() > 25].reset_index(drop=True)
    
    # 2. Strict Deduplication to prevent data leakage
    initial_count = len(df)
    df = df.drop_duplicates(subset=['text']).reset_index(drop=True)
    df = df.drop_duplicates(subset=['title']).reset_index(drop=True)
    dedup_count = len(df)
    print(f"[V2.0 Train] Deduplication: Removed {initial_count - dedup_count} duplicates. Unique clean rows: {dedup_count}")
    
    if sample_size and sample_size < len(df):
        print(f"[V2.0 Train] Subsampling dataset to {sample_size} for rapid benchmarking...")
        df, _ = train_test_split(df, train_size=sample_size, random_state=42, stratify=df['label'])
        df = df.reset_index(drop=True)

    # 3. Stratified Train / Test Split BEFORE fitting any transformer (LEAK-FREE)
    print("[V2.0 Train] Splitting into 80% train and 20% test sets (stratified)...")
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df['label']
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    
    print(f"[V2.0 Train] Train set size: {len(train_df)} | Test set size: {len(test_df)}")

    # 4. Instantiate and fit unified pipeline ONLY on train_df
    pipeline = NewsCredibilityPipeline(max_features=4000)
    print("[V2.0 Train] Fitting pipeline exclusively on training set (zero test leakage)...")
    t0 = time.time()
    X_train = pipeline.fit(train_df['text'].tolist(), train_df['title'].tolist())
    y_train = train_df['label'].values
    print(f"[V2.0 Train] Pipeline fitted in {time.time() - t0:.2f}s. Vocabulary size: {len(pipeline.vectorizer.get_feature_names_out())}")
    
    # Save the leak-free pipeline
    pipeline.save("models")
    
    # 5. Transform test set using the fitted pipeline
    print("[V2.0 Train] Transforming test set using fitted transformers...")
    X_test, _, _ = pipeline.transform(test_df['text'].tolist(), test_df['title'].tolist())
    y_test = test_df['label'].values
    
    # 6. Fit and evaluate all models
    models_dict = get_models()
    model_files = {
        "LogReg": "logreg_model.pkl",
        "Random Forest": "random_forest_model.pkl",
        "SVM": "svm_model.pkl",
        "Voting Ensemble": "voting_ensemble_model.pkl"
    }
    
    metrics_summary = {}
    
    print("\n" + "="*80)
    print(f"{'Model Name':<20} | {'Accuracy':<9} | {'Precision':<9} | {'Recall':<9} | {'F1-Score':<9} | {'ROC-AUC':<9} | {'PR-AUC':<9} | {'Brier (Calib)':<12}")
    print("="*80)
    
    for name, model in models_dict.items():
        print(f"[V2.0 Train] Training {name}...")
        t_start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t_start
        
        # Test predictions
        y_pred = model.predict(X_test)
        
        # Probability estimates
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            df_vals = model.decision_function(X_test)
            probs = 1.0 / (1.0 + np.exp(-df_vals))
        else:
            probs = y_pred.astype(float)
            
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        brier = brier_score_loss(y_test, probs)
        
        metrics_summary[name] = {
            "accuracy": round(float(acc) * 100, 2),
            "precision": round(float(prec) * 100, 2),
            "recall": round(float(rec) * 100, 2),
            "f1_score": round(float(f1) * 100, 2),
            "roc_auc": round(float(roc_auc) * 100, 2),
            "pr_auc": round(float(pr_auc) * 100, 2),
            "brier_loss": round(float(brier), 4),
            "train_time_sec": round(train_time, 2)
        }
        
        print(f"{name:<20} | {acc*100:6.2f}%   | {prec*100:6.2f}%   | {rec*100:6.2f}%   | {f1*100:6.2f}%   | {roc_auc*100:6.2f}%   | {pr_auc*100:6.2f}%   | {brier:8.4f}")
        
        filename = f"models/{model_files[name]}"
        with open(filename, "wb") as f:
            pickle.dump(model, f)
        print(f"[V2.0 Train] Serialized {name} to {filename}")

    # 7. Headline-only vs Full-article evaluation
    print("\n[V2.0 Train] Evaluating Short Headlines Separately vs Full Articles (Voting Ensemble)...")
    best_model = models_dict["Voting Ensemble"]
    
    # Short headlines only: transform titles as texts
    X_titles, _, _ = pipeline.transform(test_df['title'].tolist(), [""] * len(test_df))
    y_pred_titles = best_model.predict(X_titles)
    acc_titles = accuracy_score(y_test, y_pred_titles)
    f1_titles = f1_score(y_test, y_pred_titles, zero_division=0)
    
    metrics_summary["Headlines_Only_VotingEnsemble"] = {
        "accuracy": round(float(acc_titles) * 100, 2),
        "f1_score": round(float(f1_titles) * 100, 2),
        "note": "Short isolated headlines tested without article body"
    }
    print(f"[V2.0 Train] Headline-Only Accuracy: {acc_titles*100:.2f}% | F1: {f1_titles*100:.2f}%")
    print(f"[V2.0 Train] Full-Article Accuracy: {metrics_summary['Voting Ensemble']['accuracy']:.2f}% | F1: {metrics_summary['Voting Ensemble']['f1_score']:.2f}%")

    # Save metrics to JSON
    with open("models/model_metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)
    print("[V2.0 Train] Model performance metrics saved to models/model_metrics.json")
    
    # Write Markdown Report
    os.makedirs("reports", exist_ok=True)
    report_file = "reports/model_evaluation_metrics.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("# Machine Learning Model Evaluation & Calibration Report\n\n")
        f.write("## 1. Methodology & Leakage Prevention\n\n")
        f.write(f"- **Strict Deduplication**: Removed {initial_count - dedup_count} duplicate articles across text and title before splitting.\n")
        f.write("- **Split Discipline**: Stratified 80/20 train/test split completed **prior** to any vectorizer or scaler fitting.\n")
        f.write("- **Features**: Unified TF-IDF (4000 n-grams) + 12 stylometric & linguistic integrity indicators (Groups B-F).\n")
        f.write("- **Calibration**: Calibrated probabilities verified with Brier score loss.\n\n")
        f.write("## 2. Production Models Fair Benchmark (Test Set)\n\n")
        f.write("| Model Name | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Loss |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for m_name in ["LogReg", "Random Forest", "SVM", "Voting Ensemble"]:
            m = metrics_summary[m_name]
            f.write(f"| **{m_name}** | {m['accuracy']}% | {m['precision']}% | {m['recall']}% | {m['f1_score']}% | {m['roc_auc']}% | {m['pr_auc']}% | {m['brier_loss']} |\n")
        f.write("\n## 3. Headline-Only vs. Full-Article Performance\n\n")
        f.write(f"- **Full Article Accuracy**: {metrics_summary['Voting Ensemble']['accuracy']}%\n")
        f.write(f"- **Short Headline Accuracy**: {metrics_summary['Headlines_Only_VotingEnsemble']['accuracy']}%\n")
        f.write("- **Insight**: Short headlines lack document-level stylometric depth and context, which motivates claim extraction and real-time live-wire corroboration.\n")
    print(f"[V2.0 Train] Markdown report generated at {report_file}")

if __name__ == "__main__":
    train_and_save_all()
