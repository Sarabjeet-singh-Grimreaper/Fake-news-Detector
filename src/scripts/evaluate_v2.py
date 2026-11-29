import os
import sys
import pickle
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Ensure project root is on sys.path for standalone script execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.pipeline import NewsCredibilityPipeline
from src.credibility_engine import evaluate_comprehensive_credibility

def run_isolated_evaluation():
    print("\n[V2.0 Evaluation] Starting Out-of-Domain Benchmark Evaluation...")
    
    # 1. Load pipeline
    pipeline = NewsCredibilityPipeline()
    try:
        pipeline.load("models")
    except FileNotFoundError:
        print("[Error] Production pipeline assets not found in models/. Train models first.")
        return

    # 2. Load all models for fair comparison
    model_paths = {
        "Voting Ensemble": "models/voting_ensemble_model.pkl",
        "Logistic Regression": "models/logreg_model.pkl",
        "Random Forest": "models/random_forest_model.pkl",
        "Linear SVM": "models/svm_model.pkl"
    }
    
    models = {}
    for m_name, m_path in model_paths.items():
        if os.path.exists(m_path):
            with open(m_path, "rb") as f:
                models[m_name] = pickle.load(f)
                
    if not models:
        print("[Error] No models found in models/.")
        return
        
    primary_model_name = "Voting Ensemble" if "Voting Ensemble" in models else list(models.keys())[0]
    primary_model = models[primary_model_name]
    print(f"[V2.0 Evaluation] Primary Evaluation Model: {primary_model_name}")

    # 3. Read evaluation datasets
    categories = {"real": 1, "fake": 0}
    eval_samples = []
    
    for category, label in categories.items():
        dir_path = os.path.join("evaluation", category)
        if not os.path.exists(dir_path):
            continue
            
        for filename in sorted(os.listdir(dir_path)):
            if not filename.endswith(".txt"):
                continue
                
            filepath = os.path.join(dir_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                
            if not content:
                continue
                
            eval_samples.append({
                "source": f"{category}/{filename}",
                "content": content,
                "label": label,
                "category": category,
                "filename": filename
            })

    if not eval_samples:
        print("[Error] No evaluation text files found in evaluation/real or evaluation/fake.")
        return

    print(f"[V2.0 Evaluation] Loaded {len(eval_samples)} benchmark articles across {len(categories)} domains.")

    # 4. Multi-Model Baseline ML Benchmark Comparison
    print("\n" + "="*80)
    print(f"[V2.0 Evaluation] --- Multi-Model Baseline ML Evaluation Table ({len(eval_samples)} Articles) ---")
    print("="*80)
    print(f"{'Source':<26} | {'Actual':<6} | " + " | ".join([f"{m[:8]:<8}" for m in models.keys()]))
    print("-" * 80)
    
    y_true = [s["label"] for s in eval_samples]
    model_predictions = {m: [] for m in models.keys()}
    
    for s in eval_samples:
        content = s["content"]
        X_comb, _, _ = pipeline.transform([content], [s["filename"]])
        row_str = f"{s['source']:<26} | {('Real' if s['label'] == 1 else 'Fake'):<6} | "
        
        preds_for_sample = []
        for m_name, m_obj in models.items():
            pred = int(m_obj.predict(X_comb)[0])
            model_predictions[m_name].append(pred)
            lbl = "Real" if pred == 1 else "Fake"
            mark = "✓" if pred == s["label"] else "✗"
            preds_for_sample.append(f"{lbl:<5} {mark}")
            
        row_str += " | ".join(preds_for_sample)
        print(row_str)

    print("\n[V2.0 Evaluation] --- Baseline Models Performance Summary ---")
    model_metrics = {}
    for m_name, preds in model_predictions.items():
        acc = accuracy_score(y_true, preds) * 100
        prec = precision_score(y_true, preds, zero_division=0) * 100
        rec = recall_score(y_true, preds, zero_division=0) * 100
        f1 = f1_score(y_true, preds, zero_division=0) * 100
        model_metrics[m_name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
        print(f"  - {m_name:<20}: Accuracy = {acc:5.2f}% | Precision = {prec:5.2f}% | Recall = {rec:5.2f}% | F1 = {f1:5.2f}%")

    # 5. Multi-Signal Fusion Engine Evaluation (Fixing Unverified-to-Fake Bug)
    print("\n" + "="*80)
    print("[V2.0 Evaluation] --- Multi-Signal Real-Time Fact-Checking Engine Evaluation ---")
    print("="*80)
    
    multi_results = []
    y_pred_multi_binary = []
    
    for s in eval_samples:
        content = s["content"]
        # Extract title from first line if available
        first_line = content.split('\n')[0].strip()
        title = first_line if len(first_line) < 120 else ""
        
        res = evaluate_comprehensive_credibility(
            content, title=title, url="", pipeline=pipeline, model=primary_model, check_realtime=True
        )
        
        composite_score = res["composite_score"]
        verdict = res["verdict"]
        
        # Bug fix: Decouple binary classification threshold from tri-state label
        # A score >= 50.0 indicates authentic/real tendency; < 50 indicates fabricated/unverified tendency
        pred_binary = 1 if composite_score >= 50.0 else 0
        y_pred_multi_binary.append(pred_binary)
        
        is_binary_correct = (pred_binary == s["label"])
        
        # Tri-state status
        if "Unverified" in verdict or "Contested" in verdict:
            eval_status = "UNVERIFIED"
        elif is_binary_correct:
            eval_status = "PASS"
        else:
            eval_status = "FAIL"
            
        multi_results.append({
            "source": s["source"],
            "actual": "Real" if s["label"] == 1 else "Fake",
            "verdict": verdict,
            "composite_score": composite_score,
            "binary_pred": "Real" if pred_binary == 1 else "Fake",
            "eval_status": eval_status,
            "supported_claims": sum(1 for c in res.get("claim_analysis", []) if "Supported" in c["status"]),
            "reason": res["reason"][:42] + "..." if len(res["reason"]) > 42 else res["reason"]
        })
        
    print(f"{'Source':<26} | {'Actual':<6} | {'Multi-Signal Verdict':<24} | {'Score':<6} | {'Status':<10}")
    print("-" * 80)
    for r in multi_results:
        print(f"{r['source']:<26} | {r['actual']:<6} | {r['verdict']:<24} | {r['composite_score']:5.1f}% | {r['eval_status']:<10}")
        
    multi_acc = accuracy_score(y_true, y_pred_multi_binary) * 100
    multi_prec = precision_score(y_true, y_pred_multi_binary, zero_division=0) * 100
    multi_rec = recall_score(y_true, y_pred_multi_binary, zero_division=0) * 100
    multi_f1 = f1_score(y_true, y_pred_multi_binary, zero_division=0) * 100
    
    print("\n[V2.0 Evaluation] Multi-Signal Engine Accuracy (Binary Resolved): "
          f"{multi_acc:.2f}% | Precision: {multi_prec:.2f}% | Recall: {multi_rec:.2f}% | F1: {multi_f1:.2f}%")

    # 6. Write comprehensive report to reports/generalization_report.md
    os.makedirs("reports", exist_ok=True)
    report_path = "reports/generalization_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Real-World Out-of-Domain Generalization & Benchmark Report\n\n")
        f.write("This report benchmarks the VerifiQ Machine Learning detector and Evidence-Based Fact-Checking Engine across out-of-domain articles from public news agencies, health authorities, and conspiracy feeds.\n\n")
        f.write("## 1. Executive Summary\n\n")
        f.write(f"- **Benchmark Dataset Size**: {len(eval_samples)} diverse test articles\n")
        f.write(f"- **Primary Model**: {primary_model_name}\n")
        f.write(f"- **Multi-Signal Fact-Checking Accuracy**: **{multi_acc:.2f}%** (Precision: {multi_prec:.2f}%, Recall: {multi_rec:.2f}%, F1: {multi_f1:.2f}%)\n")
        f.write(f"- **Baseline Voting Ensemble Accuracy**: **{model_metrics['Voting Ensemble']['accuracy']:.2f}%**\n\n")
        
        f.write("## 2. Multi-Model Baseline Comparison Table\n\n")
        f.write("| Model Name | Accuracy | Precision | Recall | F1-Score |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for m_name, m_met in model_metrics.items():
            f.write(f"| **{m_name}** | {m_met['accuracy']:.2f}% | {m_met['precision']:.2f}% | {m_met['recall']:.2f}% | {m_met['f1']:.2f}% |\n")
            
        f.write("\n## 3. Multi-Signal Evidence & Fact-Checking Breakdown\n\n")
        f.write("| Source File | Ground Truth | Multi-Signal Verdict | Composite Score | Status | Primary Decision Factor |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for mr in multi_results:
            icon = "✅ PASS" if mr["eval_status"] == "PASS" else ("⚠️ UNVERIFIED" if mr["eval_status"] == "UNVERIFIED" else "❌ FAIL")
            f.write(f"| `{mr['source']}` | {mr['actual']} | {mr['verdict']} | {mr['composite_score']:.1f}% | {icon} | {mr['reason']} |\n")
            
    print(f"[V2.0 Evaluation] Generalization report successfully written to {report_path}")

if __name__ == "__main__":
    run_isolated_evaluation()
