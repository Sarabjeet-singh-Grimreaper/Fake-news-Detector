import numpy as np
import scipy.sparse as sp

DENSE_FEATURE_NAMES = [
    "Average Sentence Length", "Lexical Diversity", "Entropy", "Flesch Reading Ease", # Group B
    "Quotes Count", "Named Entities Est", "Credibility Citations",                   # Group C
    "Speculation Ratio",                                                            # Group D
    "Clickbait Score",                                                              # Group E
    "Polarity", "Subjectivity", "Emotional Intensity"                               # Group F
]

def explain_prediction(text_raw: str, clean_str: str, vectorized_tfidf, dense_feats_list, model, vectorizer, dense_scaled=None, fallback_model=None) -> dict:
    """
    Computes local feature contribution explanations (normalized decision influence shares)
    for a given news article prediction based on linear model coefficients or surrogate models.
    Uses scaled dense values for exact mathematical dot-product attribution.
    """
    import os
    import pickle
    
    # 2. Extract linear coefficients (supports LogisticRegression, SGDClassifier, CalibratedClassifierCV, VotingClassifier, or surrogate)
    coefficients = None
    if hasattr(model, "coef_") and model.coef_ is not None:
        coefficients = model.coef_[0]
    elif hasattr(model, "named_estimators_"):
        # Check named estimators in VotingClassifier
        if "logreg" in model.named_estimators_ and hasattr(model.named_estimators_["logreg"], "coef_"):
            coefficients = model.named_estimators_["logreg"].coef_[0]
        else:
            for est in model.named_estimators_.values():
                if hasattr(est, "coef_") and est.coef_ is not None:
                    coefficients = est.coef_[0]
                    break
    elif hasattr(model, "estimators_"):
        for est in model.estimators_:
            if hasattr(est, "coef_") and est.coef_ is not None:
                coefficients = est.coef_[0]
                break
            elif hasattr(est, "estimator") and hasattr(est.estimator, "coef_"):
                coefficients = est.estimator.coef_[0]
                break
            elif hasattr(est, "calibrated_classifiers_"):
                for cal in est.calibrated_classifiers_:
                    sub = getattr(cal, "estimator", getattr(cal, "base_estimator", None))
                    if hasattr(sub, "coef_"):
                        coefficients = sub.coef_[0]
                        break
                if coefficients is not None:
                    break

    # If model is Random Forest or tree ensemble lacking coef_, use fallback surrogate
    if coefficients is None:
        if fallback_model is not None and hasattr(fallback_model, "coef_"):
            coefficients = fallback_model.coef_[0]
        elif os.path.exists("models/logreg_model.pkl"):
            try:
                with open("models/logreg_model.pkl", "rb") as f:
                    surrogate = pickle.load(f)
                    if hasattr(surrogate, "coef_"):
                        coefficients = surrogate.coef_[0]
            except Exception:
                pass

    if coefficients is None:
        return {"error": "Model does not support coefficient extraction for explainability."}
        
    # 3. Calculate word-level contributions
    feature_names = np.array(vectorizer.get_feature_names_out())
    
    row = vectorized_tfidf.tocoo()
    word_contributions = []
    for col_idx, value in zip(row.col, row.data):
        if col_idx < len(feature_names):
            feat_name = feature_names[col_idx]
            coef = coefficients[col_idx]
            contrib = value * coef
            word_contributions.append((feat_name, float(contrib), float(value)))
        
    word_contributions = sorted(word_contributions, key=lambda x: x[1], reverse=True)
    
    top_real_words = [item for item in word_contributions if item[1] > 0][:8]
    top_fake_words = sorted([item for item in word_contributions if item[1] < 0], key=lambda x: x[1])[:8]
    
    # 4. Calculate dense metadata / stylometrics contributions
    dense_contributions = []
    dense_offset = len(feature_names)
    
    for idx, name in enumerate(DENSE_FEATURE_NAMES):
        raw_val = dense_feats_list[idx]
        scaled_val = dense_scaled[idx] if (dense_scaled is not None and idx < len(dense_scaled)) else raw_val
        coef_idx = dense_offset + idx
        coef = coefficients[coef_idx] if coef_idx < len(coefficients) else 0.0
        contrib = scaled_val * coef
        dense_contributions.append({
            "feature": name,
            "value": float(raw_val),
            "scaled_value": float(scaled_val),
            "contribution": float(contrib)
        })
        
    dense_contributions = sorted(dense_contributions, key=lambda x: x["contribution"], reverse=True)
    
    # Summarize raw contributions
    style_contrib = sum(c["contribution"] for c in dense_contributions if c["feature"] in ["Average Sentence Length", "Lexical Diversity", "Entropy", "Flesch Reading Ease"])
    credibility_contrib = sum(c["contribution"] for c in dense_contributions if c["feature"] in ["Quotes Count", "Named Entities Est", "Credibility Citations"])
    speculation_contrib = sum(c["contribution"] for c in dense_contributions if c["feature"] == "Speculation Ratio")
    clickbait_contrib = sum(c["contribution"] for c in dense_contributions if c["feature"] == "Clickbait Score")
    emotion_contrib = sum(c["contribution"] for c in dense_contributions if c["feature"] in ["Polarity", "Subjectivity", "Emotional Intensity"])
    
    # Word-level total raw contributions
    word_contrib_sum = sum(item[1] for item in word_contributions)
    
    # Absolute values for normalization
    raw_contribs = {
        "Writing Style (Group B)": style_contrib,
        "Source Credibility (Group C)": credibility_contrib,
        "Speculation (Group D)": speculation_contrib,
        "Clickbait (Group E)": clickbait_contrib,
        "Emotion (Group F)": emotion_contrib,
        "Linguistic Vocabulary (Group A)": word_contrib_sum
    }
    
    total_abs = sum(abs(v) for v in raw_contribs.values())
    if total_abs == 0:
        total_abs = 1e-5
        
    # Calculate share percentages summing to 100%
    normalized_shares = {}
    for category, val in raw_contribs.items():
        normalized_shares[category] = {
            "share": (abs(val) / total_abs) * 100.0,
            "direction": "Positive (+)" if val >= 0 else "Negative (-)"
        }

    return {
        "top_real_words": top_real_words,
        "top_fake_words": top_fake_words,
        "dense_contributions": dense_contributions,
        "category_summary": normalized_shares
    }
