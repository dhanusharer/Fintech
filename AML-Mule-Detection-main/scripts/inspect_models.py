import joblib

for f in ["best_threshold.pkl", "ensemble_weights.pkl", "score_transform.pkl", "feature_cols.pkl"]:
    try:
        obj = joblib.load(f"models/{f}")
        print(f"=== {f} ===")
        if f == "feature_cols.pkl":
            print(f"Count: {len(obj)}, Sample: {obj[:5]}")
        else:
            print(obj)
    except Exception as e:
        print(f"Error loading {f}: {e}")
