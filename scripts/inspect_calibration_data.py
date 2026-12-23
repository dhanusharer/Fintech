import duckdb
con = duckdb.connect()
print("Train labels:")
print(con.execute("DESCRIBE SELECT * FROM read_parquet('data/evaluation/train_labels.parquet')").df())
print("\nAccount predictions:")
print(con.execute("DESCRIBE SELECT * FROM read_parquet('data/serving/account_predictions.parquet')").df())
print("\nTrain labels count and prevalence:")
print(con.execute("SELECT COUNT(*) as total, SUM(is_mule) as mules, AVG(is_mule) as prevalence FROM read_parquet('data/evaluation/train_labels.parquet')").df())
print("\nPrediction sample joined with train_labels:")
print(con.execute("""
    SELECT p.account_id, p.model_score, p.risk_tier, t.is_mule
    FROM read_parquet('data/serving/account_predictions.parquet') p
    JOIN read_parquet('data/evaluation/train_labels.parquet') t
      ON p.account_id = t.account_id
    LIMIT 10
""").df())
