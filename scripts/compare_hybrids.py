import pandas as pd
import numpy as np

a = pd.read_csv("results/fullfeatures_validation.csv")
b = pd.read_csv("results/adaptive_validation.csv")

keys = ["file", "sequence"]

assert not a.duplicated(keys).any()
assert not b.duplicated(keys).any()

m = a.merge(
    b,
    on=keys,
    suffixes=("_full", "_adaptive"),
    validate="one_to_one"
)

assert len(m) == len(a) == len(b)
assert (m.truth_full == m.truth_adaptive).all()

same = m.prediction_full == m.prediction_adaptive
full_correct = m.prediction_full == m.truth_full
adaptive_correct = m.prediction_adaptive == m.truth_adaptive

print("Matched windows:", len(m))
print("Identical predictions:", same.sum())
print("Different predictions:", (~same).sum())
print("Prediction agreement:", f"{same.mean():.4%}")
print("Full-feature accuracy:", f"{full_correct.mean():.4%}")
print("Adaptive accuracy:", f"{adaptive_correct.mean():.4%}")
print("Corrected by adaptive:", (~full_correct & adaptive_correct).sum())
print("Regressed by adaptive:", (full_correct & ~adaptive_correct).sum())

if "margin_full" in m.columns:
    diff = abs(m.margin_full - m.margin_adaptive)
    print("Identical margins:", f"{(diff == 0).mean():.4%}")
    print("Mean margin difference:", diff.mean())
    print("Maximum margin difference:", diff.max())

if not same.all():
    m.loc[~same].to_csv("results/hybrid_disagreements.csv", index=False)
