import argparse, pandas as pd, numpy as np

def macro_f1(y_true, y_pred):
    try:
        from sklearn.metrics import f1_score
        return float(f1_score(y_true, y_pred, average='macro'))
    except ImportError:
        labels = np.unique(np.concatenate([y_true, y_pred]))
        f1s = []
        for c in labels:
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom else 0.0)
        return float(np.mean(f1s))

p = argparse.ArgumentParser()
for k in ('gaussian', 'full', 'fullfeatures', 'adaptive'):
    p.add_argument('--' + k, default=f"results/{k}_validation.csv")
ds = {k: pd.read_csv(f) for k, f in vars(p.parse_args()).items()}
ref = ds['full']
ref_total_cycles = ref.cycles.sum() + 100 * ref.buffer_cycles.sum()

for k, d in ds.items():
    assert np.array_equal(d[['file', 'timestamp', 'truth']].values, ref[['file', 'timestamp', 'truth']].values)
    early = (d.margin >= 41) if k != 'gaussian' else np.ones(len(d), bool)
    total_with_buf = d.cycles.sum() + 100 * d.buffer_cycles.sum()
    print(f"=== {k} ===")
    print(f"  accuracy={float((d.prediction == d.truth).mean()):.4f}, macro_F1={macro_f1(d.truth.values, d.prediction.values):.4f}")
    print(f"  infer_cycle_saving={1 - d.cycles.sum() / ref.cycles.sum():.4f}, net_cycle_saving_incl_buffer={1 - total_with_buf / ref_total_cycles:.4f}")
    q = d.processing_ms.quantile([.5, .95, .99, 1]).tolist()
    print(f"  ms: mean={d.processing_ms.mean():.3f}, median={q[0]:.3f}, p95={q[1]:.3f}, p99={q[2]:.3f}, max={q[3]:.3f} | >10ms={(d.processing_ms >= 10).sum()}, >1s={(d.processing_ms > 1000).sum()}")
    print(f"  early_coverage={early.mean():.4f}, early_acc={(d.prediction[early] == d.truth[early]).mean():.4f}")
    print(d.filter(regex='cycles$|roundtrip_ns').mean().to_string())
