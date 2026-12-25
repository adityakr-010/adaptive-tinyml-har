"""Audit each original session and materialize labeled protocol observations."""
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics"
CLEAN = ROOT / "datasets/processed"
SITES = ["hand", "chest", "ankle"]
AXES = "xyz"
NAMES = ["time_s", "activity_id", "heart_rate"]
UNITS = ["s", "id", "bpm"]
for site in SITES:
    NAMES.append(site + "_temperature")
    UNITS.append("degC")
    for sensor, unit in [("acc16", "m/s²"), ("acc6", "m/s²"), ("gyro", "rad/s"), ("mag", "µT"), ("orientation", "invalid")]:
        axes = "1234" if sensor == "orientation" else AXES
        NAMES.extend(f"{site}_{sensor}_{axis}" for axis in axes)
        UNITS.extend([unit] * len(axes))
VALID = [name for name in NAMES[2:] if "orientation" not in name]

def segments(labels, times):
    return np.cumsum(np.r_[True, (np.diff(labels) != 0) | (np.abs(np.diff(times) - .01) > .001)])

def main():
    METRICS.mkdir(exist_ok=True, parents=True)
    CLEAN.mkdir(exist_ok=True, parents=True)
    pd.DataFrame({"source_column": range(1,55), "name": NAMES, "unit": UNITS}).to_csv(ROOT/"docs/channels.csv", index=False)
    sessions, counts, missing, boundaries = [], [], [], []
    with zipfile.ZipFile(ROOT/"datasets/raw/recordings.zip") as archive:
        for path in sorted(archive.namelist()):
            match = re.search(r"/(Protocol|Optional)/subject(\d+).dat$", path)
            if not match:
                continue
            cohort, sid = match[1], int(match[2])
            with archive.open(path) as raw:
                frame = pd.read_csv(raw, sep=r"\s+", header=None, dtype={i: ("float64" if i==0 else "float32") for i in range(54)})
            assert frame.shape[1] == 54
            frame.columns = NAMES
            t = frame.time_s.to_numpy()
            labels = frame.activity_id.astype("int16").to_numpy()
            assert np.array_equal(labels, frame.activity_id) and np.all(np.diff(t) > 0)
            frame["activity_id"] = labels
            delta = np.diff(t)
            hr_t = t[frame.heart_rate.notna()]
            seg = segments(labels,t)
            starts = np.flatnonzero(np.r_[True, np.diff(seg)!=0])
            ends = np.r_[starts[1:]-1, len(frame)-1]
            for a,b in zip(starts,ends):
                boundaries.append([cohort,sid,seg[a],labels[a],t[a],t[b],b-a+1])
            for label,n in zip(*np.unique(labels,return_counts=True)):
                counts.append([cohort,sid,label,n])
            for channel,n in frame.isna().sum().items():
                missing.append([cohort,sid,channel,n,len(t)])
            sessions.append([cohort,sid,len(t),sum(labels!=0),len(starts),np.median(delta),delta.max(),sum(delta>.011),1/np.median(np.diff(hr_t))])
            if cohort == "Protocol":
                out = frame[["time_s","activity_id",*VALID]].copy()
                out.insert(2,"segment_id",seg.astype("int32"))
                kept = out.loc[labels != 0]
                np.savez_compressed(CLEAN/f"subject{sid}.npz", **{k: kept[k].to_numpy() for k in kept})
            print(cohort,sid,len(frame),flush=True)
    for table, rows, cols in [
        ("sessions",sessions,"cohort subject rows labeled segments median_dt_s max_dt_s timestamp_gaps median_hr_hz"),
        ("class_counts",counts,"cohort subject activity_id rows"),
        ("missing",missing,"cohort subject channel missing total"),
        ("segments",boundaries,"cohort subject segment_id activity_id start_s end_s rows")]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(METRICS/f"{table}.csv",index=False)

if __name__=="__main__":
    main()
