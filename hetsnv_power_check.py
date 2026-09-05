#!/usr/bin/env python
"""
EN-TEx hetSNV benchmark POWER CHECK: how many ASB-positive het-SNVs exist per TF, per donor,
and pooled — to decide which TFs can carry a well-powered model comparison (and whether EP300
needs donor pooling). Reproduces score_hetsnv.py's exact positive definition:
  total_reads = cA+cC+cG+cT ;  keep total_reads >= --min_total_reads (default 20) ;
  label = imbalance_significance (==1 is ASB-positive) ;  positives are per (SNV, tissue).
TF is parsed from the assay string (e.g. 'TF-ChIP-seq_CTCF' -> CTCF); only *-ChIP-seq assays
are treated as TF/target ChIP.

Run on the cluster (the raw TSV lives there):
  python hetsnv_power_check.py --hetsnv_tsv /home/asm242/palmer_scratch/entex_data/hetSNVs.tsv
"""
import argparse, pandas as pd
from collections import defaultdict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hetsnv_tsv", default="/home/asm242/palmer_scratch/entex_data/hetSNVs.tsv")
    ap.add_argument("--min_total_reads", type=int, default=20)
    ap.add_argument("--min_pos", type=int, default=100, help="flag TFs with >= this many pooled positives as benchmark-viable")
    ap.add_argument("--chunksize", type=int, default=2_000_000, help="rows per streamed chunk (bound memory)")
    ap.add_argument("--out", default="hetsnv_power.csv")
    args = ap.parse_args()

    # The raw TSV is tens of millions of rows (SNV x tissue x donor x assay) -> STREAM in chunks and
    # accumulate counts so peak memory stays ~one chunk, not the whole file.
    usecols = ["ref_start","donor","assay","cA","cC","cG","cT","imbalance_significance"]
    dtypes = {"cA":"int32","cC":"int32","cG":"int32","cT":"int32","imbalance_significance":"int8",
              "donor":"category","assay":"category"}
    pos = defaultdict(int); n = defaultdict(int); donors = set(); n_total = 0; n_kept = 0
    reader = pd.read_csv(args.hetsnv_tsv, sep="\t", usecols=lambda c: c in usecols,
                         dtype=dtypes, chunksize=args.chunksize)
    for ci, ch in enumerate(reader):
        n_total += len(ch)
        tr = ch["cA"].astype("int64") + ch["cC"] + ch["cG"] + ch["cT"]
        ch = ch[tr >= args.min_total_reads]
        n_kept += len(ch)
        assay = ch["assay"].astype(str)
        atype = assay.str.rsplit("_", n=1).str[0]
        target = assay.str.rsplit("_", n=1).str[-1]
        m = atype.str.contains("TF-ChIP", case=False, na=False)
        sub = pd.DataFrame({"target": target[m].values, "donor": ch["donor"].astype(str)[m].values,
                            "label": ch["imbalance_significance"].astype("int8")[m].values})
        donors.update(sub["donor"].unique())
        gp = sub.groupby(["target","donor"])["label"].agg(["sum","size"])
        for (t, d), row in gp.iterrows():
            pos[(t, d)] += int(row["sum"]); n[(t, d)] += int(row["size"])
        print(f"[chunk {ci}] rows so far {n_total} (kept {n_kept})", flush=True)

    donors = sorted(donors)
    targets = sorted({t for (t, _) in pos})
    recs = []
    for t in targets:
        rec = {"target": t,
               "pos_pooled": sum(pos[(t, d)] for d in donors),
               "n_pooled":  sum(n[(t, d)] for d in donors),
               "donors": sum(1 for d in donors if n[(t, d)] > 0)}
        for d in donors:
            rec[f"pos_{d}"] = pos[(t, d)]
        recs.append(rec)
    tab = pd.DataFrame(recs).sort_values("pos_pooled", ascending=False)
    tab["viable"] = tab["pos_pooled"] >= args.min_pos
    front = ["target","pos_pooled","n_pooled","donors","viable"]
    tab = tab[front + [c for c in tab.columns if c not in front]]
    tab.to_csv(args.out, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(f"\n[load] {n_total} rows -> {n_kept} after total_reads>={args.min_total_reads}; donors {donors}")
    print(f"\n=== EN-TEx hetSNV ASB-positive counts per TF (total_reads>={args.min_total_reads}, "
          f"pos = imbalance_significance==1; counted per SNVxtissue row) ===")
    print(tab.to_string(index=False))
    print(f"\n[viable] TFs with >= {args.min_pos} pooled positives: {tab[tab.viable].target.tolist()}")
    print(f"[wrote] {args.out}")

if __name__ == "__main__":
    main()
