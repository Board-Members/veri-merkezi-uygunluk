#!/usr/bin/env python3
"""
Every number and table in the report, from the scoring model in site_scorer.py.

    python3 scripts/report.py            # run from the repository root; writes out/

out/results.json   national surface, verdicts, medians, robustness, subsets (report text)
out/table3.csv     verdicts by province                (Tablo 3)
out/table4.csv     criteria rated weak                  (Tablo 4)
out/table5.csv     verdicts under other class thresholds (Tablo 5)
out/table6.csv     top 10 candidates, >= 60 km apart     (Tablo 6)
out/ek1.csv        per-record verdicts with record codes (Ek 1)
out/code_key.csv   record code -> data centre name (kept out of the report)
out/facilities.csv, out/score_grid.npy, out/excluded.npy   inputs for scripts/figures.py
"""
import json
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
RUNS = 200  # weight-perturbation trials per record
sys.path.insert(0, ROOT)
from site_scorer import Scorer, haversine_km, read_asc  # noqa: E402

os.makedirs(OUT, exist_ok=True)
s = Scorer(os.path.join(ROOT, "criteria.json"))
cfg, m = s.cfg, s.meta
NR, NC = m["nrows"], m["ncols"]
R = {"criteria": s.labels, "warnings": s.warnings}

# ------------------------------------------------------------------ national surface
data_mask = np.ones((NR, NC), bool)
for c in cfg["criteria"]:
    data_mask &= ~np.isnan(read_asc(os.path.join(ROOT, c["layer"]))[0])
from site_scorer import OPS  # noqa: E402
excl = {}
for hc, arr in s.constraint_layers:
    with np.errstate(invalid="ignore"):
        excl[hc["reason"]] = int((OPS[hc["op"]](arr, hc["value"]) & data_mask).sum())
sc = s.base
p90, p60 = np.percentile(sc, [90, 60])
R["national"] = dict(cells_with_data=int(data_mask.sum()), excluded_by=excl,
                     excluded_total=int((s.excluded & data_mask).sum()), eligible=int(sc.size),
                     score_min=float(sc.min()), score_max=float(sc.max()), score_mean=float(sc.mean()),
                     score_p90=float(p90), score_p60=float(p60))
score_grid = np.full(NR * NC, np.nan); score_grid[s.valid_idx] = sc; score_grid = score_grid.reshape(NR, NC)

# ------------------------------------------------------------------ province / district lookup
adm2 = gpd.read_file(os.path.join(ROOT, "boundaries", "tur_admin2.geojson"))
TR = {"Istanbul": "İstanbul", "Izmir": "İzmir", "Corlu": "Çorlu", "Korfez": "Körfez"}


# District names come from this boundary file; near district borders they can differ from OpenStreetMap
# (Table 6 names in the report were checked against OpenStreetMap). Numbers do not depend on them.
def where(lat, lon):
    hit = adm2[adm2.contains(Point(lon, lat))]
    if hit.empty:  # coastal point just outside the polygons: nearest district
        hit = adm2.loc[[adm2.distance(Point(lon, lat)).idxmin()]]
    p, d = hit.iloc[0]["adm1_name"], hit.iloc[0]["adm2_name"]
    return TR.get(p, p), TR.get(d, d)


# ------------------------------------------------------------------ existing data centres
df = pd.read_csv(os.path.join(ROOT, "datacenters.csv"))
df = df[df.status == "listed"].reset_index(drop=True)
rows, res_list = [], []
for _, f in df.iterrows():
    res = s.score_point(f.lat, f.lon, sens=RUNS)  # coastal records without data stay NO DATA
    prov, dist = where(f.lat, f.lon)
    res_list.append(res)
    rows.append(dict(name=f["name"], market=TR.get(f.market, f.market), province=prov, district=dist,
                     precision=f.precision, lat=f.lat, lon=f.lon, verdict=res["verdict"], score=res["score"],
                     percentile=res["percentile"], gap=res["gap"],
                     same_verdict=(res["robustness"] or {}).get("same_class")))
F = pd.DataFrame(rows)
scored = F[F.score.notna()].copy()
R["records"] = len(F)
R["verdicts"] = F.verdict.value_counts().to_dict()
R["scored"] = len(scored)
R["scored_medians"] = dict(score=float(scored.score.median()), percentile=float(scored.percentile.median()),
                           gap=float(scored.gap.median()))
R["robust_80"] = int((scored.same_verdict >= 0.8).sum())
R["robust_median_by_class"] = scored.groupby("verdict").same_verdict.median().to_dict()
uniq_all, uniq = F.drop_duplicates(["lat", "lon"]), scored.drop_duplicates(["lat", "lon"])
R["unique_locations"] = dict(n=len(uniq_all), verdicts=uniq_all.verdict.value_counts().to_dict(),
                             scored=len(uniq), scored_verdicts=uniq.verdict.value_counts().to_dict())
precise = scored[scored.precision.isin(["address", "area"])]
R["precise_subset"] = dict(scored=len(precise), verdicts=precise.verdict.value_counts().to_dict())

V = {"OPTIMAL": "optimal", "ACCEPTABLE": "kabul edilebilir", "SUBOPTIMAL": "zayıf", "EXCLUDED": "elenmiş",
     "NO DATA": "veri yok"}

# Tablo 3: verdicts by province
big = ["İstanbul", "Ankara", "İzmir", "Bursa", "Kocaeli"]
F["group"] = F.province.where(F.province.isin(big), "Diğer iller")
t3 = []
for g in big + ["Diğer iller", "Toplam"]:
    x = F if g == "Toplam" else F[F.group == g]
    t3.append({"Kent": g, "Kayıt": len(x), "Optimal": int((x.verdict == "OPTIMAL").sum()),
               "Kabul edilebilir": int((x.verdict == "ACCEPTABLE").sum()),
               "Zayıf": int((x.verdict == "SUBOPTIMAL").sum()),
               "Elenmiş / veri yok": int(x.verdict.isin(["EXCLUDED", "NO DATA"]).sum())})
pd.DataFrame(t3).to_csv(os.path.join(OUT, "table3.csv"), index=False)

# Tablo 4: criteria rated weak at scored records
weak = {lab: 0 for lab in s.labels}
for r_ in res_list:
    for c in r_.get("criteria", []):
        if c["rating"] == "weak":
            weak[c["label"]] += 1
t4 = pd.DataFrame({"Ölçüt": list(weak), "Zayıf bulunduğu kayıt sayısı": list(weak.values())})
t4["Oran (%)"] = (t4.iloc[:, 1] / len(scored) * 100).round().astype(int)
t4.sort_values(t4.columns[1], ascending=False).to_csv(os.path.join(OUT, "table4.csv"), index=False)

# Tablo 5: other class thresholds
t5 = []
for op, ac, g in [(90, 60, 5), (85, 50, 5), (95, 70, 5), (90, 60, 10)]:
    s.opt = dict(cfg["verdict"], optimal_percentile=op, acceptable_percentile=ac, optimal_gap=g)
    v = [s._classify(p, gg) for p, gg in zip(scored.percentile, scored.gap)]
    t5.append({"Optimal eşiği": op, "Kabul edilebilir eşiği": ac, "Komşu farkı": g, "Optimal": v.count("OPTIMAL"),
               "Kabul edilebilir": v.count("ACCEPTABLE"), "Zayıf": v.count("SUBOPTIMAL")})
s.opt = cfg["verdict"]
pd.DataFrame(t5).to_csv(os.path.join(OUT, "table5.csv"), index=False)

# Tablo 6: highest-scoring eligible cells at least 60 km apart
order = np.argsort(-np.nan_to_num(score_grid.ravel(), nan=-np.inf))
picked = []
for idx in order:
    if np.isnan(score_grid.flat[idx]):
        break
    la, lo = s._center(*divmod(int(idx), NC))
    if all(haversine_km(la, lo, a, b) >= 60 for a, b, _ in picked):
        picked.append((la, lo, float(score_grid.flat[idx])))
        if len(picked) == 10:
            break
assert abs(picked[0][2] - sc.max()) < 1e-9  # first candidate is the national maximum
raw = {c["id"]: read_asc(os.path.join(ROOT, c["layer"]))[0] for c in cfg["criteria"]}
t6 = []
for rank, (la, lo, v) in enumerate(picked, 1):
    r, c = s._rc(la, lo)
    res = s.score_point(la, lo, sens=RUNS)
    prov, dist = where(la, lo)
    t6.append({"Sıra": rank, "İl": prov, "İlçe": dist, "Enlem": round(la, 3), "Boylam": round(lo, 3),
               "Puan": round(v, 1), "Sıcaklık (°C)": round(float(raw["mean_annual_temp"][r, c]), 1),
               "Trafoya uzaklık (km)": round(float(raw["grid_distance_km"][r, c]), 1),
               "Deprem (g)": round(float(raw["seismic_hazard"][r, c]), 2),
               "Su stresi": round(float(raw["water_stress"][r, c]), 1),
               "Karar": V[res["verdict"]], "Aynı karar": res["robustness"]["same_class"]})
pd.DataFrame(t6).to_csv(os.path.join(OUT, "table6.csv"), index=False)

# Ek 1: records by city and score, named by code only
PREFIX = {"İstanbul": "İST", "Ankara": "ANK", "İzmir": "İZM", "Bursa": "BUR", "Kocaeli": "KOC"}
ALPHA = "abcçdefgğhıijklmnoöprsştuüvyz"
tr_key = lambda w: [ALPHA.index(ch) if ch in ALPHA else 99 for ch in w.replace("I", "ı").replace("İ", "i").lower()]
F["prefix"] = F.province.map(PREFIX).fillna("DGR")
F["porder"] = F.prefix.map({p: i for i, p in enumerate(["İST", "ANK", "İZM", "BUR", "KOC", "DGR"])})
F["city_first"] = (F.market != F.province) & (F.prefix != "DGR")  # e.g. Çekmeköy after İstanbul
F["ckey"] = F.market.map(lambda x: tuple(tr_key(x)))
F["s"] = F.score.fillna(-1)
E = F.sort_values(["porder", "city_first", "ckey", "s"], ascending=[True, True, True, False], kind="stable")  # ties keep the order of datacenters.csv
E["code"] = E.prefix + "-" + (E.groupby("prefix").cumcount() + 1).map("{:02d}".format)
LOC = {"address": "A", "area": "B", "postcode": "P", "city": "İ"}
fmt = lambda x, d: "—" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")
ek1 = pd.DataFrame({"Kent": E.market, "Kayıt Kodu": E.code, "Konum": E.precision.map(LOC),
                    "Puan": E.score.map(lambda x: fmt(x, 1)),
                    "Yüzdelik": E.percentile.map(lambda x: "—" if pd.isna(x) else str(round(x))),
                    "Karar": E.verdict.map(V),
                    "Aynı karar": E.same_verdict.map(lambda x: "—" if pd.isna(x) else f"%{round(x * 100)}")})
ek1.to_csv(os.path.join(OUT, "ek1.csv"), index=False)
E[["code", "name"]].to_csv(os.path.join(OUT, "code_key.csv"), index=False)

F.drop(columns=["group", "prefix", "porder", "city_first", "ckey", "s"]).to_csv(
    os.path.join(OUT, "facilities.csv"), index=False)
pd.DataFrame(t6).assign(lat=[p[0] for p in picked], lon=[p[1] for p in picked]).to_csv(
    os.path.join(OUT, "top10.csv"), index=False)
np.save(os.path.join(OUT, "score_grid.npy"), score_grid.astype("float32"))
np.save(os.path.join(OUT, "excluded.npy"), s.excluded & data_mask)
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(R, ensure_ascii=False, indent=1, default=float))
