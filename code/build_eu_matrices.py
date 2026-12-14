"""
Rebuild data_build/A_eu.npy and B_eu.npy from the Eurostat dissemination API
and compare them with the stored copies.

Usage (from the repository root):
    python code/build_eu_matrices.py            # writes data_build/rebuilt/
    python code/build_eu_matrices.py --compare  # also prints differences

Datasets: naio_10_cp1750 (unit MIO_EUR, stk_flow TOTAL) and env_ac_ainah_r2
(unit THS_T), geo EU27_2020, time 2022. Industry codes and flows are read from
data_build/meta_eu.json. A = Z / x with x the P1 row; B = emissions / x.
Industries with zero output (U) and codes with no emissions account (L68B)
get a zero column in B. C_eu.npy is fixed and is not rebuilt.

The API serves the current version of each table. Eurostat revises these
tables, so a rebuild today can differ from the stored matrices, which were
extracted on 6 July 2026 and are the reference for every result in the paper.
"""
import json
import os
import sys
import urllib.request

import numpy as np

BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
GEO, YEAR = "EU27_2020", "2022"
OUT = "data_build/rebuilt"

# SIOT code -> air emissions accounts code
EMISSION_CODE = {
    "C10-12": "C10-C12", "C13-15": "C13-C15", "C31_32": "C31_C32",
    "E37-39": "E37-E39", "J59_60": "J59_J60", "J62_63": "J62_J63",
    "M69_70": "M69_M70", "M74_75": "M74_M75", "N80-82": "N80-N82",
    "Q87_88": "Q87_Q88", "R90-92": "R90-R92",
}


def fetch(dataset, query):
    url = f"{BASE}/{dataset}?format=JSON&{query}"
    with urllib.request.urlopen(url, timeout=300) as r:
        return json.load(r)


def jsonstat(d):
    dims, sizes = d["id"], d["size"]
    cats = [list(d["dimension"][k]["category"]["index"]) for k in dims]
    out = {}
    for lin, val in d["value"].items():
        rem, key = int(lin), []
        for s, c in zip(reversed(sizes), reversed(cats)):
            key.append(c[rem % s])
            rem //= s
        out[tuple(reversed(key))] = val
    return out


def main():
    meta = json.load(open("data_build/meta_eu.json"))
    nace, flows = meta["nace"], meta["flows"]

    siot_raw = fetch("naio_10_cp1750",
                     f"unit=MIO_EUR&stk_flow=TOTAL&geo={GEO}&time={YEAR}")
    air_raw = fetch("env_ac_ainah_r2", f"geo={GEO}&time={YEAR}&unit=THS_T")
    siot, air = jsonstat(siot_raw), jsonstat(air_raw)

    def cell(r, c):
        return float(siot.get(("A", "MIO_EUR", r, c, "TOTAL", GEO, YEAR)) or 0.0)

    def emis(f, c):
        code = EMISSION_CODE.get(c, c)
        return float(air.get(("A", f, code, "THS_T", GEO, YEAR)) or 0.0)

    Z = np.array([[cell(r, c) for c in nace] for r in nace])
    x = np.array([cell("P1", c) for c in nace])
    xs = np.where(x > 0, x, 1.0)
    A = Z / xs
    A[:, x <= 0] = 0.0
    F = np.array([[emis(f, c) for c in nace] for f in flows])
    B = np.where(x > 0, F / xs, 0.0)

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/A_eu.npy", A)
    np.save(f"{OUT}/B_eu.npy", B)
    with open(f"{OUT}/source.json", "w") as fh:
        json.dump({"naio_10_cp1750_updated": siot_raw.get("updated"),
                   "env_ac_ainah_r2_updated": air_raw.get("updated")}, fh, indent=2)
    print(f"Saved {OUT}/A_eu.npy, B_eu.npy")
    print("Eurostat table dates:", siot_raw.get("updated"), air_raw.get("updated"))

    if "--compare" in sys.argv:
        for name, new in (("A_eu", A), ("B_eu", B)):
            old = np.load(f"data_build/{name}.npy")
            rel = np.abs(new - old) / np.where(old != 0, np.abs(old), 1.0)
            print(f"{name}: identical={np.array_equal(new, old)} "
                  f"max abs diff={np.abs(new - old).max():.3g} "
                  f"max rel diff={rel.max():.3g} "
                  f"cells differing={(np.abs(new - old) > 1e-12).sum()}")


if __name__ == "__main__":
    main()
