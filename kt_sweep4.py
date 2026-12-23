"""Run bf_deletion_anomaly.run_case for K in {1,2,5,10,100}, T = 1..100, eps = 1/100."""
import sys
from bf_deletion_anomaly import run_case
from concurrent.futures import ProcessPoolExecutor
if __name__ == "__main__":
    cases = [(K, T, 1, 100, 1, 2) for K in (1, 2, 5, 10, 100) for T in range(1, 101)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_case, cases))
    bad = [(r["K"], r["T"]) for r in res if not (r["ok"] and r["sealed_ok"])]
    with open(sys.argv[1], "w") as out:
        out.write("K,T,items,bf,bfp,ratio\n")
        for r in res:
            assert r["items"] == (8 * r["K"] + 2) * r["T"] + 1
            out.write(f"{r['K']},{r['T']},{r['items']},{r['bf']},{r['bfp']},{r['bfp'] / r['bf']:.6f}\n")
    print("runs:", len(res), "failing:", bad)
    for K in (1, 2, 5, 10, 100):
        rr = [r for r in res if r["K"] == K]
        print(K, "T=1:", rr[0]["items"], round(rr[0]["bfp"] / rr[0]["bf"], 4), " T=100:", rr[-1]["items"], round(rr[-1]["bfp"] / rr[-1]["bf"], 4))
