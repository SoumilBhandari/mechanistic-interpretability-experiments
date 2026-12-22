"""Guarded call of the registered analyzer's confirm mode under the per-domain freeze (advisor ruling 5). CPU only.

  nice -n 15 .venv/bin/python src/paper_c_confirm.py --scores S.csv --meta M.json --frozen F.json --out result.json
      [--domain-frozen code_frozen.json qa_frozen.json]

The analyzer (unchanged) applies the frozen file's one SESOI to whatever domains the scores hold; it does not check that
they match. This wrapper does, then calls it:
  one domain in S:  F must be the design freeze of exactly that domain.          <- the per-domain labels of record
  two domains in S: F must be `design` run on BOTH domains' design scores (the 50/50 combination), and each domain's
                    own frozen file must be given and agree with F on D_R. Nothing is combined until both are frozen.
                    The WHOLE two-domain output (pooled row, per-task rows, ld_cc, replicated) is DESCRIPTIVE: it uses the
                    combined SESOI. Single-domain labels are of record (advisor ruling).
The status is written into result.json (top level and every arm row) and printed.
"""
import argparse, contextlib, io, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_c_analyze as A

DESCRIPTIVE = "descriptive (single-domain labels are of record)"


def check(df, frozen, domain_frozen=()):
    """df: scores; frozen / domain_frozen: loaded design files. Raises AssertionError on a domain, gate or D_R mismatch.
    A failed design gate is NOT refused here: the analyzer refuses it per model (rulings 16a, 18a). Missing or unequal
    rerun rows are refused by the analyzer (rulings 18b, 22b). A combined file must match each domain freeze in gate,
    D_R and design item list (ruling 22c)."""
    domains = set(df.jtask)
    single = {}
    for d in domain_frozen:
        assert d["analyzer_sha256"] == frozen["analyzer_sha256"], "frozen files from different analyzers"
        for m, v in d["models"].items():
            assert len(v["gates"]["task"]) == 1, "a --domain-frozen file holds one domain"
            single[m, next(iter(v["gates"]["task"]))] = v
    drops = A.design_drops(frozen["models"])[1]
    for m in sorted(set(df.model)):
        have = set(df[df.model == m].jtask)
        assert domains - have <= set(drops[m]), f"{m}: domains differ between models"
        got = frozen["models"][m]["gates"]
        assert set(got["task"]) == domains, f"{m}: frozen for {sorted(got['task'])}, scores hold {sorted(domains)}"
        if len(domains) > 1:
            for k in domains:
                assert (m, k) in single, f"{m}: the {k} design freeze is missing: no combination before both are frozen"
                assert A.gates_ok(single[m, k]["gates"], k) == A.gates_ok(got, k), \
                    f"{m} {k}: the gate in the combined file differs from the domain freeze"
                assert abs(single[m, k]["gates"]["detail"][k]["d_r"] - got["detail"][k]["d_r"]) < 1e-9, \
                    f"{m} {k}: D_R in the combined file differs from the domain freeze"
                items = lambda v: [str(i) for i in v["design_items"][k]]                    # ruling 22(c)
                assert items(single[m, k]) == items(frozen["models"][m]), \
                    f"{m} {k}: the design item list in the combined file differs from the domain freeze"


def annotate(res, domains):
    """Adds the status to the analyzer's result, top level and every arm row; changes no label or number."""
    status = DESCRIPTIVE if len(domains) > 1 else f"label of record ({next(iter(domains))} only)"
    res["status"] = status
    for m in res["ld"].values():
        for row in m["arms"].values():
            row["status"] = status
    for m in res.get("ld_cc", {}).values():
        for row in m.values():
            row["status"] = status
    return res


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(allow_abbrev=False)
    for x in ("--scores", "--meta", "--frozen", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--domain-frozen", nargs="*", default=[])
    a = ap.parse_args(argv)
    load = lambda p: json.load(open(p))
    df = pd.read_csv(a.scores)
    check(df, load(a.frozen), [load(p) for p in a.domain_frozen])
    with contextlib.redirect_stdout(io.StringIO()):          # the analyzer prints the result without the status
        rc = A.main(["confirm", "--scores", a.scores, "--meta", a.meta, "--frozen", a.frozen, "--out", a.out])
    res = annotate(load(a.out), set(df.jtask))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
