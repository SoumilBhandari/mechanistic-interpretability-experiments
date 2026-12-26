import copy, json, os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import launch_inputs as L  # noqa: E402

REPO = L.ROOT
F1SIM = "results/reads/f1_cache_sim"
W = "f1-stage0: data-search games only"
# billing as projected today: 2 GPU-h per 1-h interactive chunk; assumed until a ruling cites the allocation's terms
BILLING = {"billing_rate": {"kind": "assumed", "low": 2, "high": 2, "expensive": "high", "partition": "gpuA40x4-interactive",
                            "ruling": "advisor@12 f1-billing"},
           "chunk_hours": {"kind": "assumed", "low": 1, "high": 1, "expensive": "low", "partition": "gpuA40x4-interactive",
                           "ruling": "advisor@12 f1-billing"}}


@pytest.fixture
def root(tmp_path):
    for f in ("logs/s1.log", "sim/run.py", "sim/out.txt", "proj/project.py"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True); (tmp_path / f).write_text("x\n")
    (tmp_path / "proj/project.txt").write_text("record + trunks 24-35 | + forks 35-44\n")
    (tmp_path / "q").mkdir()
    (tmp_path / "q/f1.queue").write_text("# unit\tscript\texport\tchunk_cap\tseconds_cap\tdone\tre\n"
                                         "record\tjob.slurm\tF1_STEP=record\t60\t216000\tfile:x\t^STOP\n"
                                         "long\tjob.slurm\tF1_STEP=long\t2\t115200\tfile:y\t^STOP\n")
    return tmp_path


def good():
    s = {"stream": "f1-stage0", "workload": W, "cap_gpu_h": 46, "partition": "gpuA40x4-interactive", "draws": [],
         "required": ["decode_tok_s", "cache_reuse", "a40_prefill_ratio"],
         "inputs": {**copy.deepcopy(BILLING),
             "decode_tok_s": {"kind": "measured", "value": 19.9, "job": "25618705", "log": "logs/s1.log", "workload": W},
             "cache_reuse": {"kind": "simulated", "low": .506, "high": .782, "script": "sim/run.py",
                             "output": "sim/out.txt", "workload": W, "expensive": "low"},
             "a40_prefill_ratio": {"kind": "assumed", "low": .49, "high": 1.0, "expensive": "low",
                                   "ruling": "advisor@12 f1-prefill-assumption"}},
         "limits": {"queue": "q/f1.queue", "unit": "record", "gpu_h_share": 46,
                    "used": {"chunks": 1, "seconds": 3600, "source": "state file copy"}},
         "projection": {"script": "proj/project.py", "output": "proj/project.txt", "high_gpu_h": 44,
                        "evaluated_at": {"a40_prefill_ratio": .49, "cache_reuse": .506, "billing_rate": 2, "chunk_hours": 1}}}
    s["projection"]["inputs_stamp"] = L.stamp(s)
    return s


def fails(spec, root):
    return L.check(spec, str(root))


def test_good_spec_passes(root):
    assert fails(good(), root) == []


def test_rates_reads_expensive_ends():
    r = L.rates(good())
    assert r == {"decode_tok_s": 19.9, "cache_reuse": .506, "a40_prefill_ratio": .49, "billing_rate": 2, "chunk_hours": 1}


def test_missing_required_input(root):
    s = good(); s["required"].append("context_limit")
    assert any("context_limit: required but missing" in f for f in fails(s, root))


@pytest.mark.parametrize("field,needle", [("log", "log file missing"), ("job", "no job id")])
def test_measured_needs_job_and_log(root, field, needle):
    s = good(); s["inputs"]["decode_tok_s"][field] = "nope/missing.log" if field == "log" else ""
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any(needle in f for f in fails(s, root))


def test_measured_on_other_workload_needs_carry_over(root):
    s = good(); s["inputs"]["decode_tok_s"]["workload"] = "S1 pilot"
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("carries over" in f for f in fails(s, root))
    s["inputs"]["decode_tok_s"]["carries_over"] = "decode speed is per token and independent of the task"
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert fails(s, root) == []


def test_simulated_needs_files_and_same_workload(root):
    s = good(); s["inputs"]["cache_reuse"].update(output="sim/gone.txt", workload="mixed tasks")
    s["projection"]["inputs_stamp"] = L.stamp(s)
    f = fails(s, root)
    assert any("simulation output missing" in x for x in f) and any("simulated on workload" in x for x in f)


@pytest.mark.parametrize("edit,needle", [
    ({"ruling": ""}, "no ruling"), ({"ruling": "the advisor said ok"}, "no ruling"),
    ({"expensive": None}, "expensive is not given"), ({"value": .7}, "not a single value"),
    ({"low": 1.2}, "low is above high"),
])
def test_assumed_rules(root, edit, needle):
    s = good(); s["inputs"]["a40_prefill_ratio"].update(edit)
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any(needle in f for f in fails(s, root))


def test_projection_over_cap(root):
    s = good(); s["cap_gpu_h"] = 40
    assert any("over the cap" in f for f in fails(s, root))


def test_projection_number_must_be_in_its_output(root):
    s = good(); s["projection"]["high_gpu_h"] = 43
    assert any("does not appear" in f for f in fails(s, root))


def test_projection_stale_after_input_changes(root):
    s = good(); s["inputs"]["decode_tok_s"]["value"] = 25.0
    assert any("stale" in f for f in fails(s, root))


def test_projection_must_use_expensive_end(root):
    s = good(); s["projection"]["evaluated_at"] = {"a40_prefill_ratio": 1.0}
    assert any("expensive end is 0.49" in f for f in fails(s, root))
    del s["projection"]["evaluated_at"]
    assert any("does not say what value" in f for f in fails(s, root))


def test_no_projection_fails(root):
    s = good(); del s["projection"]
    assert "no cost projection on file" in fails(s, root)


def test_cli_and_no_side_effects(root, tmp_path, capsys):
    p = tmp_path / "f1.json"; p.write_text(json.dumps(good()))
    before = sorted(os.listdir(root))
    assert L.main([str(p), "--root", str(root)]) == 0
    bad = good(); bad["cap_gpu_h"] = 1; p.write_text(json.dumps(bad))
    assert L.main([str(p), "--root", str(root)]) == 1
    assert "FAIL" in capsys.readouterr().out and sorted(os.listdir(root)) == before


def _f1_today():
    """F1 as of 2026-12-24, from its cache simulation: the assumed rates have no ruling yet."""
    s = {"stream": "f1-stage0", "workload": W, "cap_gpu_h": 46, "partition": "gpuA40x4-interactive", "draws": [],
         "required": ["context_limit", "decode_tok_s", "a100_prefill_tok_s", "a40_prefill_ratio", "trunk_reuse",
                      "parallel_decode_exp", "fork_reuse", "concurrent_trunks"],
         "inputs": {**copy.deepcopy(BILLING),
             "context_limit": {"kind": "simulated", "value": 131072, "script": f"{F1SIM}/sim.py",
                               "output": f"{F1SIM}/project.txt", "workload": W},
             "decode_tok_s": {"kind": "measured", "value": 19.9, "job": "25618705", "log": f"{F1SIM}/project.txt",
                              "workload": W},
             "a100_prefill_tok_s": {"kind": "measured", "value": 5430, "job": "25615568", "log": f"{F1SIM}/project.txt",
                                    "workload": "S1 pilot", "carries_over": "prefill rate per token on the same model"},
             "a40_prefill_ratio": {"kind": "assumed", "low": .49, "high": 1.0, "expensive": "low", "ruling": ""},
             "trunk_reuse": {"kind": "simulated", "value": .667, "script": f"{F1SIM}/sim.py",
                             "output": f"{F1SIM}/project.txt", "workload": W},
             "parallel_decode_exp": {"kind": "assumed", "low": .8, "high": .8, "expensive": "low", "ruling": ""},
             "fork_reuse": {"kind": "assumed", "low": .80, "high": .91, "expensive": "low", "ruling": ""},
             "concurrent_trunks": {"kind": "simulated", "value": 3, "script": f"{F1SIM}/sim.py",
                                   "output": f"{F1SIM}/project.txt", "workload": W}},
         "projection": {"script": f"{F1SIM}/project.py", "output": f"{F1SIM}/project.txt", "high_gpu_h": 61,
                        "evaluated_at": {"a40_prefill_ratio": .49, "parallel_decode_exp": .8, "fork_reuse": .80,
                                        "billing_rate": 2, "chunk_hours": 1}}}
    s["projection"]["inputs_stamp"] = L.stamp(s)
    return s


@pytest.mark.skipif(not os.path.isfile(os.path.join(REPO, F1SIM, "project.txt")), reason="F1 cache simulation not on disk")
def test_f1_today_fails_on_cap_and_rulings():
    f = L.check(_f1_today(), REPO)
    assert any("61 GPU-h is over the cap of 46" in x for x in f)
    for n in ("a40_prefill_ratio", "parallel_decode_exp", "fork_reuse"):
        assert any(f"input {n}: assumed with no ruling" in x for x in f)


@pytest.mark.skipif(not os.path.isfile(os.path.join(REPO, F1SIM, "project.txt")), reason="F1 cache simulation not on disk")
def test_f1_old_plan_fails():
    s = copy.deepcopy(_f1_today())
    s["inputs"]["context_limit"] = {"kind": "measured", "value": 131072, "job": "released-runs",
                                    "log": f"{F1SIM}/project.txt", "workload": "released runs, three task types"}
    s["inputs"]["trunk_reuse"] = {"kind": "assumed", "low": .80, "high": .95, "expensive": "low", "ruling": ""}
    s["inputs"]["concurrent_trunks"] = {"kind": "assumed", "low": 20, "high": 20, "expensive": "high", "ruling": ""}
    s["projection"]["high_gpu_h"] = 35
    f = L.check(s, REPO)
    assert any("context_limit: measured on workload" in x for x in f)
    assert any("trunk_reuse: assumed with no ruling" in x for x in f)
    assert any("concurrent_trunks: assumed with no ruling" in x for x in f)
    assert any("stale" in x for x in f)                       # inputs changed, the old projection was never rerun


def test_half_a_range_is_not_a_value(root):
    s = good(); del s["inputs"]["a40_prefill_ratio"]["high"]
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("needs a finite value or a finite low/high range" in f for f in fails(s, root))


def test_stamp_ignores_key_order_only():
    a = good(); b = good()
    b["inputs"] = {k: dict(reversed(list(v.items()))) for k, v in reversed(list(a["inputs"].items()))}
    assert L.stamp(a) == L.stamp(b)
    b["inputs"]["decode_tok_s"]["value"] = 20.0
    assert L.stamp(a) != L.stamp(b)


@pytest.mark.parametrize("name", ["billing_rate", "chunk_hours"])
def test_billing_inputs_always_required(root, name):
    s = good(); del s["inputs"][name]; s["projection"]["evaluated_at"].pop(name)
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any(f"input {name}: required but missing (needed by every" in f for f in fails(s, root))


def test_billing_for_another_partition_fails(root):
    s = good(); s["inputs"]["billing_rate"]["partition"] = "gpuA40x4"           # batch rate quoted for an interactive run
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("billing_rate: given for partition" in f for f in fails(s, root))
    s = good(); del s["partition"]
    assert any("missing partition" in f for f in fails(s, root))


def test_published_billing_weight(root):
    (root / "logs/partition.txt").write_text("TRESBillingWeights=gres/gpu=1.0\n")
    s = good()
    s["inputs"]["billing_rate"] = {"kind": "published", "value": 1.0, "partition": "gpuA40x4-interactive",
                                   "source": "scontrol show partition", "retrieved": "2026-12-24", "copy": "logs/partition.txt"}
    s["projection"]["evaluated_at"].pop("billing_rate"); s["projection"]["inputs_stamp"] = L.stamp(s)
    assert fails(s, root) == []
    for edit, needle in (({"source": ""}, "no source"), ({"retrieved": "today"}, "retrieval date"),
                         ({"copy": "logs/none.txt"}, "saved copy")):
        b = copy.deepcopy(s); b["inputs"]["billing_rate"].update(edit); b["projection"]["inputs_stamp"] = L.stamp(b)
        assert any(needle in f for f in fails(b, root))


def _lim(root, unit, cap_n, cap_s, used_n, used_s, share, hi, billing=2.0, chunk=1.0):
    (root / "q/x.queue").write_text(f"{unit}\tj\t-\t{cap_n}\t{cap_s}\tfile:x\t^S\n")
    s = good(); s["inputs"]["billing_rate"].update(low=billing, high=billing)
    s["inputs"]["chunk_hours"].update(low=chunk, high=chunk)
    s["limits"] = {"queue": "q/x.queue", "unit": unit, "gpu_h_share": share,
                   "used": {"chunks": used_n, "seconds": used_s, "source": "state"}}
    (root / "proj/project.txt").write_text(f"high {hi:g}\n")
    s["projection"].update(high_gpu_h=hi, evaluated_at={"a40_prefill_ratio": .49, "cache_reuse": .506, "billing_rate": billing, "chunk_hours": chunk})
    s["projection"]["inputs_stamp"] = L.stamp(s)
    return [f for f in fails(s, root) if "cap" in f or "share" in f or "limits" in f]


def test_f1_record_fits_chunk_cap(root):          # 6 chunks x 1 h x 2.0 = 12 against 11.9
    assert _lim(root, "record", 7, 99999, 1, 3600, 46, 11.9) == []
    assert any("over the chunk cap for unit record (12 GPU-h left)" in f for f in _lim(root, "record", 7, 99999, 1, 3600, 46, 12.1))


def test_f1_long_fits_seconds_cap(root):          # 32 h x 1.0 = 32 against 26
    assert _lim(root, "long", 2, 115200, 0, 0, 46, 26, billing=1.0, chunk=32) == []
    assert any("over the seconds cap" in f for f in _lim(root, "long", 2, 115200, 0, 0, 46, 33, billing=1.0, chunk=32))


def test_smallest_limit_is_the_share(root):
    assert any("over the GPU-h share" in f for f in _lim(root, "record", 30, 108000, 0, 0, 10, 11))


def test_used_counts_reduce_room(root):
    assert _lim(root, "record", 7, 99999, 0, 0, 46, 13) == []
    assert any("chunk cap" in f for f in _lim(root, "record", 7, 99999, 1, 0, 46, 13))
    assert any("seconds cap" in f for f in _lim(root, "record", 99, 36000, 0, 7200, 46, 17))


@pytest.mark.parametrize("edit,needle", [
    ({"queue": "q/none.queue"}, "queue file missing"), ({"unit": "trunks"}, "not in"),
    ({"used": {"chunks": 1, "seconds": 0}}, "cite no source"), ({"used": {"chunks": -1, "seconds": 0, "source": "s"}}, "whole numbers"),
    ({"gpu_h_share": 0}, "gpu_h_share"),
])
def test_limit_inputs_checked(root, edit, needle):
    s = good(); s["limits"].update(edit)
    assert any(needle in f for f in fails(s, root))


def test_no_limits_fails(root):
    s = good(); del s["limits"]
    assert any("no job limits on file" in f for f in fails(s, root))


def test_malformed_queue_line(root):
    (root / "q/f1.queue").write_text("record\tj\t-\tseven\t100\tfile:x\t^S\n")
    assert any("7 TAB fields" in f for f in fails(good(), root))


def test_exactly_at_the_limit_fits(root):
    assert _lim(root, "record", 7, 99999, 1, 3600, 46, 12) == []


def test_measured_or_simulated_range_must_name_expensive_end(root):
    s = good(); del s["inputs"]["cache_reuse"]["expensive"]; s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("a simulated range must say which end is expensive" in f for f in fails(s, root))


def test_projection_must_use_expensive_end_of_any_range(root):
    s = good(); s["projection"]["evaluated_at"]["cache_reuse"] = .782           # the cheap end: the F1 error
    assert any("used 0.782 for simulated range cache_reuse; its expensive end is 0.506" in f for f in fails(s, root))
    del s["projection"]["evaluated_at"]["cache_reuse"]
    assert any("does not say what value it used for simulated range cache_reuse" in f for f in fails(s, root))


def test_billing_range_held_to_expensive_end(root):
    s = good(); s["inputs"]["billing_rate"].update(kind="measured", low=1.0, high=2.0, job="1", log="logs/s1.log",
                                                   workload=W, ruling=None)
    s["inputs"]["billing_rate"].pop("expensive"); s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("billing_rate: a measured range must say which end is expensive" in f for f in fails(s, root))
    s["inputs"]["billing_rate"]["expensive"] = "high"; s["projection"]["evaluated_at"]["billing_rate"] = 1.0
    s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("used 1.0 for measured range billing_rate" in f for f in fails(s, root))


@pytest.mark.parametrize("hi", [float("nan"), float("inf"), -5, 0])
def test_projection_high_must_be_finite_and_positive(root, hi):
    s = good(); s["projection"]["high_gpu_h"] = hi
    assert any("finite number above 0" in f for f in fails(s, root))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_input_values_must_be_finite(root, bad):
    s = good(); s["inputs"]["decode_tok_s"]["value"] = bad; s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("decode_tok_s: needs a finite value" in f for f in fails(s, root))


def test_non_object_input_is_a_fail_line(root, tmp_path, capsys):
    s = good(); s["inputs"]["decode_tok_s"] = "19.9"; s["projection"]["inputs_stamp"] = L.stamp(s)
    assert any("decode_tok_s: must be an object" in f for f in fails(s, root))
    p = tmp_path / "x.json"; p.write_text(json.dumps(s))
    assert L.main([str(p), "--root", str(root)]) == 1 and "FAIL input decode_tok_s" in capsys.readouterr().out
    s["inputs"] = ["not", "an", "object"]
    assert "inputs must be an object of name -> entry" in fails(s, root)


def test_assumed_point_value_still_needs_evaluated_at(root):
    s = good(); s["projection"]["evaluated_at"].pop("billing_rate")          # assumed 2-2: no range, still checked
    assert any("does not say what value it used for assumed input billing_rate" in f for f in fails(s, root))


def _draw_root(tmp_path):
    import gzip
    (tmp_path / "data" / "bank_v5").mkdir(parents=True)
    with gzip.open(tmp_path / "data" / "bank_v5" / "used_pool_v2.json.gz", "wt") as f:
        json.dump({"tasks": [{"task_id": 1, "paper_c_role": "sealed_confirm"}, {"task_id": 3, "paper_c_role": None}]}, f)
    json.dump({"classes": {"PAPER_C_confirm": [1], "PAPER_C_design": []}}, open(tmp_path / "data" / "task_allocation.json", "w"))
    return tmp_path


@pytest.mark.parametrize("name,body,bad", [
    ("items.jsonl", '{"task_id": 3}\n{"task_id": 1}\n', True),
    ("items.jsonl", '{"task_id": 3}\n', False),
    ("items.csv", "task_id,x\n3,a\n1,b\n", True),
    ("items.json", '{"items": [{"task_id": 1}]}', True),
    ("items.json", "[3]", False),
])
def test_draws_run_sealed_check(tmp_path, name, body, bad):
    root = _draw_root(tmp_path); (root / name).write_text(body)
    fails = L._draws({"draws": [{"file": name, "id_field": "task_id"}]}, str(root))
    assert bool(fails) == bad and all("sealed" in f for f in fails)


def test_draws_required_and_validated(tmp_path):
    root = _draw_root(tmp_path)
    assert "missing draws" in L._draws({}, str(root))[0]
    assert L._draws({"draws": []}, str(root)) == []
    assert "needs file and id_field" in L._draws({"draws": [{"file": "x"}]}, str(root))[0]
    assert "cannot read ids" in L._draws({"draws": [{"file": "nope.jsonl", "id_field": "task_id"}]}, str(root))[0]
    (root / "u.jsonl").write_text('{"task_id": 99}\n')
    assert "not in the pool" in L._draws({"draws": [{"file": "u.jsonl", "id_field": "task_id"}]}, str(root))[0]
    assert L._draws({"draws": [{"file": "u.jsonl", "id_field": "task_id", "other_source": "ds"}]}, str(root)) == []


def _code_root(tmp_path):
    import code_match as CM
    root = _draw_root(tmp_path)
    (root / "data" / "paper_c" / "private").mkdir(parents=True)
    json.dump(CM.build(["def f(a):\n    return a + 1\n"]),
              open(root / "data" / "paper_c" / "private" / "sealed_code_hashes.json", "w"))
    return root


@pytest.mark.parametrize("code,ruling,bad", [
    ("def f(a):\n    return a + 1  # same\n", None, True),
    ("def g(x):\n    return x + 1\n", None, False),          # renamed only: reported, not failed
    ("def f(a):  \n    return a+1\n", "advisor@74 item3", False),
    ("def f(a):\n    return a+1\n", "because", True),
    ("def g(x):\n    return x * 2\n", None, False),
])
def test_draws_code_field(tmp_path, code, ruling, bad):
    root = _code_root(tmp_path)
    (root / "items.jsonl").write_text(json.dumps({"task_id": 3, "gen": code}) + "\n")
    d = {"file": "items.jsonl", "id_field": "task_id", "code_field": "gen"}
    if ruling:
        d["code_ruling"] = ruling
    fails = L._draws({"draws": [d]}, str(root))
    assert bool(fails) == bad, fails
    assert all("return" not in f for f in fails)


def test_draws_code_without_hash_file_fails(tmp_path):
    root = _draw_root(tmp_path)
    (root / "items.jsonl").write_text(json.dumps({"task_id": 3, "gen": "x = 1"}) + "\n")
    d = {"file": "items.jsonl", "id_field": "task_id", "code_field": "gen", "code_ruling": "advisor@74 item3"}
    fails = L._draws({"draws": [d]}, str(root))
    assert fails and "cannot use hash file" in fails[0]      # a ruling covers matches, never a missing hash file
    d["code_field"] = "nofield"
    assert "cannot read code" in L._draws({"draws": [d]}, str(root))[0]


@pytest.mark.parametrize("tid", ["MBPP/1", "Mbpp/1", "mbpp/x"])
def test_draws_prefixed_ids_refused_with_other_source(tmp_path, tid):
    root = _draw_root(tmp_path)
    (root / "items.jsonl").write_text(json.dumps({"task_id": tid}) + "\n")
    fails = L._draws({"draws": [{"file": "items.jsonl", "id_field": "task_id", "other_source": "effect map"}]}, str(root))
    assert fails
