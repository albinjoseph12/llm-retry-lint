"""Unit tests and 300-repo empirical evaluation for llm-retry-lint."""
import collections, json, os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_retry_lint as L


class TestLinter(unittest.TestCase):
    def test_detects_all_five_rules(self):
        code = """
from openai import OpenAI
client = OpenAI(api_key="k")
def ask(prompt):
    for i in range(3):
        try:
            return client.chat.completions.create(model="gpt-4o", messages=[])
        except Exception:
            return ""
"""
        rules = {f.rule for f in L.lint_source(code)}
        self.assertEqual(rules, {"LLM001", "LLM002", "LLM003", "LLM004", "LLM005"})

    def test_clean_minimal_policy_passes(self):
        code = """
import time, openai
from openai import OpenAI
client = OpenAI(api_key="k", timeout=30.0, max_retries=0)
def ask(prompt):
    for i in range(3):
        try:
            return client.chat.completions.create(model="gpt-4o", messages=[])
        except openai.RateLimitError:
            if i == 2:
                raise
            time.sleep(1.0)
"""
        findings = L.lint_source(code)
        self.assertEqual(findings, [])


def evaluate_on_300_repos():
    root = os.path.dirname(HERE)
    data_dir = os.path.join(root, "data")
    repos_dir = os.path.expanduser("~/research-data/paperB_repos")
    codes = [json.loads(l) for l in open(os.path.join(data_dir, "codes_300_final.jsonl"))]
    rule_apps = collections.Counter()
    total_findings = collections.Counter()
    scanned = 0
    per_app = {}
    for c in codes:
        slug = c["repo"].replace("/", "__")
        rpath = os.path.join(repos_dir, slug)
        if not os.path.isdir(rpath):
            continue
        scanned += 1
        fs = L.lint_path(rpath)
        app_rules = {f.rule for f in fs}
        for f in fs:
            total_findings[f.rule] += 1
        for r in app_rules:
            rule_apps[r] += 1
        per_app[c["repo"]] = sorted(app_rules)

    # Compare AST linter flags vs adjudicated codes on matching constructs
    def overlap(rule, pred_fn):
        tp = fp = fn = tn = 0
        for c in codes:
            if c["repo"] not in per_app:
                continue
            flagged = rule in per_app[c["repo"]]
            truth = pred_fn(c)
            if flagged and truth: tp += 1
            elif flagged and not truth: fp += 1
            elif not flagged and truth: fn += 1
            else: tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 3), "recall": round(rec, 3)}

    summary = {
        "n_apps_scanned": scanned,
        "apps_with_any_finding": sum(bool(v) for v in per_app.values()),
        "rule_apps": dict(sorted(rule_apps.items())),
        "total_findings": dict(sorted(total_findings.items())),
        "vs_adjudicated": {
            "LLM001_vs_no_or_partial_timeout": overlap("LLM001", lambda c: c["timeout"] != "explicit_all"),
            "LLM002_vs_retry_all": overlap("LLM002", lambda c: c["retried_errors"] == "all"),
            "LLM003_vs_nested_retries": overlap("LLM003", lambda c: c["nested_retries"] == "yes"),
            "LLM004_vs_silent_failure": overlap("LLM004", lambda c: c["silent_failure"] == "yes"),
        },
    }
    out_path = os.path.join(HERE, "eval_300_summary.json")
    json.dump(summary, open(out_path, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--eval" in sys.argv:
        evaluate_on_300_repos()
    else:
        unittest.main()
