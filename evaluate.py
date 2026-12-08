"""Offline evaluation of rectified articles.

Metrics (see README "Evaluation"):
  A. Reference set (reference_articles/, 10 human-edited articles): edit recall / precision,
     fix accuracy, and similarity to the human version vs. the do-nothing baseline.
  B. Annotation proxy (the 101 AI files' "Error Annotations" blocks, used here only, never by the
     pipeline): annotated-error recall, fix correctness, and edits that touch no annotated span.
  B2. Optional LLM judge (--judge) for those unannotated edits, plus a hand-review sample.
  C. Preservation: % of words changed per article.
  D. Hard output checks: file present, non-empty, no fences / annotation / JSON leftovers, structure kept.
  E. Cost: tokens per article from logs/.

Examples:
  python evaluate.py                         # evaluate rectified_articles/ on all ids
  python evaluate.py --ids 1-40              # dev split
  python evaluate.py --baseline strip        # do-nothing baseline (annotations stripped)
  python evaluate.py --ids 1-10 --diffs      # also print our word diffs
  python evaluate.py --judge                 # + LLM judge of unannotated edits (costs tokens)
  python evaluate.py --calibrate eval_reports/judge_sample_X.md   # judge vs. hand labels
"""

import argparse
import difflib
import json
import random
import re
import statistics
import time
from pathlib import Path

from editor.apply_edits import locate, tokens as norm_tokens
from editor.preprocess import parse_annotations, strip_annotations

MAPPING = json.loads(Path("article_mapping.json").read_text())
REF_DIR = Path("reference_articles")
REPORT_DIR = Path("eval_reports")
NOISY_REFS = {"article_001", "article_004", "article_009"}


# ---------------------------------------------------------------------------
# Word-level diff helpers
# ---------------------------------------------------------------------------

def word_spans(text):
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def diff_edits(a_words, b_words):
    sm = difflib.SequenceMatcher(None, a_words, b_words, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            out.append({"i1": i1, "i2": i2, "old": " ".join(a_words[i1:i2]),
                        "new": " ".join(b_words[j1:j2])})
    return out


def overlaps(e, s1, s2):
    if e["i1"] == e["i2"]:  # pure insertion: touches the span if inserted inside/at its edges
        return s1 <= e["i1"] <= s2
    return e["i1"] < s2 and s1 < e["i2"]


def edit_overlaps(e, f):
    lo, hi = (f["i1"], f["i2"]) if f["i1"] != f["i2"] else (f["i1"], f["i1"] + 0)
    if e["i1"] == e["i2"] and f["i1"] == f["i2"]:
        return abs(e["i1"] - f["i1"]) <= 1
    if f["i1"] == f["i2"]:
        return e["i1"] <= f["i1"] <= e["i2"]
    return overlaps(e, lo, hi)


def changed_words(edits):
    return sum(max(e["i2"] - e["i1"], len(e["new"].split())) for e in edits)


def ratio(a_words, b_words):
    return difflib.SequenceMatcher(None, a_words, b_words, autojunk=False).ratio()


def clean_tok(s):
    return " ".join(norm_tokens(s))


# ---------------------------------------------------------------------------
# Annotation spans
# ---------------------------------------------------------------------------

def annotation_spans(raw_ai, body):
    """Map each annotation's `error` text to a word-index span in the body."""
    anns = parse_annotations(raw_ai) or []
    body_word_spans = word_spans(body)
    located, unlocated = [], []
    for a in anns:
        err = str(a.get("error", "")).strip()
        err = err.strip("\"'“” ").strip()
        if not err:
            continue
        hits = locate(body, err) if "..." not in err else []
        if not hits:
            unlocated.append(a)
            continue
        c1, c2 = hits[0]
        idx = [k for k, (_, s, t) in enumerate(body_word_spans) if s < c2 and c1 < t]
        if idx:
            located.append({**a, "w1": idx[0], "w2": idx[-1] + 1})
    return located, unlocated, len(anns)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def parse_ids(spec):
    ids = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids.update(range(int(a), int(b) + 1))
        elif part:
            ids.add(int(part))
    return ids


def load_output(m, args, body):
    if args.baseline == "strip":
        return body
    p = Path(args.outputs) / Path(m["rectified_file"]).name
    return p.read_text(encoding="utf-8") if p.exists() else None


def evaluate(args):
    ids = parse_ids(args.ids) if args.ids else None
    rows = [m for m in MAPPING if ids is None or int(m["article_id"].split("_")[1]) in ids]
    ref_rows, ann_rows, pres, hard_fail, costs = [], [], [], [], []
    unannotated = []  # (article_id, edit, ai_words, out_words)

    for m in rows:
        aid = m["article_id"]
        raw_ai = Path(m["ai_generated_file"]).read_text(encoding="utf-8")
        body = strip_annotations(raw_ai)
        out = load_output(m, args, body)

        # D. hard checks
        problems = []
        if out is None:
            problems.append("missing")
        else:
            if not out.strip():
                problems.append("empty")
            if "```" in out:
                problems.append("code fence")
            if "Error Annotations" in out or '"error":' in out or '"correction":' in out:
                problems.append("annotation/JSON leftovers")
            in_lines = [l for l in body.splitlines() if l.strip()]
            out_lines = [l for l in out.splitlines() if l.strip()]
            if not (len(in_lines) - 2 <= len(out_lines) <= len(in_lines)):
                problems.append(f"line count {len(in_lines)}->{len(out_lines)}")
            if sum(l.startswith("#") for l in in_lines) != sum(l.startswith("#") for l in out_lines):
                problems.append("heading count changed")
        if problems:
            hard_fail.append((aid, problems))
        if out is None:
            continue

        a_words = body.split()
        o_words = out.split()
        ours = diff_edits(a_words, o_words)

        # C. preservation
        pres.append((aid, 100 * changed_words(ours) / max(1, len(a_words)), len(ours)))

        # A. reference set
        ref_path = REF_DIR / f"{aid}.txt"
        if ref_path.exists():
            r_words = ref_path.read_text(encoding="utf-8").split()
            gold = diff_edits(a_words, r_words)
            hit = [g for g in gold if any(edit_overlaps(o, g) for o in ours)]
            prec = [o for o in ours if any(edit_overlaps(o, g) for g in gold)]
            exact = 0
            for g in hit:
                ov = [o for o in ours if edit_overlaps(o, g)]
                if any(clean_tok(o["new"]) == clean_tok(g["new"]) for o in ov) or \
                   clean_tok(g["new"]) in clean_tok(" ".join(o["new"] for o in ov)) and g["new"]:
                    exact += 1
            ref_rows.append({
                "id": aid, "gold": len(gold), "ours": len(ours), "recall_hits": len(hit),
                "precision_hits": len(prec), "fix_exact": exact,
                "sim": ratio(o_words, r_words), "sim_baseline": ratio(a_words, r_words),
            })

        # B. annotation proxy
        located, unlocated, n_ann = annotation_spans(raw_ai, body)
        if n_ann:
            touched = 0
            eligible = correct = 0
            for a in located:
                ov = [o for o in ours if overlaps(o, a["w1"], a["w2"])]
                if ov:
                    touched += 1
                corr = str(a.get("correction", ""))
                err = str(a.get("error", ""))
                remaining = norm_tokens(err)
                added = []
                for t in norm_tokens(corr):
                    if t in remaining:
                        remaining.remove(t)
                    else:
                        added.append(t)
                if added and len(corr.split()) <= len(err.split()) + 5:
                    eligible += 1
                    new_toks = set(norm_tokens(" ".join(o["new"] for o in ov)))
                    if ov and all(t in new_toks for t in added):
                        correct += 1
            spans = [(a["w1"], a["w2"]) for a in located]
            un = [o for o in ours if not any(overlaps(o, s1, s2) for s1, s2 in spans)]
            for o in un:
                unannotated.append((aid, o, a_words, o_words))
            ann_rows.append({"id": aid, "annotated": n_ann, "located": len(located),
                             "touched": touched, "fix_eligible": eligible, "fix_correct": correct,
                             "unannotated_edits": len(un), "our_edits": len(ours)})

        # E. cost
        logp = Path("logs") / f"{aid}.json"
        if logp.exists() and args.baseline is None:
            lg = json.loads(logp.read_text())
            pt = sum(p.get("usage", {}).get("prompt_tokens", 0) or 0 for p in lg.get("passes", []))
            ct = sum(p.get("usage", {}).get("completion_tokens", 0) or 0 for p in lg.get("passes", []))
            costs.append((aid, pt, ct, len(lg.get("passes", [])), lg.get("error")))

        if args.diffs:
            print(f"\n--- {aid}")
            for o in ours:
                print(f"   [-{o['old']}-] {{+{o['new']}+}}")

    report = summarize(ref_rows, ann_rows, pres, hard_fail, costs, len(rows))
    if args.judge and unannotated:
        report["judge"] = run_judge(unannotated)
    REPORT_DIR.mkdir(exist_ok=True)
    label = args.label or ("baseline-" + args.baseline if args.baseline else "run")
    path = REPORT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.json"
    path.write_text(json.dumps({"summary": report, "ref_rows": ref_rows, "ann_rows": ann_rows,
                                "preservation": pres, "hard_fail": hard_fail, "costs": costs},
                               indent=2, ensure_ascii=False))
    print(f"\nReport saved to {path}")


def summarize(ref_rows, ann_rows, pres, hard_fail, costs, n):
    S = {}
    print(f"\n=== Evaluated {n} articles ===")
    if ref_rows:
        def agg(rows):
            g = sum(r["gold"] for r in rows) or 1
            o = sum(r["ours"] for r in rows) or 1
            h = sum(r["recall_hits"] for r in rows) or 1
            return {"n": len(rows),
                    "edit_recall": sum(r["recall_hits"] for r in rows) / g,
                    "edit_precision": sum(r["precision_hits"] for r in rows) / o,
                    "fix_exact": sum(r["fix_exact"] for r in rows) / h,
                    "sim": statistics.mean(r["sim"] for r in rows),
                    "sim_baseline": statistics.mean(r["sim_baseline"] for r in rows)}
        S["A_all"] = agg(ref_rows)
        clean = [r for r in ref_rows if r["id"] not in NOISY_REFS]
        if clean:
            S["A_clean"] = agg(clean)
        print("\nA. Reference set (human edits)")
        for k in ("A_all", "A_clean"):
            if k in S:
                v = S[k]
                print(f"  {k:8s} n={v['n']:2d}  edit recall {v['edit_recall']:.2f}  precision "
                      f"{v['edit_precision']:.2f}  fix-exact {v['fix_exact']:.2f}  "
                      f"sim {v['sim']:.4f} (baseline {v['sim_baseline']:.4f}, "
                      f"gain {v['sim'] - v['sim_baseline']:+.4f})")
        for r in ref_rows:
            print(f"    {r['id']}: gold {r['gold']:2d} ours {r['ours']:2d} hit {r['recall_hits']:2d} "
                  f"prec {r['precision_hits']:2d} exact {r['fix_exact']:2d} sim {r['sim']:.3f} "
                  f"(base {r['sim_baseline']:.3f})")
    if ann_rows:
        loc = sum(r["located"] for r in ann_rows)
        S["B"] = {
            "articles": len(ann_rows),
            "annotated": sum(r["annotated"] for r in ann_rows),
            "located": loc,
            "recall": sum(r["touched"] for r in ann_rows) / max(1, loc),
            "fix_correct": sum(r["fix_correct"] for r in ann_rows) / max(1, sum(r["fix_eligible"] for r in ann_rows)),
            "fix_eligible": sum(r["fix_eligible"] for r in ann_rows),
            "our_edits": sum(r["our_edits"] for r in ann_rows),
            "unannotated_edits": sum(r["unannotated_edits"] for r in ann_rows),
        }
        b = S["B"]
        print(f"\nB. Annotation proxy ({b['articles']} articles, {b['located']}/{b['annotated']} annotations located)")
        print(f"  error recall {b['recall']:.3f}   fix correctness {b['fix_correct']:.3f} "
              f"(of {b['fix_eligible']} short corrections)   our edits {b['our_edits']}   "
              f"unannotated edits {b['unannotated_edits']}")
        worst = sorted(ann_rows, key=lambda r: r["touched"] / max(1, r["located"]))[:5]
        print("  lowest recall: " + ", ".join(f"{r['id']} {r['touched']}/{r['located']}" for r in worst))
    if pres:
        vals = sorted(p[1] for p in pres)
        p90 = vals[min(len(vals) - 1, int(0.9 * len(vals)))]
        S["C"] = {"median_pct_changed": statistics.median(vals), "p90_pct_changed": p90,
                  "over_15pct": [p[0] for p in pres if p[1] > 15]}
        print(f"\nC. Preservation: median {S['C']['median_pct_changed']:.1f}% words changed, "
              f"p90 {p90:.1f}%, >15%: {S['C']['over_15pct']}")
    S["D"] = hard_fail
    print(f"\nD. Hard checks: {'all pass' if not hard_fail else hard_fail}")
    if costs:
        pt, ct = sum(c[1] for c in costs), sum(c[2] for c in costs)
        S["E"] = {"articles": len(costs), "prompt_tokens": pt, "completion_tokens": ct,
                  "tokens_per_article": (pt + ct) / len(costs),
                  "two_pass": sum(c[3] > 1 for c in costs),
                  "errors": [(c[0], c[4]) for c in costs if c[4]]}
        print(f"\nE. Cost: {pt:,} prompt + {ct:,} completion tokens over {len(costs)} articles "
              f"({(pt + ct) / len(costs):,.0f}/article, projected 104 = {(pt + ct) / len(costs) * 104:,.0f}); "
              f"second pass on {S['E']['two_pass']}; errors: {S['E']['errors']}")
    return S


# ---------------------------------------------------------------------------
# B2. LLM judge + hand calibration
# ---------------------------------------------------------------------------

def _context(words, i1, i2, k=12):
    return " ".join(words[max(0, i1 - k):i1]), " ".join(words[i2:i2 + k])


def run_judge(unannotated):
    from editor import llm
    from editor.prompts import JUDGE_SYSTEM, JUDGE_USER

    by_article = {}
    for aid, o, a_words, _ in unannotated:
        by_article.setdefault(aid, []).append((o, a_words))
    results = []
    for aid, items in by_article.items():
        src = Path(next(m for m in MAPPING if m["article_id"] == aid)["source_file"]).read_text()
        lines = []
        for k, (o, a_words) in enumerate(items):
            pre, post = _context(a_words, o["i1"], o["i2"])
            lines.append(f"[{k}] ...{pre} <<{o['old']}>> {post}...\n    -> <<{o['new']}>>")
        try:
            resp = llm.chat([{"role": "system", "content": JUDGE_SYSTEM},
                             {"role": "user", "content": JUDGE_USER.format(source=src, edits="\n".join(lines))}],
                            reasoning_effort="low", tag=f"judge:{aid}")
            verdicts = {v.get("id"): v for v in llm.parse_json(resp["content"]).get("verdicts", [])}
        except Exception as e:
            print(f"  judge failed on {aid}: {e}")
            verdicts = {}
        for k, (o, a_words) in enumerate(items):
            v = verdicts.get(k, {})
            pre, post = _context(a_words, o["i1"], o["i2"])
            results.append({"id": aid, "k": k, "old": o["old"], "new": o["new"], "pre": pre, "post": post,
                            "verdict": v.get("verdict", "unknown"), "why": v.get("why", "")})
    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(f"\nB2. Judge on {len(results)} unannotated edits: {counts}   (LLM usage {llm.USAGE})")
    # Hand-review sample
    random.seed(0)
    sample = random.sample(results, min(20, len(results)))
    REPORT_DIR.mkdir(exist_ok=True)
    p = REPORT_DIR / f"judge_sample_{time.strftime('%Y%m%d-%H%M%S')}.md"
    with p.open("w", encoding="utf-8") as f:
        f.write("# Judge calibration sample\n\nFill each `HUMAN:` line with supported / unsupported / "
                "style_only, then run `python evaluate.py --calibrate <this file>`.\n\n")
        for r in sample:
            f.write(f"## {r['id']}#{r['k']}\n...{r['pre']} [-{r['old']}-] {{+{r['new']}+}} {r['post']}...\n\n"
                    f"JUDGE: {r['verdict']} ({r['why']})\nHUMAN: \n\n")
    print(f"  hand-review sample written to {p}")
    jp = p.with_suffix(".json")
    jp.write_text(json.dumps({"items": sample, "all_results": results}, indent=2, ensure_ascii=False),
                  encoding="utf-8")
    print(f"  review it interactively: python review_judge.py {jp}")
    return {"counts": counts, "results": results}


def calibrate(path):
    if str(path).endswith(".json"):
        items = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
        labelled = [(it["verdict"], it["human"]) for it in items if it.get("human")]
        if not labelled:
            print("No human labels yet (use review_judge.py).")
            return
        agree = sum(j == h for j, h in labelled)
        print(f"Judge/hand agreement: {agree}/{len(labelled)} = {agree / len(labelled):.2f}")
        conf = {}
        for j, h in labelled:
            conf[(h, j)] = conf.get((h, j), 0) + 1
        print("human -> judge counts:", {f"{h}->{j}": n for (h, j), n in sorted(conf.items())})
        return
    text = Path(path).read_text(encoding="utf-8")
    pairs = re.findall(r"JUDGE: (\w+).*?\nHUMAN: *(\w*)", text)
    labelled = [(j, h) for j, h in pairs if h]
    if not labelled:
        print("No HUMAN labels filled in yet.")
        return
    agree = sum(j == h for j, h in labelled)
    print(f"Judge/hand agreement: {agree}/{len(labelled)} = {agree / len(labelled):.2f}")
    human = {}
    for _, h in labelled:
        human[h] = human.get(h, 0) + 1
    print(f"Hand labels: {human}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="rectified_articles")
    ap.add_argument("--ids", help="e.g. 1-40 or 1,5,9")
    ap.add_argument("--baseline", choices=["strip"], help="evaluate the do-nothing baseline instead")
    ap.add_argument("--diffs", action="store_true", help="print our word-level edits per article")
    ap.add_argument("--judge", action="store_true", help="LLM-judge unannotated edits (costs tokens)")
    ap.add_argument("--calibrate", help="compare a filled judge sample file with the judge verdicts")
    ap.add_argument("--label", help="label for the saved report")
    a = ap.parse_args()
    if a.calibrate:
        calibrate(a.calibrate)
    else:
        evaluate(a)
