import json

import pytest
from conftest import REQ

from forgeai import mock_llm
from forgeai.docs import BM25Index, chunk_documents, fact_in_text, jaccard, load_documents, numbers_in
from forgeai.evalgen import (EvalGenerator, TARGET, csv_cases, fact_overlap, generate_evalset, stratified_split)
from forgeai.llm import LLM

GAPS = ["payroll tax"]


def run(big_corpus, gaps=GAPS, **kw):
    docs, chunks = big_corpus
    return generate_evalset(LLM("mock"), REQ, gaps, docs, chunks, **kw)


def test_enough_cases_and_full_coverage(big_corpus):
    ev = run(big_corpus)
    cases, c = ev["cases"], ev["counts_by_type"]
    assert ev["total"] == len(cases) >= 20 and ev["audit"]["shortfall"] == 0
    assert c["multi_doc"] >= 2 and c["ambiguous"] >= 2 and c["out_of_scope"] >= 4 and c["gap"] == 1 and c["csv_row"] >= 1
    assert sum(c.values()) == ev["total"]                                   # counts per type are saved and consistent
    assert ev["coverage"]["docs_without_answerable_case"] == [] and ev["coverage"]["gaps_without_case"] == []
    ids = [x["id"] for x in cases]
    assert len(ids) == len(set(ids))
    for x in cases:
        assert x["generated_by"] and "split" in x
        if not x["must_refuse"]:
            assert x["source_chunk_ids"] and x["source_passages"] and x["expected_sources"] and x["key_facts"]
            assert 1 <= len(x["key_facts"]) <= 3
    assert next(x for x in cases if x["type"] == "gap")["gap_topic"] == "payroll tax"
    json.dumps(ev)                                                          # serialisable


def test_every_kept_fact_is_verified_and_every_drop_has_a_reason(big_corpus):
    ev = run(big_corpus)
    for x in ev["cases"]:
        if not x["must_refuse"]:
            assert all(fact_in_text(f, " ".join(x["source_passages"])) for f in x["key_facts"])
    assert all(d["reason"] for d in ev["audit"]["dropped"])
    assert ev["audit"]["generated"] == ev["audit"]["kept"] + sum(1 for d in ev["audit"]["dropped"] if d["question"])


def test_kept_cases_have_no_near_duplicates(big_corpus):
    qs = [x["question"] for x in run(big_corpus)["cases"]]
    assert all(jaccard(a, b) <= 0.7 for i, a in enumerate(qs) for b in qs[i + 1:])


# ---- self-checks (each with a scripted bad model) ----------------------------------
def only(monkeypatch, task, fn):
    monkeypatch.setitem(mock_llm.HANDLERS, task, fn)


def test_drops_fact_not_in_passage_and_wrong_number(big_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable", lambda m: json.dumps(
        {"question": "How many working days of study leave are staff entitled to per year?", "key_facts": ["99 working days"]}))
    ev = run(big_corpus)
    reasons = [d["reason"] for d in ev["audit"]["dropped"]]
    assert any("key fact not found in source passage" in r for r in reasons)
    assert all(c["type"] != "answerable" for c in ev["cases"])             # nothing hallucinated survived


def test_drops_leaking_question_and_too_many_facts(big_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable", lambda m: json.dumps(
        {"question": "Is it true that shore staff get leave per year for study?", "key_facts": ["shore staff", "leave per year"]}))
    assert any("leaks its own answer" in d["reason"] for d in run(big_corpus)["audit"]["dropped"])
    only(monkeypatch, "evalgen.answerable", lambda m: json.dumps(
        {"question": "What are the leave rules for staff here?", "key_facts": ["a", "b", "c", "d"]}))
    assert any("4 key facts" in d["reason"] for d in run(big_corpus)["audit"]["dropped"])


def test_drops_near_duplicates(big_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable", lambda m: json.dumps(
        {"question": "How many working days of leave do shore staff receive each year?", "key_facts": ["manager approval is mandatory"]}))
    ev = run(big_corpus)
    assert sum(1 for c in ev["cases"] if c["type"] == "answerable" and not c.get("second_of")) == 1
    assert any(d["reason"].startswith("near-duplicate of ans-01") for d in ev["audit"]["dropped"])


def test_drops_refusal_questions_that_look_answerable(big_corpus, monkeypatch):
    qs = ["How many working days of annual leave are shore staff entitled to per year?",     # answerable! must be dropped
          "Can you recommend a good recipe for lasagne with fresh basil?",
          "Who won the football match between the two famous rival clubs yesterday?"]
    only(monkeypatch, "evalgen.out_of_scope", lambda m: json.dumps({"questions": qs}))
    ev = run(big_corpus)
    kept = [c["question"] for c in ev["cases"] if c["type"] == "out_of_scope"]
    assert qs[0] not in kept and qs[1] in kept
    assert any("looks answerable" in d["reason"] and d["question"] == qs[0] for d in ev["audit"]["dropped"])


def test_gap_case_falls_back_to_template_when_model_writes_answerable_question(big_corpus, monkeypatch):
    only(monkeypatch, "evalgen.gap", lambda m: json.dumps(
        {"question": "How many working days of annual leave are shore staff entitled to per year?"}))
    ev = run(big_corpus)
    gap = next(c for c in ev["cases"] if c["type"] == "gap")
    assert gap["generated_by"] == "template:gap" and "payroll tax" in gap["question"]
    assert sum("looks answerable" in d["reason"] for d in ev["audit"]["dropped"] if d["type"] == "gap") >= 2


def test_malformed_llm_output_is_audited_not_fatal(big_corpus):
    docs, chunks = big_corpus
    llm = LLM("mock", transport=lambda m, j, t, n: ("not json", 1, 1))
    ev = generate_evalset(llm, REQ, GAPS, docs, chunks)
    assert ev["audit"]["llm_failures"] and any("no valid JSON" in d["reason"] for d in ev["audit"]["dropped"])
    assert ev["counts_by_type"]["csv_row"] >= 1                           # deterministic CSV cases still produced


# ---- rounds, shortfall, never pad ---------------------------------------------------
def test_extra_rounds_recover_after_a_bad_start(big_corpus, monkeypatch):
    good = mock_llm.HANDLERS["evalgen.answerable"]
    calls = {"n": 0}

    def flaky(m):
        calls["n"] += 1
        return json.dumps({"question": "Totally bogus question number %d about nothing" % calls["n"], "key_facts": ["999 bogus units"]}) \
            if calls["n"] <= 8 else good(m)
    only(monkeypatch, "evalgen.answerable", flaky)
    ev = run(big_corpus)
    names = [r["round"] for r in ev["audit"]["rounds"]]
    assert names[0] == "initial" and "extra1" in names and len(names) <= 3
    assert ev["audit"]["rounds"][1]["kept_after"] > ev["audit"]["rounds"][1]["kept_before"]


def test_shortfall_is_recorded_and_never_padded(big_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable", lambda m: json.dumps({"question": "A bogus question about nothing at all", "key_facts": ["999 units"]}))
    only(monkeypatch, "evalgen.multi_doc", lambda m: json.dumps({"question": "bogus multi question about nothing", "key_facts": ["999"]}))
    ev = run(big_corpus)
    a = ev["audit"]
    assert [r["round"] for r in a["rounds"]] == ["initial", "extra1", "extra2"]   # capped at 2 extra rounds
    assert ev["total"] < 20 and a["shortfall"] == 20 - ev["total"] and "no weak cases were added" in a["shortfall_note"]
    assert ev["total"] == len(ev["cases"])                                    # nothing invented to reach the number


def test_tiny_corpus_reports_shortfall_honestly(kb_dir_csv):
    docs = load_documents(kb_dir_csv)
    ev = generate_evalset(LLM("mock"), REQ, GAPS, docs, chunk_documents(docs, 60, 8))
    assert ev["audit"]["shortfall"] > 0 and "unused prose chunks" in ev["audit"]["shortfall_note"]


# ---- deterministic parts ----------------------------------------------------------------
def test_csv_cases_are_template_built_with_exact_values(big_corpus):
    import random
    docs, chunks = big_corpus
    csv = next(d for d in docs if d.kind == "csv")
    cases = csv_cases(csv, chunks, 5, random.Random(1), set())
    assert len(cases) == 5 and all(c["generated_by"] == "template:csv_row" and c["expected_sources"] == ["catalog.csv"] for c in cases)
    for c in cases:
        cell_values = {v for row in csv.rows for v in row.values()}
        assert c["key_facts"][0] in cell_values and c["source_chunk_ids"][0].startswith("catalog.csv#")
        assert fact_in_text(c["key_facts"][0], c["source_passages"][0])
    again = csv_cases(csv, chunks, 5, random.Random(1), set())
    assert [c["question"] for c in cases] == [c["question"] for c in again]  # deterministic


def test_csv_generation_uses_no_llm(big_corpus):
    docs, chunks = big_corpus

    def boom(*a):
        raise AssertionError("LLM must not be called for CSV cases")
    gen = EvalGenerator(LLM("mock", transport=boom), REQ, [], docs, chunks)
    gen.gen_csv(4)
    assert [c["type"] for c in gen.kept] == ["csv_row"] * 4


def test_answerable_chunks_spread_across_docs_and_figure_rich_first(big_corpus):
    docs, chunks = big_corpus
    gen = EvalGenerator(LLM("mock"), REQ, [], docs, chunks)
    picked = gen._pick_spread(6)
    assert {c.doc_id for c in picked[:3]} == {"travel.md", "leave.md", "conduct.md"}      # one from each before repeats
    for d in ("travel.md", "leave.md", "conduct.md"):
        first = next(c for c in picked if c.doc_id == d)
        best = max(len(numbers_in(c.text)) for c in chunks if c.doc_id == d and c.kind == "text")
        assert len(numbers_in(first.text)) == best


def test_multi_doc_pairs_come_from_different_docs_with_shared_vocab(big_corpus):
    from forgeai.docs import tokenize
    docs, chunks = big_corpus
    pairs = EvalGenerator(LLM("mock"), REQ, [], docs, chunks)._pairs(3)
    assert len(pairs) == 3
    for a, b in pairs:
        assert a.doc_id != b.doc_id and len(set(tokenize(a.text)) & set(tokenize(b.text))) >= 3


# ---- split --------------------------------------------------------------------------------
def test_stratified_split_rules(big_corpus):
    ev = run(big_corpus)
    cases, split = ev["cases"], ev["split"]
    assert set(split["dev"]).isdisjoint(split["holdout"]) and len(split["dev"]) + len(split["holdout"]) == len(cases)
    by_type = {}
    for c in cases:
        by_type.setdefault(c["type"], []).append(c["split"])
    for t, sp in by_type.items():
        if len(sp) >= 3:
            assert "holdout" in sp and "dev" in sp, t
    assert 0.2 <= len(split["holdout"]) / len(cases) <= 0.4
    assert split["counts"] == {"dev": len(split["dev"]), "holdout": len(split["holdout"])}


def test_split_is_seeded_and_handles_small_groups():
    mk = lambda t, n: [{"id": f"{t}{i}", "type": t} for i in range(n)]  # noqa: E731
    cases = mk("answerable", 10) + mk("gap", 1) + mk("multi_doc", 2) + mk("ambiguous", 3)
    s1, s2 = stratified_split([dict(c) for c in cases], 7), stratified_split([dict(c) for c in cases], 7)
    assert s1 == s2
    stratified_split(cases, 7)
    sp = {c["id"]: c["split"] for c in cases}
    assert sp["gap0"] == "dev" and {sp["multi_doc0"], sp["multi_doc1"]} == {"dev"}
    assert sorted(sp[f"ambiguous{i}"] for i in range(3)).count("holdout") == 1
    assert sum(sp[f"answerable{i}"] == "holdout" for i in range(10)) == 3


def test_prompt_templates_are_committed_files():
    from pathlib import Path
    names = ["evalgen_answerable", "evalgen_multi_doc", "evalgen_ambiguous", "evalgen_out_of_scope", "evalgen_gap",
             "judge_fact", "judge_grounding"]
    for n in names:
        assert (Path(__file__).parent.parent / "forgeai" / "prompts" / f"{n}.md").read_text().strip()


# ---- group-aware split ------------------------------------------------------------------
def _answerable_with_children(n_parents=10, n_children=4):
    cases = [{"id": f"ans-{i:02d}", "type": "answerable"} for i in range(n_parents)]
    cases += [{"id": f"amb-{i:02d}", "type": "ambiguous", "derived_from": f"ans-{i:02d}"} for i in range(n_children)]
    cases += [{"id": f"oos-{i}", "type": "out_of_scope"} for i in range(5)]
    return cases


@pytest.mark.parametrize("seed", range(12))
def test_ambiguous_child_always_shares_its_parents_split(seed):
    cases = _answerable_with_children()
    stratified_split(cases, seed)
    sp = {c["id"]: c["split"] for c in cases}
    for c in cases:
        if c["type"] == "ambiguous":
            assert sp[c["id"]] == sp[c["derived_from"]], (seed, c["id"])
    amb = [sp[c["id"]] for c in cases if c["type"] == "ambiguous"]
    assert "holdout" in amb and "dev" in amb                    # still stratified: >=3 ambiguous -> both splits
    ans = [sp[c["id"]] for c in cases if c["type"] == "answerable"]
    assert ans.count("holdout") == 3 and ans.count("dev") == 7  # answerable quota unchanged


def test_group_split_on_a_real_generated_evalset_has_no_cross_split_leak(big_corpus):
    ev = run(big_corpus)
    sp = {c["id"]: c["split"] for c in ev["cases"]}
    kids = [c for c in ev["cases"] if c["type"] == "ambiguous"]
    assert kids and all(c["derived_from"] in sp and sp[c["id"]] == sp[c["derived_from"]] for c in kids)
    assert "parent_id" not in kids[0]


def test_split_without_children_is_unchanged_and_orphans_are_independent():
    cases = [{"id": f"ans-{i}", "type": "answerable"} for i in range(10)]
    cases += [{"id": "amb-0", "type": "ambiguous", "derived_from": "does-not-exist"}]
    stratified_split(cases, 3)
    assert sum(c["split"] == "holdout" for c in cases if c["type"] == "answerable") == 3
    assert next(c for c in cases if c["type"] == "ambiguous")["split"] == "dev"


# ---- weak facts (clause numbers etc.) ------------------------------------------------------------------------
@pytest.mark.parametrize("fact,weak", [
    ("5.1 For trips", True), ("4.2 Exception for", True), ("03", True), ("25", True), ("10.1", True), ("75", True),
    ("USD 180 per night", False), ("25 working days", False), ("24 hours", False), ("4.2 less than 1 year of service", False),
    ("receipts are mandatory", False), ("12 months", False),
])
def test_weak_fact_detection(fact, weak):
    from forgeai.evalgen import weak_fact
    assert (weak_fact(fact) is not None) is weak


def test_clause_number_facts_are_dropped_with_a_reason(big_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable", lambda m: json.dumps(
        {"question": "What does the policy state about leave entitlement for staff?", "key_facts": ["10.1"]}))
    ev = run(big_corpus)
    assert any("has no word, only numbers or a clause number" in d["reason"] for d in ev["audit"]["dropped"])
    assert all(c["type"] != "answerable" for c in ev["cases"])


# ---- small-corpus adaptation ----------------------------------------------------------------------------------------
TINY_A = """# Laptop Policy

## Requests

Laptop requests must be submitted in the portal and are approved by the line manager within 3 working days of submission. Delivery of a standard laptop takes 5 working days after approval.

## Replacement

Every laptop is refreshed after 4 years of use. A faulty laptop is replaced once the fault has been confirmed, and a loan laptop is available for up to 10 working days.

## Leavers

A leaver must return all equipment within 5 working days of the last working day. Equipment that is returned late is reported to the finance team after 14 days.
"""
TINY_B = """# Password Policy

## Rules

A password must contain at least 14 characters and must not repeat any of the last 12 passwords. After 5 failed sign-in attempts an account is locked for 15 minutes.

## Remote access

The VPN must be connected on every network outside the office and a session ends automatically after 12 hours. Personal devices may never connect, and the helpdesk answers on extension 4000.

## Incidents

A suspected phishing email must be reported within 1 hour using the report button. A lost phone must be reported to the helpdesk within 24 hours so that the codes can be reset.
"""


@pytest.fixture
def tiny_corpus(tmp_path):
    d = tmp_path / "tiny"
    d.mkdir()
    (d / "laptops.md").write_text(TINY_A)
    (d / "passwords.md").write_text(TINY_B)
    docs = load_documents(d)
    return docs, chunk_documents(docs, 60, 0)


def run_tiny(tiny, **kw):
    docs, chunks = tiny
    return generate_evalset(LLM("mock"), {**REQ, "documents": []}, [], docs, chunks, **kw)


def test_two_short_documents_still_reach_twenty_cases_through_second_cases(tiny_corpus):
    docs, chunks = tiny_corpus
    assert sum(1 for c in chunks if c.kind == "text") <= 8                       # genuinely a tiny corpus
    ev = run_tiny(tiny_corpus)
    cases, c = ev["cases"], ev["counts_by_type"]
    assert ev["total"] >= 20 and ev["audit"]["shortfall"] == 0, (ev["total"], c, ev["audit"]["rounds"])
    second = [x for x in cases if x.get("second_of")]
    assert second and len(second) <= sum(1 for x in cases if x["type"] == "answerable" and not x.get("second_of"))
    by_id = {x["id"]: x for x in cases}
    for s in second:                                                              # different facts, same passage, same split
        first = by_id[s["second_of"]]
        assert first["source_chunk_ids"] == s["source_chunk_ids"] and s["generated_by"] == "evalgen_answerable_second"
        assert not any(fact_overlap(f, g) for f in s["key_facts"] for g in first["key_facts"])
        assert s["split"] == first["split"]
        assert all(fact_in_text(f, " ".join(s["source_passages"])) for f in s["key_facts"])
    assert 5 < c["out_of_scope"] <= 8                                              # raised towards 8, hard-capped
    assert 2 <= c["ambiguous"] <= 5
    assert [r["round"] for r in ev["audit"]["rounds"]][0] == "initial" and len(ev["audit"]["rounds"]) <= 3
    for x in cases:                                                               # every self-check still held
        if not x["must_refuse"]:
            assert all(fact_in_text(f, " ".join(x["source_passages"])) for f in x["key_facts"]) and x["key_facts"]


def test_second_cases_never_overlap_the_first_cases_facts_and_ambiguous_follows_its_parent(tiny_corpus):
    ev = run_tiny(tiny_corpus)
    by_id = {x["id"]: x for x in ev["cases"]}
    for x in ev["cases"]:
        link = x.get("derived_from") or x.get("second_of")
        if link:
            assert by_id[link]["split"] == x["split"], x["id"]                      # also through chains (ambiguous of a second case)
    amb_of_second = [x for x in ev["cases"] if x["type"] == "ambiguous" and by_id[x["derived_from"]].get("second_of")]
    for x in amb_of_second:
        root = by_id[by_id[x["derived_from"]]["second_of"]]
        assert x["split"] == root["split"]


def test_second_cases_that_repeat_the_first_facts_are_dropped_and_never_padded(tiny_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable_second", lambda m: json.dumps(
        {"question": "Which laptop rule applies when something else happens here?", "key_facts": ["3 working days"]}))
    ev = run_tiny(tiny_corpus)
    assert any("overlaps the first case's fact" in d["reason"] for d in ev["audit"]["dropped"])
    assert not any(x.get("second_of") for x in ev["cases"])                         # the bad second cases were NOT kept
    assert ev["total"] < 20 and ev["audit"]["shortfall"] == 20 - ev["total"]        # honest shortfall, no padding
    assert "no weak cases were added" in ev["audit"]["shortfall_note"]


def test_a_second_case_needs_a_real_new_fact_so_empty_replies_leave_a_shortfall(tiny_corpus, monkeypatch):
    only(monkeypatch, "evalgen.answerable_second", lambda m: json.dumps({"question": "", "key_facts": []}))
    ev = run_tiny(tiny_corpus)
    assert not any(x.get("second_of") for x in ev["cases"]) and ev["audit"]["shortfall"] > 0


def test_second_cases_are_not_generated_when_prose_chunks_are_plentiful(big_corpus):
    ev = run(big_corpus)
    assert ev["total"] >= 20 and not any(x.get("second_of") for x in ev["cases"])  # only used once the prose chunks run out
    assert ev["counts_by_type"]["out_of_scope"] <= 7


def test_fact_overlap_rules():
    assert fact_overlap("5 working days", "5 days") and fact_overlap("USD 180 per night", "USD 180 a night")
    assert fact_overlap("receipts are mandatory", "receipts are mandatory for claims")
    assert not fact_overlap("14 days in advance", "25 working days") and not fact_overlap("laptop refresh every 4 years", "10 working days loan")


def test_split_groups_follow_chains_and_keep_quotas():
    cases = [{"id": f"ans-{i:02d}", "type": "answerable"} for i in range(8)]
    cases += [{"id": f"ans-{8 + i:02d}", "type": "answerable", "second_of": f"ans-{i:02d}"} for i in range(5)]
    cases += [{"id": f"amb-{i:02d}", "type": "ambiguous", "derived_from": f"ans-{8 + i:02d}"} for i in range(4)]
    cases += [{"id": f"oos-{i}", "type": "out_of_scope"} for i in range(6)]
    for seed in range(10):
        cs = [dict(c) for c in cases]
        stratified_split(cs, seed)
        sp = {c["id"]: c["split"] for c in cs}
        for c in cs:
            link = c.get("derived_from") or c.get("second_of")
            if link:
                assert sp[c["id"]] == sp[link], (seed, c["id"])
        amb = [sp[c["id"]] for c in cs if c["type"] == "ambiguous"]
        assert "holdout" in amb and "dev" in amb, seed
        ans = [sp[c["id"]] for c in cs if c["type"] == "answerable"]
        assert 1 <= ans.count("holdout") <= len(ans) - 1, seed
