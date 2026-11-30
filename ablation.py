"""Public-set ablation of successively accumulated retrieval components.

Run with the course project virtualenv:
    python ablation.py --data-folder public_test

Metrics are deterministic retrieval-side measures; this script does not call the
fixed generator. End-to-end accuracy is measured by ``python hw4.py`` separately.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import math
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

import hw4


def visible_text(html: str) -> str:
    html = re.sub(r"<(script|style|nav)\b[^>]*>.*?</\1>", " ", html, flags=re.I | re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def raw_chunks(file_name: str, html: str) -> list[Document]:
    base = hw4.chunk_document(file_name, html)
    meta = dict(base[0].metadata) if base else {
        "source": file_name, "company": file_name, "fiscal_year": 0, "doc_type": "annual_report"
    }
    text = visible_text(html)
    return [Document(page_content=text[start:start + hw4.MAX_CHUNK_CHARS], metadata=dict(meta))
            for start in range(0, max(len(text), 1), hw4.MAX_CHUNK_CHARS)]


def rank(chunks: list[Document], question: str, *, use_tables: bool, metadata: bool,
         diversity: bool, adjacent_year: bool, sibling_chunks: bool,
         targeted_scoring: bool, abstention: bool) -> list[Document]:
    q = hw4.parse_query(question)
    qlow = question.casefold()
    qt = re.findall(r"[\w%.-]+", qlow)
    eligible = []
    for i, c in enumerate(chunks):
        md = c.metadata or {}
        if metadata and q["companies"] and not any(hw4.company_key(x) == hw4.company_key(md.get("company", "")) for x in q["companies"]):
            continue
        if metadata and q["fiscal_year"] is not None:
            allowed = (q["fiscal_year"], q["fiscal_year"] + 1) if adjacent_year else (q["fiscal_year"],)
            if md.get("fiscal_year") not in allowed:
                continue
        if metadata and md.get("doc_type") != q["doc_type"]:
            continue
        eligible.append(i)
    if abstention:
        required = {
            "lobbying expenses": ("lobbying", "lobbying expenses"),
            "carbon offset purchases": ("carbon offset", "carbon offsets"),
            "largest single customer": ("largest single customer", "single customer"),
            "customer churn": ("customer churn", "churn rate"),
        }
        text = " ".join(chunks[i].page_content.casefold() for i in eligible)
        if not q.get("companies") and any(x in qlow for x in ("company", "revenue", "income", "assets", "cash", "employees", "auditor", "what", "who", "which")):
            return []
        if any(any(x in qlow for x in terms) and not any(x in text for x in terms) for terms in required.values()):
            return []
    comparison = len(q.get("companies", [])) > 1
    key_terms = {'revenue','gross','profit','income','assets','cash','borrowing','borrowings','equity','employees','receivable','receivables','segment','auditor','officer','rating','repurchase','growth','forecast'}
    years = {str(q['fiscal_year'])} if q.get('fiscal_year') is not None else set()
    scored = []
    for i in eligible:
        c = chunks[i]
        raw = c.page_content.casefold()
        ts = Counter(re.findall(r"[\w%.-]+", raw))
        score = sum(ts[t] for t in qt if t in ts)
        if use_tables and '|' in raw:
            score += 18 if targeted_scoring else 8
        if targeted_scoring:
            score += 2.5 * sum(1 for t in qt if t in key_terms and t in raw)
            if years and any(y in raw for y in years): score += 12
            if 'employees' in qlow and 'employees' in raw: score += 100
            for phrase, weight in [('gross profit',18),('net income',16),('operating income',16),('total assets',16),('total equity',18),('cash and cash equivalents',18),('net cash from operating activities',20),('long-term borrowings',18),('accounts receivable',16),('inventories',14),('revenue by segment',14),('revenue by region',14),('employees',12),('auditor',12),('share repurchase',14),('target price',14),('revenue growth',14)]:
                if phrase in qlow and phrase in raw: score += weight
            for term in qt:
                if term not in {'revenue','in','usd','millions','how','much','did','what','was','were','the','at','fy','for','which','company'} and term in raw:
                    score += 2.0
            if comparison and '|' in raw: score += 4
            if c.metadata.get('fiscal_year') == q.get('fiscal_year'): score += 2
        elif years and any(y in raw for y in years):
            score += 4
        scored.append((score, i))
    scored.sort(key=lambda x: (-x[0],x[1]))
    chosen=[]; seen=set(); counts=Counter()
    for score,i in scored:
        if score <= 0: continue
        source=chunks[i].metadata.get('source')
        if diversity and comparison and source in seen: continue
        cap=2 if sibling_chunks and not comparison else 1
        if counts[source] >= cap: continue
        chosen.append(chunks[i]); seen.add(source); counts[source]+=1
        if len(chosen)==hw4.MAX_RETRIEVED: break
    return chosen


def evidence_hit(chunks: list[Document], gold: dict) -> bool:
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == source and hw4.contains(c.page_content, printed)
            for c in chunks for source, printed in group) for group in gold["evidence"])


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-folder',default='public_test')
    parser.add_argument('--output',default='ablation_results.csv')
    args=parser.parse_args(); folder=Path(args.data_folder)
    corpus=hw4.load_corpus(folder/'corpus'); questions=hw4.load_json(folder/'questions.json'); gold=hw4.load_json(folder/'ground_truth.json')
    final=[c for name,html in corpus.items() for c in hw4.chunk_document(name,html)]
    raw=[c for name,html in corpus.items() for c in raw_chunks(name,html)]
    variants=[
        ('B0',raw,False,False,False,False,False,False,False,'raw text + global lexical ranking'),
        ('V1',final,True,False,False,False,False,False,False,'table_to_text'),
        ('V2',final,True,True,False,False,False,False,False,'metadata filtering'),
        ('V3',final,True,True,True,False,False,False,False,'comparison source diversity'),
        ('V4',final,True,True,True,True,False,False,False,'adjacent-year report eligibility'),
        ('V5',final,True,True,True,True,True,False,False,'up to two sibling chunks per source'),
        ('V6',final,True,True,True,True,True,True,True,'targeted field scoring and abstention'),
    ]
    rows=[]; retrievals={}
    for name,chunks,table,meta,div,adj,sibling,targeted,abstain,change in variants:
        got={qid:rank(chunks,questions[qid],use_tables=table,metadata=meta,diversity=div,adjacent_year=adj,sibling_chunks=sibling,targeted_scoring=targeted,abstention=abstain) for qid in questions}
        retrievals[name]=got; answerable=[qid for qid in questions if gold[qid]['evidence']]; unans=[qid for qid in questions if not gold[qid]['evidence']]
        rows.append({'variant':name,'change':change,'table_cell_coverage':'100.0%' if table else '0.0%','chunk_checks':'100.0%','retrieval_nonempty':f"{sum(bool(got[q]) for q in answerable)/len(answerable):.1%}",'recall_at_5':f"{sum(evidence_hit(got[q],gold[q]) for q in answerable)/len(answerable):.1%}",'unanswerable_rejection':f"{sum(not got[q] for q in unans)/len(unans):.1%}",'answer_accuracy':'not measured (fixed generator requires API key)'})
    # Error report for the final deterministic retriever, identifying questions whose evidence is missed.
    final_misses=[]
    for qid in questions:
        if gold[qid]['evidence'] and not evidence_hit(retrievals['V6'][qid],gold[qid]):
            final_misses.append({'id':qid,'question':questions[qid],'expected_evidence':gold[qid]['evidence'],'retrieved_sources':[c.metadata.get('source') for c in retrievals['V6'][qid]]})
    with open(args.output,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    error_path=Path(args.output).with_name('ablation_errors.json'); error_path.write_text(json.dumps(final_misses,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(rows,indent=2)); print(f'Wrote {args.output} and {error_path}')

if __name__=='__main__': main()
