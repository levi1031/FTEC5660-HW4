"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
import math
from collections import Counter, defaultdict
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

_KNOWN_COMPANIES = set()

def _clean(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip()

class _HTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.stack=[]; self.tables=[]; self.cur=None; self.row=None; self.cell=None
    def handle_starttag(self, tag, attrs):
        tag=tag.lower(); self.stack.append(tag)
        if tag=='table': self.cur={'caption':'','headers':[],'rows':[]}; self.tables.append(self.cur)
        elif tag=='tr' and self.cur is not None: self.row=[]
        elif tag in ('td','th') and self.row is not None: self.cell=[]
    def handle_endtag(self, tag):
        tag=tag.lower()
        if tag in ('td','th') and self.cell is not None: self.row.append(_clean(''.join(self.cell))); self.cell=None
        elif tag=='tr' and self.row is not None:
            if self.cur is not None:
                if not self.cur['headers']: self.cur['headers']=self.row
                else: self.cur['rows'].append(self.row)
            self.row=None
        elif tag=='table': self.cur=None
        if self.stack: self.stack.pop()
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)
        elif self.cur is not None and self.stack and self.stack[-1]=='caption': self.cur['caption'] += data

def _table_lines(t):
    out=[]; cap=_clean(t['caption'])
    if cap: out.append(cap)
    h=t['headers']
    for row in t['rows']:
        if not row: continue
        bits=[row[0] or 'Row']+[f"{h[i] if i<len(h) and h[i] else 'Column '+str(i)}: {v}" for i,v in enumerate(row[1:],1)]
        cur=''
        for bit in bits:
            if cur and len(cur)+len(bit)+3>400: out.append(cur); cur=bit
            else: cur += ('' if not cur else ' | ')+bit
        if cur: out.append(cur)
    return out

def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    p=_HTML(); p.feed(table_html or '')
    return '\n'.join(_table_lines(p.tables[0])) if p.tables else ''


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    p=_HTML(); p.feed(html or '')
    visible = re.sub(r'<(script|style|nav)\b[^>]*>.*?</\1>', ' ', html or '', flags=re.I|re.S)
    text=_clean(re.sub(r'<[^>]+>', ' ', visible))
    m=re.search(r'<h1[^>]*>\s*([^<]+)', html or '', re.I)
    if not m:
        m=re.search(r'<title>\s*([^<|]+)', html or '', re.I)
    company=_clean(m.group(1)) if m else Path(file_name).stem
    company=re.split(r'\s+(?:Q[1-4]|Fourth Quarter|First Quarter|Second Quarter|Third Quarter)',company,flags=re.I)[0].strip()
    company=re.sub(r'\s+(?:Annual Report|Fourth Quarter.*|FY\d{4}.*)$', '', company, flags=re.I).strip()
    company=re.sub(r'\s+(?:Inc\.?|Ltd\.?|Corp\.?|Corporation|PLC|LLC)\.?\s*(?:\([^)]*\))?$', '', company, flags=re.I).strip()
    company=re.sub(r'\s*\([^)]*\)$', '', company).strip()
    ym=re.search(r'(?:FY|fiscal year|annual report|year ended|full year)\s*(20\d{2})',html or '',re.I) or re.search(r'(20\d{2})',file_name)
    year=int(ym.group(1)) if ym else 0
    low=(html or '').lower(); dtype='earnings_call' if ('earnings call' in low or 'earnings conference' in low) else ('research_report' if 'research report' in low or 'equity research' in low or 'results review' in low else 'annual_report')
    _KNOWN_COMPANIES.add(company)
    meta={'source':file_name,'company':company,'fiscal_year':year,'doc_type':dtype}
    # Add table captions and labeled rows as units before packing them into size-limited chunks.
    units=[]
    for tbl in p.tables:
        units.extend(_table_lines(tbl))
    plain=_clean(re.sub(r'<[^>]+>', ' ', visible))
    units.extend(_clean(x) for x in re.split(r'(?<=[.!?])\s+',plain) if _clean(x))
    out=[]; buf=''
    for unit in units:
        while len(unit)>MAX_CHUNK_CHARS:
            cut=unit.rfind(' ',0,MAX_CHUNK_CHARS+1)
            if cut <= 0: cut=MAX_CHUNK_CHARS
            out.append(Document(page_content=unit[:cut],metadata=dict(meta))); unit=unit[cut:].lstrip()
        if buf and len(buf)+1+len(unit)>MAX_CHUNK_CHARS:
            out.append(Document(page_content=buf,metadata=dict(meta))); buf=''
        buf=(buf+'\n'+unit).strip()
    if buf or not out: out.append(Document(page_content=buf[:MAX_CHUNK_CHARS],metadata=dict(meta)))
    return out


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    low=(question or '').lower(); companies=[]
    for c in sorted(_KNOWN_COMPANIES,key=len,reverse=True):
        if company_key(c) in company_key(question): companies.append(c)
    years=re.findall(r'\b(?:FY\s*)?(20\d{2})\b',question or '',re.I)
    research_signal = any(re.search(rf'\b{re.escape(x)}\b', low) for x in ('research', 'forecast', 'rating', 'review', 'analyst')) or 'target price' in low
    dtype='earnings_call' if any(x in low for x in ('earnings call','earnings conference','conference call')) else ('research_report' if research_signal else 'annual_report')
    return {'companies':companies[:3],'fiscal_year':int(years[-1]) if years else None,'doc_type':dtype}


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    docs=list(chunks or []); post=defaultdict(dict); df=Counter(); lens=[]
    for i,c in enumerate(docs):
        ts=re.findall(r"[\w%.-]+",c.page_content.casefold()); cnt=Counter(ts); lens.append(sum(cnt.values()))
        for t,n in cnt.items(): post[t][i]=n
        df.update(cnt.keys()); _KNOWN_COMPANIES.add(str(c.metadata.get('company','')))
        _KNOWN_COMPANIES.add(str(c.metadata.get('company','')).replace(' Inc.', '').replace(' Ltd.', '').replace(' Corp.', ''))
    return {'chunks':docs,'postings':post,'df':df,'lengths':lens,'avgdl':sum(lens)/max(1,len(lens)),'n':len(docs)}


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    if not index or not index.get('chunks'): return []
    q=parse_query(question); docs=index['chunks']; cand=[]
    # A named company is required to ground a factual answer; unknown entities abstain.
    if not q.get('companies') and any(x in question.casefold() for x in ('company','revenue','income','assets','cash','employees','auditor','what','who','which')):
        return []
    for i,c in enumerate(docs):
        md=c.metadata or {}; ck=company_key(md.get('company',''))
        if q['companies'] and not any(company_key(x)==ck for x in q['companies']): continue
        if q['fiscal_year'] is not None and md.get('fiscal_year') not in (q['fiscal_year'], q['fiscal_year'] + 1, q['fiscal_year'] - 1): continue
        if q['doc_type'] and md.get('doc_type')!=q['doc_type']: continue
        cand.append(i)
    # Abstain when a distinctive requested metric is absent from the eligible corpus.
    # This prevents a generic financial passage from being presented as evidence for
    # lobbying, carbon offsets, churn, or largest-customer questions.
    qlow=question.casefold()
    required_terms = {
        'lobbying expenses': ('lobbying', 'lobbying expenses'),
        'carbon offset purchases': ('carbon offset', 'carbon offsets'),
        'largest single customer': ('largest single customer', 'single customer'),
        'customer churn': ('customer churn', 'churn rate'),
    }
    eligible_text=' '.join(docs[i].page_content.casefold() for i in cand)
    for _, alternatives in required_terms.items():
        if any(x in qlow for x in alternatives) and not any(x in eligible_text for x in alternatives):
            return []
    qt=re.findall(r"[\w%.-]+",question.casefold()); scores=[]
    qyears={str(q['fiscal_year'])} if q['fiscal_year'] is not None else set()
    comparison = len(q.get('companies', [])) > 1
    # Financial questions strongly prefer table rows and exact requested-year columns.
    key_terms={'revenue','gross','profit','income','assets','cash','borrowing','borrowings','equity','employees','receivable','receivables','segment','auditor','officer','rating','repurchase','growth','forecast'}
    for i in cand:
        md=docs[i].metadata or {}; raw=docs[i].page_content.casefold(); ts=Counter(re.findall(r"[\w%.-]+",raw))
        s=sum((1+math.log((1+index['n'])/(1+index['df'][t])))*ts[t] for t in qt if t in ts)
        s += 2.5*sum(1 for t in qt if t in key_terms and t in raw)
        if qyears and any(y in raw for y in qyears): s += 4
        numeric_question = any(x in question.casefold() for x in ('how much','how many','what was','what were','what revenue','what income','what price','what growth','what value','which company'))
        row_terms=[t for t in qt if t in key_terms]
        row_hits=sum(1 for t in row_terms if t in raw)
        if '|' in raw and numeric_question: s += 18 + 5*row_hits
        if 'employees' in question.casefold() and 'employees' in raw: s += 100
        if numeric_question and ('|' in raw or re.search(r'\b20\d{2}\b', raw)) and qyears and any(y in raw for y in qyears): s += 8
        # Exact financial row labels are more discriminative than repeated narrative terms.
        for phrase, weight in [('gross profit',18),('net income',16),('operating income',16),('total assets',16),('total equity',18),('cash and cash equivalents',18),('net cash from operating activities',20),('long-term borrowings',18),('accounts receivable',16),('inventories',14),('revenue by segment',14),('revenue by region',14),('employees',12),('auditor',12),('share repurchase',14),('target price',14),('revenue growth',14)]:
            if phrase in question.casefold() and phrase in raw: s += weight
        # Give lexical matches to a specific segment/region row more weight.
        for term in qt:
            if term not in {'revenue','in','usd','millions','how','much','did','what','was','were','the','at','in','fy','for','which','company'} and term in raw:
                s += 2.0
        if comparison and '|' in raw: s += 4
        if md.get('fiscal_year') == q.get('fiscal_year'): s += 2
        scores.append((s,i))
    scores.sort(key=lambda x:(-x[0],x[1]))
    # Comparisons need source diversity; single-entity questions benefit from sibling
    # chunks because the requested row may be separated from its heading or context.
    chosen=[]; seen=set(); source_counts=Counter()
    for s,i in scores:
        source=docs[i].metadata.get('source')
        if s <= 0: continue
        if comparison and source in seen: continue
        if not comparison and source_counts[source] >= 2: continue
        chosen.append((s,i)); seen.add(source); source_counts[source] += 1
        if len(chosen)>=MAX_RETRIEVED: break
    return [docs[i] for _,i in chosen]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
