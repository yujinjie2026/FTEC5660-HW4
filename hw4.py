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


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    ### YOUR CODE HERE
    from bs4 import BeautifulSoup

    def cell_text(element):
        return " ".join(element.get_text(" ", strip=True).split()) if element else ""

    def span(cell, attribute):
        value = str(cell.get(attribute, "1"))
        return max(1, int(value)) if value.isdecimal() else 1

    table = BeautifulSoup(table_html, "lxml").find("table")
    if table is None:
        return ""

    caption = cell_text(table.find("caption", recursive=False))
    rows = [row for row in table.find_all("tr") if row.find_parent("table") is table]
    grid = [{} for _ in rows]

    for row_index, row in enumerate(rows):
        column = 0
        for cell in row.find_all(["td", "th"], recursive=False):
            while column in grid[row_index]:
                column += 1
            width = span(cell, "colspan")
            for destination in grid[row_index : row_index + span(cell, "rowspan")]:
                for offset in range(width):
                    destination[column + offset] = cell
            column += width

    headers = {index for index, row in enumerate(rows) if row.find_parent("thead")}
    if not headers and rows:
        first_cells = rows[0].find_all(["td", "th"], recursive=False)
        if first_cells and all(cell.name == "th" and cell.get("scope") != "row" for cell in first_cells):
            headers.add(0)

    output = [caption] if caption else []
    for index, row in enumerate(grid):
        if index in headers or not row:
            continue

        label_cell = row.get(0)
        label = cell_text(label_cell)
        line = label
        seen = set()

        for column, cell in sorted(row.items()):
            if column == 0 or cell is label_cell or id(cell) in seen:
                continue
            seen.add(id(cell))

            titles = [cell_text(grid[number].get(column)) for number in sorted(headers)]
            title = " / ".join(dict.fromkeys(name for name in titles if name))
            value = cell_text(cell)
            pair = f"{title}: {value}" if title else value

            if line != label and len(line) + 3 + len(pair) > MAX_LINE_CHARS:
                output.append(line)
                line = label
            line += f" | {pair}"

        if line:
            output.append(line)

    return "\n".join(output)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    ### YOUR CODE HERE
    from textwrap import wrap
    from bs4 import BeautifulSoup, Tag

    def plain(element):
        return " ".join(element.get_text(" ", strip=True).split()) if element else ""

    def years_in(text):
        return sorted({
            int(year)
            for year in re.findall(r"(?<![\d.,])(?:19|20)\d{2}(?!\d|[.,]\d)", text)
        })

    def add_passage(text, prefix, properties):
        if not text:
            return
        if prefix and prefix != text and len(prefix) < MAX_CHUNK_CHARS // 2:
            prefix += "\n"
        else:
            prefix = ""

        width = MAX_CHUNK_CHARS - len(prefix)
        passages = [text] if len(text) <= width else wrap(
            text, width=width, break_on_hyphens=False
        )
        for passage in passages:
            chunks.append(Document(page_content=prefix + passage, metadata=properties))

    block_tags = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "dt", "dd", "table"}
    ignored_tags = {"nav", "script", "style", "noscript", "svg"}

    def blocks(parent):
        for child in parent.children:
            if not isinstance(child, Tag) or child.name in ignored_tags:
                continue
            if child.name in block_tags or child.find(list(block_tags)) is None:
                yield child
            else:
                yield from blocks(child)

    soup = BeautifulSoup(html, "lxml")
    heading = plain(soup.find("h1"))
    company = re.sub(
        r"\s*\((?:[^()]+:\s*[A-Z0-9.\-]+|[A-Z0-9.\-]{1,10})\)$", "", heading
    ).strip()
    if not company:
        return []

    lead = "\n".join((
        plain(soup.title), plain(soup.find("h2")),
        plain(soup.select_one(".subtitle")), heading,
    ))
    report_patterns = (
        ("research_report", r"FY\s*(\d{4})\s+results? review|results? review(?:\s+for)?\s+(?:FY\s*)?(\d{4})"),
        ("earnings_call", r"(\d{4})\s+earnings (?:conference )?call|earnings (?:conference )?call(?:\s+for)?\s+(?:FY\s*)?(\d{4})"),
        ("annual_report", r"annual report\s+(?:FY\s*)?(\d{4})|(?:FY\s*)?(\d{4})\s+annual report"),
    )
    for doc_type, pattern in report_patterns:
        match = re.search(pattern, lead, re.IGNORECASE)
        if match:
            year = next(int(value) for value in match.groups() if value)
            break
    else:
        match = re.search(
            r"fiscal year ended.{0,55}?((?:19|20)\d{2})",
            plain(soup.body),
            re.IGNORECASE,
        )
        if not match:
            return []
        doc_type, year = "annual_report", int(match.group(1))

    if not hasattr(chunk_document, "company_names"):
        chunk_document.company_names = set()
    chunk_document.company_names.add(company)

    metadata = {
        "source": file_name,
        "company": company,
        "fiscal_year": year,
        "doc_type": doc_type,
    }
    broker = plain(soup.select_one(".broker")).split("|", 1)[0].strip()
    if doc_type == "research_report" and broker:
        metadata["broker"] = broker

    chunks = []
    headings = {}
    speaker = ""
    for element in blocks(soup.body or soup):
        section = " | ".join(headings.values())
        subtitle = next(reversed(headings.values()), "")

        if element.name == "table":
            caption = plain(element.find("caption", recursive=False))
            rendered = table_to_text(str(element)).splitlines()
            rows = rendered[1:] if caption else rendered
            headers = element.find("thead") or element.find("tr")
            years = years_in(f"{caption} {plain(headers)}") or [year]
            properties = {
                **metadata, "kind": "table", "section": section,
                "caption": caption, "years": years,
            }
            if not rows:
                add_passage(caption, "", {**properties, "row_label": ""})
            for row in rows:
                add_passage(
                    row, caption or subtitle,
                    {**properties, "row_label": row.partition(" | ")[0]},
                )
            continue

        text = plain(element)
        prefix = speaker or subtitle
        if element.name in {"h2", "h3", "h4", "h5", "h6"}:
            level = int(element.name[1:])
            headings = {depth: value for depth, value in headings.items() if depth < level}
            headings[level] = text
            speaker = prefix = ""
        elif "speaker" in element.get("class", []):
            speaker, prefix = text, ""

        add_passage(text, prefix, {
            **metadata, "kind": "text", "section": section,
            "years": years_in(text) or [year],
        })

    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    ### YOUR CODE HERE
    question = unicodedata.normalize("NFKC", question)
    year = re.search(r"(?<![A-Za-z0-9])(?:FY\s*)?((?:19|20)\d{2})(?!\d)", question, re.I)

    if re.search(r"\b(?:earnings|results)\s+(?:conference\s+)?call\b", question, re.I):
        doc_type = "earnings_call"
    elif re.search(
        r"\b(?:target price|price target|investment rating|analyst report|broker(?:age)? report|"
        r"research report|results review|equity research|forecast(?:s|ed)?\s+for\s+(?!(?:fy|q)\s*\d)|"
        r"(?<!credit )rating\b.*\b(?:give|assign|set|maintain|issue|raise|cut)|"
        r"(?:broker|analyst)\w*\b.*\b(?:estimate|projection|recommendation|forecast)\w*)\b",
        question,
        re.I,
    ):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    word = r"[A-Z][A-Za-z0-9&.\-]*(?:['’][A-Za-z]{2,}[A-Za-z0-9&.\-]*)*"
    connector = r"(?:of|the|and|de|del|van|von|&)"
    name_pattern = rf"{word}(?:\s+(?:{connector}\s+)?{word})*"
    subject = (
        rf"\b(?i:did|does|do|was|were|is|are|has|have|had)\s+({name_pattern})"
        r"(?=\s+(?i:hold|report|generate|earn|spend|announce|headquarter\w*|"
        r"incorporat\w*|record|make|post|operate|recognize|declare|have|increase|decrease|list)\b|[?]|$)"
    )
    months = set(
        "january february march april may june july august september october november december".split()
    )

    def clean_name(value):
        value = value.strip(" \t.,;:?!\"“”")
        value = re.sub(r"^(?:What|Who|Which|Did|Does|Was|Were|Is|Are|The)\s+", "", value)
        key = company_key(value)
        if not key or key in months or re.fullmatch(r"(?:fy|q)\s*\d+|usd", key):
            return None
        return value

    def known_names(text):
        words = re.findall(r"[A-Za-z0-9]+", text.casefold())
        mentions = []

        for company in sorted(getattr(chunk_document, "company_names", ())):
            alias = company_key(company).split()
            if not alias:
                continue
            width = len(alias)
            for start in range(len(words) - width + 1):
                if words[start:start + width] == alias:
                    mentions.append((start, start + width, company))

        names = []
        end = 0
        for start, stop, company in sorted(mentions, key=lambda item: (item[0], -item[1])):
            if start >= end:
                names.append(company)
                end = stop
        return names

    companies = []
    comparison = re.search(
        r"\b(?:which (?:company|firm|business)|compare|comparison|between|versus|vs|"
        r"(?:higher|lower|more|less|fewer|larger|smaller)\b[^?]*\bthan)\b",
        question,
        re.I,
    )
    if comparison:
        separator = re.search(r":|\bbetween\s+", question, re.I)
        alternatives = (question[separator.end():] if separator else question).strip()
        parts = re.split(r"\s+(?:or|versus|vs\.?|than)\s+", alternatives, flags=re.I)
        if len(parts) == 1 and separator:
            parts = re.split(r"\s+and\s+", alternatives, flags=re.I)

        if len(parts) == 2:
            for part in parts:
                match = re.search(subject, part) or re.match(rf"({name_pattern})", part)
                candidate = clean_name(match[1]) if match else None
                known = known_names(part)
                if candidate and (len(company_key(candidate).split()) > 1 or not known):
                    companies.append(candidate)
                elif known:
                    companies.append(known[0])
        if not companies:
            companies = known_names(question)

    if not companies and doc_type == "research_report":
        target = (
            rf"\b(?i:give|assign|rate|value|recommend)\s+({name_pattern})|"
            rf"\b(?i:for|on|of)\s+({name_pattern})(?=[\s,?'’]|$)"
        )
        for match in re.finditer(target, question):
            candidate = clean_name(match[1] or match[2])
            if candidate:
                companies.append(candidate)
                break

    if not companies:
        possessive = rf"(?<![\w-])({name_pattern})['’](?:s\b|(?!\w))"
        disclosure = (
            rf"\b(?i:financial statements (?:of|for)|figures (?:of|for)|performance of|"
            rf"(?:revenue|income|profit|assets|borrowings|inventories|equity) of)\s+({name_pattern})"
        )
        for pattern in (possessive, subject, disclosure):
            for match in re.finditer(pattern, question):
                candidate = clean_name(match[1])
                if candidate:
                    companies.append(candidate)
                    break
            if companies:
                break

    unique_names = {company_key(name): name for name in companies or known_names(question)}
    return {
        "companies": list(unique_names.values()),
        "fiscal_year": int(year[1]) if year else None,
        "doc_type": doc_type,
    }


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    ### YOUR CODE HERE
    from collections import defaultdict
    from types import SimpleNamespace
    from rank_bm25 import BM25Okapi

    stop_words = set(
        (
            "a an and are as at be by company could did do does earn end for from "
            "generate give had has have higher hold held how in is it its large made "
            "more much of on or report reported s set share than the their to value "
            "was were what when where which who with would year fiscal fy usd dollars "
            "dollar million millions billion billions percent percentage quarter "
            "quarterly fourth q4 december number many amount size compare between "
            "review result results announce announced management guide guidance "
            "forecast forecasted estimate estimated"
        ).split()
    )
    year_pattern = re.compile(r"\b(?:fy\s*|fiscal\s+(?:year\s+)?)?(20\d{2})[ae]?\b", re.I)
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    date_prefix = rf"\d{{1,2}}\s+(?:{months})\s+"
    date_pattern = re.compile(rf"\b{date_prefix}20\d{{2}}\b", re.I)
    column_pattern = re.compile(
        rf"(?:^|\|)\s*(?:fy\s*|{date_prefix})?(20\d{{2}})[ae]?\s*:",
        re.I,
    )
    amount_pattern = re.compile(r"(?<!\w)\(?-?\d[\d,]*(?:\.\d+)?\s*%?\)?")

    def normalise(value):
        text = unicodedata.normalize("NFKC", value).casefold()
        aliases = {
            r"\bcfo\b": "chief financial officer",
            r"\bceo\b": "chief executive officer",
            r"\bcoo\b": "chief operating officer",
            r"\b(?:stock\s+)?buy\s*-?\s*backs?\b": "share repurchase",
            r"\bprogrammes?\b": "program",
            r"\b(?:headquartered|headquarters)\b": "headquarter",
        }
        for pattern, replacement in aliases.items():
            text = re.sub(pattern, replacement, text)
        return " ".join(re.findall(r"[a-z0-9]+", text))

    def tokenise(text):
        terms = []
        for token in normalise(text).split():
            if token.isdigit() or token in stop_words:
                continue
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
                token = token[:-1]
            terms.append(token)
        return terms

    groups = defaultdict(list)
    entries = []
    tokenised_chunks = []

    for chunk in chunks:
        meta = chunk.metadata
        content = chunk.page_content
        caption = str(meta.get("caption", ""))
        row = str(meta.get("row_label", ""))
        is_table = meta.get("kind") == "table"

        numeric_content = date_pattern.sub(" ", content)
        if not is_table:
            numeric_content = year_pattern.sub(" ", numeric_content)

        words = tokenise(content)
        groups[company_key(meta["company"]), meta["doc_type"]].append(len(entries))
        tokenised_chunks.append(words or ["_"])
        entries.append(
            SimpleNamespace(
                chunk=chunk,
                text=normalise(content),
                words=set(words),
                row_words=set(tokenise(row)),
                caption=normalise(caption),
                caption_words=set(tokenise(caption)),
                section=normalise(str(meta.get("section", ""))),
                document_year=int(meta["fiscal_year"]),
                text_years={int(year) for year in year_pattern.findall(content)},
                column_years={int(year) for year in column_pattern.findall(content)},
                has_amount=bool(amount_pattern.search(numeric_content)),
                is_table=is_table,
            )
        )

    return SimpleNamespace(
        groups=groups,
        entries=entries,
        bm25=BM25Okapi(tokenised_chunks) if tokenised_chunks else None,
        normalise=normalise,
        tokenise=tokenise,
    )


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    ### YOUR CODE HERE
    parsed = parse_query(question)
    companies = list(dict.fromkeys(company_key(name) for name in parsed["companies"]))
    if index.bm25 is None or not companies or len(companies) > MAX_RETRIEVED:
        return []

    doc_type = parsed["doc_type"]
    year = parsed["fiscal_year"]
    query = index.normalise(question)
    suffixes = "inc|corp|corporation|ltd|limited|plc|llc|co"

    for company in sorted(parsed["companies"], key=len, reverse=True):
        name = index.normalise(company)
        query = re.sub(rf"\b{re.escape(name)}\b(?:\s+(?:{suffixes}))?", " ", query)
    query = re.sub(r"\b(?:fy\s*)?20\d{2}\b", " ", query)

    if "headquarter" in query or re.search(r"\b(?:where|which city)\b.*\bbased\b", query):
        intent, terms = "headquarters", {"headquarter"}
    elif "target price" in query and doc_type == "research_report":
        intent, terms = "target", {"target", "price"}
    elif "rating" in query and doc_type == "research_report":
        intent, terms = "rating", {"rating"}
    elif re.search(r"\b(?:audit firm|auditor|audited)\b", query):
        intent, terms = "auditor", {"audit", "audited", "auditor"}
    elif officer := re.search(r"\bchief\s+(?:[a-z]+\s+){1,2}officer\b", query):
        intent, terms = "officer", set(index.tokenise(officer.group()))
    else:
        intent = "amount"
        if doc_type == "earnings_call" and "repurchase" in query:
            terms = {"repurchase"}
        elif doc_type == "earnings_call" and "revenue growth" in query:
            terms = {"revenue", "growth"}
        else:
            if doc_type == "research_report":
                query = re.split(r"\b(?:does|did)\b", query, maxsplit=1)[0]
            terms = set(index.tokenise(query))

    def score(entry):
        same_edition = year is None or entry.document_year == year
        if year is not None:
            if entry.column_years and year not in entry.column_years:
                return None
            if not same_edition and year not in entry.text_years:
                return None

        if intent == "headquarters":
            if "headquarter" in entry.words:
                return 36 + 12 * entry.text.startswith("headquarter ")
            return None

        if intent == "auditor":
            if {"audited", "statement"} <= entry.words:
                return 44 + 8 * same_edition
            if "audit" in entry.section and "auditor" in entry.words:
                return 29 + 8 * same_edition
            return None

        if intent == "officer":
            if not terms <= entry.words:
                return None
            executive_table = entry.is_table and "executive officer" in entry.caption
            return 34 + 18 * executive_table + 12 * same_edition

        if intent == "rating":
            ratings = r"buy|hold|reduce|sell|neutral|outperform|underperform"
            if re.search(rf"\brating\s+(?:{ratings})\b", entry.text):
                standalone = entry.text.startswith("rating ") and len(entry.text.split()) <= 10
                return 32 + 18 * standalone
            if "rating" in entry.words and "rating" not in entry.section.split():
                return 19
            return None

        if intent == "target":
            if "target price" in entry.text and entry.has_amount:
                standalone = re.match(r"(?:12 month )?target price ", entry.text)
                return 35 + 12 * bool(standalone)
            return None

        if not entry.has_amount or not terms or not terms <= entry.words | entry.caption_words:
            return None

        if entry.is_table:
            row_matches = terms & entry.row_words
            if not row_matches or not terms <= entry.row_words | entry.caption_words:
                return None
            coverage = len(row_matches) / len(terms)
            extra = min(len(entry.row_words - terms), 6)
            return 42 + 18 * coverage - extra + 6 * same_edition

        if doc_type == "earnings_call":
            return 27 + 4 * (year in entry.text_years)
        return 22 + 5 * same_edition

    evidence = []
    lexical_scores = index.bm25.get_scores(sorted(terms))

    for company in companies:
        candidates = []
        for pos in index.groups.get((company, doc_type), ()):
            entry = index.entries[pos]
            direct_score = score(entry)
            if direct_score is not None:
                candidates.append((direct_score, lexical_scores[pos], -len(entry.text), pos))

        if not candidates:
            return []

        best_position = max(candidates)[-1]
        evidence.append(index.entries[best_position].chunk)

    return evidence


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
