import re

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4


splitter = RecursiveCharacterTextSplitter(
    chunk_size=hw4.MAX_CHUNK_CHARS,
    chunk_overlap=200,
)


def chunk_v1(file_name, html):
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True).lower()
    heading = soup.h1.get_text(" ", strip=True)
    company = re.sub(r"\s*\([^()]*\)\s*$", "", heading)
    fiscal_year = int(re.search(r"(?:19|20)\d{2}", title).group())

    if "annual report" in title:
        doc_type = "annual_report"
    elif "earnings call" in title:
        doc_type = "earnings_call"
    else:
        doc_type = "research_report"

    metadata = {
        "source": file_name,
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }

    # V1: preserve the row and column labels when converting tables.
    for table in soup.find_all("table"):
        table_text = hw4.table_to_text(str(table))
        table.replace_with("\n" + table_text + "\n")

    return splitter.create_documents([soup.get_text()], [metadata])


def build_bm25(chunks):
    tokens = [chunk.page_content.lower().split() for chunk in chunks]
    return BM25Okapi(tokens), chunks


def retrieve_top_five(index, question):
    bm25, chunks = index
    return bm25.get_top_n(
        question.lower().split(),
        chunks,
        n=hw4.MAX_RETRIEVED,
    )


if __name__ == "__main__":
    hw4.parse_query = lambda question: {}
    hw4.chunk_document = chunk_v1
    hw4.build_index = build_bm25
    hw4.retrieve = retrieve_top_five
    hw4.main()