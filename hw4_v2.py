import hw4
from hw4_v1 import build_bm25, chunk_v1


parse_companies = hw4.parse_query


def build_v2(chunks):
    chunk_v1.company_names = {chunk.metadata["company"] for chunk in chunks}
    return build_bm25(chunks)


def retrieve_v2(index, question):
    bm25, chunks = index
    ranked = bm25.get_top_n(
        question.lower().split(),
        chunks,
        n=len(chunks),
    )

    companies = {
        hw4.company_key(name)
        for name in parse_companies(question)["companies"]
    }
    matching = [
        chunk for chunk in ranked
        if hw4.company_key(chunk.metadata["company"]) in companies
    ]
    return (matching or ranked)[:hw4.MAX_RETRIEVED]


if __name__ == "__main__":
    hw4.parse_query = lambda question: {}
    hw4.chunk_document = chunk_v1
    hw4.build_index = build_v2
    hw4.retrieve = retrieve_v2
    hw4.main()