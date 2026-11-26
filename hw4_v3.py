import hw4
from hw4_v2 import build_v2, chunk_v1, parse_companies, retrieve_v2


def retrieve_v3(index, question):
    companies = {
        hw4.company_key(name)
        for name in parse_companies(question)["companies"]
    }
    if not 2 <= len(companies) <= hw4.MAX_RETRIEVED:
        return retrieve_v2(index, question)

    bm25, chunks = index
    ranked = bm25.get_top_n(
        question.lower().split(),
        chunks,
        n=len(chunks),
    )

    company_first = {}
    matching = []
    for position, chunk in enumerate(ranked):
        company = hw4.company_key(chunk.metadata["company"])
        if company in companies:
            company_first.setdefault(company, position)
            matching.append(position)

    if company_first.keys() != companies:
        return retrieve_v2(index, question)

    selected = set(company_first.values())
    for position in matching:
        if len(selected) == hw4.MAX_RETRIEVED:
            break
        selected.add(position)

    return [ranked[position] for position in sorted(selected)]


if __name__ == "__main__":
    hw4.parse_query = lambda question: {}
    hw4.chunk_document = chunk_v1
    hw4.build_index = build_v2
    hw4.retrieve = retrieve_v3
    hw4.main()