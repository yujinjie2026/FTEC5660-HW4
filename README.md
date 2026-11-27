## Homework 4 solution

### Retrieval pipeline

```mermaid
flowchart LR
    A["HTML reports"] --> B["Convert tables and split reports into chunks"]
    B --> C["Attach source, company, fiscal year, and document type"]
    C --> D["Build the BM25 and metadata indexes"]
    E["Question"] --> F["Extract company, year, and document type"]
    D --> G["Filter and rank candidate chunks"]
    F --> G
    G --> H{"Evidence for every requested company?"}
    H -->|Yes| I["Send selected chunks to the fixed generator"]
    H -->|No| J["Return NOT_FOUND"]
    I --> K["Write results.csv"]
    J --> K
```

I parse each HTML report and keep the original row labels, column labels, and values together when converting tables to text. I split prose by paragraph and tables by row, carrying over the table caption when available so the generator can see the unit. Each chunk records its source, company, fiscal year, and document type. The index groups chunks by company and document type and builds a BM25 index for text matching. The query parser extracts the requested companies, year, and document type. I use those fields to narrow the search, then give priority to chunks that contain the requested measure and cover the requested year. BM25 helps rank chunks with the same evidence score. For a comparison question, I select the strongest supported chunk for each company. If a requested company has no qualifying evidence, the retriever returns an empty list and the runner outputs `NOT_FOUND`.

### Ablation study

I ran all four versions on the same 60 public questions with the same fixed generator. `Recall@5` measures how many of the 46 answerable questions had all the required evidence in the retrieved passages. Answer accuracy is measured across all 60 questions. The company coverage column counts comparison questions where the retrieved passages included both named companies.

| Version | Change from the previous version | Recall@5 | Answer accuracy | Both companies covered | Comparison answers correct |
|---|---|---:|---:|---:|---:|
| B0 | Baseline. Extract text with BeautifulSoup, split it with `RecursiveCharacterTextSplitter`, and retrieve the top five chunks using BM25 over the full corpus with lowercase whitespace tokens. Keep the required metadata. | 28.3% (13/46) | 45.0% (27/60) | 5/12 | 1/12 |
| V1 | Use `table_to_text` before splitting to preserve table captions and the association between row labels, column labels, and values. | 37.0% (17/46) | 53.3% (32/60) | 9/12 | 3/12 |
| V2 | Filter the ranked candidates by the companies named in the question, using the full ranking as a fallback when there are no matches. | 54.3% (25/46) | 65.0% (39/60) | 9/12 | 4/12 |
| V3 | Reserve the highest-ranked chunk for each company in a comparison question, then fill the remaining positions in BM25 rank order. | 54.3% (25/46) | 66.7% (40/60) | 12/12 | 4/12 |

### Error analysis

**V1 made table values easier to retrieve.** Recall rose from 13 to 17 questions and the number of correct answers rose from 27 to 32. In `q012`, the question asked for Northgate Robotics’ long-term borrowing at the end of 2024. B0 returned `NOT_FOUND`. V1 retrieved the relevant evidence and answered `838.4`. Keeping the year and the row label next to the value gave the retriever a more useful text representation of the table.

**V2 reduced wrong-company retrieval.** Company filtering added eight evidence hits and seven correct answers. In `q051`, V1 retrieved reports from other companies and returned `NOT_FOUND`. After filtering for Northgate Robotics, V2 retrieved the relevant annual-report evidence and answered `492.1` for net accounts receivable.

**V3 improved coverage of both companies in comparison questions.** Coverage increased from 9/12 to 12/12, while complete evidence hits stayed at 4/12. In `q021`, V3 retrieved passages from both Northgate Robotics and Northgate Payments. The passages still lacked the two cash figures needed for the end-of-2024 comparison, so the generator returned `NOT_FOUND`. For this question, company coverage alone was insufficient. Each selected passage also needed the right measure and year.

V3’s additional correct answer came from `q055`, a single-company question. I checked that V2 and V3 sent the same chunks in the same order. The generator returned `507.2` in the V2 run and `456.2` in the V3 run. The change in that answer occurred at generation time.

### Final system

The final `hw4.py` combines several additional changes, including structure-aware chunking, document type and year checks, evidence ranking, and abstention. It scored **75/75** on the public test set, with **46/46** complete evidence hits and **60/60** correct answers. The experimental versions from B0 through V3 returned chunks for all 14 unanswerable questions. The final retriever returned an empty list for all 14.

## Task 6 Reflection

Ten years from now, I hope I’m someone a colleague feels comfortable approaching when a number in a report looks off. Even if an AI agent can write the report and build the model, I’d still like to be able to explain where a figure came from and how much confidence I have in it. If I haven’t checked something, I want to be comfortable saying so.

I’m still interested in working in fintech. One thing I’d like to do is make financial information easier to use without losing details that matter to a decision. I saw a small example of this in this Homework. I used AI to help write the code and ran the experiments myself. One question asked which of two companies held more cash at the end of 2024. After I tested a version that reserved a passage for each company, the system found both companies’ reports. It still couldn’t answer because the passages it picked didn’t contain the cash figures for the year in question. Going through that example made it easier for me to see where the system had failed. I had to check the line item and the year in each report to understand what was missing.

I’d still be willing to spend time doing that sort of checking, even if an agent could do most of it for me. I want to be able to read a financial statement myself, spot when two numbers are measured on different bases, and explain why that matters to someone who hasn’t read the report. Outside work, I’d like people to know me as someone who listens when they’re having a difficult time and follows through when I’ve said I’ll help.

If AI can eventually do most of the work I do today, I’d still care about whether I keep my word and take responsibility when I get something wrong. Tomorrow I can start with one small change. Before asking AI to help with an analysis, I’ll write down what I think the answer might be and what evidence would change my mind. When I get the result back, I’ll check at least one important claim against the original source. That’s a habit I’d like to keep even as the tools get better.
