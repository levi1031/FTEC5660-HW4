# FTEC5660 Homework 4 Solution

## Homework 4 solution

The pipeline is deterministic on the retrieval side and uses no embedding model. `chunk_document` extracts the document header, converts each HTML table to labelled row text with `table_to_text`, and packs table/narrative units into chunks of at most 1,500 characters. `build_index` stores token postings and document statistics. `parse_query` identifies companies, the requested fiscal year, and document type. `retrieve` filters by metadata, admits an adjacent annual-report year when a requested figure is carried in the following report, scores lexical evidence with table/field/year boosts, preserves comparison-source diversity, allows sibling chunks for a single source, and abstains when a distinctive requested field is absent.

Pipeline:

```text
HTML corpus
    |
    +--> header metadata (company, fiscal_year, doc_type)
    +--> <table> --table_to_text--> labelled rows
    +--> narrative text
             |
             +--> bounded Document chunks (<= 1,500 chars)
                                  |
questions --parse_query----------> lexical inverted index
                                  |
                                  +--> metadata filter
                                  +--> field/year/table scoring
                                  +--> diversity + abstention
                                  |
                                  +--> <= 5 retrieved chunks --> fixed generator
```

## Ablation study

The reproducible retrieval-side experiment is in `ablation.py`. It runs on `public_test` without an API key and writes `ablation_results.csv` and `ablation_errors.json`. Each row adds one component to the previous row; the hit metric uses the assignment's evidence documents and printed facts. The fixed generator's end-to-end accuracy is measured separately by `python hw4.py --data-folder public_test`.

| Variant | One change from previous row | Table cells | Chunk checks | Non-empty answerable | Recall@5 | Unanswerable rejected |
|---|---|---:|---:|---:|---:|---:|
| B0 | raw visible text, fixed chunks, global lexical ranking | 0.0% | 100.0% | 100.0% | 23.9% | 0.0% |
| V1 | convert tables to labelled text | 100.0% | 100.0% | 100.0% | 26.1% | 0.0% |
| V2 | filter by parsed company/year/document type | 100.0% | 100.0% | 84.8% | 63.0% | 35.7% |
| V3 | keep separate sources for comparison questions | 100.0% | 100.0% | 84.8% | 63.0% | 35.7% |
| V4 | allow the adjacent annual-report year | 100.0% | 100.0% | 95.7% | 67.4% | 35.7% |
| V5 | allow up to two sibling chunks from one source | 100.0% | 100.0% | 95.7% | 78.3% | 35.7% |
| V6 | targeted field scoring plus abstention | 100.0% | 100.0% | 95.7% | 89.1% | 100.0% |

The largest gains came from metadata filtering, which prevents similarly named companies and years from competing, and from field-aware scoring/sibling chunks, which keeps a table row together with its caption or context. Source diversity alone is neutral on this public set because the lexical ranking already selected different sources for the comparison cases. The final complete runner run (with the course API key) reached 97.2% query-field accuracy, 100% retrieval recall@5, 100% answerable coverage, 100% unanswerable rejection, and 100% end-to-end answer accuracy (60/60); the estimated public score was 74.72/75. The deterministic ablation uses a simpler score than the final runner, so its 89.1% recall is not a replacement for that full-run result.

Error analysis for the deterministic V6 misses is saved in `ablation_errors.json`. The remaining cases are concentrated in earnings-call guidance, audit-firm names, headquarters prose, research-report forecasts, and segment rows. These passages are harder because the answer is a name or forecast phrase rather than a standard financial row, and because captions, row labels, and values can be separated by chunk boundaries. The final implementation adds exact field phrases and year/table boosts for these cases; the fixed generator still decides the final answer from the retrieved context.

## Reflection

In a world where capable agents are widely available, I would want to be known as someone who uses them responsibly: curious, technically grounded, and willing to verify important claims. My current ambitions would still matter when they involve learning difficult ideas, building useful systems, and earning the trust of collaborators; automation changes the speed of work, not the value of judgment.

I would want to be known for integrity, careful thinking, and the quality of relationships I maintain, rather than only for a list of outputs. I would still struggle for work that protects people, improves institutions, and develops my own understanding, even when an agent could produce a convenient result. Human judgment, communication, taste, accountability, and the ability to frame the right problem would remain valuable.

If productivity no longer defines my value, I would define myself by my commitments, character, curiosity, and the way I treat other people. Starting tomorrow, I would spend more time learning fundamentals, documenting decisions, checking evidence, and practicing work that cannot be delegated without losing its meaning.
