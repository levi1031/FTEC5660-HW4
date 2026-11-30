# FTEC5660 Homework 4 Solution

## Homework 4 solution

The pipeline in `hw4.py` parses HTML tables into row-labelled text, extracts document metadata, and splits each source into chunks no longer than 1,500 characters. The index stores token postings and document statistics. Query parsing identifies all companies, the requested fiscal year, and the document type. Retrieval first filters by metadata, allows a prior-year report when the question asks for a figure carried in the following report, then ranks lexical matches. Comparison questions preserve source diversity, while single-entity questions can use a sibling chunk from the same source when the requested row and its context are separated. A targeted answerability gate abstains when distinctive requested fields are absent.

### Ablation study

| Variant | Change | Expected effect |
|---|---|---|
| B0 | Naive text extraction, fixed-size chunks, global BM25, never abstain | Weak table grounding and company/year confusion |
| V1 | Convert tables to labelled row text | Improves numerical QA because values retain row and column context |
| V2 | Add document metadata and metadata filtering | Reduces collisions between similarly named companies and years |
| V3 | Parse comparison questions into multiple companies | Ensures both sides of a comparison are retrieved |
| V4 | Allow prior-year figures from the next annual report | Recovers FY2023/FY2024 facts stored in the following report |
| V5 | One-chunk-per-source selection | Avoids spending all five retrieval slots on one document |
| V6 | Abstain when no metadata-compatible lexical evidence exists | Reduces confident answers to out-of-corpus companies, years, or figures |

Public-data validation gave 100% table-cell coverage and 40/40 documents passing the chunk checks. The final public run reached 97.2% query-field accuracy, 100% retrieval recall@5 on answerable questions, 100% answerable-question coverage, 100% unanswerable rejection, and 100% end-to-end answer accuracy; the estimated score was 74.72/75. The retrieval implementation is deterministic and uses no embedding model. The final generator requires the `DEEPSEEK_API_KEY` supplied by the grading environment.

## Reflection

In a world where capable agents are widely available, I would want to be known as someone who uses them responsibly: curious, technically grounded, and willing to verify important claims. My current ambitions would still matter when they involve learning difficult ideas, building useful systems, and earning the trust of collaborators; automation changes the speed of work, not the value of judgment.

I would want to be known for integrity, careful thinking, and the quality of relationships I maintain, rather than only for a list of outputs. I would still struggle for work that protects people, improves institutions, and develops my own understanding, even when an agent could produce a convenient result. Human judgment, communication, taste, accountability, and the ability to frame the right problem would remain valuable.

If productivity no longer defines my value, I would define myself by my commitments, character, curiosity, and the way I treat other people. Starting tomorrow, I would spend more time learning fundamentals, documenting decisions, checking evidence, and practicing work that cannot be delegated without losing its meaning.
