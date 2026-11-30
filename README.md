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

Ten years from now, if powerful personal agents are available to almost everyone, I would want to be known as a person who combines technical ability with judgment and responsibility. I would not want my identity to be “the person who can produce the fastest output,” because an agent may make that advantage widely available. I would rather be trusted to understand a problem deeply, recognize what is at stake, ask good questions, and decide when an apparently efficient solution is unsafe or incomplete. Using an agent well would include knowing when to challenge it, when to verify it, and when not to use it.

My current ambitions would still matter even in that world. I would still want to learn difficult subjects, build useful systems, and work on problems that improve people’s lives and institutions. An agent could help me explore a technical topic, draft code, or compare possible approaches, but it could not replace the satisfaction of developing my own understanding. The goal would shift from proving that I can produce every intermediate step myself to becoming capable of directing, evaluating, and taking responsibility for a complete piece of work.

I would want to be known beyond my professional achievements for integrity, generosity, curiosity, and the quality of the relationships I maintain. I would hope that colleagues remember me as someone who shared credit, explained difficult ideas patiently, kept promises, and treated people fairly when there was pressure or disagreement. These qualities are not made less important by automation. In fact, when routine production becomes cheap, trust and character may become more important because people will need to know whose judgment they can rely on.

I would still be willing to struggle for work that develops my understanding and serves a meaningful purpose, even when an agent could make the struggle unnecessary. I would read primary sources, debug difficult systems, speak with affected users, and revise an argument after criticism rather than accepting the first plausible answer. Some effort is valuable because it changes the person doing it. Learning a concept, building practical empathy, and making a careful decision cannot always be delegated without losing the experience that gives the result its meaning.

The skills that would still make me valuable are problem framing, communication, domain knowledge, statistical and logical reasoning, ethical judgment, and the ability to work with other people. I would also value taste: the ability to distinguish a technically valid answer from one that is useful, clear, maintainable, and appropriate for its audience. Agents can generate many alternatives, but someone still has to choose the right objective, define quality, notice missing context, and explain the trade-offs to people who are affected by the decision.

If my value were no longer determined mainly by what I could personally produce, I would define myself by my commitments and conduct. I would ask whether I am dependable, whether I make other people stronger, whether I stay honest when a shortcut is tempting, and whether my work reflects values I can defend. Productivity would remain useful, but it would be one instrument rather than the definition of a life. My identity would come from what I care about, what I take responsibility for, and how I respond when the correct choice is difficult.

Starting tomorrow, I would change my habits in several concrete ways. I would keep learning fundamentals instead of outsourcing all understanding to an agent; record important assumptions and decisions; verify numbers, citations, and claims before relying on them; and separate brainstorming from final judgment. I would also spend more time speaking directly with users and collaborators, because context and trust are easy to lose when work is mediated entirely by tools. Finally, I would reserve time for projects, relationships, and forms of learning that I choose for their meaning rather than their efficiency. That is how I would try to remain useful without making usefulness the only measure of who I am.
