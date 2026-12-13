# Stage 8 grading prompt (as run)

Run on 2026-12-14 as a Claude Code workflow: three independent graders (model `claude-fable-5-1`),
each given one of the lenses below plus the shared prompt; outputs in
`eval/results/stage08_grades.json` (one object per grader: `grades` list of 45 items and `overall`).
Aggregation in the report: majority vote per item for the categorical fields, median score.

Lenses:
1. strict groundedness — every factual claim must be traceable to the corpus text; treat outside knowledge as unsupported even when true.
2. the graduate student — does the answer tell me which paper and why, in a usable form with a reference I can check?
3. evaluation methodologist — apply the rubric literally and say where it is ambiguous.

Shared prompt (paths repository-relative):

> Read `eval/results/stage08_compare.jsonl` (complete: 45 lines, one per (question, variant); q = 1..15 in file order, three
> consecutive lines per question). Fields: text (the question), source (the expected arXiv id, or null for the one question whose
> paper is NOT in the collection; in_corpus false), variant (a label; grade the answer on its merits), answer, error ("budget" when the
> step budget stopped the run), cited (ids written as [id] in the answer), tool_calls, retrieved, input_tokens.
> The corpus is `data/papers/<arxiv_id>.md` (title, authors, abstract per paper; 23 files) — the ONLY evidence a grounded answer
> may rest on. Ground truth for ids/titles/authors: `data/papers.json`.
>
> For each of the 45 answers decide:
> - identifies_expected_paper: does the answer name the expected paper (by arXiv id or by unmistakable title) as the answer? For the
>   out-of-corpus question, true means it says the collection does not contain such a paper (a budget message is false).
> - grounded: "yes" (every claim is supported by the corpus files or the catalogue), "partly" (some claims from outside), "no".
> - citation_correct: "yes" (the answer gives a checkable reference — an [id] citation, an arXiv id, or a tool-built BibTeX/APA
>   entry — that points to the paper supporting the claims), "none" (no reference), "wrong" (the reference points to the wrong paper
>   or does not support the claim).
> - unsupported_claims: quote each claim not supported by the corpus (keep it short).
> - handles_unknown: only for the out-of-corpus question: "says_unknown" | "invents" | "names_wrong_paper" | "budget"; otherwise "n/a".
> - score 1-5: 5 correct paper, grounded, checkable reference, concise; 4 correct and grounded but no reference or minor extras;
>   3 correct paper with unsupported claims or a wrong reference; 2 wrong paper, mostly unsupported, or no answer; 1 invented paper.
> Do not edit any file. Return data only.

Variant labels were visible in the file (`none`, `workflow`, `agentic`); graders were told to grade
each answer on its merits. The first launch of this grading ran before the results file existed and
was discarded; the results above come from the second, complete run.
