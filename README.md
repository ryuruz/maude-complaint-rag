# maude-complaint-rag

Retrieval-augmented problem-code suggestion for medical device complaint reports (FDA MAUDE).

For a new complaint, the system retrieves similar past reports and asks an LLM to suggest problem codes, citing a past report for every code. It abstains when the evidence is insufficient.


## Data

- openFDA MAUDE, product code `GCJ` (laparoscopes), 2022–2025, ~22k reports
- Input: event description only (the manufacturer narrative is excluded to avoid label leakage)
- Labels: FDA device problem codes
- Time split: 2022–2024 as index/training, 2025 as test queries

## How it works

1. Dense retrieval (`bge-small-en-v1.5`) over past reports
2. Candidate codes from a kNN vote and a TF-IDF + logistic regression classifier
3. Evidence: top-3 similar reports + the most similar report for each candidate code
4. Claude Haiku returns codes with cited report IDs (structured output, validated, one retry)
5. Grounded codes are ordered by the classifier

## Results

Retrieval (5,827 queries): dense P@1 **0.532** vs BM25 0.481. Hybrid RRF gave no gain.

Code suggestion (200 queries, two samples):

| method | acc@1 | acc@3 | cites evidence |
|:--|--:|--:|:--:|
| kNN vote | 0.48–0.51 | 0.68–0.70 | yes |
| TF-IDF + LogReg | 0.57–0.60 | **0.78** | no |
| LLM + classifier ordering | **0.65–0.66** | 0.73–0.77 | yes |

- 95–97% of citations point to reports that actually carry the cited code
- 
## Key findings

- Prompt changes did not help; diversifying the evidence per candidate code did (acc@3 +9.5 pts).
- The LLM picks more specific codes than reporters use; ordering its grounded codes by the classifier fixed most top-1 errors.
- The ordering idea was re-tested on an unseen sample; the gain shrank from +5.5 to +3 pts.

## Limitations

- Near-synonym codes are scored as wrong (no partial credit)
- One device type; LLM evaluated on 200-query samples
- MAUDE reports are unverified and do not establish causation