# Weight-space methods on two NCM tasks

5 December 2026

HazyResearch evaluates XSum news summarization, WMT14 German-to-English translation, three levels of Sudoku, and unconditional text generation on LM1B, TinyStories and OpenWebText. We chose two different demands on a program: generate a complete English sentence from an article, and fill a board under constraints. We use Qwen and our own authored program. NCM provided the benchmark choices, Sudoku files and scoring conventions. [Repository at the inspected revision](https://github.com/HazyResearch/ncm/tree/af2cf6f63d4b4a1f8b0906a16388d6753f240992) · [Official metric code](https://github.com/HazyResearch/ncm/blob/af2cf6f63d4b4a1f8b0906a16388d6753f240992/scripts/eval_merge.py)

## XSum news summarization

Can a weight edit that helped on short classification answers also help when every output token matters? We sampled 128 training articles, 32 validation articles and 160 test articles without replacement from the corresponding official XSum splits. The sampled IDs and normalized document hashes were disjoint. Text and untruncated references came from EdinburghNLP's published Parquet files. NCM evaluates 11,334 test articles with a different tokenizer and model. Our pilot supports within-sample comparisons. [Official XSum snapshot](https://huggingface.co/datasets/EdinburghNLP/xsum/tree/7d4d486c2f8ef850b1a11aead99b894ff3dd7da9) · [NCM XSum configuration](https://github.com/HazyResearch/ncm/blob/af2cf6f63d4b4a1f8b0906a16388d6753f240992/config/eval/xsum.yaml)

Qwen2.5-1.5B-Instruct sees the first 512 Qwen article tokens and a request for one sentence. Greedy generation stops at EOS or 64 new tokens. Fitting observes Qwen's final hidden states while supplying reference prefixes on train articles. A vocabulary direction compares observed next-token counts with the counts Qwen predicts. We smooth each count by two, take the log ratio and clip it to ±3. The constant control adds this direction to the output scores at every step. The fitted version learns how much to add from the current hidden state, using a ridge-regularized quadratic approximation to next-token loss. For hidden state h, the correction is s × (1 + h·k) × d. This is an intercept and a rank-one output-weight change, applied in factored form. The extension to open vocabulary learns the direction from train references. It differs from the earlier two-letter edit. Each intervention selects its strength from 0.5 and 1 by mean validation ROUGE-L. Prompt and decoding settings stay fixed. Lead sentence uses the article's first sentence or first line. All arms receive the same complete references and stemmed ROUGE-1/2/L F1 scoring.

| XSum, 160 held-out articles | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Article lead | 16.78 | 1.76 | 12.04 |
| Prompted Qwen | 27.49 | 7.13 | 20.13 |
| Constant vocabulary adjustment | 27.48 | 7.15 | 20.08 |
| Fitted rank-one edit | 26.83 | 6.74 | 20.16 |

The fit used 3,464 reference-token positions. Validation selected strength 0.5 for both interventions. The fitted edit changed 159 of 160 generated strings, yet its paired ROUGE-L difference from intact Qwen was +0.03 (95% article-bootstrap interval −1.10 to +1.13). ROUGE-1 and ROUGE-2 differences were −0.66 and −0.39. This pilot establishes that the edit affects open-ended generation. It gives no clear average quality gain on the measured overlap metrics.

On the first sampled article (ID 36101502), prompted Qwen identified the singer as Laura Marling. The reference names Laura Mvula. The edit got her name right and focused its summary on stage fright, while the reference foregrounds her upcoming performance. This illustrates how entity accuracy and choice of main event can move independently. A systematic factuality evaluation would require additional judgments. [Scores, outputs and paired intervals](../results/xsum_rank_one/report.json) · [Runner](../examples/xsum_rank_one.py)

## Sudoku as a standalone authored program

We scored every released board exactly once, with 2,000 in each difficulty. A fixed 27 × 81 binary matrix assigns each cell to its row, column and box. Multiplication aggregates which digits are present in each unit and sends exclusions back to its cells. The first channel fills a cell if it has one legal digit. The second counts legal positions for each digit in each unit and fills a digit if it has only one possible position. Both channels repeat until they reach a fixed point. All weights encode known Sudoku rules. The program uses zero training boards and makes no guesses. A separate baseline uses conventional minimum-remaining-values backtracking. [Released boards and solutions](https://huggingface.co/datasets/hazyresearch/ncm-datasets/tree/6580ba41a4b0a976dde876fbe84d25327617b0e6/sudoku)

| Exact reference boards solved | Easy | Medium | Hard |
|---|---:|---:|---:|
| Cell rule alone | 96.60% | 76.15% | 26.90% |
| Both authored channels | 99.90% | 98.80% | 85.45% |
| Conventional search | 100% | 100% | 100% |

On hard puzzles the second channel added 1,171 complete solutions. The composed program correctly filled 90.89% of initially blank cells on hard boards. All its filled digits agreed with the references across the three levels. Failures were unfinished boards. Search solved all 6,000 exactly. This measures the contribution of a known rule in an authored weight program. It makes no claim that a model learned Sudoku, or that matrix-based rules improve on a specialist solver. [Per-level results](../results/ncm_sudoku/report.json) · [Runner](../examples/ncm_sudoku.py)

## Reproduction

Use the repository research environment with the local Qwen checkpoint and rouge-score 0.1.2. The summary report records the model revision, sampled article IDs, generated outputs, validation choices and paired article-bootstrap intervals. The Sudoku report includes input-file hashes and masks identifying solved boards.

```powershell
hf download EdinburghNLP/xsum --repo-type dataset --revision 7d4d486c2f8ef850b1a11aead99b894ff3dd7da9 --include "data/*.parquet" --local-dir artifacts/xsum
hf download hazyresearch/ncm-datasets --repo-type dataset --revision 6580ba41a4b0a976dde876fbe84d25327617b0e6 --include "sudoku/*/*.pickle" --local-dir artifacts/ncm-data
python -m examples.xsum_rank_one
python -m examples.ncm_sudoku
```
