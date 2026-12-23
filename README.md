# crowd-law

> **Status, December 23, 2026: working draft, not peer reviewed.** Done: the theorems, the forecast with one small model and with four search engines, and the living bank of 128 invented places. All marks were written down before the runs, and missed ones are listed in the paper. Still open: one big patch as a rival for the bank, a bank with real text, chat models that choose from long lists, and larger models.

**How many memories, skills or tools fit under one model before it mixes them up?** A guarantee, a forecast that needs no training, and a small living example.

Picture a large language model that never changes. Under it sleep many small sets of weights, one for each customer, project or place. A pattern in the model's own neurons is the doorbell: when a known context appears, one small set wakes up, helps, and goes on learning. When no bell rings, the model is its old self, bit for bit.

That can be built, and parts of it exist. The open question is how many fit. This project has four answers.

1. **A guarantee.** If every memory is judged on its own, the loudest bell wins, and new memories are of the same kind as the old ones, then twice as many rivals at worst square the true accuracy, and no doubling costs more than 25 points. 90% becomes at least 81%. That holds for every model. (For a fixed library of tools the promise is weaker: from half of it to all of it about 50 points can go. `library` calculates it.) The inequality is old, psychologists use it to study human memory; here it goes to work for the memories and tools of language models. It also holds for the usual scores of a search, the mean reciprocal rank and NDCG with one relevant text, as long as the list isn't cut off. The [proofs](docs/PROOF.md) are short.
2. **A forecast.** From 64 contexts and the frozen model alone you can calculate how often the right bell will win among 1,000. In our tests with Wikipedia paragraphs it missed the truth by 5.2 points (SmolLM2-135M) on average, and by 3.4 points when made from 256 contexts (second version; the first one, tested blind, missed by 6.3). It reads the scores and assumes that all questions share the shape of their loudest strangers. Without an assumption a small crowd says little about a large one: two made-up banks that agree to about one point at every size up to 64 can be right in 81% and in 8% of the cases among 1,024.
3. **A rule of thumb.** *Four times as many rivals halve the odds of a right choice.* 80% are odds of 4 to 1; four times as many rivals make it 2 to 1, that is 67%. We saw it in our ten doorbells and then in ten published curves of search engines: continued from 100,000 texts to 8.8 million, it was never off by more than 4.3 points (from 10,000 texts by up to 12). Models that learn a collection by heart fall faster in the end. It's an observation, not a promise. It says nothing about which of two systems will be ahead, and for faces the fall is known to be much gentler.
4. **A test.** If accuracy falls faster than the law allows, the assistant doesn't judge its tools one at a time, or the added tools are of another kind than the old ones. And if it calls *no tool at all* more often after tools were added, it doesn't judge them one at a time either: more tools can only make a judge of single tools less silent. So what else is in the list changes its judgment. That can be the length of the list or what its entries say; the law doesn't tell which. To find out, replace the added tools by empty entries of the same length and measure again.

## Use it

```
pip install numpy
python crowd.py floor 0.90 100 1000              # 90% with 100 memories: what is certain for 1,000?
python crowd.py floor 0.90 100 1000 --questions 100   # the same, if the 90% come from only 100 questions
python crowd.py library 0.95 20 200 --size 200   # the same inside a fixed library of 200 tools
python crowd.py range 0.95 20 0.92 40 200 --questions 1000 1000   # floor and ceiling from two measured sizes
python crowd.py rule 0.90 100 1000               # what usually happens, a rule of thumb
python crowd.py suspect 0.95 20 0.60 40 --questions 100 100   # can crowding explain a fall from 95% to 60%?
python crowd.py silent 0.093 0.516 --runs 250 250   # no tool called: 9% before, 52% after adding tools
python crowd.py forecast data/example_scores.csv 128 1024 4096   # what will really happen?
python crowd.py forecast data/example_scores.csv 1024 --list 8      # how often is the right one among the 8 loudest?
python crowd.py fit data/example_scores.csv 0.9 0.5              # how many fit?
```

```
with 1000 contexts at least 34.5%, if the new ones are of the same kind
with 1000 contexts at least 34.5%, if the new ones are of the same kind
but if the 90% were measured with 100 questions, the true value may be 83.6%, and then the promise is 16.4%
with 200 of the 200 contexts at least 47.6%
with 200 contexts between 59.9% and 93.4%, if the new ones are of the same kind (95% limits for the measured numbers)
with 1000 contexts about 74%, if four times as many rivals halve the odds (no promise; the floor is 34.5%)
a judge of single contexts keeps at least 90.0% at 40, measured 60.0%: 4.6 standard errors below, too steep: the contexts aren't judged one at a time, or the new ones are of another kind
more tools can only make a judge of single tools less silent; measured 9.3% before and 51.6% after (10.3 standard errors): so the rest of the list changes the judgment, by its length or by what it says
    128 contexts: 73% expected, error bar 6 points
   1024 contexts: 46% expected, error bar 10 points
   4096 contexts: 32% expected, error bar 10 points
   1024 contexts: 81% expected, error bar 6 points (right one among the 8 loudest)
90% right: up to about 24 contexts
50% right: up to about 730 contexts
```

`forecast` and `fit` read a square table: row = question, column = memory, the right memory on the diagonal, any score where larger means louder. 64 rows are a good start. The error bar comes from leaving out every memory once. The example table holds 64 paragraphs of Wikipedia, heard by layer 10 of SmolLM2-135M; measured with thousands of other paragraphs, the true values are 76%, 52% and 36%, and 90% and 50% are reached at 25 and 1,218 contexts.

Please mind the difference between `floor` and `library`. If your tools are a fixed set and you test random parts of it, only the second one holds. When every tool has one twin, half of the library works in half of the cases, and the whole library never.

## The whole idea in a few lines

```python
P_next = P_now ** ((later - 1) / (now - 1))      # guaranteed: at worst this many right choices
```

One question meets M - 1 strangers. If each of them is softer than the right bell with chance T, all of them are with chance T^(M-1). Averaging over the questions gives P(M). The average of squares is never smaller than the square of the average, and that's the law. No doubling can cost more than a quarter because u - u² is never larger than ¼.

## Results

**The forecast.** Share of right choices among 1,024 paragraphs of Wikipedia, mean over five layers and two kinds of questions. The error is the average miss of a single draw of 64 contexts.

| model | true share, lowest to highest | error, from 64 | error, from 256 | bell curve per question, from 64 |
|---|---|---|---|---|
| SmolLM2-135M | 42% to 70% | 5.2 points | 3.4 points | 20.5 points |

**Search engines that people use.** The same forecast, letter for letter, for keyword search and three small public embedding models. Whole paragraphs of Wikipedia, questions written by people. In brackets: the average miss of a single draw of 64.

| engine | right among 1,024 | forecast from 64 | right among 4,096 | forecast from 64 |
|---|---|---|---|---|
| keyword search (BM25) | 86.4% | 86.8% (3.3 points) | 76.7% | 79.5% (5.3 points) |
| all-MiniLM-L6-v2 | 83.8% | 82.7% (4.0 points) | 70.0% | 70.4% (5.9 points) |
| bge-small-en-v1.5 | 86.3% | 84.8% (3.6 points) | 75.0% | 74.1% (5.0 points) |
| e5-small-v2 | 93.2% | 91.2% (2.8 points) | 85.1% | 82.9% (4.5 points) |

So 64 of your own documents, with one question for each, are enough for a first look at a collection of thousands. The forecast also names the better one of two engines in 88% of the draws, a plain count of the right answers among the same 64 in 76%. If thousands of documents already exist, measure instead: that takes only seconds.

**The living bank.** 128 made-up places, each described by three texts, all 384 texts in random order. Nobody says which place a text is about. Share of right answers afterwards:

| | SmolLM2-135M, name given | SmolLM2-135M, no name |
|---|---|---|
| frozen model alone | 0.6% | 0.5% |
| **the loudest bell wakes its patch** | 86% | 43% |
| forecast from the first 32 patches | 87% | 47% |
| text of the loudest bell put in front of the question | 73% | 38% |

**Getting better.** After one, two and three texts about its place a patch answers 80%, 90% and 93% of the questions. Reading the first text three times gives only 82%.

**Bells under bells.** Under every big bell (a mean over words) hang small ones, one per word. Only the 16 loudest big bells get a second, closer hearing. Without the name the right place is then found in 63% instead of 45% of the cases. With big bells alone only about 40 patches would fit at that accuracy, instead of 176. With the name it stays at 95%. How long the short list must be can be calculated beforehand (`forecast ... --list`).

## What it can't do

- New memories must be of the same kind as the old ones. If somebody adds a twin for every tool, no law and no forecast helps.
- The forecast was tested with SmolLM2-135M, on Wikipedia paragraphs and tools, and with four search engines. At the last layer we tried it is a few points too low.
- The places of the living example are made up by a program, with eight facts each. Real projects are messier.
- The law is about judging one memory at a time. A chat model that reads the whole list can do better or worse. That's what `suspect` is for.
- Our doorbell isn't the best one. If a question doesn't name its place, plain keyword search (BM25) over the stored texts finds the right patch in 67% of the cases, the doorbell in 45%. The law and the forecast hold for both, for keyword search as long as its word weights are fixed; for a real system take the better bell.
- A doorbell is only quiet for the kind of question that set its level. Ours was set with questions about encyclopedia articles, and 43% of the requests to an assistant woke a patch.

## Repeat it

```
python tests/test_crowd.py                       # tries to break the laws, a few seconds
pip install torch transformers
python living/bank_demo.py                       # eight made-up places, about five minutes on a laptop
```

`exam/` has the marks that were written down before each run, and the programs of the exams. `results/` has every number of the paper.

## Paper

[How Many Sleeping Patches Fit Under One Model? A Crowd Law for Doorbells](paper/crowd-law.pdf), draft for review, not submitted.

## License

Programs: Apache 2.0. Texts, figures, paper and results: CC BY 4.0. See NOTICE for the sources.
