# Marks, written down before the runs

Practice data (looked at freely, never reported as results): SQuAD paragraphs of articles whose number is divisible by 4, read by SmolLM2-135M; made-up worlds of seed 77.

## Part C: a list of tools in the text of a chat model (written 2026-12-22 17:50, before any chat model larger than a 135M smoke test had seen a list)

What the law says. If the assistant judged every tool on its own and took the best one, then with N = 199 tools in the pool and rivals drawn at random
the accuracies would have to obey P(M2) >= phi(P(M1)), phi = the convex broken line through the points (C(198-r, M1-1)/C(198, M1-1), C(198-r, M2-1)/C(198, M2-1)), r = 0, 1, 2, ...
(the crowd law for a finite pool; for a large pool it reads P(2M-1) >= P(M)^2). 400 questions, every tool about twice, rivals 1, 2, 4, 8, 16, 32, 64. Errors: bootstrap over tools.

- C1, decision rule, no expectation: a model "falls faster than a crowd can explain" if P(M2) is below phi(P(M1)) by more than 2 standard errors for at least one doubling of the rivals. Every model is reported, whatever comes out.
- C2, expectation: reading a long list hurts by itself. With the same 9 tools allowed, showing all 65 costs at least 3 points compared with showing only the 9, in most of the models tested.
- C3, expectation: the tournament (8 small lists, then the winners) is better than the one list of 65 in most of the models tested. (For an assistant that judges every tool on its own, both would be exactly equal.)

## Part A: how many doorbells fit? (written 2026-12-22 17:56, before any score between exam articles had been computed)

Device, fixed on practice articles: mean state of one layer over the first 63 heard tokens, every neuron on the same scale (center and scale from the practice articles of the same model), cosine, the loudest bell rings.
Bell = tokens 0 to 63 of a paragraph. Asked with "text" = tokens 64 to 127 of the same paragraph (read separately), or "question" = one human-written question about the paragraph.
Exam = SQuAD articles whose number is not divisible by 4. Conditions: 5 layers x 2 kinds = 10 per model; models SmolLM2-135M (8,192 paragraphs read) and Qwen2.5-0.5B (as many as the evening allows, at least 4,096; it was never looked at before).
Forecast "pooled tail": take K = 64 contexts, standardize every question's 63 stranger scores, put all 64 x 63 in one bag, p = share of the bag at least as high as the right score, forecast = mean of (1-p)^(M-1). Nothing is fitted. 200 random draws of 64.
Truth = exact mean over all crowds of M contexts from the exam pool.

- A1: at M = 1,024 the mean forecast is within 5 points of the truth in at least 8 of the 10 conditions, for each model.
- A2: a single draw of 64 contexts misses the truth at M = 1,024 by at most 8 points on average, in at least 8 of 10 conditions, for each model.
- A3: averaged over the conditions this error is smaller than that of each of the four alternatives (bell curve per question; kernel per question; logistic curve in ln M; straight line in ln M), and at most 60% of the error of the two fitted curves.
- A4: at M = 4,096 (or the largest M the pool of the model allows, if smaller) the mean forecast is within 10 points in at least 8 of 10 conditions.
- A5: "the next doubling costs at most twice the last one": the floor computed from the true values at M/2 and M lies below the truth at 2M in every case (theorem, so this only checks the program) and by at most 7 points (this is the claim: the floor is useful).
- A6: at the second listening layer, 128 mapped neurons keep at least 90% and 64 mapped neurons at least 75% of the right rings of all neurons at M = 1,024, and 64 mapped ones beat 64 random ones.

## Part A2: skills and tools as contexts (same time)

Bell of a class = mean state of 8 example requests; asked with other requests of the class. Sets: CLINC150 (150 intents) and MetaTool (199 tools). The map (center, scale) is the one made on encyclopedia questions; nothing is adapted to tools.
Forecast from 32 random classes to all 150 or 199. 200 draws.
- A7: mean forecast within 6 points of the truth in at least 4 of the 5 layers, for each set and model.

## Part B: the living bank (written 2026-12-22 18:14, before any text of the exam worlds had been read)

128 made-up places (32 kinds, 4 siblings each; seed 2026), every one described by 3 texts in different words, 384 texts in one random order. Nobody tells the system which place a text is about, or that a place is new.
Fixed on practice places (seeds 77 and 78): bells listen at layer 5 of 30 (Qwen2.5-0.5B: layer 4 of 24), whole text, all neurons on the same scale; a text counts as known if a bell is louder than the level that at most 1% of new practice places reached;
patches of rank 4 on the MLP matrices of the upper half; 16 small steps per text, every step with the sentences in a new order. Questions: 8 facts per place, asked once with the name of the place in the question and once with only two pieces of its scenery ("without name").
Right = greedy writing gives exactly the stored answer. Models: SmolLM2-135M, and Qwen2.5-0.5B, which had never been looked at.

- B1: at most 2% of the texts wake a wrong patch, and at most 165 patches are born for the 128 places.
- B2: for unrelated encyclopedia paragraphs (exam articles) and unrelated questions at most 2% wake a patch; whenever nobody is awake, every output number is identical, bit for bit, to that of an untouched copy of the model (512 paragraphs and 512 questions).
- B3: right answers over all places: at least 70% with the name, at least 30% without.
- B4: the forecast made from the first 32 patches (bells from the frozen model; worth of a right and of a wrong patch measured on these 32) is within 6 points of the right answers in the full bank, for both kinds of questions.
- B5: the bank gives at least twice as many right answers (with name) as one patch of the same size that read the same texts in the same order, and more than one patch of 16 times the size. A single large patch that may re-read all old texts is reported without an expectation.
- B6: 32 places change their password and a new text about each arrives. At least 90% of these texts wake the right patch without being told; then the new password is given in at least 70% of the cases and the old one in at most 10% (right patch awake, both kinds of questions); no patch that was not woken changes by a single bit.

## Part A8: a second forecast (written 2026-12-22 18:31, after exam 1 on SmolLM2-135M, before this method had touched any exam article of any model)

Why: exam 1 passed its marks, but its own table shows that the first forecast is right at 64 contexts because two errors cancel. With 16 contexts it is far too high, with 256 it is too low (question types with light and heavy tails share one bag). A forecast that gets worse with more data is not good enough.
Second forecast, chosen on practice articles only (pilot15.py, pilot16.py): every question keeps its own level and spread, taken from its 1.5*sqrt(K) loudest strangers (level = the next loudest one, spread = mean excess above it);
only the shape comes from the common bag of these excesses, and beyond the bag's top 10% the tail continues as an exponential. Right scores below the own level: plain counting. (Water engineers do the same with floods of many rivers.)

- A8a: on the exam articles, averaged over the 10 conditions, the mean absolute error of one draw at M = 1,024 falls from K = 16 to 64 to 256 contexts, for each model.
- A8b: at K = 64 it is at most 7 points and not larger than that of the first forecast plus half a point; at K = 256 it is at most 4 points and smaller than that of the first forecast; for each model.
- A8c: at K = 64 the mean forecast for M = 1,024 is within 6 points of the truth in at least 8 of 10 conditions, for each model.
Qwen2.5-0.5B is the cleaner test: nothing of it had been looked at. For SmolLM2-135M the exam articles were the same as in exam 1.

Addition to B4 (2026-12-22 18:31, before the exam run of the bank): "the forecast" means the second forecast of part A8, applied to the first 32 patches; the first forecast is reported next to it.

Addition to part C (2026-12-22 19:00, before any answer of a chat model had been seen):
- C4, no expectation: comebacks. The lists are nested, so a judge who looks at one tool at a time and takes the best can never lose with a short list and win with a longer one that contains it. We report the share of the questions with such a comeback, and the share of the lost questions that come back at the next size. Every comeback shows directly that the list as a whole changes the judgment.
- C5, decision rule, no expectation: all lengths at once (added 2026-12-22 19:18, still before any answer; the idea comes from Kellen et al. 2021, who test human memory with the complete system). Seven accuracies can come from a judge of single tools only if they are a mixture of the curves P_r, r = 0 to 198. Measure: the smallest possible largest gap between the seven measured accuracies and such a mixture. Compared with 400 simulated runs of the best mixture (nested lists, same number of requests): "no crowd fits" if fewer than 5% of the simulated gaps are as large.

Addition to B5 (2026-12-22 19:22, before the bank's exam answers existed): the chip test on 4 practice places of Qwen2.5-0.5B showed that a single patch of 16 times the size explodes at the learning rate that was chosen for the tiny patches (loss 4.8, then 11.9). B5 is graded as written above. For fairness ones.py also gives every single patch three learning rates (the bank's, a quarter, a sixteenth) and the paper reports the best of them, chosen on the exam itself, in favor of the single patch.
- C6, no expectation: the way out "none" (added 2026-12-22 19:30, before any answer; the idea comes from two published tables that I read at 19:29: with more skills in the library, agents load no skill at all more and more often, arXiv 2605.24050 table 10 and 2610.18522 tables 14 to 16). Same lists of 2, 5, 17 and 65 tools, the right tool always among them, but "none" is allowed. A judge who looks at one tool at a time against a fixed bar can't say "none" more often when tools are added, however similar they are. We report the share of "none" for each length; "silence grows" if the share at 65 is higher than at 2 by more than 2 standard errors (paired over questions).

Addition to parts A and A8 (2026-12-22 19:39, before this model had read a single text for this work): a third and much bigger model, SmolLM3-3B (3 billion weights, 16-bit, layers 6, 12, 18, 24, 30 of 36, 4,096 paragraphs read, so the pool allows at most M = 2,048). Same recipe, nothing is chosen on it, same marks A1 to A6 and A8a to A8c.

Note on the exam run of part B (2026-12-22 19:58): the graphics chip hung after text 376 of 384 (19:25). The last eight texts and all questions ran on the processor from the saved patches (from 19:53 on). Nothing else was changed.

**Outcome of part B so far (graded 22:42; `results/living_exam_bells.json`, `living_exam_silence.json`, `living_exam_result.json`, `learn_exam_result.json`).** B1 missed: no text woke a wrong patch, but 176 patches were born, 165 were allowed. B2 met. B3 met: 85.7% right answers with the name, 43.1% without. B4 met: calculated from the first 32 patches were 86.8% and 46.8%. B7 met. B5 (single patches), B6 (news) and the text in front of the question wait for their runs.

Part B7 (2026-12-22 20:04, asked for by a first reader; written before the run, but after I had seen in the exam of the bank that patches which had read 1, 2 or 3 texts answer 77, 91 and 93% right): does a small patch get better with every text it reads? learn.py: every place gets one patch, woken by hand, that reads the place's three texts one after another; for comparison it reads the first text three times, with the same number of steps.
- B7: after three texts at least 5 points more right answers than after one (both kinds of questions together), and more than after reading the first text three times.

Change to part C (2026-12-22 20:18, before any chat model had answered a question of the exam): 200 questions instead of 400, every tool once, because the graphics chip has less time than planned. Models: Qwen3-0.6B, and Qwen3-4B if there is time; SmolLM3-3B is dropped here.

Contexts under contexts, first design (2026-12-22 20:27): dropped after practice, no exam. A parent patch per kind of place, awake between layer 5 and 15 (stack.py): on 128 practice places (seed 79) the whole stack found the right place in 93.5% (with name) and 44.9% (without) of the cases, the plain flat row of bells in 96.1% and 45.1%; among the four siblings the awake parent 62.7%, the sleeping model 63.6% (without name).
Second design, "a second look" (second.py): the K loudest patches wake up one after another, each reads the question with its own weights, and the least surprised one stays awake. Decided before any result: the surprise is counted as the difference to the sleeping model on the same question, so that a patch that makes every text likely has no advantage. Practice (places with other seeds) decides about K and the exact score; then marks (Part D), then the exam on the bank of part B.

## Part D: a second look (2026-12-22 20:36, before any patch of the exam bank had read a question for this purpose)

What practice said (32 other places, seed 80, 41 patches, 512 questions). The rule that was fixed first, the plain sum of the surprise minus that of the sleeping model, fails: with 4 candidates 54.7% right places without a name (the loudest bell alone 55.5%) and 60.5% with it (97.7%). A few words with a huge loss decide everything, and most questions with a name don't need a second look at all. So on practice I chose bounded votes:
- Only if the loudest bell leads the second loudest by less than 0.05, the 8 loudest patches wake up.
- Every word of the question is a vote: loss with the patch minus loss of the sleeping model, cut off at -3 and +1. The votes are summed, 20 times the loudness of the patch's bell is subtracted, the smallest sum wins.
On practice: right places 62.1% instead of 55.5% without a name, 95.7% instead of 97.7% with it; right answers 59.0% instead of 50.8% and 87.1% instead of 88.3%. A perfect listener would find 82.4% of the places without a name. The four loudest texts in front of the question give 28.1% and 48.0% right answers.

Marks for the exam, on the bank of part B (128 places, 176 patches, 2,048 questions), with exactly this rule:
- D1: without a name, the right place is found at least 4 points more often than by the loudest bell, and the gain is more than 2 standard errors (over places).
- D2: with the name, at most 2 points less often.
- D3: without a name, right answers rise by at least 4 points.
- D4: more right answers than with the four loudest texts put in front of the question, with and without the name.

What came out (20:39, `results/second_exam.json`): D1 met (+4.3 points, standard error 1.3), D3 met (+4.8), D4 met, D2 missed (-5.6 points with the name, 2 were allowed). It helps where the bell is unsure and harms where it is sure. Depth isn't shown in this form.

## Part E: small bells under the big bell (2026-12-22 21:00, before any text or question of the exam bank had been compared word by word)

Built after the second look had failed in the exam (Part D), tuned only on practice places. The idea: a big bell is a mean over words, and a mean forgets which words they were. Fixed now:
- Under every big bell hang small bells, one for each word (token) of the openings that the patch has read: the same 576 neurons of layer 5, not averaged. Center and scale of the neurons come from the words of all openings in the bank.
- The question rings the big bells. Under the 16 loudest the small ones are heard: for every word of the question the best cosine under each patch. A word that finds a good match everywhere says nothing. So a word counts by the square of what its best match has over the mean best match under the first 32 patches (nothing if it is below that mean). The largest sum wins.
- Nothing is trained. No text is read again. The patches stay as they are.

Practice said: 32 places (seed 80, 41 patches): right places 69.5% instead of 55.5% without a name, 98.4% instead of 97.7% with it; right answers 63.7% instead of 50.8% and 89.1% instead of 88.3%. 128 places (seed 79, 183 patches, no patches trained): 64.2% instead of 44.0% (gain 20.1, standard error 2.2) and 94.6% both. One long row of all small bells: 66.4% and 94.4%; calculated from the first 32 patches: 65.5% and 92.2%. Looked at on practice and not chosen: the plain sum of the best matches (57.7% and 93.8% with 8 candidates), powers 1, 1.5 and 3 instead of the square (all within 3 points), 8 candidates (60.6% and 94.6%), layers 1 to 3.

Marks for the exam, on the bank of part B (128 places, 176 patches, 2,048 questions), with exactly this rule:
- E1: without a name, the right place is found at least 12 points more often than by the loudest big bell alone (45.2%), and the gain is more than 2 standard errors (over places).
- E2: with the name, at most 2 points less often (95.4%).
- E3: without a name, right answers rise by at least 10 points (43.1%).
- E4: for one long row of all small bells, the second forecast from the first 32 patches is within 6 points of the truth for all 176 patches, with and without the name.
A perfect listener would find 81.6% of the exam places without a name.

**Outcome (exam run 21:36 to 21:38, graded 21:39, `results/fine_exam.json`): all four marks met.** E1: 63.5% instead of 45.2% of the places without a name (+18.3 points, standard error 2.0). E2: 94.8% instead of 95.4% with the name (-0.6, standard error 1.0). E3: right answers without a name 59.7% instead of 43.1% (+16.6, standard error 1.9); with the name 85.4% instead of 85.7%. E4: one long row of all small bells, calculated from the first 32 patches: 68.4% and 92.1%, true for all 176: 66.6% and 94.7%. For comparison (no mark): keyword search over the texts that every patch has read finds 67.2% without and 91.0% with a name, and its patches answer 62.1% and 82.6% right; if a name is looked up first, 89.6%.

## Part F: do law and forecast hold for search engines that people use? (written 2026-12-22 21:09, before any of the four engines below had been asked with whole paragraphs or with tools, and before any forecast for any of them had been made)

Known at this time: keyword search over the first 64 tokens of the paragraphs, with word weights from the whole pool, is right among 1,024 in 81.8% of the questions (a strict reader found it, my own program confirmed it a minute ago). Nothing else.

Engines, fixed beforehand: (1) keyword search, BM25 with k1 = 1.2 and b = 0.75, word weights and mean length taken from the 2,125 practice paragraphs (for store b from their first 64 tokens), so that every paragraph is judged on its own; (2) all-MiniLM-L6-v2, mean over tokens; (3) bge-small-en-v1.5, first token, questions with the instruction of the model card; (4) e5-small-v2, mean over tokens, with "query: " and "passage: ". The score of an embedding is the cosine. Texts are cut after 256 word pieces.

Stores: (a) the 6,067 exam paragraphs of part A, whole; (b) their first 64 tokens as in part A; both asked with the first question that people wrote about the paragraph; (c) the 199 tools of MetaTool, stored as their short descriptions, asked with up to 20 requests per tool.

Forecast: the second forecast of part A8, letter for letter (c = 1.5, end of the bag 0.1). From 64 paragraphs and one question each, 200 random draws. No constant is adapted, no practice run is made with these engines.

- F1: for (a) and (b), eight cases: the mean forecast from 64 for 1,024 lies within 6 points of the truth in at least 7 of 8.
- F2: a single forecast from 64 misses the truth at 1,024 by at most 6 points on average over the eight cases, and by less than the kernel method and the bell curves do.
- F3: at 4,096, sixty-four times as many: by at most 7 points on average.
- F4: tools: from 64 of the 199 (one request each) to all 199: the mean forecast lies within 6 points of the truth for at least 3 of the 4 engines.
- F5: which engine will be better? For every pair of engines on (a) and on (b) whose truths at 4,096 differ by at least 3 points: from the same 64 paragraphs and questions the forecast names the better engine more often than the plain count of right answers among the 64 does (a tie counts one half), on average over the pairs by at least 5 points.
- Reported without an expectation: the floor of Theorem 1 from the truth at 128; the sizes at which 90% and 50% are reached; for keyword search the same with word weights taken from the crowd itself (random crowds), because that is what most programs do.
(Added before any run: if the twelve loudest strangers of a question all score the same, which can happen with keyword search, the question adds nothing to the common bag.)

Keyword search as the doorbell of the living bank (2026-12-22 21:13, wish of a strict reader; reported without an expectation): BM25 with one document per patch (all texts that this patch has read), k1 = 1.2, b = 0.75. Known when this was written: it finds the right place in 91.0% (with the name) and 67.2% (without); the big bells 95.4% and 45.2%. Not known: the answers of the patches that it wakes. fine_ask.py asks them together with those of part E.

C7, no expectation (added 2026-12-22 21:17, before any chat model had answered a question; wish of a strict reader, after the experiment of arXiv 2610.18522 with masked skills): is it the length of the list or what the other entries say? The same nine tools may be picked in three lists: the nine alone; the nine and 56 empty entries, each as long as the real one it replaces ("slot_01: empty empty ..."); the nine and 56 real ones. The first difference is the price of the length, the second the price of what the others say.
- F6 (added 21:42, before any of the four engines had been run; systems.py had not been started yet). A rule of thumb that we found today on known curves: **four times as many rivals halve the odds of a right choice**, in other words P(M) is close to 1/(1 + sqrt((M-1)/K)) with one number K per bell. In the ten conditions of exam 1 it stays within 3.5 points of the truth at 16, 64, 256, 1,024 and 4,096 contexts (K by least squares), and for keyword search over the first 63 tokens within 4.2 points at 128, 1,024 and 4,096 and 6,067. Bell curves give the same slope if the right scores of different questions are spread as widely as the scores of strangers. Marks, for the four engines on both stores of paragraphs (8 cases): (a) with K by least squares at the same five sizes the rule stays within 5 points in at least 7 of 8; (b) continued from the true share at 256, it hits the truth within 4 points at 1,024 and within 7 points at 4,096 in at least 6 of 8.
- F7 (added 2026-12-22 22:12, wish of a strict reader; none of the three embedding engines has been asked anything yet, and the program for them hasn't been started). The simplest rival: **one count, continued by the square root.** Of the 64 paragraphs of a draw c are found (each question judged among these 64 only); p = (c + 1/2) / 65, and the forecast for M is o / (1 + o) with o = p / (1 - p) * sqrt(63 / (M - 1)). And the **mean of both** (this and the second forecast). Known: for keyword search the strict reader has calculated truth and second forecast at 21:30 (whole paragraphs: truth 86.4 and 76.7 at 1,024 and 4,096, one draw misses by 3.5 and 5.4; first 64 tokens: 81.9 and 74.0, misses 4.1 and 4.9), so keyword search doesn't count for these marks. On the ten curves of exam 1, where the square root was found, the reader's program gives the one count a miss of 13.8, 7.3 and 3.0 points at 1,024 from 16, 64 and 256 contexts (second forecast: 12.7, 5.2, 3.4), and the mean of both 2.4 from 256. Marks, on average over the six cases (three embedding engines, two stores), from 64 paragraphs: (a) the second forecast misses the truth by less than the one count does, at 1,024 and at 4,096; (b) the mean of both misses it by less than each of the two alone, at 1,024.

## Part G: a bank for real text (written 2026-12-22 21:51, before any practice run with this program; until now there was only a smoke test with 4 practice paragraphs and one training step)

Why: the places of Part B are invented. Here the contexts are 256 paragraphs of Wikipedia (SQuAD, exam articles, at most 1,100 characters), and the questions are written by people, two for each paragraph. `real.py`, `real.sh`.
- One patch per paragraph (rank 4, layers 15 to 29 of SmolLM2-135M, as in Part B), trained on this paragraph alone. No other model helps, and nobody sees an exam question before the end.
- Four settings are tried on 32 practice paragraphs from other articles: 16 steps at rate 0.01 with the text alone; 16 steps at 0.01, 32 at 0.01 and 32 at 0.005 with "quiz": in half of the steps the patch reads questions that a few lines of code make from the paragraph's own sentences (one name, number or long word is replaced by "what" and becomes the answer). The setting whose patch, woken by hand, makes the right answers of the practice questions most probable (nats per token) is used in the exam. Nothing else is chosen.
- Bells: those of exam 1, layer 5, mean over the first 63 tokens, center and scales from the practice articles. For comparison keyword search (BM25, word weights from the practice articles).
- Measured for every question: is the answer that the model writes exactly the right one, and how much more probable does the right answer become, in nats per token, compared with the model alone. Standard errors over paragraphs.

Marks:
- G1: from the first 32 paragraphs, the second forecast says how often the right bell is the loudest among 64, 128 and 256; mean error at most 7 points.
- G2: the gain of the whole bank of 256 in nats per token, calculated from the first 32 paragraphs (share of right bells times the worth of the right patch, plus the rest times the worth of the loudest wrong one), is within 25% of the measured gain.
- G3: with the loudest bell's patch awake the right answers are more probable than for the model alone, by more than 5 standard errors.
- G4: with the text that keyword search finds in front of the question, its patch awake adds something: more than 2 standard errors over the text alone, and more than 2 over the same text with a stranger's patch awake (so that it isn't only the habit of answering questions).
- G5, an expectation against the bank: the text in front beats the patch (both found by keyword search) by more than 2 standard errors.

## Outcomes added on December 23, 2026

(The "strict reader" in this file was an automated review of our own draft, not a person. All times are from our own computer. Nobody outside can check them, so please read them as our word.)

**Part B6, news (`results/living_exam_news.json`): missed.** The loudest bell was the right one for all 32 new texts, but only 24 of them passed the threshold (75%, 90% were promised). The new password came in 62.5% of the cases with the name and 78.1% without (70% were promised), the old one in 25.0% and 15.6% (at most 10% were allowed). No patch that was not woken changed.

**The text in front of the question (reported without a mark).** Text of the loudest bell: 73.0% right answers with the name, 37.9% without. Right text put there by hand: 76.1% and 75.2%.

**Part F, search engines (`results/systems_*.json`), run at 08:24.** F1 met: 8 of 8. F2 met: 3.3 points, kernel method 5.8, bell curves 8.5. (The program itself printed "no result" for the two rivals and so "missed": in 3 of 200 draws of keyword search all strangers of a question score the same, and both rivals divide by zero. `f2_ties.py`, written after the run, counts such a question as won or lost outright.) F3 met: 4.9 points. F4 met: 4 of 4. F5 met: 87.5% against 75.7%, ten pairs. F6 met: (a) 8 of 8, (b) 7 of 8. F7: the first half met (3.2 against 5.3 points at 1,024, 4.8 against 8.8 at 4,096), the second half missed (the mean of both misses by 3.6 points, the second forecast alone by 3.2).

**Not run yet:** B5 (one patch for all places), part C (chat models that choose from lists), part G (real text), and the second and third model of parts A and B.
