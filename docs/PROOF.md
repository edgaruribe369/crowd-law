# Proofs

The picture: a big frozen model on top. Under it many tiny weight systems ("patches"), all asleep. A pattern of a few neurons of the big model that was mapped beforehand works as a doorbell. When it appears, exactly one patch wakes up, helps, and keeps tuning itself. Under it there can be further doorbells.

## 0. Words

- **Context** c: one place, user, project, skill or tool. Contexts are drawn from some population. We don't assume anything about it.
- **Bell** x(c): a few hundred numbers stored for the context (here: the mean state of one layer of the frozen model while it read about c).
- **Question** y: the state of the same layer while the model reads a new text that belongs to one context.
- **Score** s(x, y): any fixed rule that says how loud bell x rings for y. It looks at one bell at a time. That is the first of two assumptions. The second one: new contexts come from the same population as the old ones or, in a fixed library, are picked at random.
- **Loudest bell wins.** With M contexts in the bank, P(M) is the chance that the right one wins (ties count as lost, or are broken by a coin; both are covered).

## 1. The crowd law

**Theorem 1.** Let the M contexts be drawn independently from one population, the question belong to one of them. For a pair (right bell, question) let p be the chance that the bell of one randomly drawn stranger is at least as loud as the right one, and T = 1 - p. Then

    P(M) = E[ T^(M-1) ]                                                          (1)

and therefore, for all k > 1 with k(M-1) a whole number and all 1 <= A < B <= C:

    (a) square law          P(1 + k(M-1)) >= P(M)^k              (k = 2: twice as many rivals, at worst the square)
    (b) straight-line law   ln P(C) >= ln P(B) - (C-B)/(B-A) * ( ln P(A) - ln P(B) )
                            (from M/2 to M to 2M: in logarithms the next doubling costs at most twice what the last one did)
    (c) the 25-point law    P(M) - P(2M-1) <= 1/4
                            and for k times as many rivals at most k^(-1/(k-1)) * (1 - 1/k)
    (d) one more            P(M) - P(M+1) <= (1/M)(1-1/M)^(M-1), about 0.37/M for large M (0.5/M for M = 2)

*Proof.* Fix the right bell and the question. The M-1 strangers are independent of them and of each other, and each loses with chance T. All of them lose with chance T^(M-1). Averaging over (right bell, question) gives (1). With coin-broken ties, T^(M-1) is replaced by E[(p_less + U p_equal)^(M-1)] with one uniform U per question, which is again a mean of powers of a number between 0 and 1; nothing below changes.
(a) Put u = T^(M-1), a number in [0,1]. T^(k(M-1)) = u^k, and u^k is a convex function of u for k >= 1, so E[u^k] >= (E u)^k (Jensen).
(b) Hoelder's inequality: for a number T >= 0 the logarithm of E[T^n] is a convex function of n. A convex function lies above the straight line through two of its points once we leave the interval between them.
(c) P(M) - P(1+k(M-1)) = E[u - u^k] <= the largest value of u - u^k on [0,1], reached at u = k^(-1/(k-1)). For k = 2 it is 1/2 - 1/4.
(d) P(M) - P(M+1) = E[T^(M-1)(1-T)] <= the largest value of t^(M-1)(1-t), reached at t = 1 - 1/M. QED

All four are sharp: T = one fixed number gives equality in (a) and (b); the best u gives equality in (c); T = 1 - 1/M gives equality in (d).

**What it means in numbers.** From 90% to 50% the number of rivals must grow at least 6.5-fold, from 90% to 20% at least 15.2-fold, from 99% to 90% at least 10.4-fold (all rounded down). A crowd fades, it doesn't fall off a cliff.

**With a threshold.** If a bell only counts above a loudness theta, (1) becomes E[ring * T^(M-1)] with ring = 1 if the right bell is loud enough. Divide by E[ring]: the same law holds for the share among the questions that ring at all.

## 2. The same law for a finite library

Real libraries are finite: N tools, and we test smaller random sub-libraries of them.

**Theorem 2.** Take any N contexts and any score that looks at one bell at a time; nothing is random except which M-1 of the N-1 others are in the crowd. Let P(M) be the average over all questions and all crowds. For A < B put P_r(M) = C(N-1-r, M-1) / C(N-1, M-1), the chance that none of r fixed rivals is in the crowd, and let phi be the broken line through the points (P_r(A), P_r(B)), r = 0, 1, 2, ... Then phi is convex and

    P(B) >= phi( P(A) ).

*Proof.* A question that is beaten by exactly r of the N-1 others is won in a crowd of M with chance P_r(M). The slope of the broken line between r+1 and r is, by Pascal's rule, a constant times C(n, B-2)/C(n, A-2) with n = N-2-r, and this is (A-2)!/(B-2)! * (n-A+2)(n-A+1)...(n-B+3), which grows with n. So the slope is larger for smaller r, which is where P_r(A) is larger: phi is convex. P(B) = mean over questions of phi(P_r(A)) >= phi(mean of P_r(A)) = phi(P(A)). QED

For a huge library phi(P) is P^((B-1)/(A-1)), the square law. But for the step from half of the library to the whole library it is only about 2P - 1: if every tool has exactly one twin in the library, half-libraries give about 50% and the whole library 0%. **So a test on small random parts promises less about the whole library than about a fresh crowd of the same size from a big population.** Whoever quotes the 25-point law for a full, fixed library uses it wrongly; there about 50 points can go (50.3 with 200 tools, 55.6 with ten).

## 3. Silence

A text that belongs to no context wakes somebody if any of the M bells is louder than theta. Let Q(M) be the chance that all stay silent. The same argument gives Q(M) = E[(1-q)^M] and so Q(kM) >= Q(M)^k: if 64 bells are silent for 99% of the unrelated texts, 128 bells are silent for at least 98%, and 1,024 bells for at least 85%.

**Silence can't grow.** Now let an assistant choose among tools or stay silent, and let it judge every tool on its own: it calls nothing if no tool passes its bar. If the bar and the score of a tool don't depend on what else is in the list, every added tool is one more chance to pass, so the silent cases with the longer list are a part of the silent cases with the shorter one. This holds for any bar, for a bar that differs from request to request, for judges who roll dice for every tool, and for tools as similar as you like. So if an assistant calls nothing *more* often after tools were added, it doesn't judge its tools one at a time: what else is in the list changes the judgment. That can be the length of the list or what the other entries say. An assistant that acts only when one tool clearly leads falls silent more often the more look-alikes it sees. The law can't tell these cases apart; an experiment can (arXiv 2610.18522 replaced the added skills by empty signs of the same length, and most of the silence went away). (In choice theory the property is called regularity.)

## 4. The bank

Patches are stored apart. At most one is awake. If none is awake the program that runs is the frozen model.

**Theorem 3.** (i) If no bell rings, every output number is that of the frozen model. (ii) Tuning the awake patch changes no output for any text for which another patch or no patch is awake. (iii) If somebody always wakes up: let a be the chance of a right answer with the right patch awake, given that the right bell won, and b the same for a wrong patch, given that a wrong bell won. Then

    accuracy(M) = P(M) a + (1 - P(M)) b .

(iv) Call the worth of a patch for a question the chance that the answer is right while this patch is awake. If for every question the mean worth of the wrong patch that wakes up doesn't depend on how many patches there are, then doubling the number of rivals costs at most H/4: accuracy(M) - accuracy(2M-1) <= H/4, where H <= 1 is the largest difference in worth between the right patch and a wrong one; and one more patch costs at most (H/M)(1-1/M)^(M-1), about 0.37 H/M for large M.

*Proof.* (i), (ii): the numbers used in the computation are the same. (iii): the two cases. (iv): accuracy(M) = E[b(q)] + E[T(q)^(M-1) h(q)]; subtract and use u - u^2 <= 1/4, or t^(M-1)(1-t) <= (1/M)(1-1/M)^(M-1). QED

So in such a bank no patch overwrites another. (Inside one patch a new text can still blur an old one.) What looks like forgetting is mostly a bell that isn't found. The patch is still there, and a clearer question wakes it. (Forgetting curve: P(M) is a mixture of exponentials in M, so it falls ever more slowly, like the ones psychologists measure.)

## 5. A row of bells or a tree of bells?

**Theorem 4.** Let y be the frozen state for a text and X all stored bells. (i) No tree of decisions that uses only y and X finds the right context more often than the best rule that may use y and all bells at once. (ii) If the parent of the loudest child is woken first and the loudest of its children next, the result is exactly that of the flat row. (iii) So, over one frozen state, a tree saves comparisons (branches times depth instead of M) but adds no information. (It can still beat the plain loudest bell, because a parent that averages its children's bells is less noisy than each of them. A flat rule that looks at all bells could do the same.) More room needs new information: a parent that is awake and *reads the text again*.

(iv) If the levels do hear something new, room multiplies while accuracy multiplies too: if each level finds the right one of c branches with chance a, given that the levels above were right, d levels find the right one of c^d contexts with chance a^d. Three levels of 20 branches with 90% each: 8,000 contexts, 73%.

*Proof.* (i) A tree is one of the rules that turn (y, X) into a choice; the best rule is at least as good as any. (ii) The loudest of all bells is the loudest within its own family, and its family is the one chosen. (iii) follows; after the parent woke up, the next bells listen to another function of the text, which (i) doesn't cover. (iv) is the chain rule. QED

**Theorem 5 (shortlist).** Let P_K(M) be the chance that fewer than K of the M-1 strangers are at least as loud as the right bell, so that the right one is among the K that get a second hearing. For contexts drawn independently

    P_K(M) = E Pr[ Bin(M-1, p) < K ],          K = 1 is formula (1),
    P_{k(K-1)+1}( 1 + k(M-1) )  >=  P_K(M)^k    for all k >= 1, K >= 1.

So the first floor can be forecast from the same p as before, and the list may grow a little slower than the crowd: with k times as many strangers a list of k(K-1)+1 instead of K loses at worst the k-th power.

*Proof.* Fix the question. Each stranger is at least as loud with chance p, independently, so the number of louder ones is binomial. Split k(M-1) strangers into k groups of M-1. If each group holds at most K-1 louder ones, there are at most k(K-1) altogether. For a fixed question the groups are independent, so this has chance u^k with u = Pr[Bin(M-1, p) < K], and E u^k >= (E u)^k. QED

## 6. How far can counting see?

Suppose we only know how often the right context was found, for small crowds. What do these numbers say about large ones, for every model and every population? (Contexts are drawn as in Theorem 1.)

**Theorem 6 (floor and ceiling).** Let 1 < A < B < C and P(A) < 1. If P(A) and P(B) are known exactly, P(C) can be every number between

    floor     P(B) * (P(B) / P(A))^((C-B)/(B-A))
    ceiling   1 - (1 - P(A)) * (1 - t^(C-1)) / (1 - t^(A-1)),
              where 0 <= t < 1 solves (1 - t^(B-1)) / (1 - t^(A-1)) = (1 - P(B)) / (1 - P(A))

and nothing else. (`crowd.py range`)

*Proof.* The floor is (b) of Theorem 1. It is reached if T takes only the values 0 and (P(B)/P(A))^(1/(B-A)). For the ceiling: if P(A) = P(B), T is 0 or 1 and nothing changes anymore. Otherwise give a share w of the questions T = t and the rest T = 1, with w (1 - t^(A-1)) = 1 - P(A). This population has the right accuracies for A and B, and the ceiling is its accuracy for C. Choose c0, c1, c2 so that f(x) = c0 + c1 x^(A-1) + c2 x^(B-1) - x^(C-1) has a zero at 1 and a double zero at t. (There is exactly one choice, because by Descartes' rule of signs no combination of 1, x^(A-1), x^(B-1) has three positive zeros.) By the same rule f has no other positive zero. It is negative for large x, so it is not negative on [0,1], and E f(T) >= 0 says that no population with these two accuracies does better. Mixtures of the two extreme populations give everything in between. QED

This is a case of the classical moment problem; the two extreme populations are its lower and upper principal representation (Krein and Nudel'man 1977).

**Theorem 7 (a small crowd decides a large one).** Let n = M - 1, d < n, and let S be the sum of 2n random signs. There are numbers c_0, ..., c_d, the same for every population, with

    | P(M) - ( c_0 P(1) + c_1 P(2) + ... + c_d P(1+d) ) |  <=  Pr(|S| > 2d)  <=  2 exp(-d^2/n).

*Proof.* Write x in [0,1] as cos^2(u/2). Then x^n = cos^(2n)(u/2) = E cos(S u/2) = sum over j of Pr(|S| = 2j) cos(ju), and cos(ju) is a polynomial of degree j in cos u = 2x - 1. If the sum stops at j = d, it changes by at most Pr(|S| > 2d). Put x = T and take the mean, with E T^j = P(1+j). The last step is Hoeffding's inequality. QED

So for every model the exact accuracies among up to about 1.9 sqrt(M) contexts decide, to within one point, what happens among M: 59 are enough for 1,024. That a power is nearly a polynomial of the square root of its degree is classical (Newman and Rivlin 1976, Sachdeva and Vishnoi 2014).

**But only exact numbers do that.** The c_j are huge and magnify every error. Take two made-up banks. In one, 81.4% of the questions never lose, and the others lose to one stranger in 40. In the other, 97.8% lose to one stranger in 417, and the rest to two in five. At every size up to 64 their accuracies differ by at most 1.1 points. Among 1,024 contexts the first is right in 81% of the cases, the second in 8%. Linear programs give the largest possible difference (in points) between two populations whose accuracies agree at every size up to 64:

| agree up to 64 | at 128 | at 256 | at 1,024 | at 4,096 |
|---|---|---|---|---|
| exactly | 0.0 | 0.0 | 0.5 | 17.1 |
| within 0.001 points | 1.1 | 8.9 | 44.6 | 76.3 |
| within 0.1 points | 5.9 | 21.6 | 61.1 | 86.3 |
| within 1 point | 13.9 | 34.8 | 73.0 | 92.7 |

So in the worst case right and wrong, counted in small crowds, see about one doubling ahead. Whoever wants to see farther has to assume something about the bank. `forecast` reads the scores and assumes that the questions share the shape of their loudest strangers. Without this assumption scores say no more than how many strangers were louder, and two banks can agree in that to one point in crowds of 64 and still be right in 70% and in 16% of the cases among 1,024. (In one, 70% of the questions never lose, 28% lose to one stranger in 95 and 2% to one in 5. In the other, 93% lose to one in 580 and 7% to one in 25. A linear program finds 56 points as the largest possible difference.)

## 7. Scores of a ranking

Search is rarely scored by right and wrong alone.

**Theorem 8.** Let a right context at rank r earn f(r), with 0 <= f <= 1 and f(1+a+b) >= f(1+a) f(1+b) for all whole numbers a, b >= 0, and let P_f(M) be the mean among M contexts, drawn as in Theorem 1. Then

    P_f( 1 + k(M-1) )  >=  P_f(M)^k    for every whole number k >= 1.

The mean reciprocal rank, f(r) = 1/r, and NDCG with one relevant text, f(r) = 1/log2(1+r), are such scores.

*Proof.* Split the k(M-1) strangers into k groups, and let B_i be the number of louder ones in group i. For a fixed question the B_i are independent, and f(1 + B_1 + ... + B_k) >= f(1+B_1) ... f(1+B_k). So its mean score is at least the k-th power of its mean score among M, and Jensen's inequality does the rest. For 1/r use (1+a)(1+b) >= 1+a+b. For NDCG put x = log2(2+a) and y = log2(2+b); both are at least 1, so xy >= x + y - 1 = log2((2+a)(2+b)/2) >= log2(2+a+b). QED

A cutoff breaks the condition: two ranks of 6 count, but a right context at rank 11 doesn't. If the list ends at rank 10 for M contexts, it has to end at rank 19 after one doubling.

## 8. A rule of thumb, not a law

The floor is what must happen. What usually happens, in our ten doorbells and in ten published curves of search engines, is gentler: *four times as many rivals halve the odds of a right choice,*

    P(M)  ~  1 / (1 + sqrt((M-1)/K))        with one number K for each system.     (`crowd.py rule`)

Why so gentle? Because questions differ. The hard ones are lost early, and the easy ones survive the crowd. How often a question is nearly unbeatable decides the slope: if the chance p that a stranger is louder has a density like p^(s-1) near 0, then P(M) falls like M^(-s), and for s < 1 so does the mean reciprocal rank. The rule says s = 1/2.

It doesn't break the law, because some population follows it exactly: T = exp(-X^2 / (2 K Z^2)) with X exponential and Z normal. (For a normal Z, E exp(-a/Z^2) = exp(-sqrt(2a)), so E T^(M-1) = E exp(-X sqrt((M-1)/K)) = 1/(1 + sqrt((M-1)/K)).)

But it's an observation. It never changes the order of two systems, although real curves sometimes cross, and in face recognition the fall was much gentler still (6 points for every tenfold gallery in the Face Recognition Vendor Test 2002, NISTIR 6965). Models that learn a whole collection by heart and answer with the number of a text (eleven versions in arXiv 2305.11841, table 3) keep to the rule up to a million texts and are 6 to 20 points below it at 8.8 million. There more is at work than a crowd of rivals.

## 9. What the law doesn't cover (with the smallest counterexamples)

- **Look-alikes that arrive later.** 20 tools without a mistake, then a twin for each: from 100% to 50% by one doubling. The new ones aren't drawn like the old ones.
- **Two different libraries put together.** Each may be right half of the time and the union never. Only P(A and B) >= P(A) + P(B) - 1 holds.
- **Judges that look at the whole list at once,** like a chat model that reads all tools in its text. Its opinion of the right tool can change with everything else in the list. This makes the law useful as a test: if accuracy falls faster than Theorem 2 allows, the tools weren't judged one at a time. It doesn't tell why: the list may be too long, or the other entries say something that misleads.

## Where it comes from

Formula (1) and the square law are old. In psychology (1) is the "generalized area theorem", and (a) is a case of the multiplicative inequality of Sattath and Tversky (1976). Kellen, Winiger, Dunn and Singmann (Psychological Review 2021, equations 14 and 15) use both to test theories of human memory. For rivals that are exchangeable but not independent, like those of a finite library, they give the complete Block-Marschak system of inequalities (equation 12); Theorem 2 is what it says for two sizes. Zheng, Achanta and Benjamini (JMLR 2018) use (1) to extrapolate classifiers. We haven't seen the bounds in points (c, d), the two-size form of Theorem 2, or any use for memories and tools of language models.

## 10. A road that failed

The first idea was a law from the spectrum of the frozen states: bell curves in every direction, one signal-to-noise ratio per direction, and a capacity C = 1/2 sum log2(1/(1-rho_i^2)) bits. The formula is right for bell curves. For real text it is badly wrong: on practice data it promised 90 to 100% where 40 to 55% was true, because real contexts come in families and strangers have a much fatter tail than a bell curve.
