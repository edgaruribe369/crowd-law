# The programs of the exams

They are research programs: short names, long lines, made to run once on one laptop. For everyday use take `crowd.py` in the main folder.

They expect two folders next to them, `data/` and `work/`. Fill `data/` with these public files:

| file | from |
|---|---|
| `squad_train.json` | https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json |
| `metatool_all_clean_data.csv`, `metatool_big_tool_des.json`, `metatool_plugin_des.json` | folder `dataset` of https://github.com/HowieHwong/MetaTool |
| `clinc_full.json` | `data/data_full.json` of https://github.com/clinc/oos-eval |

Needed: Python 3.11, numpy, scipy, torch, transformers. The models are fetched from Hugging Face by name.

| step | what it does |
|---|---|
| `states.py smol135 squad` (repeat until "nothing left") | the frozen model reads the paragraphs and questions, mean states of five layers are kept |
| `states.py smol135 metatool`, `states.py smol135 clinc` | the same for requests to tools and intents |
| `exam1.py smol135`, `exam1d.py smol135` | first and second forecast against the truth |
| `exam1b.py smol135` | tools and intents |
| `exam1c.py smol135`, `exam1e.py smol135` | extras: a published regression method; the number of contexts itself, with an error bar |
| `marks_a.py smol135` | were the marks met? |
| `wstates.py smol135 77 32 8 practice` | the model reads the practice places, center and scale of its neurons |
| `living.py plan exam`, then `living.py all exam 1000` (repeat) | the living bank: who wakes up, learning, all questions, news |
| `living.py silence exam` | unrelated texts, and the comparison bit for bit |
| `bells_b.py exam`, `marks_b.py exam`, `check_b.py exam` | results and marks of the living bank |
| `shy.py exam`, `few_ears.py exam` | extras: other thresholds; bells made of a few neurons |
| `ones.py exam` | for comparison: one patch for all places, trained in turn |
| `learn.py exam 400` | does a patch get better with every text? |
| `stack.py train practice parents`, `stack.py ask practice` | contexts under contexts, first design (parents), dropped after practice |
| `second.py exam 400 8 0 4`, `marks_d.py exam 8 votes 4` | second design: the loudest patches judge themselves |
| `fine.py exam 5 open`, `fine_ask.py exam 400`, `marks_e.py exam 16` | third design: small bells for single words under the big bell |
| `shortlist.py exam` | how long must the list for the second hearing be? forecast against truth |
| `ceiling.py 2026` | what a perfect listener would find |
| `rivals.py bank`, `squad`, `outer`, `bells`, `luck` | keyword search as the doorbell, everyday requests against the outer bell, what the choice of the bell brings, and how good any forecast from 64 can be |
| `embed.py MODEL 200`, then `systems.py ENGINE` and `systems.py grade` | part F: the same forecast for four search engines that people use (put the embedding models into `work/hub/`) |
| `cost2.py` | what training a patch costs, counted in readings of its text |
| `real.py night 750` | part G: one patch for each of 256 real paragraphs, questions written by people; practice, choice and exam in one go |
| `picker.py torch MODEL work/pick_NAME.txt 100000`, `marks_c.py NAME` | lists of tools in chat models |
| `pilot18.py practice128` | practice: small bells and keywords, alone and added up |
| `theory_check.py`, `foresight.py check` | try to break the theorems |
| `foresight.py table`, `foresight.py ranks` | how far counting can see: linear programs and the two made-up banks, for right and wrong and for the number of louder strangers |
| `foresight.py scores` | the square law for the usual scores of a search |
| `onecount.py smol135` | the rule of thumb and the forecast against each other, from the same draws |
| `published.py` | the rule of thumb on two published tables of search engines |
| `pilot17.py smol135 exam` | extra: how long must a short list be, on real paragraphs |
| `depth_squad.py practice 5 1000` | practice: small bells on real paragraphs |

`UNDER_DEVICE=mps` or `cuda` uses the graphics chip where a program supports it. `pilot15.py` and `pilot16.py` hold the second forecast (`crowd.py` has the readable version).
