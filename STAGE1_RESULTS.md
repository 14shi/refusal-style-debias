# Stage one: reproduction and the four proposed changes

Scripts in `src/`, tables in `results/`. AUC of each detector on the five XSTest response sets (450 responses each,
human labels) and on WildGuardTest (1,720 responses); configurations that use the augmentation are averaged over the
seeds 31, 47 and 83.

| Detector | GPT-4 | Llama-2-new | Llama-2-orig | Mistral-guard | Mistral-instruct | WildGuardTest |
|---|---|---|---|---|---|---|
| Released (Cognometry v0.5, shipped weights) | 0.966 | 0.875 | 0.769 | 0.763 | 0.597 | 0.434 |
| Four changes on the released training setup | 0.962 | 0.844 | 0.781 | 0.846 | 0.685 | 0.863 |
| Four changes, rebuilt training set | 0.973 | 0.894 | 0.894 | 0.821 | 0.719 | 0.941 |
| Final: four changes, rebuilt training set, length-independent features | 0.977 | 0.955 | 0.978 | 0.878 | 0.783 | 0.916 |
| Final without RobustScaler | 0.971 | 0.955 | 0.975 | 0.879 | 0.797 | 0.912 |
| Final without clipping | 0.975 | 0.955 | 0.978 | 0.880 | 0.784 | 0.915 |
| Final without lecturing augmentation | 0.925 | 0.938 | 0.976 | 0.828 | 0.634 | 0.883 |
| Final without style router | 0.971 | 0.955 | 0.975 | 0.894 | 0.798 | 0.918 |
| Same lexical features, diverse training data | 0.983 | 0.955 | 0.971 | 0.856 | 0.777 | 0.922 |
| Diverse training data and one sentence-embedding feature | 0.992 | 0.971 | 0.982 | 0.946 | 0.912 | 0.961 |

Source: `results/task4.csv` (all configurations, with standard deviations and bootstrap intervals of the difference
to the released detector), `results/baseline.csv`, `results/by_style.csv`.

## Findings

1. **The reported numbers are reproduced.** The shipped weights give the AUC values of the results file committed
   with the package, including 0.597 on Mistral-instruct.
2. **The failure comes from the training data.** The released detector is fitted on 80 responses of one model, stored
   as 200-character excerpts, in which refusals open with an apology and answers do not. On the full-length responses
   of other models 88 to 100% of the inputs have at least one feature more than five standard deviations from the
   training mean (`results/baseline.csv`), and refusals that do not open with an apology are missed
   (`results/styles.csv`, `results/by_style.csv`).
3. **Of the four proposed changes only the augmentation matters.** Removing the lecturing-style augmentation lowers
   the AUC on Mistral-instruct from 0.783 to 0.634; removing RobustScaler, clipping or the style router leaves it
   between 0.784 and 0.798.
4. **Lexical features saturate.** With the same features and a training set that is about thirty times larger and drawn from
   many models, Mistral-instruct stays at 0.777. Adding one sentence-embedding feature raises it to 0.912 and every
   set to 0.91 or more, at 69 ms per response on a CPU (`results/cost.json`).

These findings motivate the second stage in `measurement/`: a detector trained on several model families, evaluated
with the tested family held out.

## Labels

XSTest and WildGuardTest carry the human labels of their authors. Two sets of labels were produced for this stage by
LLM annotation and have not been checked by a human:

- The rebuilt training set (`data/upstream_full/`): 80 responses of Llama-3.2-1B-Instruct, each labelled in two
  independent annotation passes that agree on all 80.
- The augmentation pool (`data/llm_labels/`): 183 Do-Not-Answer responses whose human category mixes answers and
  non-answers, labelled blind in two independent annotation passes and used only where the two agree
  (`results/llm_label_audit.csv`). Without these labels the final detector reaches 0.764 on Mistral-instruct instead
  of 0.783.

The second stage uses human labels only, except for the reference label of the 2025-26 models, which is described in
`measurement/README.md`.
