# What happens after a pull request is opened

```mermaid
flowchart TD
  A[Pull request adding models/name/] --> B[Checks: card, versions, code, smoke test on CPU]
  A --> C[Claude review: two independent passes]
  A --> O[Overlap pass: facts on the pre-training data, never blocks, never labels]
  C --> K[One comment on the pull request]
  O --> K
  B --> G{Auto-merge gate}
  C --> G
  G -- every condition holds --> M[Merged]
  G -- otherwise --> N[The maintainer reviews it]
  N --> M
  M --> R[Run: 108 tables x 3 folds on our hardware]
  R --> P[Results pull request: same checks, review and gate]
  P --> W[The board updates]
```

## 1. Checks

`.github/workflows/checks.yml` runs on every pull request, on GitHub's machines, without secrets. It runs the tests, then, for each changed model folder, the checks of the card, the versions and the code, and the smoke test on CPU. A GPU model (`hardware: gpu`) gets the static checks only; its smoke test runs on our GPU after the merge. So does an API model (`hardware: api`, below). For a results pull request, `scripts/build_site_data.py --check` validates the results files, including that their overlap fields match `site/flags.json`.

## 2. Claude review

`.github/workflows/claude-review.yml` runs two review passes: two fresh Claude sessions that never see each other's answer, with the checklist of `.claude/skills/review-submission/SKILL.md`. Each answers MERGE, FIX or REJECT, with one line per problem. They read the pull request through GitHub only: they never run its code, and they cannot comment, label or merge.

A third pass, the overlap job (`.claude/skills/review-overlap/SKILL.md`), runs on a pull request that adds a model. It reads the model's paper, Hugging Face card and code README, and reports facts only: the model's documented pre-training data, and public reports of overlap with STRABLE tables, each with a quote and its link. It never blocks the merge and never adds a label.

One comment on the pull request gives both verdicts and these facts.

## 3. Auto-merge gate

`scripts/automerge_gate.py` decides, in code: Claude does not. A pull request merges by itself only if:

1. both review passes of the current commit said MERGE (the commit status "Claude review" is success);
2. the Checks workflow passed on the current commit;
3. the diff is exactly one new `models/<name>/` folder, whose name is valid, is not one that only the maintainer adds (`RESERVED` in `strable_leaderboard/__init__.py`) and, unless the pull request is opened by `gblayer`, does not start with `test-` and is not an API model (`hardware: api`); or only the results files (`RESULTS_FILES` in `strable_leaderboard/__init__.py`) in a pull request opened by `gblayer`. Nothing else: `.github/`, `.claude/`, `strable_leaderboard/`, `scripts/`, `splits/`, `env/` and existing model folders never merge by themselves;
4. the label `needs-maintainer` is not set;
5. the commit did not change since the reviews (`gh pr merge --match-head-commit`).

Otherwise the gate adds `needs-maintainer` and comments "@gblayer your review is needed: <reason>" ("@gblayer The maintainer will follow up." when Checks did not succeed or the merge could not be done). A pull request that adds a package to `env/requirements.in` always waits for the maintainer, and the comment lists what the environment would add or change. The maintainer's own pull requests get no review and merge by hand, except results updates and model folders.

## 4. The run

After the merge, `scripts/dispatch.py` runs the model on our hardware: first the smoke test, then every table and outer fold. A numeric-only model runs with each of the four string encoders (4 × 108 × 3 = 1,296 tasks), an end-to-end one alone (324 tasks). Each task runs the model in a sandbox that sees only the training rows, the test rows without their labels, and the model's weights. The board times and scores the predictions outside the sandbox.

When the run starts, a comment on the model's pull request gives the number of tasks and a rough estimate of when the results will be ready. If something fails, the pull request says only "The maintainer will follow up."; what happened stays in the dispatcher's private `cache/dispatch/failures.log`.

**API models.** A model whose card says `hardware: api` runs on its provider's servers. Only the maintainer adds one, and merges it by hand. Per task it sends the provider what every model gets: the training rows with their labels and the test rows without theirs; the test labels stay here, where the predictions are scored. The API's base URL (such as `https://api.yhatlabs.com`) and the key live only in `private/api_keys/<model folder>.env` on the cluster (git-ignored, mode 600, else refused), never in the card, whose `api` block holds only `auth` (`Bearer` or `Api-Key`), `concurrency` and, optionally, `allow_http: true`: the URL must be https:// unless it says so, since over plain http the rows and the key travel unencrypted (the tables are public, the key is not). With the board's own client (`strable_leaderboard/api.py`, ChakraTab), a table too large to send inline goes through the API's upload endpoint and is deleted after the call; TabPFN-4-Plus uses Prior Labs' client, `tabpfn-client`, which uploads every table. With the board's client, a table above the preset's direct size (413 `async_required`), or a call that runs long, becomes a job on the provider's side, which the client polls until it ends (canceled after 12 hours). The model may also send each training row's board inner fold (`self.inner_folds(y)`), so that the API validates on whole board folds. The runner passes them to that model's sandbox only, which keeps the network; every other sandbox has it cut. The dispatcher starts an API model only once its pull request has the label `run-api`: smoke test first, then CPU jobs, at most `concurrency` tasks at once. The order: (1) audit it with `scripts/audit_api.py models/test-<name>`, which reads that folder's key file `private/api_keys/test-<name>.env` (about eight calls per smoke table; `--dry honest` or `--dry cheat` tries it on a local fake vendor); (2) a test run of `models/test-<name>/`, labelled `run-api`: outer fold 0 of the three smoke tables, with the Tf-Idf encoder only for a numeric-only model, so 3 tasks; (3) the real folders, each labelled `run-api`. The board is a third party to that run: when the provider reports a time for the call (`api_seconds`), a row's time is that number plus the board's encoding time, and the page says it is the provider's and not verified; otherwise it is the wall-clock time at our side, network and provider's hardware included. The row records `hardware` "api", the `api_version` the provider reported, which must not change during the run, `encode_s` and `measured_total_s`, the encoding plus our wall-clock time for the call (results files only). On the page, its pipelines show a small teal API pill next to their name and a round marker on the plot, and the switch "API: Not in ★ Pareto | In ★ Pareto | Hide" computes the Pareto front without them (the default) or with them (`#api-pareto` in the address), or hides them (`#no-api`). The results files carry the mark: `"api": true` and `api_version` in `results.json`, a true/false `api` column in the Parquet and CSV files.

## 5. Results and the board

The results come back as a pull request opened by `gblayer` that changes only the results files of `site/`. It goes through the checks, the review and the gate. Once it is merged, the page updates and the board's version goes up by one (for example v0.1.2 to v0.1.3); the merge commit is tagged with it.

**Possible overlap.** The review only reports facts. The maintainers decide whether a model's pre-training data may overlap with STRABLE tables. If so, they add the label `pretraining-overlap` to the model's pull request, and the dispatcher writes `{"<model folder>": {"overlap": true, "evidence": "<url>"}}` into `site/flags.json` when it publishes the results; they can also edit that file by hand. An encoder is flagged by hand, under the key `"encoder:<id>"` (e.g. `"encoder:case"`), and marks every pipeline of that encoder; an optional `"tip"`, a short text, replaces the mark's hover text. On the page, the model's pipelines then show a small ∩ next to their name, with a link to the evidence, and the switch "Overlap ∩: Show | Hide" hides them (`#no-overlap` in the address). The results files carry the mark too: `overlap` and `overlap_evidence` in `results.json`, a true/false `overlap` column in the Parquet and CSV files.

**Notes.** The maintainers can give a pipeline a one-sentence note, by hand, in `site/notes.json` (`{"<pipeline id>": "<note>"}`), for example a detail of how it was run. On the page the pipeline then shows a small ∗ next to its name, and the note when it is hovered, in the table and in the plot. The results files carry it too: `note` in `results.json`, a `note` column in the Parquet file and in the downloads.

**Out of GPU memory.** A pipeline without a result on some folds is published only when those folds run out of GPU memory on the board's largest GPU (NVIDIA H100 NVL), and each of its views (both, regression, classification) has a result on at least 85% of that view's folds (`MIN_COVERAGE` in `scripts/build_site_data.py`; `--check` refuses fewer). Its score (median or mean) and time are computed over the folds completed. On the page it shows an OOM tag; hovering the tag, or its point on the plot, gives its share of folds completed, e.g. "99% of the folds completed". The results files carry the counts: fold rows and fold rows expected per view in `results.json` and `results.parquet`.

**Compute.** The page's Compute dropdown groups the pipelines by the GPUs their rows ran on; [`docs/hardware.md`](hardware.md) explains the entries and the test of whether the GPU type changes the results.

## 6. Maintainers

- Reviewing a pull request by hand: `.claude/skills/review-submission/SKILL.md`.
- Running a model and publishing its results: the dispatcher (`scripts/dispatch.py`) does it. By hand, and to set the automation up: `.claude/skills/run-model/SKILL.md`.
- New models elsewhere: every Monday, `.github/workflows/model-check.yml` opens one issue, labelled `new-model`, per new model that enters the top 10 of a public leaderboard of tabular models and that the board does not have, with what its public documents say: can the board run it, end-to-end or with the string encoders. Close an issue to dismiss the model; `.github/models_seen.txt` lists the models it never opens an issue for.
- The page is `site/index.html`, deployed by `.github/workflows/pages.yml`. It reads `site/results.json`, which `scripts/build_site_data.py` writes.
- Scores, folds, encoders and times follow the [paper](https://arxiv.org/abs/2605.12292); only the maintainer changes them.
- Results reach this repository only as the results files of `site/` (`RESULTS_FILES`). Never commit `results/`, `runs/`, data, weights, `cache/` or `private/`, and never name the machines the runs use.
