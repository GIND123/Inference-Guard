# InferenceGuard: JOSS eligibility and architecture audit

Audited against the Journal of Open Source Software requirements as published on
`joss.readthedocs.io` (submitting, review criteria and paper pages) and against
the repository state at commit `8dfacf4`, 31 December 2026.

This document is written for the five maintainers. It is a plan, not a
celebration: every "yes" below is backed by a command you can re-run, and every
"no" has an owner-sized next step.

---

## 1. The headline: we cannot submit yet, and the reason is the calendar

JOSS requires that

> "The repository must have been public for more than six months prior to
> submission, with active development spanning that period."

`Inference-Guard` was created on **15 September 2026**. Six months from that
date is **15 March 2027**. Nothing in this audit changes that, and no amount of
code written in January changes it either. The earliest honest submission date
is **mid-March 2027**.

```bash
gh api repos/GIND123/Inference-Guard --jq .created_at   # 2026-09-15T17:36:57Z
```

That is not bad news. It is a ten-week runway, and JOSS tells us exactly how
it will be spent. The same page warns that

> "All or most commits concentrated in the last few weeks before submission"

is not acceptable, and that it wants

> "Commits distributed over 6+ months showing gradual feature development."

Our distribution so far:

| month | commits |
|---|---|
| 2026-09 | 90 |
| 2026-10 | 90 |
| 2026-11 | 144 |
| 2026-12 | 17 |

September to November is exactly the shape JOSS wants. **December is the
problem**: 17 commits, and they are release-and-docs commits, not feature work.
If January and February look like December, a reviewer reading the graph sees a
course project that stopped when the course stopped, then twitched back to life
to get published. The single most valuable thing we can do between now and March
is to keep a genuine, visible development rhythm: roughly 20 to 40 commits a
month, from more than one person, landing real changes.

**Action: treat 15 March 2027 as the submission date and work backwards.** The
roadmap in §6 is built around it.

---

## 2. Requirement-by-requirement

### 2.1 Hard requirements

| requirement | status | evidence |
|---|---|---|
| OSI-approved licence, as a real file | **PASS** | `LICENSE`, MIT, five named authors |
| Public, browsable, issues open to anyone without registration | **PASS** | public repo, `hasIssuesEnabled: true` |
| Obvious research application | **PASS** | inferential privacy; SynthPAI; see §4 |
| Paper does not centre on new research results | **PASS once written** | the paper must describe the *software*; our ASR table is supporting evidence, not the thesis |
| Submitter is a major contributor | **PASS** | all five authors have substantial commit history (§2.4) |
| Public for > 6 months, active development spanning it | **FAIL until 2027-03-15** | §1 |
| Feature-complete, "no half-baked solutions" | **PARTIAL** | §3 |
| Not a minor utility, thin wrapper, or single-function package | **PASS** | 17,417 LOC in `src/`, eleven subsystems |
| `paper.md` + `paper.bib` in the repo | **MISSING** | §2.3 |

### 2.2 Documentation requirements a reviewer ticks off

| reviewer check | status | note |
|---|---|---|
| Statement of need | **PARTIAL** | `README.md` "What It Is" explains the problem well but never says who the software is *for*, nor how it relates to other work. JOSS checks both. |
| Dependencies documented, installation automated | **PARTIAL** | `pyproject.toml` is clean, but the README's first install instruction is a 20-package `pip install -q ...` one-liner that does not match it, and `presidio` and `spacy` appear there but not in `pyproject.toml`. A reviewer following the README does not get the package the metadata describes. |
| Example usage | **PARTIAL** | the README is a *training* walkthrough. There is no "here is how you protect one string" example, which is the first thing a reviewer tries. |
| API documented to a suitable level | **WEAK** | `docs/API.md` documents the HTTP surface. The Python API is undocumented, and the only importable entry point is `src.pipeline.InferenceGuardPipeline`, which is not mentioned in the README at all. |
| Automated tests | **PARTIAL, with a live bug** | 14,856 LOC of tests and CI on every PR, but `pytest tests` currently **errors** on a clean machine. See §3.1. |
| Community guidelines (contribute / report / support) | **PASS** | `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, two issue templates |
| Tagged releases or formal release process | **PASS** | `v1.0.0`, 31 December 2026 |

### 2.3 `paper.md`: six required sections, not three

JOSS has tightened what a paper must contain. The current required sections are:

1. Summary
2. Statement of need
3. **State of the field**, and it must carry a "build vs. contribute"
   justification, i.e. why we wrote new software instead of contributing to an
   existing project. §4 of this document is the raw material for that section.
4. **Software design**
5. **Research impact statement**: realized or credible near-term significance.
6. **AI usage disclosure**: transparent disclosure of generative AI use.

Length is **750 to 1750 words**. Citations go in `paper.bib`; ShortDOIs are not
permitted and must be expanded.

Two of these deserve flagging now rather than in March.

**Research impact.** We have no external users, no citations, and no
integrations. Zero stars. For a five-author submission JOSS does not demand the
"multiple indicators" it demands of single authors, but "credible near-term
significance" still has to be argued, and it is much easier to argue if by March
we can point to a published package, a reproducible benchmark other people have
run, and at least some outside engagement. §6 schedules this.

**AI usage disclosure.** This section is mandatory and it is not optional
boilerplate. A substantial amount of this repository was written with
AI assistance, and the paper will have to say so plainly. To be clear about what
this does and does not mean: it is a statement in the paper about how the
software was produced. It is a separate question from how commits are attributed
in git history, which is the maintainers' call. But the disclosure itself is a
submission requirement, and a submission that omits or understates it is the
kind of thing that gets withdrawn rather than revised. Decide the wording as a
team, early, and write it honestly.

### 2.4 Authorship

Reviewers check each author for a "substantial contribution to the submitted
software (as determined by the commit history)".

```
anna     150 commits (across 4 identities)
Yiwei     78 commits (across 3 identities)
GIND123   61 commits
Chatur    42 commits (across 2 identities)
Bingqi    18 commits (across 4 identities)
```

All five clear the bar, Bingqi most narrowly. Two hygiene problems:

- **Fifteen distinct author identities for five people.** `git shortlog -sne`
  is the exact command a reviewer runs, and it currently reports a crowd. Add a
  `.mailmap` so it reports five people.
- **Eight commits are authored as `anna <116811255+GIND123@users.noreply.github.com>`**,
  i.e. Anna's name against Govind's GitHub no-reply address. That misattributes
  authorship and a `.mailmap` would collapse it into the wrong person. Work out
  which of the two actually wrote them before mapping anything.

---

## 3. Architecture findings

Ordered by what a JOSS reviewer hits first.

### 3.1 `pytest tests` errors on a clean machine (live bug, blocks review)

`tests/README.md` promises, in bold:

> On a machine with no model stack installed that gives roughly
> `144 passed, 23 skipped`. **Nothing should error.**

What actually happens:

```
$ python3 -m pytest tests -q -o pythonpath=.
E   ModuleNotFoundError: No module named 'pydantic'
ERROR tests/test_remote_model_backend.py
ERROR tests/test_ssn_alias.py
!!!!!!! Interrupted: 2 errors during collection !!!!!!!
35 skipped, 2 errors in 0.22s
```

Two modules import `src.contracts.schemas` (which imports `pydantic`) at module
scope without a `pytest.importorskip` guard, so **collection aborts** and the
pure tier never runs. CI does not catch it because CI installs
`requirements-ci.txt`, which includes `pydantic`.

This is the first command a reviewer runs. It is a two-line fix and a guard test
that proves the tier stays clean. **Highest priority, smallest change.**

### 3.2 The distribution installs a package called `src`

```toml
[tool.setuptools.packages.find]
include = ["src*", "web*", "scripts*", "hf_roberta_risk_model*"]
```

`pip install inference-guard` therefore drops four top-level names into
`site-packages`: `src`, `web`, `scripts`, and `hf_roberta_risk_model`. Three
consequences, in increasing order of seriousness:

1. `import src` is how a user reaches our library. There is no `import
   inferenceguard`. The name in `pyproject.toml` and the name you type are
   unrelated.
2. `src`, `web` and `scripts` are among the most commonly squatted top-level
   names in Python. Any other project in the same environment that does the same
   thing collides with us, and the failure mode is a silent wrong import.
3. It signals "application that was never meant to be installed" at exactly the
   moment we are claiming to be a library.

96 of 144 Python files use absolute `from src....` imports, so renaming the
directory is a genuinely large change. The staged fix:

- **Now:** add a real top-level `inferenceguard` package that is the documented
  public API, and stop shipping `web`/`scripts` as importable top-level
  packages. Small, additive, no churn.
- **Later (v2.0.0):** rename `src/` to `inferenceguard/` for real, with
  `src` kept as a deprecation shim for one minor version.

### 3.3 There is no extension interface, anywhere

```bash
$ grep -rn "Protocol\|abstractmethod" src/ --include=*.py | wc -l
1          # and that one hit is a field named `protocol_deviation`
```

Zero protocols. Zero abstract base classes. `InferenceGuardPipeline.__init__`
takes six subsystems typed `Optional[Any]`:

```python
def __init__(self, pseudonym_manager: Optional[Any] = None,
             risk_estimator: Optional[Any] = None,
             cue_attributor: Optional[Any] = None,
             rewriter_service: Optional[Any] = None,
             utility_evaluator: Optional[Any] = None,
             leakage_tracker: Optional[Any] = None, ...)
```

The dependency injection is already right, which is the hard part. What is
missing is any statement of *what shape* those six things have. A contributor
who wants to add a rewriter has to read `QwenPrivacyRewriterService` and guess,
and `CONTRIBUTING.md` tells them to

> "Register it as a method in `run_comparative_benchmark`"

that is, to edit a function in `src/evaluation/run.py`. Every new method is a
core-file edit and a merge conflict with every other new method.

JOSS asks that software be "designed for maintainable extension". This is the
single biggest architectural gap, and it is also the thing standing between us
and outside contributors: there is currently no way to extend InferenceGuard
without modifying it.

**Fix:** declare the six seams as `typing.Protocol`s, add a registry with
`importlib.metadata` entry-point discovery so a third-party package can register
a method without touching this repository, and make `run_comparative_benchmark`
read from the registry.

### 3.4 Notebooks and hosted models are explicitly out of scope

> "While useful for many areas of research, pre-trained machine learning models
> and notebooks are not in-scope for JOSS."

We have four notebooks at the repository root and two Hugging Face-hosted
checkpoints that the pipeline defaults to. Nothing here is disqualifying, but
the framing has to be right: **the contribution is the library**; the
checkpoints are artifacts it loads and the notebooks are how they were produced.
Move the notebooks to `notebooks/`, say in the README that they reproduce the
training rather than constitute the software, and make sure every claim in the
paper is reachable from installed code.

The related trap: JOSS says web-based tools are often out of scope for lack of
modularity and testability, and are in scope when they "expose a core library".
Our `web/` UI is a demo in front of `InferenceGuardPipeline`, which is the right
architecture. It is just not *visible* as the right architecture, because the
README leads with Colab and training. Lead with the library.

### 3.5 `requires-python` claims support we never test

`pyproject.toml` says `requires-python = ">=3.9"`. CI tests **3.11 only**, and
`requirements-ci.txt` pins `numpy==2.4.6` and `scipy==1.17.1`, neither of which
supports 3.9. So the floor is untested and probably false. Either test the range
we claim with a CI matrix, or raise the floor to what we actually support. A
matrix across 3.10 / 3.11 / 3.12 / 3.13 is cheap and is what reviewers expect.

### 3.6 Smaller things, each real

- **`ruff` is a declared dev dependency and never runs.** No lint job in CI. The
  "quality assurance" line in the reviewer's good-practices checklist is free
  points we are not taking.
- **The repository description is `MSML 641`** and there are no topics. That is
  the first text a reviewer sees. It should describe the software.
- **`CHANGELOG.md` and `CHANGES.md` both exist.** Pick one.
- **Four stray top-level directories** (`artifacts/`, `data/`, `experiments/`,
  `hf_roberta_risk_model/`) plus a `.pptx` and a `.bat` file. Course residue.
- **No `docs/` build.** `docs/` is 50 loose files, nine of them raw session
  logs and CSVs from the user study. A reviewer asked to assess API
  documentation has nowhere to land. Even a minimal MkDocs site with the four
  real documents and a generated API reference would fix this.
- **No `CITATION.cff` DOI field yet.** Correct for now: JOSS issues the archive
  DOI *after* review, and we then update the review issue with the version and
  DOI. Leave a placeholder and remember the step.

---

## 4. State of the field, with numbers

This is the raw material for the paper's required "state of the field" section
and its build-vs-contribute justification. Figures retrieved 31 December 2026.

| project | stars | last push | licence | what it actually does |
|---|---|---|---|---|
| `microsoft/presidio` | 12,971 | 2026-12-27 | MIT | **Explicit** PII detection and anonymization. Active, excellent, span-based. Does not model inference. |
| `NVIDIA/NeMo-Guardrails` | 7,903 | 2026-12-30 | NOASSERTION | Dialogue policy rails. Topic and safety control, not attribute inference. Non-OSI licence. |
| `protectai/llm-guard` | 3,235 | 2026-07-08 | MIT | Input/output scanners incl. PII. **Archived.** |
| `LeapBeyond/scrubadub` | 435 | 2023-09-01 | Apache-2.0 | Rule-based PII scrubbing. Unmaintained for 3+ years. |
| `eth-sri/SynthPAI` | 64 | 2025-07-27 | MIT | The dataset we train on. Data, not a library. Dormant ~17 months. |
| `eth-sri/llm-anonymization` | 23 | 2025-05-23 | MIT | Adversarial anonymization from the ICLR 2025 paper that defined this threat model. **Research code, dormant ~19 months.** |
| `tsinghua-fib-lab/AgentStealth` | 7 | 2025-12-02 | MIT | RL anonymizer against author profiling. Research code. |

Read that table as two clusters:

- **Maintained tools that solve a different problem.** Presidio and NeMo
  Guardrails are healthy, widely used, and deliberately scoped to explicit
  entities and dialogue policy. Neither estimates what a text *implies*.
- **Tools that solve our problem and are not maintained.** The ETH SRI work
  defined adversarial anonymization and produced SynthPAI; its code has not been
  touched in 19 months and has 23 stars. AgentStealth has 7. The most popular
  general-purpose scanner in the space, LLM Guard, is archived.

**There is no maintained, installable, tested library for inferential privacy.**
That is the gap, and it is a defensible one to claim in a paper.

### Build vs. contribute

JOSS now requires us to justify writing new software rather than contributing to
an existing project. The honest answers:

- **Why not contribute to Presidio?** Architecture mismatch, not politics.
  Presidio is a recognizer framework over explicit spans: a recognizer answers
  "is this span an entity". Inferential risk is a whole-text, multi-attribute,
  calibrated-probability question with a rewriting loop and an adversarial
  evaluation harness attached. It does not fit inside a recognizer, and bolting
  it on would distort a library that is excellent at what it does.
  **We integrate Presidio instead**: it is our explicit-PII layer and our
  published baseline. That is the cooperative framing and it happens to be true.
- **Why not contribute to `eth-sri/llm-anonymization`?** It is a paper
  reproduction, dormant for 19 months, with no package, no test suite and no
  release. There is nothing to contribute *to*. We cite it as the origin of the
  threat model and of the dataset.
- **What is genuinely new here?** Three things, and they are the spine of the
  paper: (1) a calibrated per-attribute risk estimator rather than a binary
  detector, with explicit and inferential risk reported separately and never
  averaged; (2) cumulative multi-turn leakage tracking, which no listed tool
  attempts; (3) a held-out adversarial evaluation harness with a model that is
  never used for training, selection or tuning, reporting Wilson intervals and
  refusing to claim differences the intervals do not support.

### The differentiator worth protecting

Our strongest and least copyable claim is the one that makes us look *worse* in
a marketing table: **on our held-out evaluation, Presidio is no better than no
protection at all against attribute inference** (ASR 0.360 vs 0.365), and is
*worse* than raw text on three of four attributes. We published that, with
intervals, including the finding that our fine-tuned rewriter is not
statistically distinguishable from prompt-only at n=50.

Keep that discipline. A reviewer who finds a project that reports its own null
results trusts everything else in the repository. It is also, concretely, the
evidence for the statement of need: it shows the existing maintained tool does
not solve this problem, measured rather than asserted.

---

## 5. What to build, in order

| # | change | why | size |
|---|---|---|---|
| 1 | Fix the two unguarded test modules | `pytest tests` errors on a clean checkout | XS |
| 2 | Top-level `inferenceguard` public API; stop shipping `web`/`scripts` | `import src` is not a library | S |
| 3 | `Protocol`s for the six pipeline seams + entry-point registry | nothing is extensible without editing core | M |
| 4 | CI: Python matrix + `ruff` lint job | we claim 3.9 and test 3.11 | S |
| 5 | README: lead with the library, add a 10-line quickstart, add the stack diagram | first thing a reviewer reads | S |
| 6 | `paper.md` + `paper.bib`, all six sections | required, and the AI disclosure needs team agreement | M |
| 7 | `.mailmap`; resolve the misattributed commits | `git shortlog -sne` reports 15 people | XS |
| 8 | Repo description and topics | currently "MSML 641" | XS |
| 9 | Move notebooks to `notebooks/`; clear top-level residue | notebooks are out of scope; say so | S |
| 10 | MkDocs site with generated API reference | reviewers assess API docs | M |

Items 1 to 5 are being opened as pull requests now. Items 6 to 10 are being
opened as issues, scoped so that someone outside the original five can pick one
up.

---

## 6. Runway to 15 March 2027

The constraint is not work, it is *visible, distributed* work over time.

**January.** Land items 1 to 5. Publish to PyPI so `pip install inferenceguard`
is real. Write `paper.md` and circulate the AI disclosure wording for all five
authors to agree. Get the `.mailmap` and repository metadata right.

**February.** Items 6 to 10. Get the benchmark reproducible end to end from a
fresh clone by someone who did not write it, and have one of us actually do that
on a clean machine and file what breaks. Start looking for a first outside
user; even one person running our benchmark and opening an issue is a research
impact indicator we currently do not have.

**Early March.** Freeze features. Tag `v1.1.0`. Re-read the review criteria
cold against the repository. Submit on or after 15 March.

Two standing rules for the runway, both from JOSS's own pre-review gates:

- Commits land throughout, from more than one maintainer. A quiet February
  followed by a busy March reads exactly like the pattern JOSS says it rejects.
- Every number that appears in the paper comes from a committed artifact that a
  committed script regenerates. We already have that rule in `CONTRIBUTING.md`.
  Do not relax it for the paper.

---

## 7. Honest risk register

| risk | likelihood | what to do |
|---|---|---|
| Reviewer reads the commit graph as a course project that stopped | **high if December repeats** | keep a real rhythm Jan to Mar; the fix is behavioural, not technical |
| "Scope: this is a model and some notebooks" | medium | §3.4: lead with the library, move the notebooks, make the API the front door |
| AI disclosure handled badly | medium | write it early, honestly, with all five authors agreeing; it is mandatory |
| Research impact statement is thin | **high** | this is our weakest section; get one external user or reproduction before March |
| Reviewer cannot install and run it | medium | §3.1 and §3.2; then have someone do a cold clone-install-run and file what breaks |
| Bingqi's contribution questioned | low | 18 commits clears the bar, but more between now and March would settle it |

---

## 8. Verdict

**Not yet eligible, and the only reason is the six-month public-history rule.**
Everything else on the hard-requirements list is either passing or is a few days
of work. The software is well past the "minor utility" bar at 17.4k LOC of
`src/` with eleven subsystems, a real test suite, CI, community files, a tagged
release and a genuine research application in a field where no maintained
alternative exists.

The two things that would actually sink a submission are both fixable now: a
test suite that errors on a clean machine, and a library you reach by typing
`import src`. Fix those two, keep committing through February, write the paper
honestly, and this is a credible submission in March.
