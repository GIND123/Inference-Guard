# Contributing to InferenceGuard

Thank you for helping. InferenceGuard is research software for measuring and
reducing *inferential* privacy leakage in text: what a language model can
infer about an author (age, location, occupation, education) from ordinary
clues, not only from explicit identifiers.

Contributions of every size are welcome: bug reports, documentation fixes,
new evaluation data, baselines, tests and features.

By taking part you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to get help or report a problem

| You want to | Do this |
|---|---|
| Ask a usage question | Open an issue and describe what you tried. Label it `question` if you can |
| Report a bug | Open an issue with the **Bug report** template |
| Suggest a feature or a new baseline | Open an issue with the **Feature request** template |
| Report a security or privacy problem | **Do not open a public issue.** Follow [SECURITY.md](SECURITY.md) |

Maintainers aim to reply to issues within two weeks.

## The one rule about data

This is a privacy project, so issues and pull requests must never contain
real personal information, yours or anyone else's.

- Use invented examples. The ones in the README are a good model.
- Do not paste SynthPAI comment text into issues. Refer to a comment by its
  `id` instead. SynthPAI is CC-BY-NC-SA-4.0 and is not covered by this
  project's MIT license.
- Do not commit user-study data without the study owner's agreement and a
  check that it contains nothing identifying.
- Never commit secrets. `.env` is gitignored; keep it that way.

## Setting up a development environment

Python 3.11 is what CI uses.

```bash
git clone https://github.com/GIND123/Inference-Guard.git
cd Inference-Guard
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU is enough for the tests
pip install -r requirements-ci.txt
pip install -e ".[dev]"
```

Optional extras for the full Presidio baseline:

```bash
pip install presidio-analyzer presidio-anonymizer spacy
python -m spacy download en_core_web_lg
```

To work with the raw SynthPAI text, fetch it at the pinned revision (it is
never committed):

```bash
python scripts/prepare_data.py
```

## Running the tests

```bash
pytest tests -q -o pythonpath=.              # what CI runs
pytest tests -q -o pythonpath=. --run-slow   # also downloads real models; may need a GPU
```

Skipped tests are expected on a machine without the full model stack. A
non-zero exit means something is actually broken. See
[tests/README.md](tests/README.md) for the three test tiers and how to guard
a test that needs a heavy dependency.

## Making a change

1. **Open or find an issue first** for anything larger than a typo, so we can
   agree on the approach before you write code.
2. **Branch from `main`.** Use a short prefix that says what kind of change it
   is, for example `fix/`, `feat/`, `docs/`, `eval/` or `infra/`.
3. **Keep each pull request to one change.** Small PRs are reviewed faster.
4. **Add or update tests.** A bug fix should come with a test that fails
   without the fix.
5. **Update the documentation** that your change affects: the README,
   [docs/API.md](docs/API.md), [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md),
   or a docstring.
6. **Open a pull request** against `main`. Say what changed, why, and how you
   tested it. Link the issue with `Closes #123`.
7. **CI must pass** and at least one maintainer must approve before merging.

### Style

- Follow the style of the surrounding code: type hints, module docstrings,
  and a one-line docstring on public functions and classes.
- `ruff` is in the `dev` extra. Run `ruff check` on the files you changed
  before pushing.
- Keep heavy imports (`torch`, `transformers`) out of modules that do not
  need them, so the lightweight parts stay importable without a GPU stack.
- Write commit messages in the imperative ("Add X", "Fix Y") and say why the
  change was needed.

## Rules for evaluation work

These rules keep our numbers honest. Changes that break them will not be
merged.

- **The held-out attacker stays held out.** `microsoft/Phi-4-mini-instruct` in
  `src/evaluation/attacker.py` must never be used to train, select, filter or
  tune anything.
- **Splits are by author profile, never by comment.** Use the committed splits
  in `data/splits/`, checked by `python scripts/check_splits.py`.
- **Pin what you measure.** Record the model ID and Hub revision, dataset
  revision, command, seed and hardware with every result.
- **Commit the evidence.** A number quoted in a document must come from a
  committed artifact that a committed script can regenerate.
- **Report uncertainty.** At small sample sizes, attach intervals (for example
  with `scripts/heldout_intervals.py`) and do not claim differences the
  intervals do not support.
- **Explicit PII and inferential risk are reported separately**, never
  averaged into a single score.

## Adding a new rewriting or redaction method

A new method should be comparable with the existing four (`raw`, `presidio`,
`prompt_baseline`, `qlora_sft`). You no longer edit `src/evaluation/run.py` to
add one: methods register themselves.

1. Implement `rewrite(text) -> str`. That is the whole interface, described by
   `inferenceguard.protocols.RewriteMethod`. Nothing to inherit from.
2. Register a factory for it. The factory receives a `MethodContext` carrying
   the shared subsystems and is called once per run, not once per sample, so
   anything expensive belongs in the factory rather than in `rewrite`.

   ```python
   from inferenceguard.registry import MethodContext, register

   class StripRareWords:
       def rewrite(self, text: str) -> str:
           ...

   @register(
       "strip_rare_words",
       label="Strip rare words",
       description="Removes low-frequency tokens that act as location cues.",
       requires_models=False,
   )
   def build_strip_rare_words(context: MethodContext) -> StripRareWords:
       return StripRareWords()
   ```

   If it belongs in this repository, register it in `src/evaluation/methods.py`
   alongside the built-in four. Declare `requires_models` honestly: it is what
   tells the harness whether your method can run in a no-download test.
3. Add a unit test that runs without downloading models. Because the method is
   now a plain object, you can build it with fakes and assert on its output
   directly; see `tests/test_rewrite_method_registry.py`.
4. Report its attack success rate, utility metrics and latency alongside the
   existing rows. It appears in the table automatically, under the `label` you
   registered.

### Publishing a method from your own package

You do not need a pull request here at all. Publish an entry point and our
benchmark will discover it:

```toml
[project.entry-points."inferenceguard.rewrite_methods"]
my-method = "mypackage.methods:build_my_method"
```

Then `python -m src.evaluation.run --methods raw my-method` compares yours
against the baseline. A plugin that fails to import is logged and skipped rather
than being fatal, but it stays unregistered, so asking for it by name raises
instead of silently measuring raw text.

### Replacing a pipeline subsystem

The six subsystems `InferenceGuardPipeline` composes (pseudonym manager, risk
estimator, cue attributor, rewriter service, utility evaluator, leakage tracker)
each have a `typing.Protocol` in `inferenceguard.protocols` documenting the
contract, including the invariants implementers must honour. Pass your own to
the constructor. Nothing needs to subclass anything.

## Recognition

Everyone who contributes is credited in the release notes. Significant
contributors may be invited to be authors of future papers about the
software, following the [JOSS authorship policy](https://joss.readthedocs.io/en/latest/submitting.html#authorship).

## Project governance

InferenceGuard is maintained by its five original authors, listed in
[LICENSE](LICENSE). Decisions are made by discussion in issues and pull
requests, and by agreement among the maintainers when that is needed. A pull
request needs approval from at least one maintainer who did not write it.
