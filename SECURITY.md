# Security and privacy policy

InferenceGuard handles text that people consider sensitive, so we treat
security and privacy problems as the most serious class of bug.

## Supported versions

| Version | Supported |
|---|---|
| Latest release and `main` | Yes |
| Anything older | No: upgrade to the latest release |

## What to report

Please report anything that could expose a user's text or let someone learn
more about a user than they intended. For example:

- User text leaving the machine when the user expects local-only processing
- Raw text appearing in logs, traces, error messages, telemetry or stored files
- One caller seeing another caller's text, session or pseudonym mappings
- Pseudonyms that can be reversed, or session aliases that leak across sessions
- A message reported as "protected" when identifiers remain
- Secrets, tokens or credentials committed to the repository
- Personal information in committed data, logs or user-study records
- Ordinary vulnerabilities in the web API (`web/api.py`, `src/api/app.py`),
  such as injection, path traversal or denial of service

## How to report

**Please do not open a public issue, pull request or discussion for a
security or privacy problem.** Public reports put users at risk before a fix
is available.

Report privately instead:

1. **Preferred:** use GitHub private vulnerability reporting: open the
   repository's **Security** tab and choose **Report a vulnerability**.
   *(Maintainers: enable this under Settings → Code security.)*
2. **Or email:** **govind02@umd.edu**

Please include:

- What the problem is and what it lets an attacker do
- Steps to reproduce, using **invented** text only, never real personal data
- The version or commit, how you ran it (local, Docker, remote backend) and
  which environment variables were set
- Whether you plan to disclose it publicly, and when

## What happens next

- We acknowledge your report within **5 working days**.
- We confirm the problem and agree a fix timeline with you within **14 days**.
- We fix it, release the fix, and publish an advisory crediting you, unless
  you prefer to stay anonymous.
- We ask that you give us **90 days** from the acknowledgement before
  disclosing publicly, or less if a fix is released sooner.

## What InferenceGuard does and does not promise

InferenceGuard **reduces** what a model can infer from text. It **does not
make anyone anonymous**, and its risk scores are estimates. These are known
properties, not vulnerabilities, and they are documented in
[docs/engineering/known-limitations.md](docs/engineering/known-limitations.md):

- Conversation state, including raw turn text, is held in process memory.
- With `IG_MODEL_BACKEND=remote`, text is sent to the configured hosted model
  endpoints.
- The Business gateway forwards protected text to an upstream model you
  configure.

## Safe configuration

| Setting | Safe value | Why |
|---|---|---|
| `IG_DEBUG_TRACE` | `false` | The debug trace holds the last caller's raw text. Never enable it on a shared or public server |
| `IG_DEMO_MODE` | `false` | Demo replies are canned and claim completed actions |
| `HF_TOKEN` | Only in `.env`, never committed | Write tokens can publish models |
| Host | `127.0.0.1` for personal use | Binding to `0.0.0.0` exposes the API to your network |

## Data in this repository

The repository is meant to contain synthetic data only. If you find anything
that looks like a real person's information in committed files or their
history, report it privately as above. We will remove it and, where needed,
clean the history.
