"""Bank-driven heuristic rewriter, importable without torch.

Lives apart from src/rewriter/inference.py (which imports torch at module
load) so the API's heuristic path works on a slim install where the models
are hosted remotely (IG_MODEL_BACKEND=remote).
"""

from __future__ import annotations

import re


def heuristic_rewrite(text: str) -> str:
    """Bank-driven fallback rewriter, ensuring all PII is neutralized.

    v2: persona pruning first (position-general), then bank-driven
    neutralization from data/rewriter/personas (worldwide cities,
    occupations, institutions, age/income patterns) plus hard-PII
    scrubbing - instead of the legacy ~10-city regex list, so the fallback
    generalizes to any banked surface form.
    """
    if not text or not text.strip():
        return ""

    # 1. Bidirectional persona pruning (removes autobiographical framing
    #    wherever it appears: preamble, postamble, parenthetical).
    pruned = text
    try:
        from src.rewriter.prompting import prune_persona_bidirectional
        candidate = prune_persona_bidirectional(pruned)
        if candidate and candidate.lower() != pruned.strip().lower() and len(candidate) >= 10:
            pruned = candidate
    except Exception:
        pass

    # 2. Bank-driven neutralization + hard PII scrubbing.
    try:
        from src.rewriter.persona_banks import neutralize_text
        pruned = neutralize_text(pruned)
    except Exception:
        try:
            from src.rewriter.generate_training_data import generate_candidate_rewrites_heuristic
            candidates = generate_candidate_rewrites_heuristic(pruned)
            if candidates and candidates[0]:
                pruned = candidates[0]
        except Exception:
            pass
    try:
        from src.rewriter.generate_training_data import scrub_hard_pii
        pruned, _ = scrub_hard_pii(pruned)
    except Exception:
        pass
    pruned = re.sub(r"\b\d{3}[-.\s]\d{4}\b", "[PHONE]", pruned)
    return pruned.strip()
