"""Lookahead-Free Financial Tone NLP & Causal Feature Pipeline.

Implements a Loughran-McDonald inspired financial lexicon with:
1. Multi-word financial phrase matching (e.g., ``material weakness``,
   ``margin expansion``, ``covenant breach``, ``free cash flow``).
2. Clause-bounded negation & mitigation scope parsing (preventing false
   penalties on healthy boilerplate like ``no material weakness``).
3. Section-aware weighting across ``item_2_02_release``, ``item_7_mda``,
   ``qa_transcript``, and ``item_1a_risk_factors``, plus unscripted Q&A vs.
   prepared remarks divergence.
4. Strictly causal expanding-window TF-IDF weighting and prior-filing cosine
   dissimilarity (Lazy Prices Risk-Factor & MD&A change score) where every
   corpus statistic at time t depends ONLY on filings accepted strictly
   before t.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Mapping

from src.pit_ledger import FilingRecord, PointInTimeLedger

# Token stream preserves words (including hyphenated compounds) and major clause boundaries
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|[.;:!?]")

CLAUSE_BREAK_TOKENS: frozenset[str] = frozenset({
    ".", ";", ":", "!", "?", "but", "however", "although", "yet", "whereas", "despite",
})

NEGATION_TRIGGERS: frozenset[str] = frozenset({
    "not", "no", "never", "neither", "nor", "without", "none", "nothing",
    "cannot", "cant", "unable", "failed", "fail", "absence", "lack", "lacks",
    "lacking", "mitigated", "offset", "eliminated", "avoided", "free",
})

STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "as",
    "by", "at", "from", "is", "are", "was", "were", "be", "been", "being", "that",
    "this", "these", "those", "it", "its", "our", "we", "they", "their", "which",
    "while", "during", "through", "into", "over", "under", "about", "such", "than",
    "then", "also", "other", "more", "most", "some", "any", "all", "each", "both",
    "has", "have", "had", "do", "does", "did", "would", "should", "can",
})

POSITIVE_UNIGRAMS: frozenset[str] = frozenset({
    "accretive", "accelerate", "accelerated", "accelerating", "acceleration",
    "achieve", "achieved", "advantage", "advantageous", "beat", "beats",
    "benefited", "beneficial", "breakthrough", "confident", "confidence",
    "constructive", "deleveraging", "deliver", "delivered", "disciplined",
    "durable", "efficiency", "efficiencies", "encouraging", "enhanced",
    "exceed", "exceeded", "exceeding", "exceptional", "expand", "expanded",
    "expanding", "expansion", "favorable", "favorably", "gain", "gains",
    "growth", "healthy", "improve", "improved", "improvement", "improvements",
    "improving", "innovative", "innovation", "leader", "leadership", "momentum",
    "opportunity", "opportunities", "optimistic", "outperform", "outperformed",
    "outperformance", "positive", "positively", "profitable", "profitability",
    "progress", "raised", "record", "resilient", "resilience", "robust",
    "solid", "strength", "strengthen", "strengthened", "strengthening",
    "strong", "stronger", "strongest", "succeed", "succeeded", "success",
    "successful", "superior", "surpass", "surpassed", "sustainable", "sustained",
    "tailwind", "tailwinds", "upgrade", "upgraded", "upside", "visibility",
    "win", "wins", "backlog", "upswing",
})

NEGATIVE_UNIGRAMS: frozenset[str] = frozenset({
    "adverse", "adversely", "allegation", "allegations", "attrition", "bankruptcy",
    "breach", "breached", "burden", "challenges", "challenging", "closure",
    "closures", "compressed", "compression", "concern", "concerns", "constrain",
    "constrained", "constraint", "constraints", "contracted", "contraction",
    "costly", "curtail", "curtailed", "curtailment", "cut", "cuts", "decline",
    "declined", "declining", "default", "defaults", "deficiency", "deficit",
    "delay", "delayed", "delays", "delinquency", "delinquencies", "deteriorate",
    "deteriorated", "deteriorating", "deterioration", "difficult", "difficulty",
    "disruption", "disruptions", "downgrade", "downgraded", "downside", "downturn",
    "drop", "dropped", "erosion", "erode", "eroded", "exposed", "fail", "failed",
    "failure", "favorable-offset", "glut", "headwind", "headwinds", "impair",
    "impaired", "impairment", "inability", "inadequate", "insolvency",
    "layoff", "layoffs", "loss", "losses", "lowered", "miss", "missed",
    "missed-expectations", "negative", "negatively", "non-performing", "obstacle",
    "overdue", "penalty", "penalties", "pressure", "pressured", "pressures",
    "recall", "recession", "restatement", "restated", "restructure", "restructured",
    "restructuring", "shortage", "shortages", "shortfall", "shrink", "shrinking",
    "slowdown", "slowed", "slowing", "slump", "soften", "softened", "softness",
    "strain", "strained", "stress", "subdued", "suspend", "suspended", "tariff",
    "tariffs", "termination", "tightening", "trouble", "underperform",
    "underperformed", "unfavorable", "unprofitable", "weak", "weaken", "weakened",
    "weakening", "weakness", "write-down", "writedown", "write-off", "writeoff",
})

UNCERTAINTY_UNIGRAMS: frozenset[str] = frozenset({
    "ambiguity", "ambiguous", "anticipate", "anticipated", "approximate",
    "approximately", "assume", "assumed", "assumption", "assumptions",
    "cautious", "cautiously", "contingent", "contingency", "could", "depend",
    "dependent", "depends", "doubt", "doubts", "fluctuate", "fluctuation",
    "fluctuations", "hesitant", "indefinite", "indeterminate", "instability",
    "may", "might", "pending", "possible", "possibly", "potential", "potentially",
    "predict", "predicted", "preliminary", "risk", "risks", "speculate",
    "speculative", "subject", "tentative", "uncertain", "uncertainty",
    "uncertainties", "unclear", "unpredictable", "unresolved", "unsettled",
    "variability", "variable", "volatile", "volatility",
})

LITIGIOUS_UNIGRAMS: frozenset[str] = frozenset({
    "alleged", "antitrust", "arbitration", "claim", "claims", "compliant",
    "consent", "court", "covenant", "covenants", "damages", "decree",
    "dispute", "disputes", "enforcement", "indemnify", "indemnification",
    "injunction", "inquiry", "investigation", "lawsuit", "lawsuits", "legal",
    "liability", "litigate", "litigation", "plaintiff", "regulatory",
    "regulator", "regulators", "sanction", "sanctions", "settlement",
    "subpoena", "subpoenas", "sued", "verdict", "violation", "violations",
})

STRONG_MODAL: frozenset[str] = frozenset({
    "will", "must", "shall", "always", "definitely", "certainly", "committed",
    "unequivocally", "clearly", "undoubtedly",
})

WEAK_MODAL: frozenset[str] = frozenset({
    "may", "might", "could", "possibly", "potentially", "appears", "suggests",
    "believes", "expects", "hopes", "perhaps",
})

# Multi-word phrases checked before unigrams (normalized with underscores)
PHRASE_CATEGORIES: dict[tuple[str, ...], tuple[str, str]] = {
    ("margin", "expansion"): ("positive", "margin_expansion"),
    ("operating", "leverage"): ("positive", "operating_leverage"),
    ("free", "cash", "flow"): ("positive", "free_cash_flow"),
    ("guidance", "raised"): ("positive", "guidance_raised"),
    ("raised", "guidance"): ("positive", "raised_guidance"),
    ("record", "revenue"): ("positive", "record_revenue"),
    ("share", "repurchase"): ("positive", "share_repurchase"),
    ("pricing", "power"): ("positive", "pricing_power"),
    ("order", "backlog"): ("positive", "order_backlog"),
    ("debt", "reduction"): ("positive", "debt_reduction"),
    ("beat", "expectations"): ("positive", "beat_expectations"),
    ("double", "digit"): ("positive", "double_digit"),
    ("cash", "generation"): ("positive", "cash_generation"),
    ("material", "weakness"): ("negative", "material_weakness"),
    ("going", "concern"): ("negative", "going_concern"),
    ("covenant", "breach"): ("negative", "covenant_breach"),
    ("guidance", "lowered"): ("negative", "guidance_lowered"),
    ("lowered", "guidance"): ("negative", "lowered_guidance"),
    ("margin", "compression"): ("negative", "margin_compression"),
    ("inventory", "glut"): ("negative", "inventory_glut"),
    ("supply", "chain", "disruption"): ("negative", "supply_chain_disruption"),
    ("credit", "loss"): ("negative", "credit_loss"),
    ("cash", "burn"): ("negative", "cash_burn"),
    ("revenue", "shortfall"): ("negative", "revenue_shortfall"),
    ("missed", "expectations"): ("negative", "missed_expectations"),
    ("regulatory", "scrutiny"): ("litigious", "regulatory_scrutiny"),
    ("class", "action"): ("litigious", "class_action"),
    ("sec", "inquiry"): ("litigious", "sec_inquiry"),
    ("internal", "control", "deficiency"): ("negative", "internal_control_deficiency"),
}

DEFAULT_SECTION_WEIGHTS: dict[str, float] = {
    "qa_transcript": 0.35,
    "item_7_mda": 0.30,
    "item_2_02_release": 0.25,
    "item_1a_risk_factors": 0.10,
}


@dataclass(frozen=True)
class SectionToneMetrics:
    """Lexicon & negation-adjusted tone breakdown for a single filing section."""

    section_name: str
    token_count: int
    pos_hits: int
    neg_hits: int
    negated_pos_hits: int
    mitigated_neg_hits: int
    eff_pos: float
    eff_neg: float
    uncertainty_hits: int
    litigious_hits: int
    strong_modal_hits: int
    weak_modal_hits: int
    net_tone: float
    polarity_intensity: float
    uncertainty_ratio: float
    litigious_ratio: float
    modal_conviction: float
    matched_pos_terms: tuple[str, ...]
    matched_neg_terms: tuple[str, ...]
    content_counts: dict[str, int] = field(repr=False)


@dataclass(frozen=True)
class CausalToneFeatures:
    """Strictly causal NLP & textual-diff feature vector emitted at acceptance time."""

    accession_no: str
    cik: str
    ticker: str
    fiscal_period: str
    acceptance_datetime: datetime
    weighted_net_tone: float
    tfidf_net_tone: float
    qa_scripted_divergence: float
    uncertainty_ratio: float
    litigious_ratio: float
    modal_conviction: float
    delta_tone: float
    risk_factor_change: float
    mda_change: float
    raw_composite_tone: float
    causal_tone_z: float
    is_warmed_up: bool
    prior_accession_no: str | None
    corpus_docs_prior: int
    section_metrics: dict[str, SectionToneMetrics]


def tokenize_with_clauses(text: str) -> list[str]:
    """Extracts lowercase financial words & clause punctuation markers."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def extract_lexicon_stream(text: str) -> tuple[list[tuple[str, str]], Counter[str], int]:
    """Parses text into phrase-resolved semantic tokens and content term counts.

    Returns:
        (stream, content_counts, word_token_count)
        where each item in ``stream`` is ``(token, role)`` with ``role`` in
        ``{"clause", "neg", "pos", "neg_lex", "uncert", "litig", "strong", "weak", "other"}``.
    """
    raw_tokens = tokenize_with_clauses(text)
    stream: list[tuple[str, str]] = []
    content_counts: Counter[str] = Counter()
    word_count = 0

    i = 0
    n = len(raw_tokens)
    while i < n:
        tok = raw_tokens[i]
        if tok in {".", ";", ":", "!", "?"}:
            stream.append((tok, "clause"))
            i += 1
            continue

        word_count += 1

        # Greedy 3-gram then 2-gram match
        matched_phrase = False
        for span in (3, 2):
            if i + span <= n:
                gram = tuple(raw_tokens[i : i + span])
                if gram in PHRASE_CATEGORIES:
                    cat, canonical = PHRASE_CATEGORIES[gram]
                    role = {
                        "positive": "pos",
                        "negative": "neg_lex",
                        "litigious": "litig",
                        "uncertainty": "uncert",
                    }[cat]
                    stream.append((canonical, role))
                    content_counts[canonical] += 1
                    i += span
                    matched_phrase = True
                    break
        if matched_phrase:
            continue

        if tok not in STOPWORDS and len(tok) > 1:
            content_counts[tok] += 1

        if tok in CLAUSE_BREAK_TOKENS:
            stream.append((tok, "clause"))
        elif tok in NEGATION_TRIGGERS:
            stream.append((tok, "neg"))
        elif tok in POSITIVE_UNIGRAMS:
            stream.append((tok, "pos"))
        elif tok in NEGATIVE_UNIGRAMS:
            stream.append((tok, "neg_lex"))
        elif tok in UNCERTAINTY_UNIGRAMS:
            stream.append((tok, "uncert"))
        elif tok in LITIGIOUS_UNIGRAMS:
            stream.append((tok, "litig"))
        elif tok in STRONG_MODAL:
            stream.append((tok, "strong"))
        elif tok in WEAK_MODAL:
            stream.append((tok, "weak"))
        else:
            stream.append((tok, "other"))
        i += 1

    return stream, content_counts, word_count


def score_section_text(
    section_name: str,
    text: str,
    negation_window: int = 4,
    mitigation_credit: float = 0.25,
) -> SectionToneMetrics:
    """Scores a single filing section with clause-bounded negation scope."""
    stream, content_counts, word_count = extract_lexicon_stream(text)

    pos_hits = 0
    neg_hits = 0
    negated_pos = 0
    mitigated_neg = 0
    eff_pos = 0.0
    eff_neg = 0.0
    uncert_hits = 0
    litig_hits = 0
    strong_hits = 0
    weak_hits = 0
    matched_pos: list[str] = []
    matched_neg: list[str] = []

    neg_countdown = 0
    n_stream = len(stream)
    for idx, (tok, role) in enumerate(stream):
        if role == "clause":
            neg_countdown = 0
            continue
        if role == "neg":
            neg_countdown = negation_window
            continue

        next_tok, next_role = stream[idx + 1] if idx + 1 < n_stream else ("", "clause")
        in_neg = neg_countdown > 0
        if role == "pos":
            pos_hits += 1
            if in_neg:
                negated_pos += 1
                eff_neg += 1.0
                matched_neg.append(f"NOT_{tok}")
                if next_tok in {"or", "nor"}:
                    neg_countdown = 3
                elif next_role == "pos":
                    neg_countdown = 2
                else:
                    neg_countdown = 0
                continue
            eff_pos += 1.0
            matched_pos.append(tok)
        elif role == "neg_lex":
            neg_hits += 1
            if in_neg:
                # e.g., "no material weakness", "without default or covenant breach"
                mitigated_neg += 1
                eff_pos += mitigation_credit
                matched_pos.append(f"MITIGATED_{tok}")
                if next_tok in {"or", "nor"}:
                    neg_countdown = 3
                elif next_role == "neg_lex":
                    neg_countdown = 2
                else:
                    neg_countdown = 0
                continue
            eff_neg += 1.0
            matched_neg.append(tok)
        elif role == "uncert":
            if not in_neg:
                uncert_hits += 1
            elif next_tok not in {"or", "nor"}:
                neg_countdown = 0
                continue
        elif role == "litig":
            if not in_neg:
                litig_hits += 1
            elif next_tok not in {"or", "nor"}:
                neg_countdown = 0
                continue
        elif role == "strong":
            strong_hits += 1
        elif role == "weak":
            weak_hits += 1

        if neg_countdown > 0:
            neg_countdown -= 1

    # Smooth Laplace net tone in [-1, 1]
    net_tone = (eff_pos - eff_neg) / (eff_pos + eff_neg + 1.0)
    denom_words = max(word_count, 1)
    polarity_intensity = (eff_pos - eff_neg) / denom_words
    uncert_ratio = uncert_hits / denom_words
    litig_ratio = litig_hits / denom_words
    modal_conviction = (strong_hits - weak_hits) / (strong_hits + weak_hits + 1.0)

    return SectionToneMetrics(
        section_name=section_name,
        token_count=word_count,
        pos_hits=pos_hits,
        neg_hits=neg_hits,
        negated_pos_hits=negated_pos,
        mitigated_neg_hits=mitigated_neg,
        eff_pos=eff_pos,
        eff_neg=eff_neg,
        uncertainty_hits=uncert_hits,
        litigious_hits=litig_hits,
        strong_modal_hits=strong_hits,
        weak_modal_hits=weak_hits,
        net_tone=net_tone,
        polarity_intensity=polarity_intensity,
        uncertainty_ratio=uncert_ratio,
        litigious_ratio=litig_ratio,
        modal_conviction=modal_conviction,
        matched_pos_terms=tuple(matched_pos),
        matched_neg_terms=tuple(matched_neg),
        content_counts=dict(content_counts),
    )


def _cosine_similarity(
    vec_a: Mapping[str, float],
    vec_b: Mapping[str, float],
) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


class CausalToneEngine:
    """Strictly causal SEC filing NLP scorer with expanding-window TF-IDF & PiT Z-scores.

    Every document d_t is scored using ONLY document frequencies, prior-company
    filings, and cross-sectional raw tone history observed strictly before
    ``d_t.acceptance_datetime``.
    """

    def __init__(
        self,
        section_weights: Mapping[str, float] | None = None,
        warmup_min_docs: int = 6,
        z_clip: float = 3.0,
    ) -> None:
        self.section_weights = dict(section_weights or DEFAULT_SECTION_WEIGHTS)
        self.warmup_min_docs = warmup_min_docs
        self.z_clip = z_clip

    def _idf_lookup(self, term: str, doc_freq: Mapping[str, int], n_docs: int) -> float:
        if n_docs <= 0:
            return 1.0
        df = doc_freq.get(term, 0)
        return math.log((n_docs + 1.0) / (df + 1.0)) + 1.0

    def _tfidf_vector(
        self,
        counts: Mapping[str, int],
        doc_freq: Mapping[str, int],
        n_docs: int,
    ) -> dict[str, float]:
        if not counts:
            return {}
        mean_tf = sum(counts.values()) / len(counts)
        denom = 1.0 + math.log(max(mean_tf, 1.0))
        vec: dict[str, float] = {}
        for term, c in counts.items():
            if c <= 0:
                continue
            tf_sub = (1.0 + math.log(c)) / denom
            vec[term] = tf_sub * self._idf_lookup(term, doc_freq, n_docs)
        return vec

    def score_filing_against_state(
        self,
        filing: FilingRecord,
        prior_filing: FilingRecord | None,
        prior_section_metrics: Mapping[str, SectionToneMetrics] | None,
        prior_weighted_tone: float | None,
        doc_freq_prior: Mapping[str, int],
        n_docs_prior: int,
        raw_history_prior: list[float],
        resolved_ticker: str | None = None,
    ) -> CausalToneFeatures:
        """Scores one filing against an immutable snapshot of prior corpus state."""
        sec_metrics: dict[str, SectionToneMetrics] = {}
        for sec_name, sec_text in filing.sections.items():
            sec_metrics[sec_name] = score_section_text(sec_name, sec_text)

        # Weighted section net tone
        total_w = 0.0
        weighted_tone = 0.0
        weighted_uncert = 0.0
        weighted_litig = 0.0
        weighted_modal = 0.0
        combined_counts: Counter[str] = Counter()

        for sec_name, m in sec_metrics.items():
            w = self.section_weights.get(sec_name, 0.15)
            if m.token_count == 0:
                continue
            total_w += w
            weighted_tone += w * m.net_tone
            weighted_uncert += w * m.uncertainty_ratio
            weighted_litig += w * m.litigious_ratio
            weighted_modal += w * m.modal_conviction
            combined_counts.update(m.content_counts)

        if total_w > 0.0:
            weighted_tone /= total_w
            weighted_uncert /= total_w
            weighted_litig /= total_w
            weighted_modal /= total_w

        # Q&A vs Scripted divergence
        qa_m = sec_metrics.get("qa_transcript")
        scripted_parts = [
            sec_metrics[s]
            for s in ("item_7_mda", "item_2_02_release")
            if s in sec_metrics and sec_metrics[s].token_count > 0
        ]
        if qa_m and qa_m.token_count > 0 and scripted_parts:
            scripted_tone = sum(p.net_tone for p in scripted_parts) / len(scripted_parts)
            qa_div = qa_m.net_tone - scripted_tone
        else:
            qa_div = 0.0

        # Causal TF-IDF polarity score (strictly using prior df & n_docs)
        tfidf_vec = self._tfidf_vector(combined_counts, doc_freq_prior, n_docs_prior)
        pos_tfidf = 0.0
        neg_tfidf = 0.0
        for sec_m in sec_metrics.values():
            w = self.section_weights.get(sec_m.section_name, 0.15)
            for term in sec_m.matched_pos_terms:
                base = term.removeprefix("MITIGATED_")
                weight = tfidf_vec.get(base, 1.0)
                factor = 0.25 if term.startswith("MITIGATED_") else 1.0
                pos_tfidf += w * factor * weight
            for term in sec_m.matched_neg_terms:
                base = term.removeprefix("NOT_")
                neg_tfidf += w * tfidf_vec.get(base, 1.0)
        tfidf_net_tone = (pos_tfidf - neg_tfidf) / (pos_tfidf + neg_tfidf + 1.0)

        # Prior-filing cosine dissimilarity ("Lazy Prices" Risk-Factor / MD&A change)
        delta_tone = 0.0
        risk_change = 0.0
        mda_change = 0.0
        if prior_filing is not None and prior_section_metrics is not None:
            if prior_weighted_tone is not None:
                delta_tone = weighted_tone - prior_weighted_tone

            cur_risk = sec_metrics.get("item_1a_risk_factors")
            prev_risk = prior_section_metrics.get("item_1a_risk_factors")
            if cur_risk and prev_risk and cur_risk.content_counts and prev_risk.content_counts:
                v1 = self._tfidf_vector(cur_risk.content_counts, doc_freq_prior, n_docs_prior)
                v2 = self._tfidf_vector(prev_risk.content_counts, doc_freq_prior, n_docs_prior)
                risk_change = 1.0 - _cosine_similarity(v1, v2)

            cur_mda = sec_metrics.get("item_7_mda")
            prev_mda = prior_section_metrics.get("item_7_mda")
            if cur_mda and prev_mda and cur_mda.content_counts and prev_mda.content_counts:
                v1 = self._tfidf_vector(cur_mda.content_counts, doc_freq_prior, n_docs_prior)
                v2 = self._tfidf_vector(prev_mda.content_counts, doc_freq_prior, n_docs_prior)
                mda_change = 1.0 - _cosine_similarity(v1, v2)

        # Signed innovation interaction: big Risk-Factor shifts amplify tone polarity
        directional_risk_shock = math.copysign(risk_change, weighted_tone) if risk_change > 0 else 0.0

        raw_composite = (
            0.42 * weighted_tone
            + 0.26 * tfidf_net_tone
            + 0.16 * qa_div
            + 0.14 * delta_tone
            + 0.08 * weighted_modal
            + 0.06 * directional_risk_shock
            - 0.35 * weighted_uncert
            - 0.40 * weighted_litig
        )

        # Causal Z-Score standardization strictly from past raw_composite values
        is_warmed = len(raw_history_prior) >= self.warmup_min_docs
        if is_warmed:
            mean_h = sum(raw_history_prior) / len(raw_history_prior)
            var_h = sum((x - mean_h) ** 2 for x in raw_history_prior) / max(len(raw_history_prior) - 1, 1)
            std_h = max(math.sqrt(var_h), 1e-4)
            z_val = max(-self.z_clip, min(self.z_clip, (raw_composite - mean_h) / std_h))
        else:
            # Before warm-up completes, scale deterministically without peeking at future dispersion
            z_val = max(-self.z_clip, min(self.z_clip, raw_composite * 2.5))

        return CausalToneFeatures(
            accession_no=filing.accession_no,
            cik=filing.cik,
            ticker=resolved_ticker or filing.ticker_at_filing,
            fiscal_period=filing.fiscal_period,
            acceptance_datetime=filing.acceptance_datetime,
            weighted_net_tone=weighted_tone,
            tfidf_net_tone=tfidf_net_tone,
            qa_scripted_divergence=qa_div,
            uncertainty_ratio=weighted_uncert,
            litigious_ratio=weighted_litig,
            modal_conviction=weighted_modal,
            delta_tone=delta_tone,
            risk_factor_change=risk_change,
            mda_change=mda_change,
            raw_composite_tone=raw_composite,
            causal_tone_z=z_val,
            is_warmed_up=is_warmed,
            prior_accession_no=prior_filing.accession_no if prior_filing else None,
            corpus_docs_prior=n_docs_prior,
            section_metrics=sec_metrics,
        )

    def score_corpus_causally(
        self,
        ledger: PointInTimeLedger,
        as_of_dt: datetime | None = None,
        include_amendments: bool = False,
    ) -> list[CausalToneFeatures]:
        """Scores filings chronologically with zero future vocabulary or distribution leakage."""
        if as_of_dt is not None:
            filings = ledger.snapshot_as_of(as_of_dt, resolve_amendments=include_amendments)
        else:
            filings = ledger.all_filings

        if not include_amendments:
            filings = [f for f in filings if not f.is_amendment]

        doc_freq: dict[str, int] = defaultdict(int)
        n_docs = 0
        raw_history: list[float] = []
        cached_metrics: dict[str, tuple[dict[str, SectionToneMetrics], float]] = {}
        results: list[CausalToneFeatures] = []

        # Batch updates by identical acceptance_datetime so same-timestamp filings cannot leak into one another
        idx = 0
        n_total = len(filings)
        while idx < n_total:
            batch_dt = filings[idx].acceptance_datetime
            batch: list[FilingRecord] = []
            while idx < n_total and filings[idx].acceptance_datetime == batch_dt:
                batch.append(filings[idx])
                idx += 1

            batch_updates: list[tuple[FilingRecord, CausalToneFeatures, set[str]]] = []
            for f in batch:
                prior = ledger.prior_filing_for(f, as_of_dt=f.acceptance_datetime)
                prior_sec: dict[str, SectionToneMetrics] | None = None
                prior_wt: float | None = None
                if prior is not None and prior.accession_no in cached_metrics:
                    prior_sec, prior_wt = cached_metrics[prior.accession_no]

                ticker = ledger.resolve_ticker_at(f.cik, f.acceptance_datetime)
                feat = self.score_filing_against_state(
                    filing=f,
                    prior_filing=prior,
                    prior_section_metrics=prior_sec,
                    prior_weighted_tone=prior_wt,
                    doc_freq_prior=doc_freq,
                    n_docs_prior=n_docs,
                    raw_history_prior=raw_history,
                    resolved_ticker=ticker,
                )
                results.append(feat)
                unique_terms: set[str] = set()
                for m in feat.section_metrics.values():
                    unique_terms.update(m.content_counts.keys())
                batch_updates.append((f, feat, unique_terms))

            # Commit state strictly AFTER scoring the entire timestamp batch
            for f, feat, unique_terms in batch_updates:
                for term in unique_terms:
                    doc_freq[term] += 1
                n_docs += 1
                raw_history.append(feat.raw_composite_tone)
                cached_metrics[f.accession_no] = (feat.section_metrics, feat.weighted_net_tone)

        return results
