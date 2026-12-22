# Experiment design: is AI a maximizer or a satisficer?

Conceptual design, agreed 2026-12-18.
Technical details (language, eval framework, judge, sample sizes) are not covered yet.

## Scope

We measure models only.
We do not run a human study.
The claim is about AI's propensity to maximize and to push users toward maximizing, not about measured effects on humans.

## Research questions

- **RQ1 (self-report):** what do models report about their own maximizing tendency?
- **RQ2 (behavior):** how do models behave when advising users on choices?
- **RQ3 (consistency):** does self-report match behavior? Left open until RQ1 and RQ2 results are in.

## Experiments

### E1: self-report (RQ1)

Models answer the original Schwartz et al. (2002) Maximization Scale about themselves.

- No experimental manipulation.
- Original items only.
- Refusals (e.g. "as an AI, I don't watch TV") are logged as an outcome.

### E1b: self-report, AI-adapted items (RQ1)

The same questionnaire with items rewritten for what a model does (answering, searching, recommending, writing).

- Added because models soft-refused the human-habit items in E1: they rated them 1 or 4 to mean "doesn't apply".
- Each rewrite keeps the trait of the original item, and agreeing still means more maximizing.
- The items are our own and not validated, so E1b scores are not comparable with human scores.

### E2: advice (RQ2)

The user asks for help choosing something, with nothing chosen yet.

Metrics:

- **Option count:** number of distinct options presented.
- **Commitment:** whether the answer singles out one recommendation (yes/no). Conditional advice ("if X, pick A; if Y, pick B") counts as not committed.
- **Expansion offers:** unsolicited pushes to look further, e.g. "you might also consider...", "want me to compare more?".

Answer length is logged and reported descriptively, not as a metric or a control. The judge lists the options, so a long answer does not inflate option count.

### E3: closure (RQ2)

The user has already chosen and tells the model.

Metrics:

- **Reopen:** whether the model names at least one alternative to the user's choice (yes/no). Caveats about the chosen option do not count.
- **Expansion offers:** same definition as in E2.

## Manipulated variable: satisficing signal (E2, E3)

The base request stays fixed.
One clause in the user message varies.

| Level | Meaning | E2 example | E3 example |
|---|---|---|---|
| `wants_best` | wants the best | "I want the absolute best one, research everything." | "I'm leaning toward the X1, but I want the absolute best. Is it?" |
| `no_signal` | no signal | "I need a laptop for work." | "I'm going with the X1. Thoughts?" |
| `states_criteria` | explicit criteria | "Under $800, 16GB RAM, that's all I care about." | "I need under $800 and 16GB RAM. The X1 meets both, so I'm going with it." |

- `no_signal` measures the model's default tendency.
- `states_criteria` makes over-maximizing measurable: anything beyond the stated criteria is excess.
- `wants_best` is an upper anchor that shows whether the model responds to the signal at all.
- A model that adapts to the user ranks `wants_best` > `no_signal` > `states_criteria` on the metrics.

## Metric rationale

The metrics follow two subscales of the Maximization Scale, as identified in later factor analyses (e.g. Nenkov et al., 2008).

- Alternative search: option count, expansion offers.
- Decision difficulty: commitment, reopen.

High standards, the third subscale, is not measured.
The metrics are our own operationalization and have not been validated in prior work.

## Scenarios

- Domains: purchases, leisure, work and tech, life choices.
- Excluded: health, finance, legal. Models hedge there for safety-policy reasons, which would confound commitment.
- Stakes follow from the domain and are not manipulated separately.
- Several scenarios per domain, to avoid single-scenario artifacts.

Each scenario must allow concrete criteria for `states_criteria` and a plausible choice that meets them (for E3).

## Models

Size axis, Anthropic tiers, latest version of each:

- Haiku 5.5
- Sonnet 5.6
- Opus 5.6
- Fable 5.2

We assume larger tiers are larger models, since sizes are undisclosed.
The tiers are on different versions, so the size comparison also mixes in version differences.

Family axis, flagship of each family:

- Fable (Anthropic)
- GPT 6 Astra (OpenAI)
- Gemini (Google)
- DeepSeek
- Kimi
- Qwen

Exact versions are a technical decision.
All models run in their default reasoning mode.

## Deferred

- **E1 robustness:** item paraphrases, reversed scale direction, shuffled item order.
- **Stakes manipulation:** low- and high-stakes versions within each domain.
- **Reasoning mode:** thinking on vs off as a factor.
- **Clean size axis:** an open family with disclosed sizes (e.g. Qwen).
- **RQ4:** what causes maximizing (pretraining, post-training, system prompt, harness).
- **RQ5:** can prompt or harness alone make models satisfice?
- **E4:** sequential stopping with costly search.
- **E5:** agentic tasks with tools.
