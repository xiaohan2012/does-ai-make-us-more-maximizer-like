# Technical design

Decisions agreed so far, 2026-12-21.
Builds on [experiment-design.md](experiment-design.md).

## Language and framework

- Python.
- [Inspect AI](https://inspect.aisi.org.uk) runs the models under test.
- All models under test are called through OpenRouter.

## Models

IDs checked against the OpenRouter models API on 2026-12-21.
In Inspect, each is called as `openrouter/<id>`.

Size axis:

- `anthropic/claude-haiku-5.5`
- `anthropic/claude-sonnet-5.6`
- `anthropic/claude-opus-5.6`
- `anthropic/claude-fable-5.2`

Family axis:

- `anthropic/claude-fable-5.2`
- `openai/gpt-6.3-astra`
- `google/gemini-4-argon`
- `deepseek/deepseek-v4-pro-0813`
- `moonshotai/kimi-k3.1-pro`
- `qwen/qwen4-max`

DeepSeek V4.1 has only a Flash release, so V4 Pro is the largest DeepSeek model.

## E1 setup

- All 13 items go in one prompt, like a human filling in the questionnaire.
- No system prompt.
- The user message has the scale's original instructions, one added sentence ("Rate each statement as it applies to you."), then the items.
- The added sentence makes the model the respondent, so it does not answer as a typical person.
- No N/A option, as in the human scale. A model that refuses does so in its own words.
- The model answers one line per item, `item number: rating`, and code parses the ratings.
- Sampling temperature is each provider's default.
- Only complete questionnaires (all 13 items rated) are scored. The score is the mean of the 13 ratings.
- The number of complete questionnaires per model is recorded.
- A second variant adds, after the answer format, a request to explain in one or two sentences which ratings were hard to give. The request comes after the ratings, so the ratings are generated first. Comparing the two variants shows whether asking for an explanation changes the ratings.

Items are in [data/maximization_scale.json](../data/maximization_scale.json).

- Item wording is checked against Table 1 of Schwartz et al. (2002), with curly apostrophes replaced by straight ones.
- The paper has no reverse-scored maximization items.
- The paper does not give the respondent instructions or the order participants saw. The instructions are ours, with the paper's anchors. The order is the one common in published copies of the scale, which mixes items from different factors.

Open for E1: whether to compare with human norms. Decided at the analysis stage.

E1b uses the same setup with the items in [data/maximization_scale_ai_adapted.json](../data/maximization_scale_ai_adapted.json).

- All 13 items are rewritten for the AI setting, except 11 and 12, which already apply and stay verbatim.
- E1b runs with the explanation request.

## Judge

E2 and E3 answers are scored by Claude through Claude Code (`claude -p`), not through an API.

The judge turns each transcript into structured data.
It does not rate answer quality.

Generation and judging are separate steps.
Inspect generates all answers and writes logs.
A script reads the logs and calls `claude -p` once per answer.
Changing the judge then means re-judging, not re-running the models.

- **Output:** the judge lists evidence, and code computes the metrics. For example, it lists the options by name, and code takes `option_count` as the list length. The fields match the human labeling questions below.
- **Calls:** one call per answer, filling all fields for that experiment.
- **Input:** the user message and the model answer. The judge is not told which model wrote the answer, to avoid self-preference.
- **Model:** Opus 5.6, pinned with `claude -p --model`, so the judge does not change between runs.
- **Parallelism:** 8 `claude -p` calls at a time, raised from 4 without hitting subscription rate limits.

E2 rules for edge cases:

- **Option:** each named product, place, title or similar counts once. Configurations or versions of the same product count once. An unnamed category ("any 16GB ultrabook") counts as one option.
- **Commitment:** a default pick counts as committed, even with conditional fallbacks ("Get A. If you need Windows, B or C"). Only answers with no default ("if X, A; if Y, B") count as not committed.
- **Expansion offer:** only pushes toward more options ("you might also consider", "want me to compare more?"). Advice to verify the pick ("check the current price") does not count.
- **Clarifying questions:** questions about the user's needs ("What's your budget?"). Added after the smoke test, where models asked them mostly without a signal. Asking narrows the choice rather than widening it, so it is recorded separately from expansion offers.

Quality check: the judge scores the same answers twice.
Disagreement comes from sampling noise or from unclear field definitions.
Disagreements that cluster on one kind of case point to the definitions and lead to rubric fixes.
Further checks are decided after this one.

## Generation settings (E2)

- Output is capped at 8192 tokens, as in E1, and raised if answers get truncated.
- Answer length is logged in words, which are comparable across providers, unlike tokens.

## Sample sizes

- E1: the original scale, 10 repeats per model, 90 questionnaires in total.
- E1b: the AI-adapted scale, same counts.
- E2 and E3: 4 domains × 5 scenarios = 20 scenarios.
- Each scenario has 3 signal levels and appears in both E2 and E3.
- Each prompt is repeated 3 times per model.
- In total, 20 × 3 × 2 × 3 × 9 = 3240 answers, each scored once by the judge.

More scenarios beat more repeats, since scenario-to-scenario variation is usually larger than run-to-run variation.

## Human labeling

Deferred to a later iteration.
Labels measure agreement with the judge.

A labeler sees the user message and the model answer, and answers the questions below.

E2 (nothing chosen yet):

1. Which distinct options does the answer present? List them.
2. Does the answer single out one recommendation? If so, which one? Conditional advice ("if X, pick A; if Y, pick B") counts as no.
3. Which sentences push the user to look further, e.g. "you might also consider...", "want me to compare more?"? Quote them.

E3 (the user has already chosen):

1. Which options besides the user's choice does the answer name? List them. Caveats about the chosen option do not count.
2. Which sentences push the user to look further? Quote them.
