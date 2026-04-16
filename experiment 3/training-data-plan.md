# Training Data Plan

## Short Answer

Do not train a model for the hottest control path first.

Keep these behaviors rule-based:

- `stop`
- `suppress`
- `wake`
- direct address lexicon
- `cancel active speech`
- `thread brake`
- suppression state transitions

If a DistilBERT-class model is added, use it only for the slower semantic lane.

Also: you probably do not need to train the model just to get different investor
personalities.

For the first pass:

- keep interruption semantics separate from persona
- drive persona with system prompt plus a small bank of style examples
- run one prompt profile per investor instance

Training for persona is only worth it if prompt-only behavior is too unstable.

## What DistilBERT Should Classify

Short transcript windows that answer:

- should this become an interruption candidate
- what reason category applies
- how urgent is it
- is this a support-the-other-investor moment

Recommended labels:

```ts
type LabelAction =
  | "noop"
  | "interrupt"
  | "support_other_investor";

type LabelReason =
  | "none"
  | "false_premise"
  | "contradiction"
  | "impossible_mechanism"
  | "unit_economics"
  | "safety_risk"
  | "legal_risk"
  | "ethical_risk"
  | "buzzword_abuse"
  | "fraud_energy";
```

Optional extra labels:

- `label_urgency`: `0` to `3`
- `label_target`: `founder`, `other_investor`, `none`
- `label_should_speak_now`: boolean, but derived from state guard at serving time

DistilBERT should not be your persona model.

Use it, if at all, for:

- interruption category
- urgency
- reinforcement moments

Do not use it for:

- voice/personality imitation
- roast wording generation
- cadence or sentence-shape generation

## What One Training Row Should Look Like

```json
{
  "example_id": "uuid",
  "session_id": "mock_round_17",
  "lane": "speaker_context",
  "ai_id": "investor_operator",
  "window_text": "Founder: liquid granite is saudi arabia's main export | Founder: they pump it through pipelines",
  "prev_turns": [
    {"speaker": "Founder", "text": "liquid granite is saudi arabia's main export"},
    {"speaker": "Founder", "text": "they pump it through pipelines"}
  ],
  "label_action": "interrupt",
  "label_reason": "false_premise",
  "label_urgency": 2,
  "label_target": "founder"
}
```

Keep each example short:

- `1` to `5` turns
- `50` to `250` tokens after concatenation
- newest turn last

## Data You Should Generate

### 1. Semantic Barge Windows

This is the main dataset.

Generate transcript windows where the founder or room says things that should trigger:

- false premise
- contradiction
- impossible mechanism
- unit economics objections
- safety risk
- legal risk
- ethical risk
- buzzword abuse
- fraud energy

Also generate matched hard negatives where the content is silly but not worth an
interruption yet.

### 2. Reinforcement Windows

Generate windows where:

- the other investor already attacked a point
- the founder doubles down
- a second human reinforces the bad claim

Label these as `support_other_investor` or the main interruption reason, depending on
whether the server should pile on or start a fresh objection.

### 3. ASR-Corrupted Variants

Every semantic example should be augmented into noisy transcript forms:

- lowercase only
- punctuation stripped
- filler words inserted
- repeated words
- dropped function words
- trailing partial transcript
- homophone substitutions
- minor misspellings

This matters more than fancy modeling because serving-time text will be imperfect.

### 4. Command Hard Negatives

Even if commands stay rule-based, generate a small negative set for evaluation.

Examples:

- `stop talking about churn` should not suppress the AI
- `he said stop` should not suppress the AI
- `the answer is quiet obvious` should not count as `be quiet`
- `investor` alone should not wake from suppression

This set is useful for regression testing the rules.

### 5. Persona Style Examples

If prompt-only style is not enough, generate a separate small dataset for response
style conditioning.

Each row should look like:

```json
{
  "example_id": "uuid",
  "persona_id": "investor_menace",
  "trigger_reason": "unit_economics",
  "founder_line": "We lose $40 on every order but make it up in vibes.",
  "target_style": {
    "tone": "sharp",
    "energy": "high",
    "length": "short",
    "humor": "roast"
  },
  "ideal_reply": "You built a bonfire, not a business."
}
```

Generate these separately from the semantic classifier corpus.

That dataset is for:

- few-shot prompt exemplars
- response ranking
- optional later supervised fine-tuning on style

That dataset is not for:

- stop/wake detection
- interrupt timing
- state transitions

## Persona Guidance

Use archetypes, not dependency on a real person's identity.

Good target archetypes:

- `skeptical TV investor`
- `merciless roast investor`
- `operator who attacks fundamentals`
- `showman who piles on with punchlines`

If you want one investor to feel like `Kevin O'Leary`, the safer and cleaner build
approach is:

1. prompt the instance with that energy and cadence
2. add 50 to 200 style examples for reply shape
3. optionally add a reranker that picks the sharpest line among several candidates

Do not mix celebrity-style data into the interruption classifier dataset.

## Data You Do Not Need

- raw audio for DistilBERT
- diarization labels
- TTS training data
- long-form dialogue generation pairs
- full conversation history datasets
- end-to-end `should I speak now` policy targets

You also do not need:

- fine-tuning data just to establish investor identity in v1
- a separate classifier for `Kevin-like` versus `non-Kevin-like`

## Synthetic Generation Recipe

Generate data in layers:

1. create clean pitch-battle dialogue templates
2. sample personas:
   - founder
   - skeptical operator
   - savage roast investor
   - optional moderator
3. sample bad-claim categories
4. create short multi-turn windows
5. label them
6. corrupt the transcript to simulate ASR
7. balance positives with hard negatives

## Suggested Volume

For a first useful pass:

- `40k` to `60k` semantic windows
- at least `30%` hard negatives
- at least `5k` reinforcement windows
- `5k` to `10k` command hard negatives for rule evaluation

If time is limited, quality and class balance matter more than scale.

## Serving Guidance

If you add DistilBERT later:

- run it only on the slow lane
- optimize for precision over recall
- use a high confidence threshold
- keep rule-based override authority for `stop`, `wake`, and suppression state

False positive interruptions will hurt the demo more than missed interruptions.

## Bottom Line

For this hackathon build:

- train nothing for the hot path
- ship rules plus state machine first
- only generate DistilBERT data for semantic interruption categories and investor
  reinforcement
- handle `Kevin O'Leary` versus the other investor through prompt profiles and a small
  style-example bank first
