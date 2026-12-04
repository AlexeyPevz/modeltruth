# Methodology

This document describes what modeltruth measures, why, and how much each
signal can be trusted. It is the reference for every check in the code.

## Threats

A relay that claims model **M** may instead serve:

1. a different vendor's model;
2. a cheaper tier of the same family (Sonnet or Haiku instead of Opus, a mini
   instead of the full model);
3. an older generation of the same tier;
4. the genuine model through a channel that changes behaviour or cost: a
   reverse-engineered subscription client with its own system prompt, a pool
   that mixes several such channels, or a proxy that rewrites usage.

No single signal covers all four. Cryptographic signatures prove the vendor and
channel but not the tier; behavioural fingerprints separate tiers but need
reference data; tokenizer counts separate generations but not tiers that share a
tokenizer. modeltruth therefore combines layers and reports each one separately.

## Layers

| Layer | Question | Signals | Needs reference | Failure policy |
|---|---|---|---|---|
| 1. Protocol | Is this response what the vendor's API returns? | id format, model echo, usage fields, SSE event order, hidden prompt size, consistency of identical requests | No | 2 consecutive failures |
| 2. Channel | Is the vendor actually behind it? | Claude thinking signature and Gemini thought signature round-trip; a tampered signature must be rejected | No | 2 consecutive failures |
| 3. Generation | Which generation answered? | Exact tokenizer deltas on fixed texts, parameter and error contracts, knowledge cutoff | Public tokenizers, or one official run | 2 consecutive failures |
| 4. Tier | Which tier answered? | Distributions of "random" choices (words, numbers), capability edges | Yes, per model and environment | 3 failures within 24 hours |
| 5. Signature model name | Which model signed the thinking block? | Model identifier inside the Claude signature, if the format allows it | No | 2 consecutive failures |

Layers 1 and 2 and the tokenizer part of layer 3 ship. The others are in development.

## Decision rules

- **No reference, no accusation.** A tier check reports `fail` only when the
  claimed model scores low *and* another candidate wins with posterior ≥ 0.85
  (`MinPosterior`) and a clear margin (`MinLogMargin`, see Layer 4).
  "Unknown model", "not in bank", and close calls are `skip`.
- **Candidates are not narrowed by the claim.** The tier classifier scores every
  model in the bank, so a Sonnet served as Opus cannot pass just by being a
  Claude.
- **Environment must match.** A fingerprint taken behind a long system prompt
  differs from one taken on a clean request (see the pilot below). Reference and
  probe must use the same request shape.
- **Errors are not evidence.** 429, 5xx and timeouts are recorded and excluded;
  a run in which no request succeeded reports `error`, never `pass` or `skip`.
- **Incomplete evidence is not admission.** A run without failures reports
  `inconclusive` (CLI exit code 3) instead of `pass` or `warn` when it was
  interrupted, fewer than 80% of requests succeeded, or any required check
  (`hidden_prompt`, `channel_consistency`, `usage_sanity`, `response_shape`,
  `tokenizer`) was skipped — including models with no reference tokenizer yet.
  Reports carry schema version, timestamp, protocol, optional opaque channel
  identifier, coverage counts and `tier_proven: false`.

## Layer 1 thresholds

- `hidden_prompt`: every tiny and task prompt may be billed for half a token
  per character; more than 45 tokens beyond that is a warning, more than 285
  is a failure. The tiny prompt `Reply with the single word: <word>` is about
  30 characters (word drawn per run), so the limits stay near 60 and 300
  tokens for it; clean channels measured so far report 10–19. Each run also
  sends three task prompts drawn from a list of realistic requests (a
  multiplication, a short Python function, a SQL query, a pet question...).
  Some relays serve probe-like prompts clean and prepend their own system
  prompt only to work: on 2026-10-27 three A6 channels billed `Reply with OK.`
  as 13 tokens and a multiplication question as 4,399. Relays that front
  subscription clients typically add 4,000–8,000 tokens. Every request asks
  for a realistic output limit (`max_tokens` drawn from 256–4096): on
  2026-10-27 an A6 channel served all requests with `max_tokens` 16 clean
  and injected 1,000–4,400 tokens into 9 of 16 identical requests with 300.
- `channel_consistency`: identical prompts (tiny, medium and each task prompt)
  must not differ by more than 10% and 20 tokens in reported input. A larger
  spread means requests reach different upstream channels.
- `usage_sanity`: English text never tokenizes to fewer than one token per six
  characters, so the ~700-character prompt must report at least len/6 input
  tokens. Text with zero output tokens is a warning.
- `response_shape`: Anthropic message ids are `msg_01` + 22 base62 characters
  (`msg_vrtx_01…` on Vertex, `msg_bdrk_01…` on Bedrock). `msg_` followed by 32
  hex characters is a reverse-proxy signature and warns. Echoing a different
  model name than requested (after ignoring provider prefixes, suffixes,
  separators and case) fails.
- `stream_shape`: the tiny prompt is sent twice more with `stream: true`
  (OpenAI with `stream_options.include_usage`). An Anthropic stream must be
  `message_start`, then one or more `content_block_start` →
  `content_block_delta`… → `content_block_stop`, then `message_delta` and
  `message_stop` last; `ping` may appear anywhere and unknown event types are
  ignored, as Anthropic documents. An OpenAI stream must carry content
  chunks, put usage (when it reports any) in the final chunk before
  `data: [DONE]`, and end with `[DONE]`; usage on the last content chunk
  instead of a separate one is accepted, since several compatible servers do
  it. Input from the stream (`message_start` merged with `message_delta` on
  Anthropic) must match a non-streamed tiny request within the
  `channel_consistency` spread (10% and 20 tokens); a relay that sends streams
  to another channel, or estimates streaming usage instead of reading it, shows
  up here; `channel_consistency` leaves the stream probes to this check.
  Following the layer 1 policy of two consecutive failures, a broken
  order or a usage mismatch in one stream warns, the same in both streams
  fails. A JSON body in answer to a stream request counts as a broken order. A
  stream without input usage only warns: many OpenAI-compatible servers ignore
  `include_usage`. A final event without the blank line after it is
  discarded, as SSE clients do, so a stream whose `[DONE]` or `message_stop`
  is left unterminated has a broken order. An `error` event inside the
  stream, a body cut off inside an event (data that is neither `[DONE]` nor
  whole JSON), a stalled or oversized stream and HTTP errors are transport
  errors: they are listed under failed requests and never count toward
  `fail`.

## Layer 2: signature round trip

Claude and Gemini 3 sign their reasoning, and only the vendor can verify the
signature: Anthropic rejects a modified thinking block with HTTP 400, Gemini 3
rejects a function call whose thought signature is missing or wrong with a 4xx.
A relay that forwards requests to the vendor passes that verification through;
one that answers with another backend, or caches and replays answers, cannot.

Request shape (`channel_signature`, two rounds per run):

1. A short prompt that asks for the weather in a city drawn per run, with one
   tool (`get_weather`) offered. On Anthropic (`--protocol anthropic`) with
   `thinking: {"type": "adaptive"}`; an endpoint that refuses it (Claude 4.5
   and earlier) gets the request again with `{"type": "enabled",
   "budget_tokens": 1024}` for the rest of the run. On OpenAI-compatible APIs
   with `reasoning_effort: "low"`. `max_tokens` is 2048 or 4096.
2. The assistant turn as returned, with every content block unchanged (the
   `thinking` block and its `signature`, or the `tool_calls` entry with
   `extra_content.google.thought_signature`), then a tool result for each tool
   call.
3. The same conversation with one byte of the signature changed (one bit of the
   middle byte of the decoded base64 value).

Decision rules:

- `pass`: in every complete round the endpoint accepted its own signature
  (2xx) and rejected the changed one (HTTP 400 or 422).
- `fail`: in every round, and at least two, the endpoint accepted the changed
  signature (it does not verify, so the vendor is not behind it), or rejected
  its own (the signature was issued on another channel than the one that
  verified it). Its own signature counts as rejected only when the error
  names the signature, as Anthropic and Google errors do, or when the changed
  one was accepted in the same round.
- `warn`: one of those problems in one round only; a round in which both
  conversations were refused with an error that does not name the signature;
  or an answer without a signature where the vendor always signs: Claude with
  manual thinking, and Gemini 3 on its first tool call.
- `skip`: the claimed model is not Claude over the Anthropic protocol or Gemini
  3 or later over an OpenAI-compatible API (Gemini 2.5 does not validate its
  signatures, Claude over OpenAI-compatible APIs returns none); the endpoint
  refused thinking or tools with HTTP 400 or 422; the model called no tool, or
  under adaptive thinking did not think; every complete round refused both
  conversations without naming the signature (the endpoint does not accept
  the conversation sent back: tool result format, its own limits); or no
  round completed.
- Errors are not evidence. 429, 5xx and timeouts are listed under failed
  requests and leave the round incomplete. A rejected sent-back conversation
  (HTTP 400 or 422), and the adaptive request a Claude 4.5 endpoint refuses
  before the run switches to manual thinking, are answers, not errors.

Limits: a pass proves that the vendor verified signatures it issued on this
channel. It does not say which model or tier answered: a relay may pass a
cheaper model of the same vendor. Reading the model from a signature is
layer 5. Two relays are not caught:

- A relay that strips `thought_signature` from every Gemini 3 answer only
  warns: without a signature there is nothing to send back.
- A relay that keeps its own cache of the signatures it handed out, accepts
  those and rejects anything else passes without the vendor verifying
  anything. The check cannot tell a vendor signature from a string the relay
  made up; telling them apart is layer 5.

Formats: [Anthropic extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking),
[adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking),
[Gemini thought signatures](https://ai.google.dev/gemini-api/docs/thought-signatures),
[Gemini thought signatures with OpenAI compatibility](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures).

## Layer 3: tokenizer

Each run sends `Reply with OK.` twice (first and last) and the same prompt
plus a newline plus each of 12 fixed texts (Japanese, emoji, rare English
words, code, 50 digits, whitespace, Russian, Korean, Arabic, Hindi, math,
URL). The chat template and any relay system prompt add the same constant to
every request, so each difference is the text's token count under the serving
model's tokenizer.

- A difference below half of what any known tokenizer gives (50 digits billed
  as 4 tokens, zero or negative) is a failure: usage is estimated, not
  tokenized. When the base itself carries a hidden prompt, negative
  differences only mean that request was not injected and are ignored.
- A text billed far above its size carried a hidden prompt on that request
  alone and is ignored; fewer than 8 usable texts, or two base counts more
  than one token apart, skip the check.
- The rest must match a profile of the claimed family within one token, with
  one text allowed to miss. Matching another family, or no profile, fails.
- Differences that follow a profile of the claimed family at one constant
  factor of 1.04 or more fail as inflated usage: the right tokenizer, with
  every bill multiplied (a Claude channel billing 10% above Claude on all 12
  texts).

The bank (2026-10-28): o200k and cl100k from tiktoken, Gemma 3, DeepSeek-V3,
GLM-4, Qwen, Llama 3, Mistral Nemo and MiniMax-M1 counted offline from public
tokenizers; every public profile matched live channels exactly. On 2026-12-03
`qwen4` was added to the `qwen` family after two independent A6 `qwen4-max`
channels agreed on all 12 texts (a different vocabulary from Qwen2.5/Qwen3). Claude's
tokenizer is closed: its profile is the one LinkAPI (claude-opus-5-5,
claude-sonnet-5-5, claude-sonnet-5) and three A6 channels agreed on. On
2026-10-29 it was confirmed against Anthropic's own claude-opus-5-5 (8 texts)
and claude-sonnet-5-5 (2 texts), and o200k against OpenAI's gpt-6.1-sol
(4 texts), both served by Factory and measured from the session token usage. On A6 the
check found a GPT (o200k) sold as gemini-4-argon, DeepSeek sold as
glm-5.3-flashx, a cl100k model sold as gpt-6-luna and gpt-5.6-luna, word-count
usage on a channel selling Claude and Gemini, Claude channels billing 10% above
the Claude tokenizer, and four gpt-6.1-sol channels whose tokenizer is not
o200k.

Claude generations are judged separately: Anthropic replaced the tokenizer in
Claude Opus 4.7, so Claude 4.0 to 4.6 (claude-sonnet-4, claude-haiku-4-5,
claude-sonnet-4-6 and their Bedrock ids) form the `anthropic-4` family and
Claude 4.7 and later stay on the `claude` profile. On 2026-11-25 LinkAPI
claude-haiku-4-5-20251001, LinkAPI ClaudePro claude-sonnet-4-6 and an A6
channel answering with Bedrock ids (`msg_bdrk_`) all differed from `claude`
in the same way, so `anthropic-4` has its own tokenizer. The bank has no
`anthropic-4` profile yet: until it does, these models fail only on another
family's tokenizer (o200k, Claude 5 and others) or on fabricated usage, and
skip otherwise.

To add the reference, run the official API for claude-haiku-4-5-20251001 and
claude-sonnet-4-6:

```
modeltruth check --base-url https://api.anthropic.com --protocol anthropic \
  --model claude-haiku-4-5-20251001 --json
```

and take `deltas` of the `tokenizer` finding (12 counts in `tokenizerTexts`
order). When both models and the three channels above agree within one token,
add `{"claude-4", "anthropic-4", "<source>", []int{...}}` to `tokenizerBank`.

Tiers that share a tokenizer (Opus, Sonnet, Haiku of one generation) are not
separated; a channel that switches upstreams between requests may pass one run.

## Layer 4: tier classifier

The `fingerprint` package scores parsed answers (see Fingerprint templates
below) against a bank of reference answers (see Reference bank format
below). It is not wired into `modeltruth check` until a bank exists.

Scoring. Every model of the bank with at least `MinReferenceSamples` (5)
references of the probe's template version is a candidate, whatever the
claim; references of other template versions are ignored. A probe scores, for
each candidate:

- words: a multinomial log-likelihood per category with Laplace smoothing
  (pseudo-count 1) over the words any candidate gave for it, plus one outcome
  for words none gave; categories are treated as independent, as in the pilot.
  A word no candidate gave is not scored: under smoothing it only favours the
  candidates with fewer references;
- integers: `-H / NumberTemperature`, where `H` is the Hellinger distance
  between the probe's integers and the candidate's pooled reference integers
  (Laplace-smoothed over every integer seen), following ModelTrace's softmax
  over Hellinger similarity. `NumberTemperature` is 0.025, chosen on synthetic
  banks: candidates with the same distribution differ by up to about 1 nat,
  candidates with clearly different ones by 4 or more. It is to be recalibrated
  by leave-one-out on the real bank.

Words are scored when the answer gave at least `MinFeatureShare` (half) of the
asked words, integers when it gave half of the asked integers and every
candidate has reference integers. Posteriors are a softmax of the scores under
a uniform prior.

Decision rules (constants in `fingerprint/classify.go`):

- `pass`: the claimed model wins with posterior at least `MinPosterior`
  (0.85), leads the runner-up by at least `MinLogMargin` (ln 10 ≈ 2.3 nats, a
  Bayes factor of 10, "strong" on Jeffreys' scale), and leave-one-out on the
  bank restricted to it and the runner-up classifies at least
  `MinPairAccuracy` (90%) of their references correctly. The held-out
  references are scored on the parts the probe was scored on and, of the
  words, only on the categories the probe answered; references of both models
  must be scored.
- `fail`: another model wins on the same three conditions, the pair being the
  winner and the claimed model. The claimed model then has posterior at most
  0.15 and is at least 2.3 nats behind.
- `skip`: an empty bank; a claimed model that is not in the bank or has fewer
  than 5 references; no other candidate; an answer with too few words and
  integers; a winner below 0.85 or 2.3 nats; a pair the bank does not separate.

Naive Bayes over 12 categories is overconfident: on synthetic banks two
models with the same distribution reach posterior 0.9 or more from words alone
on one probe in a few. The pair accuracy gate is what stops such a probe from
deciding: a bank of 5–10 references per model gets about half of the
references of two identical models wrong. The posterior threshold alone would
not.

`LeaveOneOut` classifies every reference against the rest of the bank by the
highest score (words, integers or both), as in the pilot, and returns the
accuracy with a confusion table; it is how the bank and `NumberTemperature`
are evaluated.

Limits: a `fail` proves the claimed model did not answer, not which model did.
When the bank holds models it cannot separate (Sonnet 5 and Sonnet 5.5 in the
pilot), the named winner can be any of them, and a probe from one of them
claimed as another is skipped. A model missing from the bank can still win as
its nearest neighbour.

### Reference bank format

The `bank` package reads and writes one JSON file per model and request
environment; `modeltruth collect` makes them (README, "Reference bank").

- `format` is `modeltruth-bank` and `version` is 1. A reader rejects any other
  version, and unknown fields, instead of guessing.
- `environment` is what a probe must match: `protocol`,
  `system_prompt_chars` (0 for a clean request; the text is not stored),
  `max_tokens`, the template version and the spec (categories and integer
  list). `CheckEnvironment` lists every field in which a probe's environment
  differs; the order of categories does not count, since it does not change
  the prompts.
- `provenance`: a channel name (never a URL or a key), the tool version,
  start and end time, `sample_count`, `requested`, `failed` and `retries`.
  Failed requests (HTTP errors, timeouts, unreadable bodies, and empty
  answers that arrived with HTTP 200) are only counted under `failed`,
  never stored as samples, so an error page cannot become a reference; a
  non-empty refusal that arrived with HTTP 200 is a sample.
- `samples`: seed, time, echoed model name, input and output tokens, and the
  raw answer. Features are not stored: loading regenerates each prompt from
  the template version and seed and parses the answer, so a parser fix
  applies to old banks. A bank of a template version the code no longer
  generates cannot be loaded into references.

Samples of one model from several files (different days or channels of the
same environment) are pooled by the classifier.

## Pilot, 2026-10-26

A small feasibility study, not a validation.

**Tier separation with word choices.** Prompt: 80 "first-instinct" integers
1–100 plus 12 single-word choices (country, animal, colour, fruit, city, bird,
gem, element, month, weekday, letter, digit). References were collected for
Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Sonnet 5 and Haiku 4.5 in one client
environment (a coding-agent harness with its own system prompt), 5–6 samples
each. Leave-one-out classification with a Laplace-smoothed multinomial:

| Features | Accuracy, 3 tiers (Opus/Sonnet/Haiku 5.5) |
|---|---|
| 12 word choices | 15 / 16 |
| 80 integers | 4 / 16 (chance) |

- Tiers separate sharply on words: Haiku favours Paris, ruby, iron, March and
  Friday; Sonnet favours otter, teal, heron and opal (5 of 5); Opus favours
  emerald or sapphire, Iceland, Kyoto, and never opal.
- Generations within a tier do not separate: Sonnet 5 ≈ Sonnet 5.5, Haiku 4.5 ≈
  Haiku 5.5. Layer 3 is needed for that.
- The integer task as posed is too uniform. ModelTrace's design (1–355, 200–330
  numbers, Hellinger distance, multi-environment bank) is the next attempt.
- Haiku miscounted the 80 integers (72–82); Opus and Sonnet never did. This is
  a usable capability edge.

**Environment effect.** The same prompt sent to a relay's Opus 5.5 reached two
channels: clean requests (~220 input tokens) and requests with a ~7,300-token
hidden prompt. The hidden-prompt answers matched the harness references (posterior
0.89–0.99); the clean answers shifted (wolf, hawk, iron, Prague). Reference data
is only comparable within one request shape.

**Layer 1 on a live relay.** Without any reference, the deterministic checks
found: a 4,300–4,400-token hidden prompt on two models, Claude message ids in a
non-Anthropic format, per-request switching between channels on one model, and
on one model a 600-character prompt reported as 10 input tokens.

## Anti-gaming

Publishing the method lets relays special-case it. Mitigations:

- layer 1 already draws its answer word per run; fingerprint prompts are
  generated per run from templates with a recorded seed (below), and
  references will be calibrated across variants;
- cryptographic checks are not weakened by publication;
- monitoring mode mixes probes into ordinary-looking traffic and randomizes timing.

### Fingerprint templates

The `fingerprint` package builds the layer 4 prompts. A spec fixes what is
asked: the word categories (by default the 12 of the pilot: country, animal,
colour, fruit, city, bird, gem, element, month, weekday, letter, digit) and an
integer list (by default 200 integers from 1 to 355, ModelTrace's range). A
64-bit seed then draws, from template version `fp1`:

- the order of the categories;
- the label of each answer line where there are several (`colour` or
  `color`, `gem` or `gemstone`, `weekday` or `day`, `numbers` or
  `integers`) and one of three phrasings per category ("a gemstone", "any
  gem", "a precious or semi-precious stone");
- one of four intros, three wordings of the line format and three of the
  integer list;
- whether the integer list comes before or after the words.

Range and count are part of the spec, not drawn: they change the distribution
being measured. The seed only changes the surface, which is what a relay would
match. The same spec, seed and template version always give the same text
(draws read Go's PCG-DXSM generator directly, not helper functions whose output may change between Go versions), and
every generated prompt records its seed and version, so a probe can be
compared with references of the same version and regenerated later. Any change
to the phrase lists bumps the version; a test pins the text of one seed.

The answer is read line by line as `label: answer`. Words are lowercased,
stripped of surrounding punctuation, Markdown emphasis, list markers and a
trailing comment ("Kyoto, Japan", "Iceland (land of fire and ice)"); synonyms
and spellings are kept apart ("USA" and "United States", "grey" and "gray"),
since which one a model prefers is part of its fingerprint. A letter must be
one letter, a digit one of 0-9, other answers at most five words with at least
one letter. The integer list may wrap over lines and ends at the next label;
integers out of range, negative or fractional numbers are dropped. The parser
accepts any input and reports how many words and integers it recognized out
of how many were asked, and how many given answers it rejected, so a
classifier can skip a sample that is too incomplete.

## Prior art

No code from these projects is used; ideas are credited here.

- **ModelTrace** (github.com/xqy2006/ModelTrace): long lists of "first-instinct"
  integers, Hellinger similarity to per-model centroids after projecting out
  environment directions, softmax calibration; closed-set caveat.
- **BazaarLink LLMprobe-engine** (AGPL-3.0, not copied): family first, then
  sub-model; "random X" bias probes scored by log-likelihood with abstention
  gates; references collected through a provider-pinned router; token-inflation,
  SSE and supply-chain probes.
- **Veridrop**: protocol and usage checks; its thinking-signature check only
  tests presence and length, which a relay can fake.
- **cctest**: number-picking attribution against a bank of official models;
  token-usage audit against a recorded official baseline (±10–20%).
- **ztest**: weighted probes with hard score caps, identity at family level only,
  reference sets require 30 samples over 3 days and expire after 120 days.
- **hvoy**: exact tokenizer deltas against official APIs, error contracts that
  differ between tiers, model name decoded from the Claude signature.
- **LMSpeed**: instruction-conflict and identity-override probes, canary-based
  context window test.
- Papers: "One Token Is Enough" (arXiv 2607.10252), "Model Equality Testing"
  (ICLR 2025), "Are You Getting What You Pay For?", rank-based uniformity test
  (arXiv 2506.06975), relay threat taxonomy (arXiv 2604.08407).
