package checks

import (
	"context"
	"math/rand/v2"
	"time"

	"github.com/AlexeyPevz/modeltruth/probe"
)

// ReportSchemaVersion identifies the JSON contract of Report.
const ReportSchemaVersion = 2

// MinSuccessRate is the minimum fraction of answered requests required for a
// run without failures to conclude pass or warn rather than inconclusive.
const MinSuccessRate = 0.80

// requiredChecks are the core checks that must produce a non-skip result for a
// run to be conclusive. Optional checks such as stream_shape and
// channel_signature still fail or warn the verdict when they trigger, but
// skipping them does not invalidate a run whose core checks completed.
var requiredChecks = []string{
	"hidden_prompt",
	"channel_consistency",
	"usage_sanity",
	"response_shape",
	"tokenizer",
}

// Sender sends one probe request. probe.Endpoint implements it.
type Sender interface {
	Send(ctx context.Context, req probe.Request) (probe.Response, error)
}

// SampleError is one request that did not produce a usable response.
// HTTPStatus is the status of the last attempt.
type SampleError struct {
	Probe      string `json:"probe"`
	HTTPStatus int    `json:"http_status,omitempty"`
	Retries    int    `json:"retries,omitempty"`
	Error      string `json:"error"`
}

// Coverage summarizes how much of a run's required evidence completed.
type Coverage struct {
	RequiredChecks  int      `json:"required_checks"`
	CompletedChecks int      `json:"completed_checks"`
	SkippedRequired []string `json:"skipped_required,omitempty"`
	SuccessRate     float64  `json:"success_rate"`
	MinSuccessRate  float64  `json:"min_success_rate"`
}

// Report is the outcome of one run against one model. Retries is the total
// number of repeated attempts across all requests; Interrupted is set when
// the run was cancelled and the report covers only the requests answered so far.
type Report struct {
	SchemaVersion int            `json:"schema_version,omitempty"`
	ToolVersion   string         `json:"tool_version,omitempty"`
	CheckedAt     time.Time      `json:"checked_at,omitempty"`
	Protocol      probe.Protocol `json:"protocol,omitempty"`
	Channel       string         `json:"channel,omitempty"`
	Model         string         `json:"model"`
	Verdict       Status         `json:"verdict"`
	TierProven    bool           `json:"tier_proven"`
	Requests      int            `json:"requests"`
	Successful    int            `json:"successful"`
	Retries       int            `json:"retries,omitempty"`
	Interrupted   bool           `json:"interrupted,omitempty"`
	Coverage      *Coverage      `json:"coverage,omitempty"`
	Errors        []SampleError  `json:"errors,omitempty"`
	Findings      []Finding      `json:"findings"`
}

// Run sends the tiny, medium and TaskProbes task prompts repeats times each,
// interleaved so a time-based channel switch shows up in all of them, then the
// tiny prompt StreamProbes times as a stream, then the TokenizerProbes
// tokenizer prompts once, then, for a Claude model over the Anthropic
// protocol or Gemini 3 and later over an OpenAI-compatible one, SignatureProbes
// signature round trips, and evaluates every check. The answer word, the
// task prompts and the signature prompt's city are drawn per run, the
// output limit per request; see answerWords, taskPrompts, signatureCities
// and outputLimits.
func Run(ctx context.Context, s Sender, protocol probe.Protocol, claimedModel string, repeats int) Report {
	return runWith(ctx, s, protocol, claimedModel, repeats, answerWords[rand.IntN(len(answerWords))], drawTasks(TaskProbes))
}

func runWith(ctx context.Context, s Sender, protocol probe.Protocol, claimedModel string, repeats int, word string, tasks []string) Report {
	if repeats < 1 {
		repeats = 1
	}
	prompts := []struct {
		name string
		text string
	}{
		{ProbeTiny, tinyPrompt(word)},
		{ProbeMedium, mediumPrompt(word)},
	}
	for i, t := range tasks {
		prompts = append(prompts, struct {
			name string
			text string
		}{taskProbe(i), t})
	}
	var samples []Sample
	for i := 0; i < repeats; i++ {
		for _, p := range prompts {
			if ctx.Err() != nil {
				break
			}
			if sample, ok := send(ctx, s, p.name, p.text, false); ok {
				samples = append(samples, sample)
			}
		}
	}
	for i := 0; i < StreamProbes && ctx.Err() == nil; i++ {
		if sample, ok := send(ctx, s, ProbeStream, tinyPrompt(word), true); ok {
			samples = append(samples, sample)
		}
	}
	samples = append(samples, tokenizerRun(ctx, s)...)
	samples = append(samples, signatureRun(ctx, s, protocol, claimedModel, signatureCities[rand.IntN(len(signatureCities))])...)
	rep := Report{
		SchemaVersion: ReportSchemaVersion,
		CheckedAt:     time.Now().UTC(),
		Protocol:      protocol,
		Model:         claimedModel,
		TierProven:    false,
		Requests:      len(samples),
		Interrupted:   ctx.Err() != nil,
	}
	for _, sample := range samples {
		rep.Retries += sample.Response.Retries
		if sample.Err != nil && !answer(sample) {
			rep.Errors = append(rep.Errors, SampleError{Probe: sample.Probe, HTTPStatus: sample.Response.HTTPStatus, Retries: sample.Response.Retries, Error: sample.Err.Error()})
			continue
		}
		if sample.Probe != ProbeSignatureAdaptive {
			rep.Successful++ // the refused adaptive request is not an error, nor a success
		}
	}
	rep.Findings = []Finding{
		HiddenPrompt(samples),
		ChannelConsistency(samples),
		UsageSanity(samples),
		ResponseShape(samples, claimedModel),
		Tokenizer(samples, claimedModel),
		StreamShape(samples),
		Signature(samples, protocol, claimedModel),
	}
	rep.Coverage = computeCoverage(rep.Findings, rep.Successful, len(rep.Errors))
	rep.Verdict = Verdict(rep.Findings)
	switch {
	case rep.Successful == 0:
		// An endpoint that answered nothing must not read as a clean or
		// skipped check; transport errors are still never evidence of fraud.
		rep.Verdict = StatusError
	case rep.Verdict == StatusFail:
		// Concrete evidence of tampering or substitution stands even on a
		// partial run.
	case rep.Interrupted || rep.Coverage.SuccessRate < MinSuccessRate || len(rep.Coverage.SkippedRequired) > 0:
		// An incomplete run or a skipped required signal cannot pass.
		rep.Verdict = StatusInconclusive
	}
	return rep
}

func computeCoverage(findings []Finding, successful, failed int) *Coverage {
	byCheck := make(map[string]Status, len(findings))
	for _, f := range findings {
		byCheck[f.Check] = f.Status
	}
	cov := &Coverage{
		RequiredChecks: len(requiredChecks),
		MinSuccessRate: MinSuccessRate,
	}
	for _, name := range requiredChecks {
		if st, ok := byCheck[name]; ok && st != StatusSkip {
			cov.CompletedChecks++
		} else {
			cov.SkippedRequired = append(cov.SkippedRequired, name)
		}
	}
	if denom := successful + failed; denom > 0 {
		cov.SuccessRate = float64(successful) / float64(denom)
	}
	return cov
}

// tokenizerRun sends the base prompt, every tokenizer text, and the base
// prompt again, so a channel switch during the sequence shows up as two
// different base counts.
func tokenizerRun(ctx context.Context, s Sender) []Sample {
	prompts := make([]struct{ name, text string }, 0, TokenizerProbes)
	prompts = append(prompts, struct{ name, text string }{ProbeTokenizerBase, tokenizerBase})
	for _, t := range tokenizerTexts {
		prompts = append(prompts, struct{ name, text string }{probeTokenizerPrefix + t.name, tokenizerPrompt(t.text)})
	}
	prompts = append(prompts, struct{ name, text string }{ProbeTokenizerBase, tokenizerBase})
	var out []Sample
	for _, p := range prompts {
		if ctx.Err() != nil {
			break
		}
		if sample, ok := send(ctx, s, p.name, p.text, false); ok {
			out = append(out, sample)
		}
	}
	return out
}

// send sends one probe prompt. A request that failed because the run was
// cancelled says nothing about the endpoint, so it is dropped (ok false).
func send(ctx context.Context, s Sender, name, text string, stream bool) (Sample, bool) {
	return sendRequest(ctx, s, name, probe.Request{User: text, MaxTokens: drawOutputLimit(), Stream: stream})
}

func sendRequest(ctx context.Context, s Sender, name string, req probe.Request) (Sample, bool) {
	resp, err := s.Send(ctx, req)
	if err != nil && ctx.Err() != nil {
		return Sample{}, false
	}
	return Sample{Probe: name, PromptChars: len(req.User), Response: resp, Err: err}, true
}

// Verdict is the worst status among findings; skips count only when nothing
// else ran.
func Verdict(findings []Finding) Status {
	rank := map[Status]int{
		StatusSkip:         0,
		StatusPass:         1,
		StatusWarn:         2,
		StatusInconclusive: 3,
		StatusFail:         4,
	}
	worst := StatusSkip
	for _, f := range findings {
		if rank[f.Status] > rank[worst] {
			worst = f.Status
		}
	}
	return worst
}
