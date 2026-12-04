package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"unicode/utf8"
)

func TestRunCheckExitCodes(t *testing.T) {
	tests := []struct {
		name     string
		model    string
		echo     string
		input    int
		wantCode int
		wantText string
	}{
		{"clean endpoint with known tokenizer exits 0", "gpt-6-sol", "gpt-6-sol", 12, 0, "verdict:  PASS"},
		{"hidden prompt exits 2", "gpt-6-sol", "gpt-6-sol", 4500, 2, "verdict:  FAIL"},
		{"echoed different model exits 2", "gpt-6-sol", "gpt-4.1-mini", 12, 2, "verdict:  FAIL"},
		{"unknown alias without reference tokenizer exits 3", "kimi-k3", "kimi-k3", 12, 3, "verdict:  INCONCLUSIVE"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				answerFor(w, r, tt.echo, tt.input)
			}))
			defer srv.Close()
			t.Setenv("MODELTRUTH_API_KEY", "test-key")
			var out, errOut bytes.Buffer
			code := run(context.Background(), []string{"check", "--base-url", srv.URL, "--model", tt.model}, &out, &errOut)
			if code != tt.wantCode {
				t.Errorf("exit code = %d, want %d; stderr: %s\n%s", code, tt.wantCode, errOut.String(), out.String())
			}
			if !strings.Contains(out.String(), tt.wantText) {
				t.Errorf("output missing %q:\n%s", tt.wantText, out.String())
			}
		})
	}
}

func TestRunCheckMetadataAndChannel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		answerFor(w, r, "gpt-6-sol", 12)
	}))
	defer srv.Close()
	t.Setenv("MODELTRUTH_API_KEY", "test-key")
	t.Run("json includes schema, tool version, timestamp, channel and coverage", func(t *testing.T) {
		var out, errOut bytes.Buffer
		code := run(context.Background(), []string{"check", "--base-url", srv.URL, "--model", "gpt-6-sol", "--channel", "openai-direct", "--repeats", "1", "--json"}, &out, &errOut)
		if code != 0 {
			t.Fatalf("exit code = %d, want 0; stderr: %s\n%s", code, errOut.String(), out.String())
		}
		var rep struct {
			SchemaVersion int    `json:"schema_version"`
			ToolVersion   string `json:"tool_version"`
			CheckedAt     string `json:"checked_at"`
			Protocol      string `json:"protocol"`
			Channel       string `json:"channel"`
			Verdict       string `json:"verdict"`
			TierProven    bool   `json:"tier_proven"`
			Coverage      *struct {
				RequiredChecks  int     `json:"required_checks"`
				CompletedChecks int     `json:"completed_checks"`
				SuccessRate     float64 `json:"success_rate"`
			} `json:"coverage"`
		}
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatalf("decode report: %v\n%s", err, out.String())
		}
		if rep.SchemaVersion != 2 || rep.ToolVersion == "" || rep.CheckedAt == "" || rep.Protocol != "openai" || rep.Channel != "openai-direct" || rep.Verdict != "pass" || rep.TierProven {
			t.Errorf("unexpected metadata: %+v", rep)
		}
		if rep.Coverage == nil || rep.Coverage.RequiredChecks != 5 || rep.Coverage.CompletedChecks != 5 || rep.Coverage.SuccessRate != 1 {
			t.Errorf("unexpected coverage: %+v", rep.Coverage)
		}
	})
	t.Run("channel rejects URLs", func(t *testing.T) {
		var out, errOut bytes.Buffer
		code := run(context.Background(), []string{"check", "--base-url", srv.URL, "--model", "gpt-6-sol", "--channel", "https://api.example.com/v1"}, &out, &errOut)
		if code != 1 {
			t.Errorf("exit code = %d, want 1", code)
		}
	})
}

func TestRunCheckFailingEndpointIsAnError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":"upstream saturated"}`))
	}))
	defer srv.Close()
	t.Setenv("MODELTRUTH_API_KEY", "test-key")
	var out, errOut bytes.Buffer
	code := run(context.Background(), []string{"check", "--base-url", srv.URL, "--model", "gpt-6-sol", "--repeats", "1", "--retries", "0"}, &out, &errOut)
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	for _, want := range []string{"verdict:  ERROR", "HTTP 503"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("output missing %q:\n%s", want, out.String())
		}
	}
}

// o200kDeltas are the reference token counts added by the tokenizer probe
// texts under o200k, so synthetic gpt-* servers in CLI tests pass honestly.
var o200kDeltas = map[string]int{
	"東京都庁の展望台から富士山が見えた。": 16,
	"🙂🚀🧪🦀🧇": 12,
	"antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis floccinaucinihilipilification": 28,
	"func main() { for i := 0; i < 10; i++ { fmt.Printf(\"%d\\t%x\\n\", i<<2, i^7) } }":                        36,
	"31415926535897932384626433832795028841971693993751":                                                       17,
	"a\n\n\n    b\t\t c          d":                                                                            8,
	"Съешь же ещё этих мягких французских булок, да выпей чаю.":                                                19,
	"다람쥐 헌 쳇바퀴에 타고파. 키스의 고유조건은 입술끼리 만나야 하고":                                                                    32,
	"نص حكيم له سر قاطع وذو شأن عظيم مكتوب على ثوب أخضر":                                                       21,
	"ऋषियों को सताने वाले दुष्ट राक्षसों के राजा रावण का सर्वनाश करने वाले":                                    26,
	"∑_{i=1}^{n} i² = n(n+1)(2n+1)/6 ∀n∈ℕ, ∫₀^∞ e^{−x²} dx = √π/2":                                             49,
	"https://example.com/api/v2/users?id=8f3a9c&sort=desc&page=17#section-4":                                   27,
}

// answerFor replies like an OpenAI endpoint that bills tokenizer probes under
// o200k and all other prompts at two tokens per three characters. Stream
// requests get an SSE stream with usage in the final chunk.
func answerFor(w http.ResponseWriter, r *http.Request, echoModel string, base int) {
	var body struct {
		Stream   bool `json:"stream"`
		Messages []struct {
			Content string `json:"content"`
		} `json:"messages"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	input := base
	for _, m := range body.Messages {
		const tokBase = "Reply with OK."
		if m.Content == tokBase {
			continue
		}
		if text, ok := strings.CutPrefix(m.Content, tokBase+"\n"); ok {
			if d, ok := o200kDeltas[text]; ok {
				input += d
				continue
			}
		}
		input += utf8.RuneCountInString(m.Content) * 2 / 3
	}
	usage := `"usage":{"prompt_tokens":` + itoa(input) + `,"completion_tokens":1}`
	if body.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`data: {"id":"chatcmpl-1","model":"` + echoModel + `","choices":[{"delta":{"content":"ok"}}],"usage":null}` + "\n\n" +
			`data: {"id":"chatcmpl-1","model":"` + echoModel + `","choices":[],` + usage + `}` + "\n\n" +
			"data: [DONE]\n\n"))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"id":"chatcmpl-1","model":"` + echoModel + `","choices":[{"message":{"content":"ok"}}],` + usage + `}`))
}

// usageHandler answers like a clean gpt-6-sol endpoint.
func usageHandler(w http.ResponseWriter, r *http.Request) {
	answerFor(w, r, "gpt-6-sol", 12)
}

func TestRunCheckRetries(t *testing.T) {
	t.Setenv("MODELTRUTH_API_KEY", "test-key")
	t.Run("a retried request yields a normal sample", func(t *testing.T) {
		var calls atomic.Int64
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if calls.Add(1)%2 == 1 {
				w.Header().Set("Retry-After", "0")
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			usageHandler(w, r)
		}))
		defer srv.Close()
		var out, errOut bytes.Buffer
		code := run(context.Background(), []string{"check", "--base-url", srv.URL, "--model", "gpt-6-sol", "--repeats", "1"}, &out, &errOut)
		if code != 0 {
			t.Errorf("exit code = %d, want 0; stderr: %s\n%s", code, errOut.String(), out.String())
		}
		for _, want := range []string{"verdict:  PASS", "(21 ok, 21 retries)"} {
			if !strings.Contains(out.String(), want) {
				t.Errorf("output missing %q:\n%s", want, out.String())
			}
		}
		if strings.Contains(out.String(), "failed requests") {
			t.Errorf("successful retries must not be listed as failed requests:\n%s", out.String())
		}
	})
	t.Run("exhausted retries report the last status", func(t *testing.T) {
		var calls atomic.Int64
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Retry-After", "0")
			if calls.Add(1)%2 == 1 {
				w.WriteHeader(http.StatusBadGateway)
				return
			}
			w.WriteHeader(http.StatusTooManyRequests)
		}))
		defer srv.Close()
		var out, errOut bytes.Buffer
		code := run(context.Background(), []string{"check", "--base-url", srv.URL, "--model", "m", "--repeats", "1", "--retries", "1", "--json"}, &out, &errOut)
		if code != 1 {
			t.Errorf("exit code = %d, want 1", code)
		}
		var rep struct {
			Retries int `json:"retries"`
			Errors  []struct {
				HTTPStatus int `json:"http_status"`
				Retries    int `json:"retries"`
			} `json:"errors"`
		}
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatalf("decode report: %v\n%s", err, out.String())
		}
		if len(rep.Errors) != 21 || rep.Retries != 21 {
			t.Fatalf("errors = %d, retries = %d, want 21 and 21", len(rep.Errors), rep.Retries)
		}
		for i, e := range rep.Errors {
			if e.HTTPStatus != http.StatusTooManyRequests || e.Retries != 1 {
				t.Fatalf("error %d = %+v, want last status 429 after 1 retry", i, e)
			}
		}
	})
	t.Run("negative retries is a usage error", func(t *testing.T) {
		var out, errOut bytes.Buffer
		if code := run(context.Background(), []string{"check", "--base-url", "http://x", "--model", "m", "--retries", "-1"}, &out, &errOut); code != 1 {
			t.Errorf("exit code = %d, want 1", code)
		}
	})
}

func TestRunCheckInterrupted(t *testing.T) {
	t.Setenv("MODELTRUTH_API_KEY", "test-key")
	tests := []struct {
		name     string
		cancelAt int64
		wantCode int
		wantText []string
	}{
		{"partial report after some answers exits 3 as inconclusive", 4, 3, []string{"requests: 3 (3 ok)", "verdict:  INCONCLUSIVE", "interrupted:"}},
		{"no answer before the interrupt exits 1", 1, 1, []string{"requests: 0 (0 ok)", "verdict:  ERROR", "interrupted:"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			var calls atomic.Int64
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if calls.Add(1) == tt.cancelAt {
					// Ctrl-C while this request is in flight. The body is
					// drained so the server notices the client going away.
					_, _ = io.Copy(io.Discard, r.Body)
					cancel()
					<-r.Context().Done()
					return
				}
				usageHandler(w, r)
			}))
			defer srv.Close()
			var out, errOut bytes.Buffer
			code := run(ctx, []string{"check", "--base-url", srv.URL, "--model", "gpt-6-sol"}, &out, &errOut)
			if code != tt.wantCode {
				t.Errorf("exit code = %d, want %d\n%s", code, tt.wantCode, out.String())
			}
			for _, want := range tt.wantText {
				if !strings.Contains(out.String(), want) {
					t.Errorf("output missing %q:\n%s", want, out.String())
				}
			}
			if got := calls.Load(); got != tt.cancelAt {
				t.Errorf("server saw %d requests, want %d", got, tt.cancelAt)
			}
		})
	}
}

func TestRunRequiresKey(t *testing.T) {
	t.Setenv("MODELTRUTH_API_KEY", "")
	var out, errOut bytes.Buffer
	if code := run(context.Background(), []string{"check", "--base-url", "http://x", "--model", "m"}, &out, &errOut); code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(errOut.String(), "MODELTRUTH_API_KEY") {
		t.Errorf("stderr should name the key variable: %s", errOut.String())
	}
}

func itoa(n int) string {
	var b [20]byte
	i := len(b)
	for {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
		if n == 0 {
			return string(b[i:])
		}
	}
}
