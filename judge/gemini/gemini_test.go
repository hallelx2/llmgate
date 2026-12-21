package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"golang.org/x/oauth2"

	"github.com/hallelx2/llmgate"
)

// fake is a Decisions API stand-in that records what it was sent and
// answers every question it receives, unless told otherwise.
type fake struct {
	mu       sync.Mutex
	requests []map[string]any
	headers  []http.Header
	paths    []string
	respond  func(w http.ResponseWriter, req map[string]any)
}

func (f *fake) handler(t *testing.T) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		if err := json.Unmarshal(body, &req); err != nil {
			t.Errorf("request body is not JSON: %v", err)
		}
		f.mu.Lock()
		f.requests = append(f.requests, req)
		f.headers = append(f.headers, r.Header.Clone())
		f.paths = append(f.paths, r.URL.Path)
		f.mu.Unlock()
		if f.respond != nil {
			f.respond(w, req)
			return
		}
		answerAll(w, req)
	}
}

// answerAll answers each question with its own primitive: noul 0.9, the
// first option of a choice, the top level of a score.
func answerAll(w http.ResponseWriter, req map[string]any) {
	qs, _ := req["questions"].(map[string]any)
	answers := map[string]any{}
	for k, raw := range qs {
		q := raw.(map[string]any)
		switch q["type"] {
		case "noul":
			answers[k] = map[string]any{"type": "noul", "noul": 0.9, "confidence": 0.9}
		case "choice":
			crit := q["criteria"].(map[string]any)
			first := ""
			for name := range crit {
				if first == "" || name < first {
					first = name
				}
			}
			probs := map[string]any{}
			for name := range crit {
				probs[name] = 0.0
			}
			probs[first] = 1.0
			answers[k] = map[string]any{"type": "choice", "choice": first, "probabilities": probs, "confidence": 1.0}
		case "score":
			levels := q["criteria"].([]any)
			probs, legend := map[string]any{}, map[string]any{}
			for i, l := range levels {
				probs[fmt.Sprint(i)] = 0.0
				legend[fmt.Sprint(i)] = l
			}
			top := len(levels) - 1
			probs[fmt.Sprint(top)] = 1.0
			answers[k] = map[string]any{"type": "score", "score": float64(top), "probabilities": probs, "legend": legend, "confidence": 1.0}
		}
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"answers": answers,
		"usage":   map[string]any{"total_input_tokens": 1000, "total_output_tokens": 0, "total_tokens": 1000},
	})
}

func newJudge(t *testing.T, f *fake, mutate ...func(*Config)) *Judge {
	t.Helper()
	srv := httptest.NewServer(f.handler(t))
	t.Cleanup(srv.Close)
	cfg := Config{
		Project:     "vectorless-test",
		Location:    "us",
		BaseURL:     srv.URL,
		TokenSource: oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "test-token"}),
	}
	for _, m := range mutate {
		m(&cfg)
	}
	j, err := New(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	return j
}

func TestRequestSpeaksTheDecisionsAPIsDialect(t *testing.T) {
	f := &fake{}
	j := newJudge(t, f, func(c *Config) { c.QuotaProject = "quota-proj" })

	_, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: "question: Which state's law governs?\np_0: governed by Delaware law",
		Questions: map[string]llmgate.Question{
			"p_0": llmgate.Noul{
				Instructions: "Does p_0 answer the question?",
				Criteria:     &llmgate.NoulCriteria{True: "the answer is here", False: "it is not"},
			},
			"route": llmgate.Choice{
				Instructions: "Pick one.",
				Options:      llmgate.ChoiceOptions{{Name: "legal", Description: "a legal clause"}, {Name: "other"}},
			},
			"grade": llmgate.Score{Instructions: "Rate it.", Levels: []string{"low", "mid", "high"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if got, want := f.paths[0], "/v1beta1/projects/vectorless-test/locations/us/decisions"; got != want {
		t.Errorf("path = %q, want %q", got, want)
	}
	h := f.headers[0]
	if got := h.Get("Authorization"); got != "Bearer test-token" {
		t.Errorf("Authorization = %q", got)
	}
	if got := h.Get("X-Goog-User-Project"); got != "quota-proj" {
		t.Errorf("X-Goog-User-Project = %q, want quota-proj", got)
	}
	if got := h.Get(priorityHeader); got != "" {
		t.Errorf("priority header sent without Priority: %q", got)
	}

	req := f.requests[0]
	if req["model"] != DefaultModel {
		t.Errorf("model = %v", req["model"])
	}
	if _, ok := req["state"]; ok {
		t.Error("request carries Jev's `state` field; the Decisions API reads `input`")
	}
	if !strings.Contains(req["input"].(string), "Delaware") {
		t.Errorf("input = %v", req["input"])
	}
	qs := req["questions"].(map[string]any)
	noul := qs["p_0"].(map[string]any)
	crit := noul["criteria"].(map[string]any)
	if crit["true_description"] != "the answer is here" || crit["false_description"] != "it is not" {
		t.Errorf("noul criteria = %v; want true_description/false_description", crit)
	}
	choice := qs["route"].(map[string]any)["criteria"].(map[string]any)
	if choice["other"] != "other" {
		t.Errorf("an option with no description must be sent with a description string, got %v", choice["other"])
	}
	score := qs["grade"].(map[string]any)["criteria"].([]any)
	if len(score) != 3 || score[0] != "low" {
		t.Errorf("score criteria = %v", score)
	}
}

func TestAnswersComeBackTypedUnderTheCallersIDs(t *testing.T) {
	f := &fake{}
	j := newJudge(t, f)
	res, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: "x",
		Questions: map[string]llmgate.Question{
			"n": llmgate.Noul{Instructions: "yes?"},
			"c": llmgate.Choice{Instructions: "pick", Options: llmgate.ChoiceOptions{{Name: "a", Description: "A"}, {Name: "b", Description: "B"}}},
			"s": llmgate.Score{Instructions: "rate", Levels: []string{"lo", "hi"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if p, err := res.Noul("n"); err != nil || p != 0.9 {
		t.Errorf("Noul = %v, %v", p, err)
	}
	if c, err := res.Choice("c"); err != nil || c.Choice != "a" || c.Confidence != 1 {
		t.Errorf("Choice = %+v, %v", c, err)
	}
	if s, err := res.Score("s"); err != nil || s.Score != 1 || s.Legend[1] != "hi" {
		t.Errorf("Score = %+v, %v", s, err)
	}
	if res.Model != DefaultModel {
		t.Errorf("Model = %q", res.Model)
	}
}

// llmgate lets a caller pick any ID; the API takes only ^[A-Za-z0-9_-]{1,64}$.
// IDs that do not fit are sent under generated keys and must come back
// under the caller's own, without colliding with an ID that does fit.
func TestIDsTheAPIRejectsAreMappedAndRestored(t *testing.T) {
	f := &fake{}
	j := newJudge(t, f)
	long := strings.Repeat("x", 65)
	ids := []string{"page 3", "leaf/1.2", long, "q0", "ok_id"}
	qs := map[string]llmgate.Question{}
	for _, id := range ids {
		qs[id] = llmgate.Noul{Instructions: "yes?"}
	}
	res, err := j.Judge(context.Background(), llmgate.JudgeRequest{State: "x", Questions: qs})
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range ids {
		if _, err := res.Noul(id); err != nil {
			t.Errorf("answer for %q: %v", id, err)
		}
	}
	sent := f.requests[0]["questions"].(map[string]any)
	if len(sent) != len(ids) {
		t.Fatalf("sent %d questions, want %d (a key collided)", len(sent), len(ids))
	}
	for k := range sent {
		if !keyRE.MatchString(k) {
			t.Errorf("sent key %q breaks the API's key rule", k)
		}
	}
	if _, ok := sent["q0"]; !ok {
		t.Error("the caller's own q0 was not sent as itself")
	}
}

func TestStructuredStateAndInstructionsAreSentAsJSONText(t *testing.T) {
	f := &fake{}
	j := newJudge(t, f)
	_, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: map[string]any{"question": "q", "pages": []string{"a", "b"}},
		Questions: map[string]llmgate.Question{
			"n": llmgate.Noul{Instructions: map[string]any{"ask": "is it?", "define": "it means x"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	in, ok := f.requests[0]["input"].(string)
	if !ok {
		t.Fatalf("input is %T, want a string", f.requests[0]["input"])
	}
	var back map[string]any
	if err := json.Unmarshal([]byte(in), &back); err != nil || back["question"] != "q" {
		t.Errorf("input = %q, want the state's JSON", in)
	}
	ins, ok := f.requests[0]["questions"].(map[string]any)["n"].(map[string]any)["instructions"].(string)
	if !ok || !strings.Contains(ins, `"ask":"is it?"`) {
		t.Errorf("instructions = %v, want the object's JSON as text", ins)
	}
}

// Over 1,000 questions the API refuses the request. Judge splits the
// batch, sends the parts concurrently, and merges answers and usage.
func TestBatchesOverTheCapAreSplitAndMerged(t *testing.T) {
	f := &fake{}
	j := newJudge(t, f)
	qs := map[string]llmgate.Question{}
	for i := range 2500 {
		qs[fmt.Sprintf("q_%04d", i)] = llmgate.Noul{Instructions: "yes?"}
	}
	res, err := j.Judge(context.Background(), llmgate.JudgeRequest{State: "x", Questions: qs})
	if err != nil {
		t.Fatal(err)
	}
	if len(f.requests) != 3 {
		t.Fatalf("sent %d requests, want 3", len(f.requests))
	}
	for _, r := range f.requests {
		if n := len(r["questions"].(map[string]any)); n > MaxQuestionsPerRequest {
			t.Errorf("a request carried %d questions", n)
		}
	}
	if len(res.Answers) != 2500 {
		t.Errorf("merged %d answers, want 2500", len(res.Answers))
	}
	if res.Usage.InputTokens != 3000 || !res.Usage.TokensReported || !res.Usage.Priced {
		t.Errorf("usage = %+v, want 3000 input tokens, reported and priced", res.Usage)
	}
}

func TestOneFailedBatchFailsTheJudgmentWithItsOwnError(t *testing.T) {
	var n atomic.Int32
	f := &fake{respond: func(w http.ResponseWriter, req map[string]any) {
		if n.Add(1) == 2 {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"code":400,"message":"bad question","status":"INVALID_ARGUMENT"}}`)
			return
		}
		answerAll(w, req)
	}}
	j := newJudge(t, f)
	qs := map[string]llmgate.Question{}
	for i := range 1500 {
		qs[fmt.Sprintf("q_%04d", i)] = llmgate.Noul{Instructions: "yes?"}
	}
	_, err := j.Judge(context.Background(), llmgate.JudgeRequest{State: "x", Questions: qs})
	if llmgate.Classify(err) != llmgate.ErrClassBadRequest {
		t.Fatalf("err = %v (class %v), want the 400 itself", err, llmgate.Classify(err))
	}
}

func TestErrorsMapOntoLLMGateClasses(t *testing.T) {
	cases := []struct {
		status int
		body   string
		header map[string]string
		want   llmgate.ErrorClass
	}{
		{429, `{"error":{"code":429,"message":"Resource exhausted","status":"RESOURCE_EXHAUSTED"}}`, map[string]string{"Retry-After": "3"}, llmgate.ErrClassRateLimited},
		{403, `{"error":{"code":403,"message":"USER_PROJECT_MISSING","status":"PERMISSION_DENIED"}}`, nil, llmgate.ErrClassAuth},
		{401, `{}`, nil, llmgate.ErrClassAuth},
		{400, `{"error":{"code":400,"message":"input exceeds the 262144 token limit","status":"INVALID_ARGUMENT"}}`, nil, llmgate.ErrClassContextLength},
		{400, `{"error":{"code":400,"message":"criteria must be a map","status":"INVALID_ARGUMENT"}}`, nil, llmgate.ErrClassBadRequest},
		{404, `not found`, nil, llmgate.ErrClassBadRequest},
		{503, `{"error":{"code":503,"message":"unavailable","status":"UNAVAILABLE"}}`, nil, llmgate.ErrClassTransient},
		{504, ``, nil, llmgate.ErrClassTimeout},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprint(tc.status, tc.want), func(t *testing.T) {
			f := &fake{respond: func(w http.ResponseWriter, _ map[string]any) {
				for k, v := range tc.header {
					w.Header().Set(k, v)
				}
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			}}
			j := newJudge(t, f)
			_, err := j.Judge(context.Background(), llmgate.JudgeRequest{
				State: "x", Questions: map[string]llmgate.Question{"n": llmgate.Noul{Instructions: "yes?"}},
			})
			var le *llmgate.LLMError
			if !errors.As(err, &le) {
				t.Fatalf("err = %v, want *llmgate.LLMError", err)
			}
			if le.Class != tc.want {
				t.Errorf("class = %v, want %v (%v)", le.Class, tc.want, err)
			}
			if tc.status == 429 && le.RetryAfterDur.Seconds() != 3 {
				t.Errorf("RetryAfter = %v, want 3s", le.RetryAfterDur)
			}
		})
	}
}

// A safety block is a 200 with no answers. It must surface as a content
// refusal, never as a judgment with every answer missing.
func TestABlockedInputIsAContentRefusal(t *testing.T) {
	f := &fake{respond: func(w http.ResponseWriter, _ map[string]any) {
		_, _ = io.WriteString(w, `{"prompt_feedback":{"block_reason":"safety","block_reason_message":"blocked"}}`)
	}}
	j := newJudge(t, f)
	_, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: "x", Questions: map[string]llmgate.Question{"n": llmgate.Noul{Instructions: "yes?"}},
	})
	if llmgate.Classify(err) != llmgate.ErrClassContent {
		t.Fatalf("err = %v, want ErrClassContent", err)
	}
}

func TestMalformedAnswersAreRejectedNotZeroed(t *testing.T) {
	cases := map[string]string{
		"missing noul":      `{"answers":{"n":{"type":"noul","confidence":0.9}}}`,
		"noul out of range": `{"answers":{"n":{"type":"noul","noul":1.4}}}`,
		"wrong primitive":   `{"answers":{"n":{"type":"choice","choice":"a","probabilities":{"a":1},"confidence":1}}}`,
		"unanswered":        `{"answers":{}}`,
		"answer not asked":  `{"answers":{"n":{"type":"noul","noul":0.2},"zz":{"type":"noul","noul":0.2}}}`,
		"not JSON":          `<html>proxy</html>`,
		"untyped answer":    `{"answers":{"n":{"noul":0.2}}}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			f := &fake{respond: func(w http.ResponseWriter, _ map[string]any) { _, _ = io.WriteString(w, body) }}
			j := newJudge(t, f)
			res, err := j.Judge(context.Background(), llmgate.JudgeRequest{
				State: "x", Questions: map[string]llmgate.Question{"n": llmgate.Noul{Instructions: "yes?"}},
			})
			if err == nil {
				t.Fatalf("accepted %s: %+v", body, res)
			}
			if llmgate.Classify(err) != llmgate.ErrClassGateway {
				t.Errorf("class = %v, want gateway (%v)", llmgate.Classify(err), err)
			}
		})
	}
}

func TestAChoiceOutsideTheDeclaredOptionsIsRejected(t *testing.T) {
	f := &fake{respond: func(w http.ResponseWriter, _ map[string]any) {
		_, _ = io.WriteString(w, `{"answers":{"c":{"type":"choice","choice":"zebra","probabilities":{"zebra":1},"confidence":1}}}`)
	}}
	j := newJudge(t, f)
	_, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: "x",
		Questions: map[string]llmgate.Question{"c": llmgate.Choice{Instructions: "pick",
			Options: llmgate.ChoiceOptions{{Name: "a"}, {Name: "b"}}}},
	})
	if err == nil {
		t.Fatal("accepted a choice that was never offered")
	}
}

func TestLimitsTheAPIEnforcesAreCaughtLocally(t *testing.T) {
	opts := llmgate.ChoiceOptions{}
	for i := range 256 {
		opts = append(opts, llmgate.ChoiceOption{Name: fmt.Sprint("o", i)})
	}
	levels := make([]string, 256)
	for i := range levels {
		levels[i] = fmt.Sprint("level ", i)
	}
	cases := map[string]llmgate.Question{
		"too many options": llmgate.Choice{Instructions: "pick", Options: opts},
		"option name long": llmgate.Choice{Instructions: "pick", Options: llmgate.ChoiceOptions{{Name: strings.Repeat("n", 129)}, {Name: "b"}}},
		"too many levels":  llmgate.Score{Instructions: "rate", Levels: levels},
	}
	for name, q := range cases {
		t.Run(name, func(t *testing.T) {
			f := &fake{}
			j := newJudge(t, f)
			_, err := j.Judge(context.Background(), llmgate.JudgeRequest{State: "x", Questions: map[string]llmgate.Question{"q": q}})
			if !errors.Is(err, llmgate.ErrQuestionInvalid) {
				t.Fatalf("err = %v, want ErrQuestionInvalid", err)
			}
			if len(f.requests) != 0 {
				t.Error("an invalid request reached the wire")
			}
		})
	}
}

func TestCostFollowsGooglesListForEndpointAndTier(t *testing.T) {
	// 1,000,000 input tokens: $0.10 global, $0.11 us/eu, $0.18 / $0.198 on
	// Priority PayGo (cloud.google.com/vertex-ai/generative-ai/pricing,
	// read 2026-12-21).
	cases := []struct {
		location string
		priority bool
		want     float64
	}{
		{"global", false, 0.10},
		{"us", false, 0.11},
		{"eu", false, 0.11},
		{"global", true, 0.18},
		{"us", true, 0.198},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprint(tc.location, tc.priority), func(t *testing.T) {
			f := &fake{respond: func(w http.ResponseWriter, _ map[string]any) {
				_, _ = io.WriteString(w, `{"answers":{"n":{"type":"noul","noul":0.3,"confidence":0.7}},"usage":{"total_input_tokens":1000000,"total_output_tokens":0}}`)
			}}
			j := newJudge(t, f, func(c *Config) { c.Location = tc.location; c.Priority = tc.priority })
			res, err := j.Judge(context.Background(), llmgate.JudgeRequest{
				State: "x", Questions: map[string]llmgate.Question{"n": llmgate.Noul{Instructions: "yes?"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if !res.Usage.Priced || math.Abs(res.Usage.CostUSD-tc.want) > 1e-9 {
				t.Errorf("cost = %v (priced %v), want %v", res.Usage.CostUSD, res.Usage.Priced, tc.want)
			}
			if tc.priority && f.headers[0].Get(priorityHeader) != "priority" {
				t.Error("Priority PayGo header not sent")
			}
		})
	}
}

func TestUnreportedUsageIsNotPricedAsFree(t *testing.T) {
	f := &fake{respond: func(w http.ResponseWriter, _ map[string]any) {
		_, _ = io.WriteString(w, `{"answers":{"n":{"type":"noul","noul":0.3,"confidence":0.7}}}`)
	}}
	j := newJudge(t, f)
	res, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: "x", Questions: map[string]llmgate.Question{"n": llmgate.Noul{Instructions: "yes?"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Usage.Priced || res.Usage.TokensReported {
		t.Errorf("usage = %+v; an unreported count must not be priced as $0", res.Usage)
	}
}

func TestConstructionRefusesUnsafeOrUnservedEndpoints(t *testing.T) {
	ts := oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "t"})
	bad := []Config{
		{Project: "vectorless-test", Location: "us-central1", TokenSource: ts},
		{Project: "vectorless-test", Location: "evil.com/x", TokenSource: ts},
		{Project: "vectorless-test", BaseURL: "http://example.com", TokenSource: ts},
		{Project: "../x", TokenSource: ts},
	}
	for _, c := range bad {
		if _, err := New(context.Background(), c); err == nil {
			t.Errorf("New(%+v) accepted", c)
		}
	}
	j, err := New(context.Background(), Config{Project: "vectorless-test", TokenSource: ts})
	if err != nil {
		t.Fatal(err)
	}
	if j.Location() != "us" || !strings.HasPrefix(j.url(), "https://aiplatform.us.rep.googleapis.com/") {
		t.Errorf("default endpoint = %s", j.url())
	}
}

func TestOnRequestTracesEveryRequest(t *testing.T) {
	var traces []RequestTrace
	var mu sync.Mutex
	f := &fake{}
	j := newJudge(t, f, func(c *Config) {
		c.OnRequest = func(tr RequestTrace) { mu.Lock(); traces = append(traces, tr); mu.Unlock() }
	})
	_, err := j.Judge(context.Background(), llmgate.JudgeRequest{
		State: "hello", Questions: map[string]llmgate.Question{"n": llmgate.Noul{Instructions: "yes?"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(traces) != 1 {
		t.Fatalf("%d traces", len(traces))
	}
	tr := traces[0]
	if tr.StatusCode != 200 || tr.Questions != 1 || tr.StateBytes != 5 || tr.InputTokens != 1000 || tr.Total <= 0 {
		t.Errorf("trace = %+v", tr)
	}
}
