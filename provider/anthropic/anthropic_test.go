package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/hallelx2/llmgate"
)

// fake serves one canned Messages API reply and records the request body.
type fake struct {
	status  int
	body    string
	headers map[string]string
	got     map[string]any
	path    string
}

func (f *fake) server(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.path = r.URL.Path
		raw, _ := io.ReadAll(r.Body)
		f.got = map[string]any{}
		_ = json.Unmarshal(raw, &f.got)
		for k, v := range f.headers {
			w.Header().Set(k, v)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(f.status)
		_, _ = io.WriteString(w, f.body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func newClient(t *testing.T, base string, cfg Config) *Client {
	t.Helper()
	zero := 0
	cfg.APIKey = "test-key"
	cfg.BaseURL = base
	cfg.MaxRetries = &zero
	c, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

const okReply = `{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-5-5",
 "content":[{"type":"text","text":"Paris"}],"stop_reason":"end_turn",
 "usage":{"input_tokens":1000,"output_tokens":200,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,
          "output_tokens_details":{"thinking_tokens":0}}}`

func TestNoSamplingFieldsAndThinkingSettingsOnTheWire(t *testing.T) {
	f := &fake{status: 200, body: okReply}
	c := newClient(t, f.server(t).URL, Config{Model: "claude-haiku-5-5", Thinking: ThinkingDisabled, Effort: "low"})

	_, err := c.Complete(context.Background(), llmgate.Request{
		Messages:    []llmgate.Message{{Role: llmgate.RoleSystem, Content: "be brief"}, {Role: llmgate.RoleUser, Content: "capital of France?"}},
		Temperature: llmgate.Float64(0),
		TopP:        llmgate.Float64(0.9),
		Seed:        llmgate.Int(7),
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"temperature", "top_p", "top_k", "seed"} {
		if _, ok := f.got[k]; ok {
			t.Errorf("request carries %q; Claude 4.7+ models reject sampling parameters", k)
		}
	}
	if th, _ := f.got["thinking"].(map[string]any); th["type"] != "disabled" {
		t.Errorf("thinking = %v, want disabled", f.got["thinking"])
	}
	if oc, _ := f.got["output_config"].(map[string]any); oc["effort"] != "low" {
		t.Errorf("output_config = %v, want effort low", f.got["output_config"])
	}
	if f.got["max_tokens"].(float64) != defaultMaxTokens {
		t.Errorf("max_tokens = %v, want the default %d", f.got["max_tokens"], defaultMaxTokens)
	}
	sys, _ := f.got["system"].([]any)
	if len(sys) != 1 || sys[0].(map[string]any)["text"] != "be brief" {
		t.Errorf("system = %v", f.got["system"])
	}
}

func TestDefaultThinkingSendsNoThinkingField(t *testing.T) {
	f := &fake{status: 200, body: okReply}
	c := newClient(t, f.server(t).URL, Config{Model: "claude-haiku-5-5"})
	if _, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "hi"}}}); err != nil {
		t.Fatal(err)
	}
	if _, ok := f.got["thinking"]; ok {
		t.Errorf("thinking sent with ThinkingDefault: %v", f.got["thinking"])
	}
	if _, ok := f.got["output_config"]; ok {
		t.Errorf("output_config sent with no effort or schema: %v", f.got["output_config"])
	}
}

func TestOldBaseURLWithVersionSegmentStillWorks(t *testing.T) {
	f := &fake{status: 200, body: okReply}
	srv := f.server(t)
	c := newClient(t, srv.URL+"/v1/", Config{})
	if _, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "hi"}}}); err != nil {
		t.Fatal(err)
	}
	if f.path != "/v1/messages" {
		t.Errorf("posted to %q, want /v1/messages", f.path)
	}
}

func TestToolLoopRoundTrip(t *testing.T) {
	f := &fake{status: 200, body: `{"id":"msg_2","type":"message","role":"assistant","model":"claude-haiku-5-5",
 "content":[{"type":"text","text":"Looking."},
            {"type":"tool_use","id":"toolu_A","name":"grep","input":{"pattern":"revenue"}},
            {"type":"tool_use","id":"toolu_B","name":"read","input":{"page":3}}],
 "stop_reason":"tool_use",
 "usage":{"input_tokens":50,"output_tokens":30,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens_details":{"thinking_tokens":0}}}`}
	c := newClient(t, f.server(t).URL, Config{Model: "claude-haiku-5-5"})

	tools := []llmgate.ToolDef{{Name: "grep", Description: "search", InputSchema: []byte(
		`{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"],"additionalProperties":false}`)}}
	resp, err := c.Complete(context.Background(), llmgate.Request{
		Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "find revenue"}},
		Tools:    tools,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.ToolCalls) != 2 || resp.ToolCalls[0].ID != "toolu_A" || resp.ToolCalls[1].Name != "read" {
		t.Fatalf("tool calls = %+v", resp.ToolCalls)
	}
	if string(resp.ToolCalls[0].Input) != `{"pattern":"revenue"}` {
		t.Errorf("input = %s", resp.ToolCalls[0].Input)
	}
	if resp.Content != "Looking." || resp.FinishReason != "tool_use" {
		t.Errorf("content %q finish %q", resp.Content, resp.FinishReason)
	}
	tl, _ := f.got["tools"].([]any)
	schema := tl[0].(map[string]any)["input_schema"].(map[string]any)
	if schema["additionalProperties"] != false || schema["type"] != "object" {
		t.Errorf("schema lost a keyword: %v", schema)
	}
	if tc, _ := f.got["tool_choice"].(map[string]any); tc["type"] != "auto" {
		t.Errorf("tool_choice = %v, want auto", f.got["tool_choice"])
	}

	// Second turn: echo the calls, answer both. The two results must land
	// in ONE user message, after the assistant turn that made the calls.
	f.body = okReply
	_, err = c.Complete(context.Background(), llmgate.Request{
		Messages: []llmgate.Message{
			{Role: llmgate.RoleUser, Content: "find revenue"},
			{Role: llmgate.RoleAssistant, Content: "Looking.", ToolCalls: resp.ToolCalls},
			{Role: llmgate.RoleTool, ToolCallID: "toolu_A", Content: "p.3: revenue 36,500"},
			{Role: llmgate.RoleTool, ToolCallID: "toolu_B", Content: "page 3 text"},
		},
		Tools: tools,
	})
	if err != nil {
		t.Fatal(err)
	}
	msgs := f.got["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("messages = %d, want 3 (user, assistant, user with both results): %v", len(msgs), msgs)
	}
	asst := msgs[1].(map[string]any)
	if asst["role"] != "assistant" || len(asst["content"].([]any)) != 3 {
		t.Errorf("assistant turn = %v", asst)
	}
	results := msgs[2].(map[string]any)["content"].([]any)
	if len(results) != 2 || results[0].(map[string]any)["tool_use_id"] != "toolu_A" || results[1].(map[string]any)["tool_use_id"] != "toolu_B" {
		t.Errorf("tool results = %v", results)
	}
}

func TestCacheBreakpoints(t *testing.T) {
	f := &fake{status: 200, body: okReply}
	srv := f.server(t)

	cacheOf := func(i int) any {
		m := f.got["messages"].([]any)[i].(map[string]any)
		blocks := m["content"].([]any)
		return blocks[len(blocks)-1].(map[string]any)["cache_control"]
	}

	shorthand := newClient(t, srv.URL, Config{EnablePromptCache: true})
	req := llmgate.Request{Messages: []llmgate.Message{
		{Role: llmgate.RoleUser, Content: "DOCUMENT ..."},
		{Role: llmgate.RoleAssistant, Content: "ok"},
		{Role: llmgate.RoleUser, Content: "question"},
	}}
	if _, err := shorthand.Complete(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if cacheOf(0) == nil || cacheOf(2) != nil {
		t.Errorf("shorthand should mark the first user message only: %v / %v", cacheOf(0), cacheOf(2))
	}

	req.Messages[2].CacheBreakpoint = true
	if _, err := shorthand.Complete(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if cacheOf(0) != nil || cacheOf(2) == nil {
		t.Errorf("an explicit breakpoint turns the shorthand off: %v / %v", cacheOf(0), cacheOf(2))
	}
}

func near(a, b float64) bool { return math.Abs(a-b) < 1e-12 }

func TestUsageIsDisjointAndPriced(t *testing.T) {
	f := &fake{status: 200, body: `{"id":"m","type":"message","role":"assistant","model":"claude-haiku-5-5",
 "content":[{"type":"text","text":"x"}],"stop_reason":"end_turn",
 "usage":{"input_tokens":2000,"output_tokens":500,"cache_creation_input_tokens":3000,"cache_read_input_tokens":10000,
          "output_tokens_details":{"thinking_tokens":120}}}`}
	c := newClient(t, f.server(t).URL, Config{Model: "claude-haiku-5-5"})
	resp, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "hi"}}})
	if err != nil {
		t.Fatal(err)
	}
	u := resp.Usage
	if u.InputTokens != 2000 || u.CacheWriteTokens != 3000 || u.CacheReadTokens != 10000 || u.OutputTokens != 500 || u.ReasoningTokens != 120 {
		t.Errorf("usage = %+v", u)
	}
	if u.TotalTokens != 15500 || !u.TokensReported || !u.Priced {
		t.Errorf("usage = %+v", u)
	}
	// $0.10 in, $0.50 out, $0.125 write, $0.01 read per MTok.
	want := (2000*0.10 + 500*0.50 + 3000*0.125 + 10000*0.01) / 1e6
	if !near(u.CostUSD, want) {
		t.Errorf("cost = %.10f, want %.10f", u.CostUSD, want)
	}
}

func TestHaikuLongPromptTier(t *testing.T) {
	f := &fake{status: 200, body: `{"id":"m","type":"message","role":"assistant","model":"claude-haiku-5-5",
 "content":[{"type":"text","text":"x"}],"stop_reason":"end_turn",
 "usage":{"input_tokens":120000,"output_tokens":400,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,
          "output_tokens_details":{"thinking_tokens":0}}}`}
	c := newClient(t, f.server(t).URL, Config{Model: "claude-haiku-5-5"})
	resp, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "long"}}})
	if err != nil {
		t.Fatal(err)
	}
	// Over 100K prompt tokens: $0.50 in, $2.50 out.
	want := (120000*0.50 + 400*2.50) / 1e6
	if !near(resp.Usage.CostUSD, want) {
		t.Errorf("cost = %.10f, want %.10f (long-prompt tier)", resp.Usage.CostUSD, want)
	}
}

func TestErrorClasses(t *testing.T) {
	cases := []struct {
		status int
		body   string
		hdr    map[string]string
		want   llmgate.ErrorClass
	}{
		{429, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`, map[string]string{"retry-after": "7"}, llmgate.ErrClassRateLimited},
		{529, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, nil, llmgate.ErrClassRateLimited},
		{401, `{"type":"error","error":{"type":"authentication_error","message":"bad key"}}`, nil, llmgate.ErrClassAuth},
		{400, `{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 1200000 tokens > 1000000 maximum"}}`, nil, llmgate.ErrClassContextLength},
		{400, `{"type":"error","error":{"type":"invalid_request_error","message":"bad field"}}`, nil, llmgate.ErrClassBadRequest},
	}
	for _, tc := range cases {
		f := &fake{status: tc.status, body: tc.body, headers: tc.hdr}
		c := newClient(t, f.server(t).URL, Config{})
		_, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "hi"}}})
		var le *llmgate.LLMError
		if !errors.As(err, &le) {
			t.Fatalf("%d: error %v is not an LLMError", tc.status, err)
		}
		if le.Class != tc.want || le.StatusCode != tc.status {
			t.Errorf("%d: class %v status %d, want %v", tc.status, le.Class, le.StatusCode, tc.want)
		}
		if tc.hdr != nil && le.RetryAfterDur.Seconds() != 7 {
			t.Errorf("retry-after = %v, want 7s", le.RetryAfterDur)
		}
	}
}

func TestRefusalIsAContentError(t *testing.T) {
	f := &fake{status: 200, body: `{"id":"m","type":"message","role":"assistant","model":"claude-haiku-5-5",
 "content":[],"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber","explanation":"no"},
 "usage":{"input_tokens":10,"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens_details":{"thinking_tokens":0}}}`}
	c := newClient(t, f.server(t).URL, Config{})
	resp, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{{Role: llmgate.RoleUser, Content: "hi"}}})
	var le *llmgate.LLMError
	if !errors.As(err, &le) || le.Class != llmgate.ErrClassContent || !strings.Contains(le.Message, "cyber") {
		t.Fatalf("err = %v", err)
	}
	if resp == nil || !resp.Usage.TokensReported {
		t.Errorf("a refusal still bills its input; usage must come back: %+v", resp)
	}
}

func TestBadConfigFailsAtNew(t *testing.T) {
	if _, err := New(Config{Thinking: "enabled"}); err == nil {
		t.Error("thinking \"enabled\" (budget mode, rejected by 4.7+) should fail at New")
	}
	if _, err := New(Config{Effort: "extreme"}); err == nil {
		t.Error("unknown effort should fail at New")
	}
}

func TestToolResultWithoutCallIDIsRejected(t *testing.T) {
	c := newClient(t, "http://127.0.0.1:1", Config{})
	_, err := c.Complete(context.Background(), llmgate.Request{Messages: []llmgate.Message{
		{Role: llmgate.RoleUser, Content: "hi"}, {Role: llmgate.RoleTool, Content: "x"}}})
	var le *llmgate.LLMError
	if !errors.As(err, &le) || le.Class != llmgate.ErrClassBadRequest {
		t.Fatalf("err = %v", err)
	}
}

// TestLive calls the real API when LLMGATE_ANTHROPIC_LIVE=1 and
// ANTHROPIC_API_KEY are set: one plain call and one tool round trip on
// Claude Haiku 5.5 with thinking off, as the benchmark runs it.
func TestLive(t *testing.T) {
	if os.Getenv("LLMGATE_ANTHROPIC_LIVE") != "1" || os.Getenv("ANTHROPIC_API_KEY") == "" {
		t.Skip("set LLMGATE_ANTHROPIC_LIVE=1 and ANTHROPIC_API_KEY to run")
	}
	c, err := New(Config{Model: "claude-haiku-5-5", Thinking: ThinkingDisabled, Effort: "low"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	resp, err := c.Complete(ctx, llmgate.Request{
		Messages:    []llmgate.Message{{Role: llmgate.RoleUser, Content: "Reply with the single word: Paris"}},
		MaxTokens:   32,
		Temperature: llmgate.Float64(0),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Content, "Paris") || !resp.Usage.Priced || resp.Usage.CostUSD <= 0 || resp.Usage.ReasoningTokens != 0 {
		t.Errorf("resp = %+v", resp)
	}
	t.Logf("plain: %q in=%d out=%d cost=$%.8f", resp.Content, resp.Usage.InputTokens, resp.Usage.OutputTokens, resp.Usage.CostUSD)

	tools := []llmgate.ToolDef{{Name: "lookup_page", Description: "Read one page of the filing.",
		InputSchema: []byte(`{"type":"object","properties":{"page":{"type":"integer"}},"required":["page"]}`)}}
	msgs := []llmgate.Message{{Role: llmgate.RoleUser, Content: "Use lookup_page to read page 126, then tell me the total it shows."}}
	r1, err := c.Complete(ctx, llmgate.Request{Messages: msgs, Tools: tools, MaxTokens: 256})
	if err != nil {
		t.Fatal(err)
	}
	if len(r1.ToolCalls) == 0 {
		t.Fatalf("no tool call: %+v", r1)
	}
	msgs = append(msgs, llmgate.Message{Role: llmgate.RoleAssistant, Content: r1.Content, ToolCalls: r1.ToolCalls})
	for _, tc := range r1.ToolCalls {
		msgs = append(msgs, llmgate.Message{Role: llmgate.RoleTool, ToolCallID: tc.ID, Content: "Page 126: Total Company $ 36,500"})
	}
	r2, err := c.Complete(ctx, llmgate.Request{Messages: msgs, Tools: tools, MaxTokens: 256})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(r2.Content, "36,500") && !strings.Contains(r2.Content, "36500") {
		t.Errorf("final answer = %q", r2.Content)
	}
	t.Logf("tool loop: %q cost=$%.8f", r2.Content, r1.Usage.CostUSD+r2.Usage.CostUSD)
}
