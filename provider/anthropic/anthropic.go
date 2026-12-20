// Package anthropic constructs an llmgate.Client that calls Claude through
// Anthropic's Messages API, using the official Go SDK.
//
// It replaces the langchaingo adapter this package used to wrap, which could
// not drive the Claude 5.x models at all:
//
//   - langchaingo serialises `temperature` on every request (the field has no
//     omitempty), and the 4.7-and-later models reject any sampling parameter
//     with a 400 ("`temperature` is deprecated for this model", measured on
//     claude-haiku-5-5, 2026-12-20). The SDK has no sampling fields, so
//     Request.Temperature, TopP and Seed are accepted and not sent.
//   - Thinking could only be switched on with a token budget, which those
//     models also reject. Here it is set per client (Config.Thinking and
//     Config.Effort), so a comparison can hold it fixed across systems.
//   - Thinking tokens were not reported. They are now, as ReasoningTokens.
//
// Usage is normalised to llmgate's disjoint form (InputTokens excludes cache
// reads and writes, which Anthropic already reports separately) and priced
// from the pricing book, with Claude Haiku 5.5's long-prompt tier applied:
// a prompt over 100,000 tokens bills every token of that call at five times
// the base rates (platform.claude.com/docs/en/models/haiku-5-5/overview,
// read 2026-12-20).
package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	sdk "github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"

	"github.com/hallelx2/llmgate"
	"github.com/hallelx2/llmgate/pricing"
)

// DefaultModel is used when neither Config.Model nor Request.Model names one.
const DefaultModel = "claude-sonnet-5-5"

// defaultMaxTokens is sent when a Request leaves MaxTokens at zero; the
// Messages API requires the field.
const defaultMaxTokens = 4096

// Thinking modes for Config.Thinking.
const (
	// ThinkingDefault leaves the model's own default: adaptive thinking on
	// every Claude 5.x model, none on Opus 4.8 and earlier.
	ThinkingDefault = ""
	// ThinkingAdaptive lets the model decide when and how much to think.
	ThinkingAdaptive = "adaptive"
	// ThinkingDisabled turns thinking off. Claude Opus 5.5 and the Fable
	// models refuse it (400); Haiku 5.5 and Opus 5 accept it at effort
	// "high" or below; Sonnet 5.5 refuses it and takes ThinkingBetweenTools.
	ThinkingDisabled = "disabled"
	// ThinkingBetweenTools is Claude Sonnet 5.5's thinking-off mode.
	ThinkingBetweenTools = "between_tools"
)

// Config configures the Anthropic client.
type Config struct {
	// APIKey authenticates the calls. Empty falls back to the SDK's own
	// resolution (ANTHROPIC_API_KEY, then an `ant auth login` profile).
	APIKey string

	// Model is the default model ID; Request.Model overrides it per call.
	Model string

	// ReasoningModel is kept for configuration compatibility. It is not
	// used by Complete; set Request.Model to route a call elsewhere.
	ReasoningModel string

	// Thinking is applied to every call: ThinkingDefault, ThinkingAdaptive,
	// ThinkingDisabled or ThinkingBetweenTools. Hold it fixed across the
	// systems in a comparison so none gets more deliberation than another.
	Thinking string

	// Effort is applied to every call: "low", "medium", "high", "xhigh" or
	// "max". Empty leaves the model's default ("medium" on Opus 5.5 and
	// Haiku 5.5, "high" elsewhere).
	Effort string

	// EnablePromptCache caches the first user message of every request.
	//
	// It is a shorthand for the common shape, where a call opens with a
	// large stable block followed by the part that varies. Set
	// Message.CacheBreakpoint yourself when the prefix does not end at the
	// first message; an explicit breakpoint anywhere in the request turns
	// this shorthand off, so the two never fight.
	EnablePromptCache bool

	// BaseURL overrides the API endpoint. Empty = api.anthropic.com. A
	// trailing "/v1" is accepted and removed, so values written for the old
	// langchaingo client (which wanted the version segment) keep working.
	BaseURL string

	// Timeout bounds each request. Zero leaves the SDK default.
	Timeout time.Duration

	// MaxRetries is the SDK's own retry count for 429, 5xx and connection
	// errors. Nil leaves the SDK default (2).
	MaxRetries *int

	// HTTPClient sends the requests, for tests. Nil uses the SDK default.
	HTTPClient *http.Client
}

// Client is an Anthropic-backed llmgate.Client.
type Client struct {
	sdk         sdk.Client
	model       string
	thinking    string
	effort      string
	promptCache bool
}

var _ llmgate.Client = (*Client)(nil)

// New constructs a client. It validates the thinking and effort settings up
// front so a bad configuration fails at boot, not on the first call.
func New(cfg Config) (*Client, error) {
	switch cfg.Thinking {
	case ThinkingDefault, ThinkingAdaptive, ThinkingDisabled, ThinkingBetweenTools:
	default:
		return nil, fmt.Errorf("llmgate/anthropic: thinking %q is not one of adaptive, disabled, between_tools", cfg.Thinking)
	}
	switch cfg.Effort {
	case "", "low", "medium", "high", "xhigh", "max":
	default:
		return nil, fmt.Errorf("llmgate/anthropic: effort %q is not one of low, medium, high, xhigh, max", cfg.Effort)
	}

	opts := []option.RequestOption{}
	if cfg.APIKey != "" {
		opts = append(opts, option.WithAPIKey(cfg.APIKey))
	}
	if base := normalizeBaseURL(cfg.BaseURL); base != "" {
		opts = append(opts, option.WithBaseURL(base))
	}
	if cfg.Timeout > 0 {
		opts = append(opts, option.WithRequestTimeout(cfg.Timeout))
	}
	if cfg.MaxRetries != nil {
		opts = append(opts, option.WithMaxRetries(*cfg.MaxRetries))
	}
	if cfg.HTTPClient != nil {
		opts = append(opts, option.WithHTTPClient(cfg.HTTPClient))
	}

	model := cfg.Model
	if model == "" {
		model = DefaultModel
	}
	return &Client{
		sdk:         sdk.NewClient(opts...),
		model:       model,
		thinking:    cfg.Thinking,
		effort:      cfg.Effort,
		promptCache: cfg.EnablePromptCache,
	}, nil
}

// Model reports the default model.
func (c *Client) Model() string { return c.model }

func normalizeBaseURL(u string) string {
	u = strings.TrimRight(strings.TrimSpace(u), "/")
	return strings.TrimSuffix(u, "/v1")
}

// Complete runs one Messages API call.
func (c *Client) Complete(ctx context.Context, req llmgate.Request) (*llmgate.Response, error) {
	model := req.Model
	if model == "" {
		model = c.model
	}
	params, err := c.buildParams(model, req)
	if err != nil {
		return nil, err
	}
	msg, err := c.sdk.Messages.New(ctx, params)
	if err != nil {
		return nil, classify(ctx, err)
	}
	return toResponse(model, msg)
}

// CountTokens asks the API for the default model's own count of text as a
// single user message.
func (c *Client) CountTokens(ctx context.Context, text string) (int, error) {
	r, err := c.sdk.Messages.CountTokens(ctx, sdk.MessageCountTokensParams{
		Model:    c.model,
		Messages: []sdk.MessageParam{sdk.NewUserMessage(sdk.NewTextBlock(text))},
	})
	if err != nil {
		return 0, classify(ctx, err)
	}
	return int(r.InputTokens), nil
}

func (c *Client) buildParams(model string, req llmgate.Request) (sdk.MessageNewParams, error) {
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultMaxTokens
	}
	p := sdk.MessageNewParams{Model: model, MaxTokens: int64(maxTokens)}

	switch c.thinking {
	case ThinkingAdaptive:
		p.Thinking = sdk.ThinkingConfigParamUnion{OfAdaptive: &sdk.ThinkingConfigAdaptiveParam{}}
	case ThinkingDisabled:
		p.Thinking = sdk.ThinkingConfigParamUnion{OfDisabled: &sdk.ThinkingConfigDisabledParam{}}
	case ThinkingBetweenTools:
		p.Thinking = sdk.ThinkingConfigParamUnion{OfBetweenTools: &sdk.ThinkingConfigBetweenToolsParam{}}
	}
	if c.effort != "" {
		p.OutputConfig.Effort = sdk.OutputConfigEffort(c.effort)
	}
	if req.JSONMode && len(req.JSONSchema) > 0 {
		var schema map[string]any
		if err := json.Unmarshal(req.JSONSchema, &schema); err != nil {
			return p, &llmgate.LLMError{Class: llmgate.ErrClassBadRequest, Provider: llmgate.ProviderAnthropic,
				Message: "anthropic: JSONSchema is not a JSON object: " + err.Error(), Cause: err}
		}
		p.OutputConfig.Format = sdk.JSONOutputFormatParam{Schema: schema}
	}

	tools, err := buildTools(req.Tools)
	if err != nil {
		return p, err
	}
	p.Tools = tools
	if len(tools) > 0 {
		p.ToolChoice = toolChoice(req.ToolChoice)
	}

	system, msgs, err := c.buildMessages(req)
	if err != nil {
		return p, err
	}
	if req.JSONMode && len(req.JSONSchema) == 0 {
		// No schema to constrain to: ask in the prompt, as the contract says.
		system = append(system, sdk.TextBlockParam{Text: "Reply with a single JSON object and nothing else."})
	}
	p.System = system
	p.Messages = msgs
	return p, nil
}

// buildMessages maps llmgate's flat turns onto Messages API turns. System
// messages become the system prompt; consecutive tool results merge into one
// user turn (the API wants every result for a parallel call in one message);
// an assistant turn carries its text and tool calls as blocks.
func (c *Client) buildMessages(req llmgate.Request) ([]sdk.TextBlockParam, []sdk.MessageParam, error) {
	var system []sdk.TextBlockParam
	var msgs []sdk.MessageParam

	explicitBreakpoint := false
	for _, m := range req.Messages {
		if m.CacheBreakpoint {
			explicitBreakpoint = true
			break
		}
	}
	firstUserSeen := false

	// appendBlocks adds blocks to the last turn when it has the same role,
	// so consecutive tool results land in one user message.
	appendBlocks := func(user bool, blocks ...sdk.ContentBlockParamUnion) {
		if n := len(msgs); n > 0 {
			last := &msgs[n-1]
			if user && last.OfUser != nil {
				last.OfUser.Content = append(last.OfUser.Content, blocks...)
				return
			}
			if !user && last.OfAssistant != nil {
				last.OfAssistant.Content = append(last.OfAssistant.Content, blocks...)
				return
			}
		}
		if user {
			msgs = append(msgs, sdk.NewUserMessage(blocks...))
		} else {
			msgs = append(msgs, sdk.NewAssistantMessage(blocks...))
		}
	}

	for i, m := range req.Messages {
		switch m.Role {
		case llmgate.RoleSystem:
			if m.Content != "" {
				system = append(system, sdk.TextBlockParam{Text: m.Content})
			}
		case llmgate.RoleUser:
			if m.Content == "" {
				continue
			}
			block := sdk.TextBlockParam{Text: m.Content}
			cache := m.CacheBreakpoint || (!explicitBreakpoint && c.promptCache && !firstUserSeen)
			firstUserSeen = true
			if cache {
				block.CacheControl = sdk.NewCacheControlEphemeralParam()
			}
			appendBlocks(true, sdk.ContentBlockParamUnion{OfText: &block})
		case llmgate.RoleAssistant:
			var blocks []sdk.ContentBlockParamUnion
			if m.Content != "" {
				blocks = append(blocks, sdk.NewTextBlock(m.Content))
			}
			for _, tc := range m.ToolCalls {
				var input any = map[string]any{}
				if len(tc.Input) > 0 {
					if err := json.Unmarshal(tc.Input, &input); err != nil {
						return nil, nil, &llmgate.LLMError{Class: llmgate.ErrClassBadRequest, Provider: llmgate.ProviderAnthropic,
							Message: fmt.Sprintf("anthropic: message %d: tool call %q input is not JSON: %v", i, tc.Name, err), Cause: err}
					}
				}
				blocks = append(blocks, sdk.NewToolUseBlock(tc.ID, input, tc.Name))
			}
			if len(blocks) > 0 {
				appendBlocks(false, blocks...)
			}
		case llmgate.RoleTool:
			if m.ToolCallID == "" {
				return nil, nil, &llmgate.LLMError{Class: llmgate.ErrClassBadRequest, Provider: llmgate.ProviderAnthropic,
					Message: fmt.Sprintf("anthropic: message %d: a tool result needs ToolCallID", i)}
			}
			appendBlocks(true, sdk.NewToolResultBlock(m.ToolCallID, m.Content, false))
		default:
			return nil, nil, &llmgate.LLMError{Class: llmgate.ErrClassBadRequest, Provider: llmgate.ProviderAnthropic,
				Message: fmt.Sprintf("anthropic: message %d: unknown role %q", i, m.Role)}
		}
	}
	if len(msgs) == 0 {
		return nil, nil, &llmgate.LLMError{Class: llmgate.ErrClassBadRequest, Provider: llmgate.ProviderAnthropic,
			Message: "anthropic: request has no user or assistant messages"}
	}
	return system, msgs, nil
}

func buildTools(defs []llmgate.ToolDef) ([]sdk.ToolUnionParam, error) {
	out := make([]sdk.ToolUnionParam, 0, len(defs))
	for _, d := range defs {
		schema := sdk.ToolInputSchemaParam{}
		if len(d.InputSchema) > 0 {
			var raw map[string]any
			if err := json.Unmarshal(d.InputSchema, &raw); err != nil {
				return nil, &llmgate.LLMError{Class: llmgate.ErrClassBadRequest, Provider: llmgate.ProviderAnthropic,
					Message: fmt.Sprintf("anthropic: tool %q schema is not a JSON object: %v", d.Name, err), Cause: err}
			}
			schema.Properties = raw["properties"]
			if req, ok := raw["required"].([]any); ok {
				for _, r := range req {
					if s, ok := r.(string); ok {
						schema.Required = append(schema.Required, s)
					}
				}
			}
			extra := map[string]any{}
			for k, v := range raw {
				switch k {
				case "type", "properties", "required":
				default:
					extra[k] = v
				}
			}
			if len(extra) > 0 {
				schema.ExtraFields = extra
			}
		}
		t := sdk.ToolParam{Name: d.Name, InputSchema: schema}
		if d.Description != "" {
			t.Description = sdk.String(d.Description)
		}
		out = append(out, sdk.ToolUnionParam{OfTool: &t})
	}
	return out, nil
}

// toolChoice maps llmgate's ToolChoice. "required"/"any" and a tool name
// force a call; Claude Opus 5.5, Sonnet 5.5 and the Fable 5.1+ models refuse
// a forced choice with a 400, so callers targeting them should leave it "".
func toolChoice(choice string) sdk.ToolChoiceUnionParam {
	switch choice {
	case "", "auto":
		return sdk.ToolChoiceUnionParam{OfAuto: &sdk.ToolChoiceAutoParam{}}
	case "none":
		return sdk.ToolChoiceUnionParam{OfNone: &sdk.ToolChoiceNoneParam{}}
	case "required", "any":
		return sdk.ToolChoiceUnionParam{OfAny: &sdk.ToolChoiceAnyParam{}}
	default:
		return sdk.ToolChoiceUnionParam{OfTool: &sdk.ToolChoiceToolParam{Name: choice}}
	}
}

func toResponse(requestedModel string, msg *sdk.Message) (*llmgate.Response, error) {
	out := &llmgate.Response{Model: string(msg.Model), FinishReason: string(msg.StopReason)}
	if out.Model == "" {
		out.Model = requestedModel
	}
	var text, thoughts strings.Builder
	for _, block := range msg.Content {
		switch b := block.AsAny().(type) {
		case sdk.TextBlock:
			text.WriteString(b.Text)
		case sdk.ThinkingBlock:
			thoughts.WriteString(b.Thinking)
		case sdk.ToolUseBlock:
			input := []byte(b.JSON.Input.Raw())
			if len(input) == 0 {
				input = []byte("{}")
			}
			out.ToolCalls = append(out.ToolCalls, llmgate.ToolCall{ID: b.ID, Name: b.Name, Input: input})
		}
	}
	out.Content = text.String()
	out.ReasoningContent = thoughts.String()
	out.Usage = usageFor(out.Model, requestedModel, msg.Usage)
	out.InputTokens = out.Usage.InputTokens
	out.OutputTokens = out.Usage.OutputTokens

	if msg.StopReason == sdk.StopReasonRefusal && out.Content == "" && len(out.ToolCalls) == 0 {
		reason := "anthropic: the model declined the request"
		if cat := string(msg.StopDetails.Category); cat != "" {
			reason += " (" + cat + ")"
		}
		return out, &llmgate.LLMError{Class: llmgate.ErrClassContent, Provider: llmgate.ProviderAnthropic, Message: reason}
	}
	return out, nil
}

// longPromptTier is the prompt size above which a model bills the whole
// call at a higher rate, and the multiplier it applies. Only Claude Haiku
// 5.5 has one today: over 100,000 prompt tokens, input, output and cache
// rates are all five times the base (docs, read 2026-12-20).
var longPromptTier = map[string]struct {
	threshold int
	factor    float64
}{
	"claude-haiku-5-5": {threshold: 100_000, factor: 5},
}

func usageFor(servedModel, requestedModel string, u sdk.Usage) llmgate.Usage {
	out := llmgate.Usage{
		InputTokens:      int(u.InputTokens),
		OutputTokens:     int(u.OutputTokens),
		CacheWriteTokens: int(u.CacheCreationInputTokens),
		CacheReadTokens:  int(u.CacheReadInputTokens),
		ReasoningTokens:  int(u.OutputTokensDetails.ThinkingTokens),
		TokensReported:   true,
	}
	prompt := out.InputTokens + out.CacheWriteTokens + out.CacheReadTokens
	out.TotalTokens = prompt + out.OutputTokens

	priceAs := requestedModel
	if _, ok := pricing.Lookup(servedModel); ok {
		priceAs = servedModel
	}
	tk := pricing.Tokens{Input: out.InputTokens, Output: out.OutputTokens,
		CacheWrite: out.CacheWriteTokens, CacheRead: out.CacheReadTokens, Reasoning: out.ReasoningTokens}
	if cost, ok := pricing.ComputeTokens(priceAs, tk); ok {
		if tier, ok := longPromptTier[pricing.Canonical(priceAs)]; ok && prompt > tier.threshold {
			cost *= tier.factor
		}
		out.CostUSD, out.Priced = cost, true
	}
	return out
}

// classify turns an SDK error into an *llmgate.LLMError so callers' retry
// and fallback logic (which switch on Class) work unchanged.
func classify(ctx context.Context, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		class := llmgate.ErrClassCanceled
		if errors.Is(ctxErr, context.DeadlineExceeded) {
			class = llmgate.ErrClassTimeout
		}
		return &llmgate.LLMError{Class: class, Provider: llmgate.ProviderAnthropic, Message: "anthropic: " + ctxErr.Error(), Cause: err}
	}
	var apiErr *sdk.Error
	if !errors.As(err, &apiErr) {
		return &llmgate.LLMError{Class: llmgate.ErrClassTransient, Provider: llmgate.ProviderAnthropic,
			Message: "anthropic: " + err.Error(), Cause: err}
	}
	e := llmgate.NewLLMError(llmgate.ProviderAnthropic, apiErr.StatusCode, apiErr.Message, err)
	switch apiErr.StatusCode {
	case 529:
		e.Class = llmgate.ErrClassRateLimited // overloaded: back off and retry
	case 413:
		e.Class = llmgate.ErrClassContextLength
	case 400:
		if strings.Contains(strings.ToLower(apiErr.Message), "prompt is too long") {
			e.Class = llmgate.ErrClassContextLength
		}
	}
	if apiErr.Response != nil {
		if s := apiErr.Response.Header.Get("retry-after"); s != "" {
			if secs, perr := strconv.ParseFloat(s, 64); perr == nil && secs > 0 {
				e.RetryAfterDur = time.Duration(secs * float64(time.Second))
			}
		}
	}
	if e.Message == "" {
		e.Message = err.Error()
	}
	return e
}
