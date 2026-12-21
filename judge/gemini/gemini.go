// Package gemini implements llmgate.Judge on Google's Decisions API, whose
// model is Gemini Decision 2 (gemini-decision-2).
//
// It is the second System One implementation after judge/typesafe, and it
// lives beside it under judge/ for the same reason: nothing here is a chat
// model, and nothing implements llmgate.Client.
//
// # What changes from Jev
//
// The two APIs ask the same three kinds of question (noul, choice, score)
// against one shared input and answer them in one prefill pass, so the
// llmgate.Judge contract carries over unchanged. The wire differs in ways a
// caller never sees and this package absorbs:
//
//   - the shared content is `input`, a string, not `state`, any JSON value.
//     A structured State is serialised to JSON text, which is what Google's
//     docs prescribe for structured input;
//   - a noul's criteria are `true_description` / `false_description`;
//   - question keys must match ^[A-Za-z0-9_-]{1,64}$. llmgate lets callers
//     choose any ID, so an ID that does not fit is sent under a generated
//     key and mapped back;
//   - instructions are text only, so a structured instruction is sent as
//     its JSON;
//   - one request carries at most 1,000 questions, so a larger batch is
//     split into several requests over the same input, sent concurrently;
//   - auth is a Google OAuth token (Application Default Credentials), not
//     an API key;
//   - a request whose input a safety filter blocks comes back as a 200 with
//     no answers and a prompt_feedback block reason. That is reported as an
//     ErrClassContent error, never as an empty judgment.
//
// # Endpoints
//
// The Decisions API is served on three multi-region endpoints: global, us
// and eu. Single-region locations are not served in Preview. The default
// here is "us": on 2026-12-20 the global endpoint answered every call from
// project vectorless-prod with 429 while us and eu answered normally.
package gemini

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptrace"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"

	"github.com/hallelx2/llmgate"
	"github.com/hallelx2/llmgate/pricing"
)

const (
	// DefaultModel is the Decisions API's only model in Preview.
	DefaultModel = "gemini-decision-2"

	// DefaultLocation is the multi-region endpoint used when none is
	// configured. See the package comment for why it is not "global".
	DefaultLocation = "us"

	// MaxQuestionsPerRequest is the Decisions API's per-request cap.
	MaxQuestionsPerRequest = 1000

	// MaxInputTokens is the documented context limit for the input plus
	// every question in one request.
	MaxInputTokens = 262_144

	// MaxChoiceOptions and MaxScoreLevels bound a choice's options and a
	// score's levels, which the API caps at 255.
	MaxChoiceOptions = 255
	MaxScoreLevels   = 255

	// MaxOptionNameLen is the longest option ID the API accepts.
	MaxOptionNameLen = 128

	// EnvProject and EnvLocation are read when Config leaves them empty.
	// They are the variables Google's own SDKs read.
	EnvProject  = "GOOGLE_CLOUD_PROJECT"
	EnvLocation = "GOOGLE_CLOUD_LOCATION"

	// EnvAccessToken, when set, is used as a static bearer token instead of
	// Application Default Credentials. It is what Terraform's Google
	// provider and llmgate's vertex provider accept:
	// `export GOOGLE_OAUTH_ACCESS_TOKEN=$(gcloud auth print-access-token)`.
	// Tokens last about an hour; long runs should use ADC.
	EnvAccessToken = "GOOGLE_OAUTH_ACCESS_TOKEN"

	// EnvQuotaProject is read when Config.QuotaProject is empty; it is the
	// variable Google's client libraries read for the same purpose.
	EnvQuotaProject = "GOOGLE_CLOUD_QUOTA_PROJECT"

	// apiVersion is the path version. v1 and v1beta1 are both served in
	// Preview; v1beta1 is the one Google's samples use.
	apiVersion = "v1beta1"

	cloudPlatformScope = "https://www.googleapis.com/auth/cloud-platform"

	// priorityHeader routes a request on Priority PayGo instead of the
	// shared Standard PayGo capacity.
	priorityHeader = "X-Vertex-AI-LLM-Shared-Request-Type"

	// maxResponseBytes bounds how much of a response is read. A decision
	// response is a few hundred bytes per answer; 1,000 answers fit in a
	// small fraction of this.
	maxResponseBytes = 8 << 20
)

// ProviderGoogle identifies the Decisions API in errors and logs.
const ProviderGoogle llmgate.Provider = "google-decisions"

var (
	// keyRE is the Decisions API's question-key rule.
	keyRE = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)
	// locationRE limits Location to the three served multi-regions. The
	// location is interpolated into the host the access token is sent to,
	// so it is checked against a closed set rather than a pattern.
	locations = map[string]string{
		"global": "https://aiplatform.googleapis.com",
		"us":     "https://aiplatform.us.rep.googleapis.com",
		"eu":     "https://aiplatform.eu.rep.googleapis.com",
	}
	// projectRE matches Google Cloud project IDs, including the
	// domain-scoped "example.com:my-project" form.
	projectRE = regexp.MustCompile(`^([a-z0-9.-]+:)?[a-z][a-z0-9-]{4,61}[a-z0-9]$`)
)

// Config configures a Judge.
type Config struct {
	// Project is the Google Cloud project billed for the calls. Empty reads
	// GOOGLE_CLOUD_PROJECT, then the project the credentials name.
	Project string

	// Location is the multi-region endpoint: "us" (default), "eu" or
	// "global". Empty reads GOOGLE_CLOUD_LOCATION.
	Location string

	// Model is the default model for requests that do not name one. Empty
	// uses DefaultModel.
	Model string

	// Priority routes every request on Priority PayGo, which is billed at a
	// higher rate and is less likely to be refused with 429 when shared
	// capacity is short.
	Priority bool

	// QuotaProject, when set, is sent as X-Goog-User-Project. User
	// credentials (a gcloud login) need it, or the API answers 403
	// USER_PROJECT_MISSING; a service account does not. Empty reads
	// GOOGLE_CLOUD_QUOTA_PROJECT, then the quota project the ADC file
	// carries, if any.
	QuotaProject string

	// TokenSource supplies OAuth2 access tokens. Nil uses
	// GOOGLE_OAUTH_ACCESS_TOKEN when set, else Application Default
	// Credentials with the cloud-platform scope.
	TokenSource oauth2.TokenSource

	// HTTPClient sends the requests. Nil uses a client with a 60s timeout.
	HTTPClient *http.Client

	// BaseURL overrides the endpoint root, for tests. Empty derives it from
	// Location. Only https, or http on loopback, is accepted, because every
	// request carries a bearer token.
	BaseURL string

	// OnRequest, when set, is called once per HTTP request, success or
	// failure, with where its time went. A batch larger than
	// MaxQuestionsPerRequest makes several requests and so several calls.
	// It runs on the goroutine that made the request and must not block.
	OnRequest func(RequestTrace)
}

// RequestTrace is where one Decisions API request's time went. The fields
// mirror typesafe.RequestTrace so the same logger can serve both.
type RequestTrace struct {
	Model      string
	Questions  int
	StateBytes int // the input text
	BodyBytes  int // the whole request body

	// Prepare covers validation and marshalling.
	Prepare time.Duration

	// Connect is DNS + TCP + TLS for a new connection; zero when an idle
	// connection was reused.
	Connect    time.Duration
	ConnReused bool
	// FirstByte runs from the request going out to the first response
	// byte.
	FirstByte time.Duration
	// Total is the whole request, Prepare included.
	Total time.Duration

	StatusCode  int
	InputTokens int
	Err         error
}

// Judge is a Decisions API client implementing llmgate.Judge.
type Judge struct {
	project      string
	location     string
	model        string
	priority     bool
	quotaProject string
	ts           oauth2.TokenSource
	httpClient   *http.Client
	baseURL      string
	onRequest    func(RequestTrace)
}

var _ llmgate.Judge = (*Judge)(nil)

// New builds a Judge. It resolves credentials and the project up front, so
// a machine with no Google credentials fails here rather than on the first
// judgment.
func New(ctx context.Context, cfg Config) (*Judge, error) {
	location := firstNonEmpty(cfg.Location, os.Getenv(EnvLocation), DefaultLocation)
	root, ok := locations[location]
	if !ok {
		return nil, fmt.Errorf("llmgate/judge/gemini: location %q is not served by the Decisions API; use us, eu or global", location)
	}
	project := firstNonEmpty(cfg.Project, os.Getenv(EnvProject))
	quota := firstNonEmpty(cfg.QuotaProject, os.Getenv(EnvQuotaProject))

	ts := cfg.TokenSource
	if ts == nil {
		if tok := os.Getenv(EnvAccessToken); tok != "" {
			ts = oauth2.StaticTokenSource(&oauth2.Token{AccessToken: tok})
		}
	}
	if ts == nil {
		creds, err := findCredentials(ctx)
		if err != nil {
			return nil, fmt.Errorf("llmgate/judge/gemini: no Application Default Credentials (run `gcloud auth application-default login`, or attach a service account): %w", err)
		}
		ts = creds.TokenSource
		if project == "" {
			project = creds.ProjectID
		}
		if quota == "" {
			quota = quotaProjectOf(creds)
		}
	}
	if project == "" {
		return nil, fmt.Errorf("llmgate/judge/gemini: no project: set Config.Project or %s", EnvProject)
	}
	if !projectRE.MatchString(project) {
		return nil, fmt.Errorf("llmgate/judge/gemini: project %q is not a Google Cloud project ID", project)
	}
	if quota != "" && !projectRE.MatchString(quota) {
		return nil, fmt.Errorf("llmgate/judge/gemini: quota project %q is not a Google Cloud project ID", quota)
	}

	base := strings.TrimRight(cfg.BaseURL, "/")
	if base == "" {
		base = root
	} else if err := checkBaseURL(base); err != nil {
		return nil, err
	}

	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 60 * time.Second}
	}

	return &Judge{
		project:      project,
		location:     location,
		model:        firstNonEmpty(cfg.Model, DefaultModel),
		priority:     cfg.Priority,
		quotaProject: quota,
		ts:           oauth2.ReuseTokenSource(nil, ts),
		httpClient:   httpClient,
		baseURL:      base,
		onRequest:    cfg.OnRequest,
	}, nil
}

// Project reports the billed project.
func (j *Judge) Project() string { return j.project }

// Location reports the endpoint's multi-region.
func (j *Judge) Location() string { return j.location }

// Model reports the default model.
func (j *Judge) Model() string { return j.model }

func (j *Judge) url() string {
	return fmt.Sprintf("%s/%s/projects/%s/locations/%s/decisions", j.baseURL, apiVersion, j.project, j.location)
}

// Judge answers every question in req against req.State.
//
// Up to MaxQuestionsPerRequest questions go in one request. A larger batch
// is split into requests of at most that many, sent concurrently over the
// same input; the input is billed once per request, so callers that can
// keep a batch under the cap should.
func (j *Judge) Judge(ctx context.Context, req llmgate.JudgeRequest) (*llmgate.Judgment, error) {
	if err := req.Validate(); err != nil {
		return nil, err
	}
	if err := checkLimits(req.Questions); err != nil {
		return nil, err
	}
	model := firstNonEmpty(req.Model, j.model)

	input, err := inputText(req.State)
	if err != nil {
		return nil, err
	}

	ids := sortedKeys(req.Questions)
	wireKeys := assignKeys(ids)

	var batches [][]string
	for start := 0; start < len(ids); start += MaxQuestionsPerRequest {
		end := min(start+MaxQuestionsPerRequest, len(ids))
		batches = append(batches, ids[start:end])
	}

	results := make([]*llmgate.Judgment, len(batches))
	errs := make([]error, len(batches))
	if len(batches) == 1 {
		results[0], errs[0] = j.send(ctx, model, input, req.Questions, batches[0], wireKeys)
	} else {
		// One failed batch fails the judgment, so the rest are cancelled
		// rather than billed for answers nobody will read.
		bctx, cancel := context.WithCancel(ctx)
		defer cancel()
		var wg sync.WaitGroup
		for i, batch := range batches {
			wg.Add(1)
			go func() {
				defer wg.Done()
				results[i], errs[i] = j.send(bctx, model, input, req.Questions, batch, wireKeys)
				if errs[i] != nil {
					cancel()
				}
			}()
		}
		wg.Wait()
	}
	if err := firstRealError(errs); err != nil {
		return nil, err
	}

	out := &llmgate.Judgment{
		Model:   model,
		Answers: make(map[string]llmgate.Answer, len(ids)),
	}
	usages := make([]llmgate.Usage, 0, len(results))
	for _, r := range results {
		for id, a := range r.Answers {
			out.Answers[id] = a
		}
		usages = append(usages, r.Usage)
	}
	out.Usage = sumUsage(usages)
	return out, nil
}

// firstRealError returns the first error that is not a cancellation caused
// by another batch failing, so the caller sees the cause, not the echo.
func firstRealError(errs []error) error {
	var cancelled error
	for _, err := range errs {
		if err == nil {
			continue
		}
		if errors.Is(err, context.Canceled) {
			if cancelled == nil {
				cancelled = err
			}
			continue
		}
		return err
	}
	return cancelled
}

// wireRequest is the JSON body of a decisions call.
type wireRequest struct {
	Model     string                  `json:"model"`
	Input     string                  `json:"input"`
	Questions map[string]wireQuestion `json:"questions"`
}

// wireQuestion is one question as the Decisions API spells it.
type wireQuestion struct {
	Type         llmgate.QuestionKind `json:"type"`
	Instructions string               `json:"instructions"`
	Criteria     any                  `json:"criteria,omitempty"`
}

type wireNoulCriteria struct {
	True  string `json:"true_description,omitempty"`
	False string `json:"false_description,omitempty"`
}

// wireResponse is the JSON body of a decisions response. Answers stay raw
// until their type is known.
type wireResponse struct {
	Answers map[string]json.RawMessage `json:"answers"`
	Usage   *struct {
		TotalInputTokens  *int `json:"total_input_tokens"`
		TotalOutputTokens *int `json:"total_output_tokens"`
	} `json:"usage"`
	PromptFeedback *struct {
		BlockReason        string `json:"block_reason"`
		BlockReasonMessage string `json:"block_reason_message"`
	} `json:"prompt_feedback"`
}

// send makes one request for the questions named in ids.
func (j *Judge) send(ctx context.Context, model, input string, all map[string]llmgate.Question, ids []string, wireKeys map[string]string) (res *llmgate.Judgment, err error) {
	start := time.Now()
	tr := RequestTrace{Model: model, Questions: len(ids), StateBytes: len(input)}
	if j.onRequest != nil {
		defer func() {
			tr.Total = time.Since(start)
			tr.Err = err
			if res != nil {
				tr.InputTokens = res.Usage.InputTokens
			}
			j.onRequest(tr)
		}()
	}

	qs := make(map[string]wireQuestion, len(ids))
	back := make(map[string]string, len(ids))
	for _, id := range ids {
		wq, err := toWire(all[id])
		if err != nil {
			return nil, fmt.Errorf("question %q: %w", id, err)
		}
		k := wireKeys[id]
		qs[k] = wq
		back[k] = id
	}
	body, err := json.Marshal(wireRequest{Model: model, Input: input, Questions: qs})
	if err != nil {
		return nil, fmt.Errorf("llmgate/judge/gemini: marshal request: %w", err)
	}
	tr.BodyBytes = len(body)
	tr.Prepare = time.Since(start)

	tok, err := j.ts.Token()
	if err != nil {
		return nil, &llmgate.LLMError{
			Class:    llmgate.ErrClassAuth,
			Provider: ProviderGoogle,
			Message:  "could not get a Google access token",
			Cause:    err,
		}
	}

	var (
		wireMu    sync.Mutex
		connStart time.Time
		sent      time.Time
		connect   time.Duration
		reused    bool
		firstByte time.Duration
	)
	if j.onRequest != nil {
		defer func() {
			wireMu.Lock()
			tr.Connect, tr.ConnReused, tr.FirstByte = connect, reused, firstByte
			wireMu.Unlock()
		}()
	}
	trace := &httptrace.ClientTrace{
		GetConn: func(string) {
			wireMu.Lock()
			connStart = time.Now()
			wireMu.Unlock()
		},
		GotConn: func(info httptrace.GotConnInfo) {
			wireMu.Lock()
			reused = info.Reused
			if !info.Reused && !connStart.IsZero() {
				connect = time.Since(connStart)
			}
			wireMu.Unlock()
		},
		WroteRequest: func(httptrace.WroteRequestInfo) {
			wireMu.Lock()
			sent = time.Now()
			wireMu.Unlock()
		},
		GotFirstResponseByte: func() {
			wireMu.Lock()
			if !sent.IsZero() {
				firstByte = time.Since(sent)
			}
			wireMu.Unlock()
		},
	}

	httpReq, err := http.NewRequestWithContext(httptrace.WithClientTrace(ctx, trace), http.MethodPost, j.url(), bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("llmgate/judge/gemini: build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	tok.SetAuthHeader(httpReq)
	if j.quotaProject != "" {
		httpReq.Header.Set("X-Goog-User-Project", j.quotaProject)
	}
	if j.priority {
		httpReq.Header.Set(priorityHeader, "priority")
	}

	resp, err := j.httpClient.Do(httpReq)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, &llmgate.LLMError{
			Class:    llmgate.ErrClassTransient,
			Provider: ProviderGoogle,
			Message:  "request failed",
			Cause:    err,
		}
	}
	defer func() { _ = resp.Body.Close() }()
	tr.StatusCode = resp.StatusCode

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes+1))
	if err != nil {
		return nil, &llmgate.LLMError{
			Class:      llmgate.ErrClassTransient,
			StatusCode: resp.StatusCode,
			Provider:   ProviderGoogle,
			Message:    "read response body",
			Cause:      err,
		}
	}
	if len(raw) > maxResponseBytes {
		return nil, &llmgate.LLMError{
			Class:      llmgate.ErrClassGateway,
			StatusCode: resp.StatusCode,
			Provider:   ProviderGoogle,
			Message:    fmt.Sprintf("response body exceeds %d bytes; a decisions response is never this large", maxResponseBytes),
		}
	}
	if resp.StatusCode != http.StatusOK {
		return nil, httpError(resp, raw)
	}

	var wire wireResponse
	if err := json.Unmarshal(raw, &wire); err != nil {
		return nil, &llmgate.LLMError{
			Class:      llmgate.ErrClassGateway,
			StatusCode: resp.StatusCode,
			Provider:   ProviderGoogle,
			Message:    "response was not valid JSON; a gateway or proxy likely answered instead of the API",
			Cause:      err,
		}
	}

	// A blocked input is a 200 with no answers. Reported as a content
	// refusal: an empty judgment would read as "every answer missing",
	// and a caller thresholding on it would be misled about why.
	if pf := wire.PromptFeedback; pf != nil && pf.BlockReason != "" {
		msg := "input blocked by the Decisions API safety filter: " + pf.BlockReason
		if pf.BlockReasonMessage != "" {
			msg += ": " + pf.BlockReasonMessage
		}
		return nil, &llmgate.LLMError{
			Class:      llmgate.ErrClassContent,
			StatusCode: resp.StatusCode,
			Provider:   ProviderGoogle,
			Message:    msg,
		}
	}

	answers := make(map[string]llmgate.Answer, len(wire.Answers))
	var unknown []string
	for _, k := range sortedKeys(wire.Answers) {
		id, ok := back[k]
		if !ok {
			unknown = append(unknown, k)
			continue
		}
		a, err := decodeAnswer(wire.Answers[k], all[id])
		if err != nil {
			return nil, &llmgate.LLMError{
				Class:      llmgate.ErrClassGateway,
				StatusCode: resp.StatusCode,
				Provider:   ProviderGoogle,
				Message:    fmt.Sprintf("answer %q: %v", id, err),
			}
		}
		answers[id] = a
	}
	if err := checkComplete(all, ids, answers, unknown); err != nil {
		return nil, err
	}

	return &llmgate.Judgment{
		Model:   model,
		Answers: answers,
		Usage:   usageFor(model, wire, j.priceFactor()),
	}, nil
}

// toWire renders one llmgate question in the Decisions API's spelling.
func toWire(q llmgate.Question) (wireQuestion, error) {
	switch v := q.(type) {
	case llmgate.Noul:
		return noulWire(v)
	case *llmgate.Noul:
		return noulWire(*v)
	case llmgate.Choice:
		return choiceWire(v)
	case *llmgate.Choice:
		return choiceWire(*v)
	case llmgate.Score:
		return scoreWire(v)
	case *llmgate.Score:
		return scoreWire(*v)
	default:
		return wireQuestion{}, fmt.Errorf("%w: unsupported question type %T", llmgate.ErrQuestionInvalid, q)
	}
}

func noulWire(n llmgate.Noul) (wireQuestion, error) {
	ins, err := instructionText(n.Instructions)
	if err != nil {
		return wireQuestion{}, err
	}
	w := wireQuestion{Type: llmgate.KindNoul, Instructions: ins}
	if n.Criteria != nil && (n.Criteria.True != "" || n.Criteria.False != "") {
		w.Criteria = wireNoulCriteria{True: n.Criteria.True, False: n.Criteria.False}
	}
	return w, nil
}

func choiceWire(c llmgate.Choice) (wireQuestion, error) {
	ins, err := instructionText(c.Instructions)
	if err != nil {
		return wireQuestion{}, err
	}
	opts := make(map[string]string, len(c.Options))
	for _, o := range c.Options {
		desc := o.Description
		if desc == "" {
			// The API wants a description string for every option; llmgate
			// lets one be empty when the name says it all. The name is the
			// closest honest stand-in.
			desc = o.Name
		}
		opts[o.Name] = desc
	}
	return wireQuestion{Type: llmgate.KindChoice, Instructions: ins, Criteria: opts}, nil
}

func scoreWire(s llmgate.Score) (wireQuestion, error) {
	ins, err := instructionText(s.Instructions)
	if err != nil {
		return wireQuestion{}, err
	}
	return wireQuestion{Type: llmgate.KindScore, Instructions: ins, Criteria: s.Levels}, nil
}

// instructionText returns an instruction as text. The Decisions API takes
// text only; llmgate allows an object or array for instructions that need
// definitions or examples, and those are sent as their JSON, which the
// model reads as structured text.
func instructionText(ins any) (string, error) {
	if s, ok := ins.(string); ok {
		return s, nil
	}
	b, err := json.Marshal(ins)
	if err != nil {
		return "", fmt.Errorf("%w: instructions do not marshal: %v", llmgate.ErrQuestionInvalid, err)
	}
	return string(b), nil
}

// inputText returns the shared input as text. A string goes as is; any
// other value is serialised to JSON, the form Google's docs prescribe for
// structured input.
func inputText(state any) (string, error) {
	switch v := state.(type) {
	case string:
		return v, nil
	case nil:
		return "", nil
	case json.RawMessage:
		return string(v), nil
	case []byte:
		return string(v), nil
	}
	b, err := json.Marshal(state)
	if err != nil {
		return "", fmt.Errorf("llmgate/judge/gemini: marshal state: %w", err)
	}
	return string(b), nil
}

// checkLimits rejects what the API would refuse with a 400, before a
// round trip: more options or levels than it serves, and over-long option
// names. The 1,000-question cap is not checked here; Judge splits larger
// batches instead.
func checkLimits(qs map[string]llmgate.Question) error {
	for _, id := range sortedKeys(qs) {
		switch v := qs[id].(type) {
		case llmgate.Choice:
			if err := choiceLimits(v); err != nil {
				return fmt.Errorf("question %q: %w", id, err)
			}
		case *llmgate.Choice:
			if err := choiceLimits(*v); err != nil {
				return fmt.Errorf("question %q: %w", id, err)
			}
		case llmgate.Score:
			if len(v.Levels) > MaxScoreLevels {
				return fmt.Errorf("question %q: %w: score has %d levels, the Decisions API serves at most %d", id, llmgate.ErrQuestionInvalid, len(v.Levels), MaxScoreLevels)
			}
		case *llmgate.Score:
			if len(v.Levels) > MaxScoreLevels {
				return fmt.Errorf("question %q: %w: score has %d levels, the Decisions API serves at most %d", id, llmgate.ErrQuestionInvalid, len(v.Levels), MaxScoreLevels)
			}
		}
	}
	return nil
}

func choiceLimits(c llmgate.Choice) error {
	if len(c.Options) > MaxChoiceOptions {
		return fmt.Errorf("%w: choice has %d options, the Decisions API serves at most %d", llmgate.ErrQuestionInvalid, len(c.Options), MaxChoiceOptions)
	}
	for _, o := range c.Options {
		if len(o.Name) > MaxOptionNameLen {
			return fmt.Errorf("%w: choice option %q is %d bytes, the Decisions API accepts at most %d", llmgate.ErrQuestionInvalid, truncate(o.Name, 32), len(o.Name), MaxOptionNameLen)
		}
	}
	return nil
}

// assignKeys maps each caller ID to the key it is sent under. An ID that
// already fits the API's key rule is sent as itself, which keeps requests
// readable in logs; any other is sent as q<n>, with n chosen so it cannot
// collide with a caller ID that is sent as itself.
func assignKeys(ids []string) map[string]string {
	out := make(map[string]string, len(ids))
	taken := make(map[string]bool, len(ids))
	for _, id := range ids {
		if keyRE.MatchString(id) {
			out[id] = id
			taken[id] = true
		}
	}
	n := 0
	for _, id := range ids {
		if _, ok := out[id]; ok {
			continue
		}
		for {
			k := "q" + strconv.Itoa(n)
			n++
			if !taken[k] {
				out[id] = k
				taken[k] = true
				break
			}
		}
	}
	return out
}

// decodeAnswer turns one raw answer into a typed answer, checking it is the
// primitive that was asked.
//
// Required numeric fields decode through pointers, so a missing field is an
// error rather than a zero: a noul that silently became 0.0 would read
// downstream as a confident "no".
func decodeAnswer(raw json.RawMessage, asked llmgate.Question) (llmgate.Answer, error) {
	var probe struct {
		Type llmgate.QuestionKind `json:"type"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return nil, fmt.Errorf("read answer type: %w", err)
	}
	if probe.Type == "" {
		return nil, errors.New("answer has no type field")
	}
	if asked != nil && probe.Type != asked.Kind() {
		return nil, fmt.Errorf("asked as %s but answered as %s", asked.Kind(), probe.Type)
	}

	switch probe.Type {
	case llmgate.KindNoul:
		var a struct {
			Noul *float64 `json:"noul"`
		}
		if err := json.Unmarshal(raw, &a); err != nil {
			return nil, fmt.Errorf("decode noul: %w", err)
		}
		if a.Noul == nil {
			return nil, errors.New(`noul answer has no "noul" field`)
		}
		if err := inUnitRange("noul", *a.Noul); err != nil {
			return nil, err
		}
		return llmgate.NoulAnswer{Noul: *a.Noul}, nil

	case llmgate.KindChoice:
		var a struct {
			Choice        *string            `json:"choice"`
			Probabilities map[string]float64 `json:"probabilities"`
			Confidence    *float64           `json:"confidence"`
		}
		if err := json.Unmarshal(raw, &a); err != nil {
			return nil, fmt.Errorf("decode choice: %w", err)
		}
		if a.Choice == nil || *a.Choice == "" {
			return nil, errors.New("choice answer has no selected option")
		}
		if len(a.Probabilities) == 0 {
			return nil, errors.New("choice answer has no probability distribution")
		}
		if a.Confidence == nil {
			return nil, errors.New("choice answer has no confidence")
		}
		if err := inUnitRange("confidence", *a.Confidence); err != nil {
			return nil, err
		}
		if c, ok := asChoice(asked); ok {
			declared := make(map[string]bool, len(c.Options))
			for _, o := range c.Options {
				declared[o.Name] = true
			}
			if !declared[*a.Choice] {
				return nil, fmt.Errorf("choice %q was not one of the declared options", *a.Choice)
			}
		}
		return llmgate.ChoiceAnswer{
			Choice:        *a.Choice,
			Probabilities: a.Probabilities,
			Confidence:    *a.Confidence,
		}, nil

	case llmgate.KindScore:
		var a struct {
			Score         *float64           `json:"score"`
			Legend        map[string]string  `json:"legend"`
			Probabilities map[string]float64 `json:"probabilities"`
			Confidence    *float64           `json:"confidence"`
		}
		if err := json.Unmarshal(raw, &a); err != nil {
			return nil, fmt.Errorf("decode score: %w", err)
		}
		if a.Score == nil {
			return nil, errors.New(`score answer has no "score" field`)
		}
		if len(a.Probabilities) == 0 {
			return nil, errors.New("score answer has no probability distribution")
		}
		if a.Confidence == nil {
			return nil, errors.New("score answer has no confidence")
		}
		if err := inUnitRange("confidence", *a.Confidence); err != nil {
			return nil, err
		}
		legend, err := intKeyed(a.Legend)
		if err != nil {
			return nil, fmt.Errorf("decode score legend: %w", err)
		}
		probs, err := intKeyed(a.Probabilities)
		if err != nil {
			return nil, fmt.Errorf("decode score probabilities: %w", err)
		}
		return llmgate.ScoreAnswer{
			Score:         *a.Score,
			Legend:        legend,
			Probabilities: probs,
			Confidence:    *a.Confidence,
		}, nil

	default:
		return nil, fmt.Errorf("unknown answer type %q", probe.Type)
	}
}

func asChoice(q llmgate.Question) (llmgate.Choice, bool) {
	switch v := q.(type) {
	case llmgate.Choice:
		return v, true
	case *llmgate.Choice:
		if v != nil {
			return *v, true
		}
	}
	return llmgate.Choice{}, false
}

// checkComplete verifies the response answered exactly the questions sent.
// A partial 200 would otherwise surface much later as ErrAnswerMissing,
// far from the response that caused it.
func checkComplete(all map[string]llmgate.Question, sent []string, got map[string]llmgate.Answer, unknown []string) error {
	var problems []string
	for _, id := range sent {
		if _, ok := got[id]; !ok {
			problems = append(problems, fmt.Sprintf("%q unanswered", id))
		}
	}
	for _, k := range unknown {
		problems = append(problems, fmt.Sprintf("key %q was not asked", k))
	}
	if len(problems) == 0 {
		return nil
	}
	sort.Strings(problems)
	return &llmgate.LLMError{
		Class:    llmgate.ErrClassGateway,
		Provider: ProviderGoogle,
		Message: fmt.Sprintf("response does not match the request (%d questions asked): %s",
			len(sent), strings.Join(problems, "; ")),
	}
}

// usageFor normalises the reported counts and prices the call.
//
// Output tokens are never billed by the Decisions API, so an output cost of
// zero is a real rate. A response with no usage block is the other zero:
// pricing that as $0 with Priced=true would claim the call was free, so
// Priced stays false whenever the counts were not reported.
func usageFor(model string, wire wireResponse, factor float64) llmgate.Usage {
	if wire.Usage == nil || (wire.Usage.TotalInputTokens == nil && wire.Usage.TotalOutputTokens == nil) {
		return llmgate.Usage{}
	}
	in := derefOr(wire.Usage.TotalInputTokens, 0)
	out := derefOr(wire.Usage.TotalOutputTokens, 0)
	u := llmgate.Usage{
		InputTokens:    in,
		OutputTokens:   out,
		TotalTokens:    in + out,
		TokensReported: true,
	}
	if cost, ok := pricing.ComputeTokens(model, pricing.Tokens{Input: in, Output: out}); ok {
		u.CostUSD = cost * factor
		u.Priced = true
	}
	return u
}

// priceFactor is the multiplier on the table's global Standard PayGo rate
// for this judge's endpoint and tier. Google lists the us and eu
// multi-region endpoints at 10% over global, and Priority PayGo at 1.8x
// Standard on every endpoint ($0.10 / $0.11 / $0.18 / $0.198 per million
// input tokens, read 2026-12-21).
func (j *Judge) priceFactor() float64 {
	f := 1.0
	if j.location != "global" {
		f *= 1.1
	}
	if j.priority {
		f *= 1.8
	}
	return f
}

// sumUsage adds the usage of several requests that made one judgment. The
// total is reported only when every part was, and priced only when every
// part was: a sum with a missing term is not the bill.
func sumUsage(parts []llmgate.Usage) llmgate.Usage {
	if len(parts) == 1 {
		return parts[0]
	}
	var u llmgate.Usage
	reported, priced := true, true
	for _, p := range parts {
		u.InputTokens += p.InputTokens
		u.OutputTokens += p.OutputTokens
		u.TotalTokens += p.TotalTokens
		u.CostUSD += p.CostUSD
		reported = reported && p.TokensReported
		priced = priced && p.Priced
	}
	u.TokensReported = reported
	u.Priced = priced
	if !priced {
		u.CostUSD = 0
	}
	return u
}

// httpError maps a non-200 response onto llmgate's error classes.
//
// Classes are set from the status explicitly. A 400 is deterministic and
// must not be retried, except that a request over the context limit is
// reported as ErrClassContextLength so callers can split it. 404 means a
// wrong location or path, which retrying will not fix.
func httpError(resp *http.Response, body []byte) error {
	status, msg := googleError(body)
	e := &llmgate.LLMError{
		StatusCode: resp.StatusCode,
		Provider:   ProviderGoogle,
		Message:    msg,
	}
	if status != "" {
		e.Message = status + ": " + msg
	}
	switch {
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		e.Class = llmgate.ErrClassAuth
	case resp.StatusCode == http.StatusTooManyRequests:
		e.Class = llmgate.ErrClassRateLimited
		e.RetryAfterDur = retryAfter(resp.Header)
	case resp.StatusCode == http.StatusBadRequest && isTooLong(msg):
		e.Class = llmgate.ErrClassContextLength
	case resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusNotFound ||
		resp.StatusCode == http.StatusUnprocessableEntity || resp.StatusCode == http.StatusNotImplemented:
		e.Class = llmgate.ErrClassBadRequest
	case resp.StatusCode == http.StatusRequestTimeout || resp.StatusCode == http.StatusGatewayTimeout:
		e.Class = llmgate.ErrClassTimeout
	case resp.StatusCode >= 500:
		e.Class = llmgate.ErrClassTransient
	default:
		e.Class = llmgate.ErrClassUnknown
	}
	return e
}

// isTooLong reports whether a 400 message says the input was over the
// model's token limit.
func isTooLong(msg string) bool {
	m := strings.ToLower(msg)
	return strings.Contains(m, "token") &&
		(strings.Contains(m, "exceed") || strings.Contains(m, "too long") || strings.Contains(m, "limit") || strings.Contains(m, "too many"))
}

// googleError reads Google's standard error envelope
// ({"error":{"code","message","status"}}), falling back to the raw text.
func googleError(body []byte) (status, msg string) {
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return "", "no error body"
	}
	var env struct {
		Error struct {
			Message string `json:"message"`
			Status  string `json:"status"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err == nil && env.Error.Message != "" {
		return env.Error.Status, env.Error.Message
	}
	return "", truncate(trimmed, 512)
}

// retryAfter reads a Retry-After header in seconds or as an HTTP date.
func retryAfter(h http.Header) time.Duration {
	v := strings.TrimSpace(h.Get("Retry-After"))
	if v == "" {
		return 0
	}
	if secs, err := strconv.Atoi(v); err == nil {
		if secs <= 0 {
			return 0
		}
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

// checkBaseURL refuses a base URL that would send the bearer token in
// cleartext. Loopback http is allowed for tests and local proxies.
func checkBaseURL(raw string) error {
	switch {
	case strings.HasPrefix(raw, "https://"):
		return nil
	case strings.HasPrefix(raw, "http://127.0.0.1"), strings.HasPrefix(raw, "http://localhost"), strings.HasPrefix(raw, "http://[::1]"):
		return nil
	}
	return fmt.Errorf("llmgate/judge/gemini: base URL %q must be https (http only on loopback): every request carries a Google access token", raw)
}

// findCredentials runs the ADC search under a background context, so the
// token source keeps refreshing after ctx ends, while still returning when
// ctx does.
func findCredentials(ctx context.Context) (*google.Credentials, error) {
	type result struct {
		creds *google.Credentials
		err   error
	}
	ch := make(chan result, 1)
	go func() {
		c, err := google.FindDefaultCredentials(context.Background(), cloudPlatformScope)
		ch <- result{c, err}
	}()
	select {
	case r := <-ch:
		return r.creds, r.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// quotaProjectOf reads the quota project a user-credentials ADC file
// carries (`gcloud auth application-default set-quota-project`). A service
// account file has none, and needs none.
func quotaProjectOf(creds *google.Credentials) string {
	if creds == nil || len(creds.JSON) == 0 {
		return ""
	}
	var f struct {
		Type         string `json:"type"`
		QuotaProject string `json:"quota_project_id"`
	}
	if err := json.Unmarshal(creds.JSON, &f); err != nil {
		return ""
	}
	if f.Type == "service_account" {
		return ""
	}
	return f.QuotaProject
}

func inUnitRange(field string, v float64) error {
	if v < 0 || v > 1 {
		return fmt.Errorf("%s is %v, outside [0,1]", field, v)
	}
	return nil
}

func intKeyed[V any](in map[string]V) (map[int]V, error) {
	if in == nil {
		return nil, nil
	}
	out := make(map[int]V, len(in))
	for k, v := range in {
		i, err := strconv.Atoi(k)
		if err != nil {
			return nil, fmt.Errorf("level key %q is not an integer", k)
		}
		out[i] = v
	}
	return out, nil
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func derefOr[T any](p *T, fallback T) T {
	if p == nil {
		return fallback
	}
	return *p
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
