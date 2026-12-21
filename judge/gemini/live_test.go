package gemini

import (
	"context"
	"errors"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/hallelx2/llmgate"
)

// TestLive calls the real Decisions API. It runs only with
// DECISIONS_LIVE=1 and Google credentials for a project with Vertex AI
// enabled:
//
//	DECISIONS_LIVE=1 GOOGLE_CLOUD_PROJECT=vectorless-prod go test ./judge/gemini -run Live -v
//
// A stub proves the wire handling; only a real call proves the API accepts
// what this package sends and that the answers are sane. It asks all three
// primitives over one input, plus an ID the API's key rule rejects.
func TestLive(t *testing.T) {
	if os.Getenv("DECISIONS_LIVE") != "1" {
		t.Skip("set DECISIONS_LIVE=1 to call the Decisions API")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	j, err := New(ctx, Config{})
	if err != nil {
		t.Fatal(err)
	}

	input := "question: Which state's law governs the agreement?\n" +
		"page 14: 14. Governing Law. This Agreement shall be governed by the laws of the State of Delaware.\n" +
		"page 5: 5. Payment. Fees are due within 30 days of invoice."
	req := llmgate.JudgeRequest{
		State: input,
		Questions: map[string]llmgate.Question{
			"page 14": llmgate.Noul{
				Instructions: "Does `page 14` contain the information needed to answer `question`?",
				Criteria:     &llmgate.NoulCriteria{True: "The answer is on this page", False: "The page is about something else"},
			},
			"page_5": llmgate.Noul{
				Instructions: "Does `page 5` contain the information needed to answer `question`?",
				Criteria:     &llmgate.NoulCriteria{True: "The answer is on this page", False: "The page is about something else"},
			},
			"topic": llmgate.Choice{
				Instructions: "Which kind of clause answers `question`?",
				Options: llmgate.ChoiceOptions{
					{Name: "governing_law", Description: "A choice-of-law clause"},
					{Name: "payment", Description: "Payment terms"},
					{Name: "other", Description: "Anything else"},
				},
			},
			"clarity": llmgate.Score{
				Instructions: "How directly does the text answer `question`?",
				Levels:       []string{"Not at all", "Indirectly", "Directly and explicitly"},
			},
		},
	}

	var res *llmgate.Judgment
	for attempt := range 4 {
		res, err = j.Judge(ctx, req)
		if !llmgate.IsRateLimited(err) {
			break
		}
		t.Logf("attempt %d: 429, backing off", attempt+1)
		time.Sleep(time.Duration(1<<attempt) * time.Second)
	}
	if err != nil {
		t.Fatalf("%v (cause: %v)", err, errors.Unwrap(err))
	}

	gov, _ := res.Noul("page 14")
	pay, _ := res.Noul("page_5")
	topic, _ := res.Choice("topic")
	clarity, _ := res.Score("clarity")
	t.Logf("governing-law page %.4f, payment page %.4f, choice %s (%.3f), score %.2f, %d input tokens, $%.8f",
		gov, pay, topic.Choice, topic.Confidence, clarity.Score, res.Usage.InputTokens, res.Usage.CostUSD)

	if gov < 0.8 || pay > 0.2 {
		t.Errorf("governing-law page %.3f, payment page %.3f: the obvious answer was not found", gov, pay)
	}
	if topic.Choice != "governing_law" {
		t.Errorf("choice = %q, want governing_law", topic.Choice)
	}
	if clarity.Score < 1 {
		t.Errorf("score = %.2f, want at least 1", clarity.Score)
	}
	if !res.Usage.TokensReported || !res.Usage.Priced || res.Usage.InputTokens == 0 {
		t.Errorf("usage = %+v, want reported and priced", res.Usage)
	}
	fmt.Fprintln(os.Stderr) // keep -v output readable
}
