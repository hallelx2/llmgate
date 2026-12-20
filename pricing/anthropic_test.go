package pricing

import "testing"

// The 5.5 models must price at their own rates, not at an older model's
// that shares their prefix (claude-opus-5-5 -> claude-opus-5 was $5/$25).
func TestClaude55ModelsPriceAtTheirOwnRates(t *testing.T) {
	cases := map[string][2]float64{
		"claude-opus-5-5":   {4, 20},
		"claude-sonnet-5-5": {2, 10},
		"claude-haiku-5-5":  {0.10, 0.50},
		"claude-fable-5-2":  {8, 40},
		"claude-opus-5":     {5, 25},
		"claude-sonnet-5":   {2, 10},
	}
	for model, want := range cases {
		p, ok := Lookup(model)
		if !ok {
			t.Errorf("%s: not priced", model)
			continue
		}
		if p.InputPerMTok != want[0] || p.OutputPerMTok != want[1] {
			t.Errorf("%s = %.2f/%.2f, want %.2f/%.2f", model, p.InputPerMTok, p.OutputPerMTok, want[0], want[1])
		}
	}
	if p, _ := Lookup("claude-sonnet-5-5"); p.CacheReadPerMTok != 0.10 {
		t.Errorf("claude-sonnet-5-5 cache read = %.2f, want 0.10", p.CacheReadPerMTok)
	}
}
