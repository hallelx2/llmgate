package pricing

// System One models are priced by hand, in this file, because the upstream
// feeds do not carry them.
//
// LiteLLM and OpenRouter both index chat-completion models. A System One
// model is not one — it has no chat endpoint to resell — so it never
// appears in a refreshed snapshot, and an entry added to defaults_gen.go
// would be destroyed the next time `go generate ./pricing` runs.
//
// Hence a separate table, consulted last. Anything a feed or an explicit
// Register does know still wins, so if Jev ever shows up in a snapshot the
// live number takes over without a change here.
//
// Rates are USD per 1,000,000 tokens.
var systemOnePrices = map[string]Price{
	// TypeSafe — read from docs.typesafe.ai/models.md on 2026-09-17.
	//
	// Output tokens are free, and that zero is load-bearing: it is a real
	// published rate, not a gap in the table. Do not "fix" it by copying
	// the input rate across.
	//
	// The versioned ID is the entry that matters. The aliases are listed
	// too so a caller that sends one still prices, but an alias moves when
	// TypeSafe ships a release — price on the ID the response reports, not
	// the one the request asked for.
	"jev-1.13.0":  {InputPerMTok: 0.042, OutputPerMTok: 0},
	"jev-latest":  {InputPerMTok: 0.042, OutputPerMTok: 0},
	"jev-preview": {InputPerMTok: 0.042, OutputPerMTok: 0},

	// Google's Decisions API — read from
	// cloud.google.com/vertex-ai/generative-ai/pricing on 2026-12-21.
	//
	// The global-endpoint Standard PayGo list price. Google lists the us
	// and eu multi-region endpoints at 10% more ($0.11) and Priority PayGo
	// at $0.18 global / $0.198 multi-region; judge/gemini applies both
	// uplifts itself, as the vertex provider does for regional Gemini 3.
	// Output tokens are never billed: the zero is a real rate.
	"gemini-decision-2": {InputPerMTok: 0.10, OutputPerMTok: 0},
}

// lookupSystemOne resolves a model against the hand-maintained table.
func lookupSystemOne(model string) (Price, bool) {
	return lookupIn(systemOnePrices, model)
}
