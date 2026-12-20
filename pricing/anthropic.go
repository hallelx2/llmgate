package pricing

// Claude models newer than the compiled-in feed snapshot, priced by hand
// from Anthropic's own list.
//
// defaults_gen.go was generated on 2026-08-02. Without this table the 5.5
// models misprice: "claude-opus-5-5" resolves by longest prefix to
// "claude-opus-5" ($5/$25, real rate $4/$20), "claude-sonnet-5-5" to
// "claude-sonnet-5" (cache reads at $0.20, real rate $0.10), and
// "claude-haiku-5-5" does not price at all. Consulted in the same place as
// the Gemini table (see google.go): before any prefix match.
//
// Source: platform.claude.com/docs/en/models/<model>/overview and
// /about-claude/pricing, read 2026-12-20. Base rates in USD per 1,000,000
// tokens; CacheWrite is the 5-minute write. Claude Haiku 5.5 bills a prompt
// over 100,000 tokens at five times every rate below; this table holds the
// base tier and the anthropic provider applies the long-prompt factor.
var anthropicPrices = map[string]Price{
	"claude-fable-5-2":  {InputPerMTok: 8, OutputPerMTok: 40, CacheWritePerMTok: 10, CacheReadPerMTok: 0.20},
	"claude-fable-5-1":  {InputPerMTok: 10, OutputPerMTok: 50, CacheWritePerMTok: 12.5, CacheReadPerMTok: 0.25},
	"claude-opus-5-5":   {InputPerMTok: 4, OutputPerMTok: 20, CacheWritePerMTok: 5, CacheReadPerMTok: 0.20},
	"claude-sonnet-5-5": {InputPerMTok: 2, OutputPerMTok: 10, CacheWritePerMTok: 2.5, CacheReadPerMTok: 0.10},
	"claude-haiku-5-5":  {InputPerMTok: 0.10, OutputPerMTok: 0.50, CacheWritePerMTok: 0.125, CacheReadPerMTok: 0.01},
}

// lookupAnthropic resolves a model against the hand-maintained Claude table.
func lookupAnthropic(model string) (Price, bool) {
	return lookupIn(anthropicPrices, model)
}
