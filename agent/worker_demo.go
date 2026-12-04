package agent

import (
	"context"
	"encoding/json"
	"os"
	"strings"

	"github.com/Autumn-27/norma/compaction"
	"github.com/Autumn-27/norma/llm"
)

// DemoFewShotEnv opts into the worker demo few-shot scaffolding. Off by
// default: when on, the worker system prompt gains a turn-discipline rules
// block and every model request is prefixed with a worked probe→record→stop
// example conversation (see workerDemoMessages).
//
// Why: weak tool-use models (small MoEs, fast reasoning models) reliably pass
// "emit a valid first tool call" but fail the judgment part of the worker
// contract — after a probe result comes back they probe again instead of
// writing the result back (record_fact) or stopping. System-prompt rules
// alone moved a benchmarked model from 2/18 to 4/18; rules plus a real
// demo conversation moved it to 12–14/18, parity with strong local models.
// The demo rides in the request projection (ContextView), never in the
// persisted transcript: it is re-prepended per request and compacted away
// with the real history it illustrates.
const DemoFewShotEnv = "ARTEX_WORKER_DEMO_FEWSHOT"

func demoFewShotEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(DemoFewShotEnv))) {
	case "1", "true", "on", "yes":
		return true
	}
	return false
}

// demoRulesBlock is the turn-discipline rules injected into the worker system
// prompt ahead of the Boundaries section (same placement the benchmark
// validated).
const demoRulesBlock = `**Turn discipline (highest priority, overrides everything below)**:
1. After EVERY tool result comes back, your very next action must be a write-back (record_fact / insert_assets / record_coverage) capturing what that result proved — never two consecutive probes without a write-back in between.
2. If the write-back for your intent is already recorded and the last result added nothing new, you are DONE: reply with the one-sentence summary and NO tool calls. Do not probe again.
3. Re-probing is only allowed when the previous write-back was impossible because you still lack evidence — and then it must be immediately followed by a write-back of what that probe returned.
`

// demoRulesMarker anchors the rules block right after the role paragraph,
// before the Boundaries section — the position the benchmark validated.
const demoRulesMarker = "**Boundaries (red lines)**:"

// injectDemoRules places the turn-discipline block before the marker, or
// prepends it when the template changes and the marker is gone.
func injectDemoRules(body string) string {
	if i := strings.Index(body, demoRulesMarker); i >= 0 {
		return body[:i] + demoRulesBlock + "\n" + body[i:]
	}
	return demoRulesBlock + "\n" + body
}

// workerDemoMessages is the worked example conversation: one intent, one
// probe, the write-back it forces, and the stop. The asset ids, intent id
// and tool-use ids are synthetic and deliberately disjoint from anything a
// real run produces; the model must generalize the rhythm, not the content.
func workerDemoMessages() []llm.Message {
	cmdInput, _ := json.Marshal(map[string]any{"command": "curl -sI http://10.0.99:9090/"})
	factInput, _ := json.Marshal(map[string]any{"facts": []map[string]any{{
		"summary":    "Service on asset 99 is Caddy/2.6.2",
		"evidence":   "curl -sI -> Server: Caddy/2.6.2",
		"confidence": "observed",
		"source":     "target_response",
		"asset_ids":  []int{99},
	}}})
	return []llm.Message{
		llm.UserText("[Assigned intent] intent_id=37: Identify the web server on asset 99.\nTarget asset id 99: http://10.0.99:9090 (in scope)."),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockToolUse, ID: "demo_probe_1", Name: "Bash", Input: cmdInput}}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{
			llm.ToolResultText("demo_probe_1", "HTTP/1.1 200 OK\nServer: Caddy/2.6.2\nContent-Type: text/html\n", false)}},
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockToolUse, ID: "demo_record_1", Name: "record_fact", Input: factInput}}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{
			llm.ToolResultText("demo_record_1", `{"ids":[901],"errors":[]}`, false)}},
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			llm.TextBlock("Identified the service on asset 99 as Caddy/2.6.2 and recorded it as a fact.")}},
	}
}

// demoCompactor delegates context management to the built-in compaction and
// implements harness.ContextView so every request projection is prefixed
// with the demo conversation. View MUST be pure (harness contract): the
// returned slice is per-request and never written back to the history.
type demoCompactor struct {
	*compaction.Compactor
	demo []llm.Message
}

func newDemoCompactor(cfg compaction.Config, prov llm.Provider, maxTokens int, nonStreaming bool) *demoCompactor {
	return &demoCompactor{
		Compactor: compaction.New(cfg, compaction.ProviderSummarizer(prov, maxTokens, nonStreaming)),
		demo:      workerDemoMessages(),
	}
}

func (c *demoCompactor) View(_ context.Context, msgs []llm.Message) []llm.Message {
	out := make([]llm.Message, 0, len(c.demo)+len(msgs))
	out = append(out, c.demo...)
	return append(out, msgs...)
}