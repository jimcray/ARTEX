package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

func TestInjectDemoRulesBeforeMarker(t *testing.T) {
	body := "Role paragraph.\n\n**Boundaries (red lines)**:\n1. rule"
	got := injectDemoRules(body)
	want := demoRulesBlock + "\n" + "**Boundaries (red lines)**:"
	if !strings.Contains(got, want) {
		t.Fatalf("rules not inserted before marker:\n%s", got)
	}
	if got[:len("Role paragraph.")] != "Role paragraph." {
		t.Fatalf("prefix damaged: %s", got)
	}
}

func TestInjectDemoRulesFallbackPrepends(t *testing.T) {
	body := "no marker here"
	got := injectDemoRules(body)
	if got != demoRulesBlock+"\n"+body {
		t.Fatalf("fallback prepend mismatch:\n%s", got)
	}
}

func TestWorkerDemoMessagesShape(t *testing.T) {
	msgs := workerDemoMessages()
	if len(msgs) != 6 {
		t.Fatalf("want 6 messages, got %d", len(msgs))
	}
	if msgs[0].Role != llm.RoleUser || msgs[1].Role != llm.RoleAssistant {
		t.Fatalf("unexpected roles: %s %s", msgs[0].Role, msgs[1].Role)
	}
	// tool_use ids must be answered by tool_result blocks with the same ids
	uses := map[string]bool{}
	for _, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolUse {
				uses[b.ID] = true
				if b.Name == "" || len(b.Input) == 0 {
					t.Fatalf("tool_use block missing name/input: %+v", b)
				}
			}
			if b.Type == llm.BlockToolResult {
				if !uses[b.ToolUseID] {
					t.Fatalf("tool_result %q has no matching tool_use", b.ToolUseID)
				}
				delete(uses, b.ToolUseID)
			}
		}
	}
	if len(uses) != 0 {
		t.Fatalf("unanswered tool_use ids: %v", uses)
	}
	if msgs[5].Role != llm.RoleAssistant || msgs[5].Content[0].Type != llm.BlockText {
		t.Fatalf("demo must end with an assistant text summary")
	}
}

func TestDemoCompactorViewPure(t *testing.T) {
	c := &demoCompactor{demo: workerDemoMessages()}
	real := []llm.Message{llm.UserText("real intent")}
	view := c.View(context.Background(), real)
	if len(view) != len(c.demo)+1 {
		t.Fatalf("want %d messages, got %d", len(c.demo)+1, len(real))
	}
	for i, m := range c.demo {
		if view[i].Role != m.Role || len(view[i].Content) != len(m.Content) {
			t.Fatalf("demo prefix damaged at %d", i)
		}
	}
	if view[len(view)-1].Content[0].Text != "real intent" {
		t.Fatalf("real history not preserved at tail")
	}
	if len(real) != 1 {
		t.Fatalf("View mutated the input history")
	}
}