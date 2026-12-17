package service

import (
	"encoding/json"
	"strings"

	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
	"github.com/tidwall/gjson"
)

const openAICompatAnthropicReplayMaxTailMessages = 12

type anthropicContinuationRetryKey struct{}

func applyAnthropicCompatFullReplayGuard(req *apicompat.AnthropicRequest, continuationRetry bool) bool {
	if req == nil || len(req.Messages) <= openAICompatAnthropicReplayMaxTailMessages {
		return false
	}

	start := len(req.Messages) - openAICompatAnthropicReplayMaxTailMessages
	turnStart := anthropicUserTurnStart(req.Messages, start)
	if continuationRetry {
		// A failed continuation still needs the whole turn to reconstruct state.
		start = turnStart
	}
	start = expandAnthropicCompatTrimBoundary(req.Messages, start)
	if start <= 0 {
		return false
	}

	// On ordinary replay, pin user input without re-sending every intermediate
	// tool payload on every request. Keep tool pairs in the original tail intact.
	var prefix []apicompat.AnthropicMessage
	if turnStart < start {
		prefix = anthropicReplayUserPrefix(req.Messages[turnStart:start])
	}
	if len(prefix) == start {
		return false
	}
	req.Messages = append(prefix, req.Messages[start:]...)
	return true
}

// A tool result may carry extra instructions or a user correction. Keep the
// standalone request and the latest such update, never a detached tool result.
func anthropicReplayUserPrefix(omitted []apicompat.AnthropicMessage) []apicompat.AnthropicMessage {
	var prefix []apicompat.AnthropicMessage
	first := omitted[0]
	if !gjson.GetBytes(first.Content, `#(type=="tool_result")`).Exists() {
		prefix = append(prefix, first)
		omitted = omitted[1:]
	}
	for i := len(omitted) - 1; i >= 0; i-- {
		if omitted[i].Role != "user" {
			continue
		}
		var inputs []string
		gjson.ParseBytes(omitted[i].Content).ForEach(func(_, block gjson.Result) bool {
			switch block.Get("type").Str {
			case "text":
				if strings.TrimSpace(block.Get("text").Str) == "" {
					return true
				}
			case "image", "document":
			default:
				return true
			}
			inputs = append(inputs, block.Raw)
			return true
		})
		if len(inputs) > 0 {
			content := json.RawMessage("[" + strings.Join(inputs, ",") + "]")
			prefix = append(prefix, apicompat.AnthropicMessage{Role: "user", Content: content})
			break
		}
	}
	return prefix
}

func anthropicUserTurnStart(messages []apicompat.AnthropicMessage, start int) int {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != "user" {
			continue
		}
		content := gjson.ParseBytes(messages[i].Content)
		if content.Type == gjson.String && strings.TrimSpace(content.Str) != "" {
			return min(start, i)
		}
		var hasInput, hasToolResult bool
		content.ForEach(func(_, block gjson.Result) bool {
			switch block.Get("type").Str {
			case "tool_result":
				hasToolResult = true
			case "text":
				hasInput = hasInput || strings.TrimSpace(block.Get("text").Str) != ""
			case "image", "document":
				hasInput = true
			}
			return true
		})
		if hasInput {
			start = min(start, i)
			// Skill instructions and genuine follow-ups can both accompany a tool result.
			// Keep mixed messages, but continue back to the last standalone user input.
			if !hasToolResult {
				break
			}
		}
	}
	return start
}

func expandAnthropicCompatTrimBoundary(messages []apicompat.AnthropicMessage, start int) int {
	if start <= 0 || start >= len(messages) {
		return start
	}

	toolUseIndex := make(map[string]int)
	toolResultIndex := make(map[string]int)
	for i, msg := range messages {
		uses, results := anthropicCompatMessageToolIDs(msg)
		for _, id := range uses {
			if _, exists := toolUseIndex[id]; !exists {
				toolUseIndex[id] = i
			}
		}
		for _, id := range results {
			if _, exists := toolResultIndex[id]; !exists {
				toolResultIndex[id] = i
			}
		}
	}

	for {
		next := start
		for i := start; i < len(messages); i++ {
			uses, results := anthropicCompatMessageToolIDs(messages[i])
			for _, id := range results {
				if useIdx, ok := toolUseIndex[id]; ok && useIdx < next {
					next = useIdx
				}
			}
			for _, id := range uses {
				if resultIdx, ok := toolResultIndex[id]; ok && resultIdx < next {
					next = resultIdx
				}
			}
		}
		if next == start {
			return start
		}
		start = next
	}
}

func anthropicCompatMessageToolIDs(msg apicompat.AnthropicMessage) ([]string, []string) {
	var blocks []apicompat.AnthropicContentBlock
	if err := json.Unmarshal(msg.Content, &blocks); err != nil {
		return nil, nil
	}

	uses := make([]string, 0, 1)
	results := make([]string, 0, 1)
	for _, block := range blocks {
		switch block.Type {
		case "tool_use":
			if block.ID != "" {
				uses = append(uses, block.ID)
			}
		case "tool_result":
			if block.ToolUseID != "" {
				results = append(results, block.ToolUseID)
			}
		}
	}
	return uses, results
}
