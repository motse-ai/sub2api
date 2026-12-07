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
	if continuationRetry {
		start = anthropicRetryUserTurnStart(req.Messages, start)
	}
	start = expandAnthropicCompatTrimBoundary(req.Messages, start)
	if start <= 0 {
		return false
	}

	req.Messages = append([]apicompat.AnthropicMessage(nil), req.Messages[start:]...)
	return true
}

func anthropicRetryUserTurnStart(messages []apicompat.AnthropicMessage, start int) int {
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
