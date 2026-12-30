package service

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// sanitizeOpenAIChatCompletionsToolSchemas rewrites tool parameter schemas that
// some OpenAI-compatible Chat Completions upstreams reject. Linear MCP tools
// currently send JSON Schema type arrays such as ["string","null"] and boolean
// enums such as [true]; freeshare returns a generic 400 for both.
func sanitizeOpenAIChatCompletionsToolSchemas(body []byte) ([]byte, bool, error) {
	if len(body) == 0 || !openAIChatCompletionsBodyMayNeedToolSchemaCompat(body) {
		return body, false, nil
	}
	var decoded map[string]any
	if err := json.Unmarshal(body, &decoded); err != nil {
		return body, false, fmt.Errorf("sanitize Chat Completions tool schemas: %w", err)
	}
	changed := false
	if tools, ok := decoded["tools"].([]any); ok {
		for _, tool := range tools {
			if rewriteOpenAIChatToolSchema(tool) {
				changed = true
			}
		}
	}
	if functions, ok := decoded["functions"].([]any); ok {
		for _, function := range functions {
			if rewriteOpenAIChatFunctionSchema(function) {
				changed = true
			}
		}
	}
	if !changed {
		return body, false, nil
	}
	rewritten, err := json.Marshal(decoded)
	if err != nil {
		return body, false, fmt.Errorf("marshal sanitized Chat Completions tool schemas: %w", err)
	}
	return rewritten, true, nil
}

func openAIChatCompletionsBodyMayNeedToolSchemaCompat(body []byte) bool {
	return bytes.Contains(body, []byte(`"type"`)) &&
		(bytes.Contains(body, []byte(`"null"`)) || bytes.Contains(body, []byte(`true`)) || bytes.Contains(body, []byte(`false`)))
}

func rewriteOpenAIChatToolSchema(tool any) bool {
	obj, ok := tool.(map[string]any)
	if !ok {
		return false
	}
	changed := false
	if function, ok := obj["function"]; ok {
		if rewriteOpenAIChatFunctionSchema(function) {
			changed = true
		}
	}
	if parameters, ok := obj["parameters"]; ok {
		if rewriteOpenAIChatSchemaNode(parameters) {
			changed = true
		}
	}
	return changed
}

func rewriteOpenAIChatFunctionSchema(function any) bool {
	obj, ok := function.(map[string]any)
	if !ok {
		return false
	}
	parameters, ok := obj["parameters"]
	if !ok {
		return false
	}
	return rewriteOpenAIChatSchemaNode(parameters)
}

func rewriteOpenAIChatSchemaNode(node any) bool {
	switch typed := node.(type) {
	case map[string]any:
		changed := false
		if types, ok := typed["type"].([]any); ok {
			typed["type"] = firstNonNullSchemaType(types)
			changed = true
		}
		if enum, ok := typed["enum"].([]any); ok && schemaEnumHasBoolean(enum) {
			delete(typed, "enum")
			changed = true
		}
		for _, value := range typed {
			if rewriteOpenAIChatSchemaNode(value) {
				changed = true
			}
		}
		return changed
	case []any:
		changed := false
		for _, item := range typed {
			if rewriteOpenAIChatSchemaNode(item) {
				changed = true
			}
		}
		return changed
	default:
		return false
	}
}

func firstNonNullSchemaType(types []any) string {
	for _, item := range types {
		name, ok := item.(string)
		if ok && !strings.EqualFold(name, "null") && strings.TrimSpace(name) != "" {
			return name
		}
	}
	return "string"
}

func schemaEnumHasBoolean(enum []any) bool {
	for _, item := range enum {
		if _, ok := item.(bool); ok {
			return true
		}
	}
	return false
}
