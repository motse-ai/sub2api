package service

import (
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestSanitizeOpenAIChatCompletionsToolSchemas_RewritesNullableTypeArray(t *testing.T) {
	body := []byte(`{
		"model":"deepseek-v4-flash",
		"tools":[{
			"type":"function",
			"function":{
				"name":"mcp__linear__CreateIssue",
				"parameters":{
					"type":"object",
					"properties":{
						"description":{"type":["string","null"],"description":"Issue description"}
					}
				}
			}
		}]
	}`)

	sanitized, changed, err := sanitizeOpenAIChatCompletionsToolSchemas(body)

	require.NoError(t, err)
	require.True(t, changed)
	require.Equal(t, "string", gjson.GetBytes(sanitized, "tools.0.function.parameters.properties.description.type").String())
	require.False(t, gjson.GetBytes(sanitized, "tools.0.function.parameters.properties.description.type").IsArray())
	require.Equal(t, "Issue description", gjson.GetBytes(sanitized, "tools.0.function.parameters.properties.description.description").String())
	require.Equal(t, "deepseek-v4-flash", gjson.GetBytes(sanitized, "model").String())
}

func TestSanitizeOpenAIChatCompletionsToolSchemas_DropsBooleanEnum(t *testing.T) {
	body := []byte(`{
		"tools":[{
			"type":"function",
			"function":{
				"name":"mcp__linear__UpdateDocument",
				"parameters":{
					"type":"object",
					"properties":{
						"personal":{"type":"boolean","enum":[true]},
						"workspace":{"type":"boolean","enum":[true]}
					}
				}
			}
		}]
	}`)

	sanitized, changed, err := sanitizeOpenAIChatCompletionsToolSchemas(body)

	require.NoError(t, err)
	require.True(t, changed)
	require.Equal(t, "boolean", gjson.GetBytes(sanitized, "tools.0.function.parameters.properties.personal.type").String())
	require.False(t, gjson.GetBytes(sanitized, "tools.0.function.parameters.properties.personal.enum").Exists())
	require.False(t, gjson.GetBytes(sanitized, "tools.0.function.parameters.properties.workspace.enum").Exists())
}

func TestSanitizeOpenAIChatCompletionsToolSchemas_KeepsStringEnum(t *testing.T) {
	body := []byte(`{"tools":[{"type":"function","function":{"name":"ok","parameters":{"type":"object","properties":{"kind":{"type":"string","enum":["patch","replace"]}}}}}]}`)

	sanitized, changed, err := sanitizeOpenAIChatCompletionsToolSchemas(body)

	require.NoError(t, err)
	require.False(t, changed)
	require.Equal(t, string(body), string(sanitized))
}

func TestSanitizeOpenAIChatCompletionsToolSchemas_ValidSchemaUntouched(t *testing.T) {
	body := []byte(`{"tools":[{"type":"function","function":{"name":"ok","parameters":{"type":"object","properties":{"id":{"type":"string"}}}}}]}`)

	sanitized, changed, err := sanitizeOpenAIChatCompletionsToolSchemas(body)

	require.NoError(t, err)
	require.False(t, changed)
	require.Equal(t, string(body), string(sanitized))
}
