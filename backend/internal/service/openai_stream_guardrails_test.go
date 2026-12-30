package service

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIStreamGuardPolicy_DefaultZeroValueOff(t *testing.T) {
	gin.SetMode(gin.TestMode)
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)

	cfg := &config.Config{}
	policy := resolveOpenAIStreamGuardPolicy(context.Background(), cfg, c)
	require.False(t, policy.RunawayEnabled)
	require.False(t, policy.PostDisconnectDrainActive)
	require.False(t, policy.SkipFallbackSticky)
	require.Nil(t, newOpenAIStreamRunawayGuard(policy, time.Now()))
}

func TestOpenAIStreamGuardPolicy_ScopeAllowlistIsolation(t *testing.T) {
	groupAllowed := int64(2)
	groupOther := int64(99)
	cfg := &config.Config{
		Gateway: config.GatewayConfig{
			OpenAIStreamGuard: config.GatewayOpenAIStreamGuardConfig{
				Enabled:                           true,
				AllowedAPIKeyIDs:                  []int64{73},
				AllowedGroupIDs:                   []int64{2},
				MaxStreamBytes:                    8 * 1024 * 1024,
				PostDisconnectDrainTimeoutSeconds: 15,
				SkipFallbackAccountSticky:         true,
			},
		},
	}

	// Non-matching API key gets zero behavior change.
	ctxOtherKey := WithOpenAIStreamGuardContext(context.Background(), nil, 80, &groupAllowed, "sess-1")
	pOtherKey := resolveOpenAIStreamGuardPolicy(ctxOtherKey, cfg, nil)
	require.False(t, pOtherKey.RunawayEnabled)
	require.False(t, pOtherKey.PostDisconnectDrainActive)
	require.False(t, pOtherKey.SkipFallbackSticky)

	// Non-matching group gets zero behavior change.
	ctxOtherGroup := WithOpenAIStreamGuardContext(context.Background(), nil, 73, &groupOther, "sess-1")
	pOtherGroup := resolveOpenAIStreamGuardPolicy(ctxOtherGroup, cfg, nil)
	require.False(t, pOtherGroup.RunawayEnabled)
	require.False(t, pOtherGroup.PostDisconnectDrainActive)

	// Matching API key + group activates configured guardrails; unconfigured drain dimension fills default 256 KiB.
	ctxMatch := WithOpenAIStreamGuardContext(context.Background(), nil, 73, &groupAllowed, "sess-1")
	pMatch := resolveOpenAIStreamGuardPolicy(ctxMatch, cfg, nil)
	require.True(t, pMatch.RunawayEnabled)
	require.Equal(t, int64(8*1024*1024), pMatch.MaxStreamBytes)
	require.True(t, pMatch.PostDisconnectDrainActive)
	require.Equal(t, 15*time.Second, pMatch.PostDisconnectDrainTime)
	require.Equal(t, defaultOptInPostDisconnectDrainBytes, pMatch.PostDisconnectDrainBytes)
	require.True(t, pMatch.SkipFallbackSticky)
}

func TestOpenAIStreamGuardPolicy_OptInHeadersAndBounds(t *testing.T) {
	gin.SetMode(gin.TestMode)
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	req.Header.Set(HeaderSub2APIStreamGuard, "1")
	req.Header.Set(HeaderSub2APIStreamMaxBytes, "100") // below floor -> clamped to 256KB
	req.Header.Set(HeaderSub2APIDisconnectDrainMaxSeconds, "10")
	req.Header.Set(HeaderSub2APINoStickyFallback, "true")
	c.Request = req

	ctx := WithOpenAIStreamGuardContext(context.Background(), c, 73, nil, "sess-2")
	policy := resolveOpenAIStreamGuardPolicy(ctx, &config.Config{}, c)
	require.True(t, policy.RunawayEnabled)
	require.True(t, policy.RepetitionDetection)
	require.Equal(t, minOptInStreamMaxBytes, policy.MaxStreamBytes)
	require.Equal(t, defaultOptInStreamMaxDuration, policy.MaxStreamDuration)
	require.True(t, policy.PostDisconnectDrainActive)
	require.Equal(t, 10*time.Second, policy.PostDisconnectDrainTime)
	require.True(t, policy.SkipFallbackSticky)
}

func TestResolveOpenAIResponsesAccountMaxOutputTokensCap(t *testing.T) {
	// Default account with no Extra -> no-op.
	acctNoExtra := &Account{ID: 149}
	capVal, ok := resolveOpenAIResponsesAccountMaxOutputTokensCap(acctNoExtra, []byte(`{"model":"gpt-6.1-sol"}`))
	require.False(t, ok)
	require.Zero(t, capVal)

	// Account with opt-in cap in Extra -> injects when missing, clamps when higher, leaves alone when lower.
	acctCapped := &Account{
		ID:       239,
		Platform: PlatformOpenAI,
		Extra:    map[string]any{AccountExtraMaxOutputTokensCapKey: 32768},
	}
	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna"}`))
	require.True(t, ok)
	require.Equal(t, int64(32768), capVal)

	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna","max_output_tokens":128000}`))
	require.True(t, ok)
	require.Equal(t, int64(32768), capVal)

	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna","max_output_tokens":8192}`))
	require.False(t, ok)
	require.Zero(t, capVal)

	// max_tokens alias and numeric string must never be raised above explicit client limit.
	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna","max_tokens":1000}`))
	require.False(t, ok)
	require.Zero(t, capVal)

	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna","max_output_tokens":"1000"}`))
	require.False(t, ok)
	require.Zero(t, capVal)

	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna","max_tokens":"1000"}`))
	require.False(t, ok)
	require.Zero(t, capVal)

	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctCapped, []byte(`{"model":"gpt-6-luna","max_tokens":64000}`))
	require.True(t, ok)
	require.Equal(t, int64(32768), capVal)

	// Non-OpenAI platforms (e.g., Anthropic / Gemini) are never touched by OpenAI Responses cap.
	acctAnthropic := &Account{
		ID:       240,
		Platform: PlatformAnthropic,
		Extra:    map[string]any{AccountExtraMaxOutputTokensCapKey: 32768},
	}
	capVal, ok = resolveOpenAIResponsesAccountMaxOutputTokensCap(acctAnthropic, []byte(`{"model":"claude-sonnet"}`))
	require.False(t, ok)
	require.Zero(t, capVal)
}

func TestOpenAIStreamGuard_ConfigRequiresExplicitAllowlistAndBuildsSchemaCompliantFailedSSE(t *testing.T) {
	// Enabled: true with empty allowlists must stay off to prevent accidental global activation.
	cfgEmptyAllowlist := &config.Config{
		Gateway: config.GatewayConfig{
			OpenAIStreamGuard: config.GatewayOpenAIStreamGuardConfig{
				Enabled:        true,
				MaxStreamBytes: 10 * 1024 * 1024,
			},
		},
	}
	policy := resolveOpenAIStreamGuardPolicy(context.Background(), cfgEmptyAllowlist, nil)
	require.False(t, policy.RunawayEnabled)

	// Synthesized response.failed SSE must satisfy strict Responses schema (output: [], non-empty resp_* id, error.type).
	sse := buildOpenAIRunawayResponseFailedSSE("", "gpt-6.1-sol", 0, &openAIStreamRunawayTrip{Reason: "max_stream_bytes"})
	require.True(t, strings.HasPrefix(sse, "event: response.failed\ndata: "))
	dataPart := strings.TrimSpace(strings.TrimPrefix(sse, "event: response.failed\ndata: "))
	require.True(t, strings.HasPrefix(gjson.Get(dataPart, "response.id").String(), "resp_"))
	require.True(t, gjson.Get(dataPart, "response.output").IsArray())
	require.Equal(t, "failed", gjson.Get(dataPart, "response.status").String())
	require.Equal(t, "server_error", gjson.Get(dataPart, "response.error.type").String())
	require.Equal(t, OpenAIStreamRunawayErrorCode, gjson.Get(dataPart, "response.error.code").String())
}

func TestOpenAIStreamRunawayGuard_DetectsLimitsAndRepetitionWithoutFalsePositives(t *testing.T) {
	now := time.Now()
	policy := openAIResolvedStreamGuardPolicy{
		RunawayEnabled:        true,
		MaxStreamBytes:        64 * 1024,
		MaxStreamDuration:     60 * time.Second,
		MaxSingleItemBytes:    16 * 1024,
		MaxSingleItemDuration: 30 * time.Second,
		RepetitionDetection:   true,
	}

	t.Run("normal markdown table and prose do not trip", func(t *testing.T) {
		g := newOpenAIStreamRunawayGuard(policy, now)
		table := "| col1 | col2 | col3 |\n|------|------|------|\n" + strings.Repeat("| ---- | ---- | ---- |\n", 40)
		payload := `{"type":"response.output_text.delta","item_id":"msg_1","delta":"` + strings.ReplaceAll(table, "\n", `\n`) + `"}`
		require.Nil(t, g.ObserveSSEData("response.output_text.delta", []byte(payload), now.Add(time.Second)))
	})

	t.Run("degenerate repeating text trips repetition_loop", func(t *testing.T) {
		g := newOpenAIStreamRunawayGuard(policy, now)
		unit := "analyzing competitor sales trend 88 units; "
		for i := 0; i < 60; i++ {
			payload := `{"type":"response.output_text.delta","item_id":"msg_2","delta":"` + unit + `"}`
			trip := g.ObserveSSEData("response.output_text.delta", []byte(payload), now.Add(time.Second))
			if trip != nil {
				require.Equal(t, "repetition_loop", trip.Reason)
				require.Equal(t, "msg_2", trip.ItemID)
				return
			}
		}
		t.Fatalf("expected repetition_loop to trip")
	})

	t.Run("single item bytes trips max_single_item_bytes", func(t *testing.T) {
		p := policy
		p.RepetitionDetection = false
		p.MaxSingleItemBytes = 1024
		g := newOpenAIStreamRunawayGuard(p, now)
		chunk := strings.Repeat("a", 600)
		require.Nil(t, g.ObserveSSEData("response.function_call_arguments.delta", []byte(`{"item_id":"fc_1","delta":"`+chunk+`"}`), now.Add(time.Second)))
		trip := g.ObserveSSEData("response.function_call_arguments.delta", []byte(`{"item_id":"fc_1","delta":"`+chunk+`"}`), now.Add(2*time.Second))
		require.NotNil(t, trip)
		require.Equal(t, "max_single_item_bytes", trip.Reason)
		require.Equal(t, "fc_1", trip.ItemID)
	})

	t.Run("single item duration trips max_single_item_duration", func(t *testing.T) {
		g := newOpenAIStreamRunawayGuard(policy, now)
		require.Nil(t, g.ObserveSSEData("response.output_item.added", []byte(`{"item":{"id":"rs_1"}}`), now))
		trip := g.ObserveSSEData("response.reasoning_text.delta", []byte(`{"item_id":"rs_1","delta":"thinking"}`), now.Add(31*time.Second))
		require.NotNil(t, trip)
		require.Equal(t, "max_single_item_duration", trip.Reason)
	})
}

func TestOpenAIGatewayService_SkipStickyBindingForFallbackAndDisableFlag(t *testing.T) {
	svc := &OpenAIGatewayService{cfg: &config.Config{}}

	// Account with disable_sticky_binding=true always skips sticky.
	acctDisabled := &Account{ID: 239, Extra: map[string]any{AccountExtraDisableStickyBindingKey: true}}
	require.True(t, svc.shouldSkipStickyBindingForAccount(context.Background(), acctDisabled, 239))

	// Normal account with no opt-in header keeps sticky.
	acctNormal := &Account{ID: 149, Priority: 1}
	require.False(t, svc.shouldSkipStickyBindingForAccount(context.Background(), acctNormal, 149))

	// Fallback account marked in request state skips sticky even when account ptr is nil (after-profit-admission path).
	ctx := WithOpenAIStreamGuardContext(context.Background(), nil, 73, nil, "sess-abc")
	getOpenAIStreamGuardState(ctx).markSkipStickyAccount(239)
	require.True(t, svc.shouldSkipStickyBindingForAccount(ctx, nil, 239))
	require.False(t, svc.shouldSkipStickyBindingForAccount(ctx, nil, 149))
}

type failingAfterFirstWriteRecorder struct {
	*httptest.ResponseRecorder
	writes int
}

func (f *failingAfterFirstWriteRecorder) Write(p []byte) (int, error) {
	f.writes++
	if f.writes > 1 {
		return 0, errors.New("broken pipe")
	}
	return f.ResponseRecorder.Write(p)
}

func (f *failingAfterFirstWriteRecorder) Flush() {}

type trackingCloseReader struct {
	io.Reader
	closed atomic.Bool
}

func (r *trackingCloseReader) Close() error {
	r.closed.Store(true)
	return nil
}

func TestHandleStreamingResponse_BoundedPostDisconnectDrainClosesUpstream(t *testing.T) {
	gin.SetMode(gin.TestMode)
	baseRec := httptest.NewRecorder()
	rec := &failingAfterFirstWriteRecorder{ResponseRecorder: baseRec}
	c, _ := gin.CreateTestContext(rec)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	req.Header.Set(HeaderSub2APIDisconnectDrainMaxSeconds, "15")
	req.Header.Set(HeaderSub2APIDisconnectDrainMaxBytes, "4096")
	c.Request = req

	var sse bytes.Buffer
	_, _ = sse.WriteString("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"delta\":\"hello\"}\n\n")
	// Add > 8KB of additional streaming deltas after client disconnects.
	for i := 0; i < 60; i++ {
		_, _ = sse.WriteString("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"delta\":\"" + strings.Repeat("x", 200) + "\"}\n\n")
	}
	body := &trackingCloseReader{Reader: bytes.NewReader(sse.Bytes())}
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       body,
	}

	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	ctx := WithOpenAIStreamGuardContext(context.Background(), c, 73, nil, "sess-drain")
	_, err := svc.handleStreamingResponseWithReasoning(ctx, resp, c, &Account{ID: 239, Platform: PlatformOpenAI}, time.Now(), "gpt-6.1-sol", "gpt-6-luna", "")
	require.Error(t, err)
	require.Contains(t, err.Error(), "post-disconnect drain aborted")
	require.True(t, IsOpenAIStreamGuardAccountNeutralError(err))
	require.True(t, body.closed.Load(), "expected upstream resp.Body to be closed once post-disconnect drain cap was exceeded")
}

func TestHandleStreamingResponse_RunawayGuardEmitsResponseFailedAndClosesUpstream(t *testing.T) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	req.Header.Set(HeaderSub2APIStreamGuard, "1")
	c.Request = req

	var sse bytes.Buffer
	_, _ = sse.WriteString("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_test_1\",\"model\":\"gpt-6.1-sol\"}}\n\n")
	unit := "infinite looping phrase about 3d printer lubricant; "
	for i := 0; i < 80; i++ {
		_, _ = sse.WriteString("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"delta\":\"" + unit + "\"}\n\n")
	}
	body := &trackingCloseReader{Reader: bytes.NewReader(sse.Bytes())}
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       body,
	}

	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	ctx := WithOpenAIStreamGuardContext(context.Background(), c, 73, nil, "sess-runaway")
	_, err := svc.handleStreamingResponseWithReasoning(ctx, resp, c, &Account{ID: 239, Platform: PlatformOpenAI}, time.Now(), "gpt-6.1-sol", "gpt-6-luna", "")
	require.Error(t, err)
	require.Contains(t, err.Error(), "upstream stream runaway aborted (repetition_loop)")
	require.False(t, IsOpenAIStreamGuardAccountNeutralError(err))
	require.True(t, body.closed.Load(), "expected upstream resp.Body to be closed on runaway abort")
	require.Contains(t, rec.Body.String(), "event: response.failed")
	require.Contains(t, rec.Body.String(), OpenAIStreamRunawayErrorCode)
	require.Contains(t, rec.Body.String(), `"output":[]`)
}

func TestHandleStreamingResponse_RunawayMidEventClosesPreviousSSEEventCleanly(t *testing.T) {
	// Verify nil guard methods do not panic.
	var nilGuard *openAIStreamRunawayGuard
	require.Nil(t, nilGuard.ObserveLine("data: {}", time.Now()))
	require.Nil(t, nilGuard.ObserveSSEData("response.output_text.delta", []byte(`{}`), time.Now()))

	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	req.Header.Set(HeaderSub2APIStreamMaxBytes, "262144") // 256 KiB floor
	c.Request = req

	// Emit response.created, then an event whose `data:` line alone trips max_stream_bytes
	// BEFORE its terminating blank line is written.
	var sse bytes.Buffer
	_, _ = sse.WriteString("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_mid_1\",\"model\":\"gpt-6.1-sol\"}}\n\n")
	// Write chunks totaling > 256 KiB where the triggering event has `event:` already written.
	chunk := strings.Repeat("a", 60*1024)
	for i := 0; i < 4; i++ {
		_, _ = sse.WriteString("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"delta\":\"" + chunk + "\"}\n\n")
	}
	// Triggering event: `event:` line fits under 256 KiB, `data:` line crosses 256 KiB while eventInProgress==true.
	_, _ = sse.WriteString("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"delta\":\"" + strings.Repeat("b", 40*1024) + "\"}\n\n")

	body := &trackingCloseReader{Reader: bytes.NewReader(sse.Bytes())}
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       body,
	}

	svc := &OpenAIGatewayService{cfg: &config.Config{}}
	ctx := WithOpenAIStreamGuardContext(context.Background(), c, 73, nil, "sess-mid")
	_, err := svc.handleStreamingResponseWithReasoning(ctx, resp, c, &Account{ID: 239, Platform: PlatformOpenAI}, time.Now(), "gpt-6.1-sol", "gpt-6-luna", "")
	require.Error(t, err)
	require.Contains(t, err.Error(), "max_stream_bytes")
	require.True(t, IsOpenAIStreamGuardAccountNeutralError(err))

	// Parse emitted SSE blocks by `\n\n` and verify the final block is a standalone valid response.failed JSON event.
	blocks := strings.Split(strings.TrimSpace(rec.Body.String()), "\n\n")
	require.NotEmpty(t, blocks)
	lastBlock := strings.TrimSpace(blocks[len(blocks)-1])
	require.True(t, strings.HasPrefix(lastBlock, "event: response.failed\ndata: "), "expected standalone response.failed event, got: %q", lastBlock)
	dataPart := strings.TrimSpace(strings.TrimPrefix(lastBlock, "event: response.failed\ndata: "))
	require.True(t, gjson.Valid(dataPart), "response.failed data must be valid JSON, got: %q", dataPart)
	require.Equal(t, "response.failed", gjson.Get(dataPart, "type").String())
	require.Equal(t, OpenAIStreamRunawayErrorCode, gjson.Get(dataPart, "response.error.code").String())
}

func TestLegacyScheduler_SuppressesFallbackStickyBinding(t *testing.T) {
	gin.SetMode(gin.TestMode)
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	req.Header.Set(HeaderSub2APINoStickyFallback, "1")
	c.Request = req

	cache := &stubGatewayCache{sessionBindings: map[string]int64{}}
	svc := &OpenAIGatewayService{cfg: &config.Config{}, cache: cache}
	ctx := WithOpenAIStreamGuardContext(context.Background(), c, 73, nil, "sess-legacy")

	fallbackAcct := &Account{
		ID:       239,
		Platform: PlatformOpenAI,
		Type:     AccountTypeAPIKey,
		Extra:    map[string]any{AccountExtraIsFallbackKey: true},
	}
	normalAcct := &Account{
		ID:       149,
		Platform: PlatformOpenAI,
		Type:     AccountTypeAPIKey,
	}

	// Legacy bind must skip fallback account when X-Sub2API-No-Sticky-Fallback is set.
	svc.bindLegacyStickyCandidate(ctx, nil, "sess-legacy", fallbackAcct, OpenAIUpstreamTransportAny)
	_, err := svc.getStickySessionAccountID(ctx, nil, "sess-legacy")
	require.Error(t, err)

	// Legacy bind still binds normal primary accounts.
	svc.bindLegacyStickyCandidate(ctx, nil, "sess-legacy", normalAcct, OpenAIUpstreamTransportAny)
	boundID, err := svc.getStickySessionAccountID(ctx, nil, "sess-legacy")
	require.NoError(t, err)
	require.Equal(t, int64(149), boundID)

	// shouldClearSuppressedStickyAccount evicts fallback / disable_sticky_binding accounts on legacy sticky hit.
	require.True(t, svc.shouldClearSuppressedStickyAccount(ctx, fallbackAcct))
	require.False(t, svc.shouldClearSuppressedStickyAccount(ctx, normalAcct))

	// evictStickySessionOnRunaway must still succeed when request ctx is already canceled (post-disconnect drain).
	canceledCtx, cancel := context.WithCancel(WithOpenAIStreamGuardContext(context.Background(), c, 73, nil, "sess-evict"))
	require.NoError(t, svc.setStickySessionAccountID(context.Background(), nil, "sess-evict", 239, time.Minute))
	cancel()
	svc.evictStickySessionOnRunaway(canceledCtx, c, 239)
	_, err = svc.getStickySessionAccountID(context.Background(), nil, "sess-evict")
	require.Error(t, err)

	// Admin-configured limits cannot be loosened by client headers, only tightened.
	groupID := int64(2)
	strictCfg := &config.Config{
		Gateway: config.GatewayConfig{
			OpenAIStreamGuard: config.GatewayOpenAIStreamGuardConfig{
				Enabled:                  true,
				AllowedAPIKeyIDs:         []int64{73},
				AllowedGroupIDs:          []int64{2},
				MaxStreamBytes:           8 * 1024 * 1024,
				MaxStreamDurationSeconds: 300,
			},
		},
	}
	reqLoosen := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	reqLoosen.Header.Set(HeaderSub2APIStreamMaxBytes, "67108864") // 64 MiB > 8 MiB admin cap
	reqLoosen.Header.Set(HeaderSub2APIStreamMaxSeconds, "1800")   // 1800s > 300s admin cap
	cLoosen, _ := gin.CreateTestContext(httptest.NewRecorder())
	cLoosen.Request = reqLoosen
	pLoosen := resolveOpenAIStreamGuardPolicy(WithOpenAIStreamGuardContext(context.Background(), cLoosen, 73, &groupID, "s"), strictCfg, cLoosen)
	require.Equal(t, int64(8*1024*1024), pLoosen.MaxStreamBytes)
	require.Equal(t, 300*time.Second, pLoosen.MaxStreamDuration)
	require.False(t, pLoosen.ClientCustomMaxBytes)

	// MarkOpenAIStreamGuardSelectedAccount suppresses BindStickySession even when policy is off and account ptr is nil.
	disableAcct := &Account{ID: 301, Extra: map[string]any{AccountExtraDisableStickyBindingKey: true}}
	plainCtx := WithOpenAIStreamGuardContext(context.Background(), nil, 99, nil, "sess-disable")
	MarkOpenAIStreamGuardSelectedAccount(plainCtx, &config.Config{}, disableAcct)
	require.NoError(t, svc.BindStickySession(plainCtx, nil, "sess-disable", 301))
	_, err = svc.getStickySessionAccountID(context.Background(), nil, "sess-disable")
	require.Error(t, err)
}
