package service

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
)

// Opt-in client headers for OpenAI Responses stream guardrails.
// Clients that do not send these headers and are not matched by GatewayConfig.OpenAIStreamGuard
// retain 100% legacy behavior. These headers are never forwarded upstream.
const (
	HeaderSub2APIStreamGuard               = "X-Sub2API-Stream-Guard"
	HeaderSub2APIStreamMaxBytes            = "X-Sub2API-Stream-Max-Bytes"
	HeaderSub2APIStreamMaxSeconds          = "X-Sub2API-Stream-Max-Seconds"
	HeaderSub2APIStreamMaxItemBytes        = "X-Sub2API-Stream-Max-Item-Bytes"
	HeaderSub2APIStreamMaxItemSeconds      = "X-Sub2API-Stream-Max-Item-Seconds"
	HeaderSub2APIDisconnectDrainMaxSeconds = "X-Sub2API-Disconnect-Drain-Max-Seconds"
	HeaderSub2APIDisconnectDrainMaxBytes   = "X-Sub2API-Disconnect-Drain-Max-Bytes"
	HeaderSub2APINoStickyFallback          = "X-Sub2API-No-Sticky-Fallback"
	AccountExtraMaxOutputTokensCapKey      = "max_output_tokens_cap"
	AccountExtraDisableStickyBindingKey    = "disable_sticky_binding"
	AccountExtraIsFallbackKey              = "is_fallback"
	OpenAIStreamRunawayErrorCode           = "upstream_stream_runaway"
)

const (
	defaultOptInStreamMaxBytes           int64 = 10 * 1024 * 1024
	defaultOptInStreamMaxDuration              = 420 * time.Second
	defaultOptInSingleItemMaxBytes       int64 = 3 * 1024 * 1024
	defaultOptInSingleItemMaxDuration          = 240 * time.Second
	defaultOptInPostDisconnectDrainTime        = 15 * time.Second
	defaultOptInPostDisconnectDrainBytes int64 = 256 * 1024

	minOptInStreamMaxBytes       int64 = 256 * 1024
	maxOptInStreamMaxBytes       int64 = 64 * 1024 * 1024
	minOptInStreamMaxSeconds           = 30
	maxOptInStreamMaxSeconds           = 3600
	minOptInSingleItemMaxBytes   int64 = 128 * 1024
	maxOptInSingleItemMaxBytes   int64 = 32 * 1024 * 1024
	minOptInSingleItemMaxSeconds       = 15
	maxOptInSingleItemMaxSeconds       = 1800
	minOptInDrainSeconds               = 1
	maxOptInDrainSeconds               = 300
	minOptInDrainBytes           int64 = 4 * 1024
	maxOptInDrainBytes           int64 = 4 * 1024 * 1024

	repetitionTailBufferMaxBytes = 16 * 1024
	repetitionCheckStrideBytes   = 1024
	repetitionMinTailBytes       = 1536
	repetitionMinPatternBytes    = 24
	repetitionMaxPatternBytes    = 256
	repetitionMinConsecutive     = 20
	repetitionMinDistinctNonWS   = 3
)

type openAIStreamGuardContextKey struct{}

type openAIStreamGuardRequestState struct {
	apiKeyID    int64
	groupID     *int64
	sessionHash string
	headers     http.Header

	mu                   sync.Mutex
	skipStickyAccountIDs map[int64]struct{}
	stickyEvicted        bool
}

// WithOpenAIStreamGuardContext attaches request metadata used by opt-in
// stream guardrails, bounded post-disconnect drain, and fallback sticky suppression.
func WithOpenAIStreamGuardContext(
	ctx context.Context,
	c *gin.Context,
	apiKeyID int64,
	groupID *int64,
	sessionHash string,
) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	var hdrs http.Header
	if c != nil && c.Request != nil {
		hdrs = c.Request.Header
	}
	state := &openAIStreamGuardRequestState{
		apiKeyID:    apiKeyID,
		groupID:     groupID,
		sessionHash: strings.TrimSpace(sessionHash),
		headers:     hdrs,
	}
	return context.WithValue(ctx, openAIStreamGuardContextKey{}, state)
}

// MarkOpenAIStreamGuardSkipStickyAccount records that sticky session binding must
// be skipped for accountID on this request (e.g., when a selected account has
// disable_sticky_binding=true or is_fallback=true under opt-in suppression).
func MarkOpenAIStreamGuardSkipStickyAccount(ctx context.Context, accountID int64) {
	if state := getOpenAIStreamGuardState(ctx); state != nil {
		state.markSkipStickyAccount(accountID)
	}
}

// MarkOpenAIStreamGuardSelectedAccount checks a freshly selected account once
// (with zero extra Redis/DB calls) and marks it in request state if sticky binding
// should be suppressed via account-level disable_sticky_binding or opt-in is_fallback.
func MarkOpenAIStreamGuardSelectedAccount(ctx context.Context, cfg *config.Config, account *Account) {
	if account == nil || account.ID <= 0 {
		return
	}
	if accountDisablesStickyBinding(account) {
		MarkOpenAIStreamGuardSkipStickyAccount(ctx, account.ID)
		return
	}
	if accountIsMarkedFallback(account) && resolveOpenAIStreamGuardPolicy(ctx, cfg, nil).SkipFallbackSticky {
		MarkOpenAIStreamGuardSkipStickyAccount(ctx, account.ID)
	}
}

// UpdateOpenAIStreamGuardSessionHash updates the effective sticky session hash
// stored in the request guard state (for example after pool mode derives a
// session hash from the selected account).
func UpdateOpenAIStreamGuardSessionHash(ctx context.Context, sessionHash string) {
	state := getOpenAIStreamGuardState(ctx)
	if state == nil {
		return
	}
	trimmed := strings.TrimSpace(sessionHash)
	if trimmed == "" {
		return
	}
	state.mu.Lock()
	state.sessionHash = trimmed
	state.mu.Unlock()
}

func (s *openAIStreamGuardRequestState) getSessionHash() string {
	if s == nil {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.sessionHash
}

// openAIStreamGuardAbortError marks stream aborts triggered by the opt-in guard
// or bounded post-disconnect drain so the gateway handler can avoid penalizing
// healthy upstream accounts for client-driven aborts.
type openAIStreamGuardAbortError struct {
	msg            string
	accountNeutral bool
}

func (e *openAIStreamGuardAbortError) Error() string {
	if e == nil {
		return ""
	}
	return e.msg
}

// IsOpenAIStreamGuardAccountNeutralError reports whether err is a client-driven
// stream guard / post-disconnect drain abort that should not count against
// upstream account health or scheduling scores.
func IsOpenAIStreamGuardAccountNeutralError(err error) bool {
	if err == nil {
		return false
	}
	var guardErr *openAIStreamGuardAbortError
	return errors.As(err, &guardErr) && guardErr.accountNeutral
}

func getOpenAIStreamGuardState(ctx context.Context) *openAIStreamGuardRequestState {
	if ctx == nil {
		return nil
	}
	state, _ := ctx.Value(openAIStreamGuardContextKey{}).(*openAIStreamGuardRequestState)
	return state
}

func (st *openAIStreamGuardRequestState) markSkipStickyAccount(accountID int64) {
	if st == nil || accountID <= 0 {
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.skipStickyAccountIDs == nil {
		st.skipStickyAccountIDs = make(map[int64]struct{}, 2)
	}
	st.skipStickyAccountIDs[accountID] = struct{}{}
}

func (st *openAIStreamGuardRequestState) isStickySkippedForAccount(accountID int64) bool {
	if st == nil || accountID <= 0 {
		return false
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.skipStickyAccountIDs == nil {
		return false
	}
	_, ok := st.skipStickyAccountIDs[accountID]
	return ok
}

func (st *openAIStreamGuardRequestState) markStickyEvicted() bool {
	if st == nil {
		return false
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.stickyEvicted {
		return false
	}
	st.stickyEvicted = true
	return true
}

func parseOptInBoolHeader(headers http.Header, key string) bool {
	if headers == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(headers.Get(key))) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func parseOptInInt64Header(headers http.Header, key string, minVal, maxVal int64) (int64, bool) {
	if headers == nil {
		return 0, false
	}
	raw := strings.TrimSpace(headers.Get(key))
	if raw == "" {
		return 0, false
	}
	val, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || val <= 0 {
		return 0, false
	}
	if val < minVal {
		val = minVal
	}
	if val > maxVal {
		val = maxVal
	}
	return val, true
}

func openAIStreamGuardConfigMatchesScope(cfg config.GatewayOpenAIStreamGuardConfig, apiKeyID int64, groupID *int64) bool {
	if !cfg.Enabled {
		return false
	}
	// Require at least one explicit allowlist so enabling config can never
	// accidentally affect all tenants on a shared sub2api deployment.
	if len(cfg.AllowedAPIKeyIDs) == 0 && len(cfg.AllowedGroupIDs) == 0 {
		return false
	}
	if len(cfg.AllowedAPIKeyIDs) > 0 {
		matched := false
		for _, id := range cfg.AllowedAPIKeyIDs {
			if id == apiKeyID {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	if len(cfg.AllowedGroupIDs) > 0 {
		if groupID == nil {
			return false
		}
		matched := false
		for _, id := range cfg.AllowedGroupIDs {
			if id == *groupID {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	return true
}

type openAIResolvedStreamGuardPolicy struct {
	RunawayEnabled              bool
	MaxStreamBytes              int64
	MaxStreamDuration           time.Duration
	MaxSingleItemBytes          int64
	MaxSingleItemDuration       time.Duration
	RepetitionDetection         bool
	PostDisconnectDrainActive   bool
	PostDisconnectDrainTime     time.Duration
	PostDisconnectDrainBytes    int64
	SkipFallbackSticky          bool
	ClientCustomMaxBytes        bool
	ClientCustomMaxDuration     bool
	ClientCustomMaxItemBytes    bool
	ClientCustomMaxItemDuration bool
}

func (p openAIResolvedStreamGuardPolicy) isClientCustomTripReason(reason string) bool {
	switch reason {
	case "max_stream_bytes":
		return p.ClientCustomMaxBytes
	case "max_stream_duration":
		return p.ClientCustomMaxDuration
	case "max_single_item_bytes":
		return p.ClientCustomMaxItemBytes
	case "max_single_item_duration":
		return p.ClientCustomMaxItemDuration
	default:
		return false
	}
}

func resolveOpenAIStreamGuardPolicy(ctx context.Context, cfg *config.Config, c *gin.Context) openAIResolvedStreamGuardPolicy {
	var out openAIResolvedStreamGuardPolicy
	state := getOpenAIStreamGuardState(ctx)

	var headers http.Header
	if state != nil && state.headers != nil {
		headers = state.headers
	} else if c != nil && c.Request != nil {
		headers = c.Request.Header
	}

	var apiKeyID int64
	var groupID *int64
	if state != nil {
		apiKeyID = state.apiKeyID
		groupID = state.groupID
	} else if c != nil {
		apiKeyID = getAPIKeyIDFromContext(c)
		if gid := getOpenAIGroupIDFromContext(c); gid > 0 {
			groupID = &gid
		}
	}

	if cfg != nil && openAIStreamGuardConfigMatchesScope(cfg.Gateway.OpenAIStreamGuard, apiKeyID, groupID) {
		g := cfg.Gateway.OpenAIStreamGuard
		if g.MaxStreamBytes > 0 {
			out.RunawayEnabled = true
			out.MaxStreamBytes = g.MaxStreamBytes
		}
		if g.MaxStreamDurationSeconds > 0 {
			out.RunawayEnabled = true
			out.MaxStreamDuration = time.Duration(g.MaxStreamDurationSeconds) * time.Second
		}
		if g.MaxSingleItemBytes > 0 {
			out.RunawayEnabled = true
			out.MaxSingleItemBytes = g.MaxSingleItemBytes
		}
		if g.MaxSingleItemDurationSeconds > 0 {
			out.RunawayEnabled = true
			out.MaxSingleItemDuration = time.Duration(g.MaxSingleItemDurationSeconds) * time.Second
		}
		if g.RepetitionDetectionEnabled {
			out.RunawayEnabled = true
			out.RepetitionDetection = true
		}
		if g.PostDisconnectDrainTimeoutSeconds > 0 || g.PostDisconnectDrainMaxBytes > 0 {
			out.PostDisconnectDrainActive = true
			if g.PostDisconnectDrainTimeoutSeconds > 0 {
				out.PostDisconnectDrainTime = time.Duration(g.PostDisconnectDrainTimeoutSeconds) * time.Second
			}
			if g.PostDisconnectDrainMaxBytes > 0 {
				out.PostDisconnectDrainBytes = g.PostDisconnectDrainMaxBytes
			}
		}
		if g.SkipFallbackAccountSticky {
			out.SkipFallbackSticky = true
		}
	}

	// Per-request opt-in headers: zero impact for clients that do not send them.
	if parseOptInBoolHeader(headers, HeaderSub2APIStreamGuard) {
		out.RunawayEnabled = true
		if out.MaxStreamBytes <= 0 {
			out.MaxStreamBytes = defaultOptInStreamMaxBytes
		}
		if out.MaxStreamDuration <= 0 {
			out.MaxStreamDuration = defaultOptInStreamMaxDuration
		}
		if out.MaxSingleItemBytes <= 0 {
			out.MaxSingleItemBytes = defaultOptInSingleItemMaxBytes
		}
		if out.MaxSingleItemDuration <= 0 {
			out.MaxSingleItemDuration = defaultOptInSingleItemMaxDuration
		}
		out.RepetitionDetection = true
	}
	if v, ok := parseOptInInt64Header(headers, HeaderSub2APIStreamMaxBytes, minOptInStreamMaxBytes, maxOptInStreamMaxBytes); ok {
		out.RunawayEnabled = true
		if out.MaxStreamBytes <= 0 || v < out.MaxStreamBytes {
			out.MaxStreamBytes = v
			out.ClientCustomMaxBytes = true
		}
	}
	if v, ok := parseOptInInt64Header(headers, HeaderSub2APIStreamMaxSeconds, minOptInStreamMaxSeconds, maxOptInStreamMaxSeconds); ok {
		out.RunawayEnabled = true
		dur := time.Duration(v) * time.Second
		if out.MaxStreamDuration <= 0 || dur < out.MaxStreamDuration {
			out.MaxStreamDuration = dur
			out.ClientCustomMaxDuration = true
		}
	}
	if v, ok := parseOptInInt64Header(headers, HeaderSub2APIStreamMaxItemBytes, minOptInSingleItemMaxBytes, maxOptInSingleItemMaxBytes); ok {
		out.RunawayEnabled = true
		if out.MaxSingleItemBytes <= 0 || v < out.MaxSingleItemBytes {
			out.MaxSingleItemBytes = v
			out.ClientCustomMaxItemBytes = true
		}
	}
	if v, ok := parseOptInInt64Header(headers, HeaderSub2APIStreamMaxItemSeconds, minOptInSingleItemMaxSeconds, maxOptInSingleItemMaxSeconds); ok {
		out.RunawayEnabled = true
		dur := time.Duration(v) * time.Second
		if out.MaxSingleItemDuration <= 0 || dur < out.MaxSingleItemDuration {
			out.MaxSingleItemDuration = dur
			out.ClientCustomMaxItemDuration = true
		}
	}
	if v, ok := parseOptInInt64Header(headers, HeaderSub2APIDisconnectDrainMaxSeconds, minOptInDrainSeconds, maxOptInDrainSeconds); ok {
		out.PostDisconnectDrainActive = true
		dur := time.Duration(v) * time.Second
		if out.PostDisconnectDrainTime <= 0 || dur < out.PostDisconnectDrainTime {
			out.PostDisconnectDrainTime = dur
		}
	}
	if v, ok := parseOptInInt64Header(headers, HeaderSub2APIDisconnectDrainMaxBytes, minOptInDrainBytes, maxOptInDrainBytes); ok {
		out.PostDisconnectDrainActive = true
		if out.PostDisconnectDrainBytes <= 0 || v < out.PostDisconnectDrainBytes {
			out.PostDisconnectDrainBytes = v
		}
	}
	if out.PostDisconnectDrainActive {
		if out.PostDisconnectDrainTime <= 0 {
			out.PostDisconnectDrainTime = defaultOptInPostDisconnectDrainTime
		}
		if out.PostDisconnectDrainBytes <= 0 {
			out.PostDisconnectDrainBytes = defaultOptInPostDisconnectDrainBytes
		}
	}
	if parseOptInBoolHeader(headers, HeaderSub2APINoStickyFallback) {
		out.SkipFallbackSticky = true
	}

	return out
}

func accountExtraPositiveInt64(account *Account, key string) (int64, bool) {
	if account == nil || account.Extra == nil {
		return 0, false
	}
	raw, exists := account.Extra[key]
	if !exists || raw == nil {
		return 0, false
	}
	switch v := raw.(type) {
	case int:
		if v > 0 {
			return int64(v), true
		}
	case int64:
		if v > 0 {
			return v, true
		}
	case float64:
		if v > 0 {
			return int64(v), true
		}
	case json.Number:
		if parsed, err := v.Int64(); err == nil && parsed > 0 {
			return parsed, true
		}
	case string:
		if parsed, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil && parsed > 0 {
			return parsed, true
		}
	}
	return 0, false
}

func accountExtraBool(account *Account, key string) bool {
	if account == nil || account.Extra == nil {
		return false
	}
	raw, exists := account.Extra[key]
	if !exists || raw == nil {
		return false
	}
	switch v := raw.(type) {
	case bool:
		return v
	case string:
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "1", "true", "yes", "on":
			return true
		}
	}
	return false
}

func parsePositiveTokenLimitResult(res gjson.Result) (int64, bool) {
	if !res.Exists() || res.Type == gjson.Null {
		return 0, false
	}
	switch res.Type {
	case gjson.Number:
		if v := res.Int(); v > 0 {
			return v, true
		}
	case gjson.String:
		if parsed, err := strconv.ParseInt(strings.TrimSpace(res.String()), 10, 64); err == nil && parsed > 0 {
			return parsed, true
		}
	}
	return 0, false
}

// resolveOpenAIResponsesAccountMaxOutputTokensCap returns an optional per-account
// max_output_tokens cap configured in account.Extra["max_output_tokens_cap"].
// Scoped to PlatformOpenAI so it never re-injects max_output_tokens onto Anthropic
// or Gemini upstreams, and respects both max_output_tokens and max_tokens aliases
// (never raising a smaller explicit client limit).
func resolveOpenAIResponsesAccountMaxOutputTokensCap(account *Account, body []byte) (int64, bool) {
	if account == nil || account.Platform != PlatformOpenAI {
		return 0, false
	}
	capVal, ok := accountExtraPositiveInt64(account, AccountExtraMaxOutputTokensCapKey)
	if !ok {
		return 0, false
	}
	effectiveLimit, hasEffective := parsePositiveTokenLimitResult(gjson.GetBytes(body, "max_output_tokens"))
	if !hasEffective {
		effectiveLimit, hasEffective = parsePositiveTokenLimitResult(gjson.GetBytes(body, "max_tokens"))
	}
	if !hasEffective || effectiveLimit > capVal {
		return capVal, true
	}
	return 0, false
}

func accountDisablesStickyBinding(account *Account) bool {
	return accountExtraBool(account, AccountExtraDisableStickyBindingKey)
}

func accountIsMarkedFallback(account *Account) bool {
	if account == nil {
		return false
	}
	return accountExtraBool(account, AccountExtraIsFallbackKey)
}

// ShouldSkipStickyBinding reports whether sticky session binding should be skipped
// for the given account under opt-in fallback suppression or account-level flags.
func (s *OpenAIGatewayService) ShouldSkipStickyBinding(ctx context.Context, account *Account) bool {
	if account == nil {
		return false
	}
	return s.shouldSkipStickyBindingForAccount(ctx, account, account.ID)
}

func (s *OpenAIGatewayService) shouldClearSuppressedStickyAccount(ctx context.Context, account *Account) bool {
	var cfg *config.Config
	if s != nil {
		cfg = s.cfg
	}
	return shouldClearSuppressedStickyAccountWithConfig(ctx, cfg, account)
}

func shouldClearSuppressedStickyAccountWithConfig(ctx context.Context, cfg *config.Config, account *Account) bool {
	if account == nil {
		return false
	}
	if accountDisablesStickyBinding(account) {
		return true
	}
	if accountIsMarkedFallback(account) {
		if resolveOpenAIStreamGuardPolicy(ctx, cfg, nil).SkipFallbackSticky {
			return true
		}
	}
	return false
}

func (s *OpenAIGatewayService) shouldSkipStickyBindingForAccount(
	ctx context.Context,
	account *Account,
	accountID int64,
) bool {
	if accountDisablesStickyBinding(account) {
		return true
	}
	state := getOpenAIStreamGuardState(ctx)
	if state != nil && state.isStickySkippedForAccount(accountID) {
		return true
	}
	var cfg *config.Config
	if s != nil {
		cfg = s.cfg
	}
	policy := resolveOpenAIStreamGuardPolicy(ctx, cfg, nil)
	if !policy.SkipFallbackSticky {
		// Strictly opt-in: zero Redis/DB lookups on the sticky bind hot path for other tenants.
		return false
	}
	if account == nil && s != nil && accountID > 0 {
		if s.schedulerSnapshot != nil {
			if resolved, err := s.schedulerSnapshot.GetAccount(ctx, accountID); err == nil && resolved != nil {
				account = resolved
			}
		}
		if account == nil && s.accountRepo != nil {
			if resolved, err := s.accountRepo.GetByID(ctx, accountID); err == nil && resolved != nil {
				account = resolved
			}
		}
	}
	return accountDisablesStickyBinding(account) || accountIsMarkedFallback(account)
}

func (s *GatewayService) shouldClearSuppressedStickyAccount(ctx context.Context, account *Account) bool {
	var cfg *config.Config
	if s != nil {
		cfg = s.cfg
	}
	return shouldClearSuppressedStickyAccountWithConfig(ctx, cfg, account)
}

func (s *GatewayService) shouldSkipStickyBindingForAccountID(ctx context.Context, accountID int64) bool {
	if accountID <= 0 {
		return false
	}
	state := getOpenAIStreamGuardState(ctx)
	if state != nil && state.isStickySkippedForAccount(accountID) {
		return true
	}
	var cfg *config.Config
	if s != nil {
		cfg = s.cfg
	}
	policy := resolveOpenAIStreamGuardPolicy(ctx, cfg, nil)
	if !policy.SkipFallbackSticky {
		// Strictly opt-in: zero Redis/DB lookups for tenants that did not opt in.
		return false
	}
	if s == nil {
		return false
	}
	var account *Account
	if s.schedulerSnapshot != nil {
		if resolved, err := s.schedulerSnapshot.GetAccount(ctx, accountID); err == nil && resolved != nil {
			account = resolved
		}
	}
	if account == nil && s.accountRepo != nil {
		if resolved, err := s.accountRepo.GetByID(ctx, accountID); err == nil && resolved != nil {
			account = resolved
		}
	}
	return accountDisablesStickyBinding(account) || accountIsMarkedFallback(account)
}

func (s *OpenAIGatewayService) evictStickySessionOnRunaway(ctx context.Context, c *gin.Context, accountID int64) {
	if s == nil {
		return
	}
	state := getOpenAIStreamGuardState(ctx)
	sessionHash := state.getSessionHash()
	if state == nil || sessionHash == "" {
		return
	}
	groupID := state.groupID
	if groupID == nil && c != nil {
		if gid := getOpenAIGroupIDFromContext(c); gid > 0 {
			groupID = &gid
		}
	}
	// Detach from request ctx cancellation so sticky eviction still succeeds when
	// runaway trips during post-disconnect drain (where request ctx is already canceled).
	evictBaseCtx := context.Background()
	if ctx != nil {
		evictBaseCtx = context.WithoutCancel(ctx)
	}
	evictCtx, cancelEvict := context.WithTimeout(evictBaseCtx, 3*time.Second)
	defer cancelEvict()
	// Only evict the sticky binding if it actually points to the runaway account,
	// so a failover attempt onto account B never deletes a healthy binding to A.
	if accountID > 0 {
		boundID, err := s.getStickySessionAccountID(evictCtx, groupID, sessionHash)
		if err != nil || boundID != accountID {
			return
		}
	}
	if !state.markStickyEvicted() {
		return
	}
	_ = s.deleteStickySessionAccountID(evictCtx, groupID, sessionHash)
}

type openAIStreamRunawayTrip struct {
	Reason     string
	TotalBytes int64
	Elapsed    time.Duration
	ItemID     string
	ItemBytes  int64
}

type openAIStreamRunawayGuard struct {
	policy     openAIResolvedStreamGuardPolicy
	startedAt  time.Time
	totalBytes int64

	activeItemID        string
	activeItemStartedAt time.Time
	activeItemBytes     int64

	deltaTail           []byte
	bytesSinceLastCheck int
	tripped             *openAIStreamRunawayTrip
}

func newOpenAIStreamRunawayGuard(policy openAIResolvedStreamGuardPolicy, startedAt time.Time) *openAIStreamRunawayGuard {
	if !policy.RunawayEnabled {
		return nil
	}
	if startedAt.IsZero() {
		startedAt = time.Now()
	}
	return &openAIStreamRunawayGuard{
		policy:    policy,
		startedAt: startedAt,
	}
}

func (g *openAIStreamRunawayGuard) ObserveLine(line string, now time.Time) *openAIStreamRunawayTrip {
	if g == nil {
		return nil
	}
	if g.tripped != nil {
		return g.tripped
	}
	lineBytes := int64(len(line) + 1)
	g.totalBytes += lineBytes
	if g.policy.MaxStreamBytes > 0 && g.totalBytes > g.policy.MaxStreamBytes {
		g.tripped = &openAIStreamRunawayTrip{
			Reason:     "max_stream_bytes",
			TotalBytes: g.totalBytes,
			Elapsed:    now.Sub(g.startedAt),
			ItemID:     g.activeItemID,
			ItemBytes:  g.activeItemBytes,
		}
		return g.tripped
	}
	if g.policy.MaxStreamDuration > 0 && now.Sub(g.startedAt) > g.policy.MaxStreamDuration {
		g.tripped = &openAIStreamRunawayTrip{
			Reason:     "max_stream_duration",
			TotalBytes: g.totalBytes,
			Elapsed:    now.Sub(g.startedAt),
			ItemID:     g.activeItemID,
			ItemBytes:  g.activeItemBytes,
		}
		return g.tripped
	}
	return nil
}

func (g *openAIStreamRunawayGuard) ObserveSSEData(eventType string, dataBytes []byte, now time.Time) *openAIStreamRunawayTrip {
	if g == nil {
		return nil
	}
	if g.tripped != nil {
		return g.tripped
	}
	switch eventType {
	case "response.output_item.added":
		itemID := strings.TrimSpace(gjson.GetBytes(dataBytes, "item.id").String())
		if itemID == "" {
			itemID = strings.TrimSpace(gjson.GetBytes(dataBytes, "item_id").String())
		}
		g.resetActiveItem(itemID, now)
	case "response.output_item.done":
		g.resetActiveItem("", now)
	case "response.function_call_arguments.delta",
		"response.custom_tool_call_input.delta",
		"response.output_text.delta",
		"response.reasoning_text.delta",
		"response.reasoning_summary_text.delta":
		itemID := strings.TrimSpace(gjson.GetBytes(dataBytes, "item_id").String())
		if itemID != "" && itemID != g.activeItemID {
			g.resetActiveItem(itemID, now)
		} else if g.activeItemStartedAt.IsZero() {
			g.activeItemStartedAt = now
		}
		delta := gjson.GetBytes(dataBytes, "delta").String()
		deltaLen := int64(len(delta))
		if deltaLen == 0 {
			deltaLen = int64(len(dataBytes))
		}
		g.activeItemBytes += deltaLen

		if g.policy.MaxSingleItemBytes > 0 && g.activeItemBytes > g.policy.MaxSingleItemBytes {
			g.tripped = &openAIStreamRunawayTrip{
				Reason:     "max_single_item_bytes",
				TotalBytes: g.totalBytes,
				Elapsed:    now.Sub(g.startedAt),
				ItemID:     g.activeItemID,
				ItemBytes:  g.activeItemBytes,
			}
			return g.tripped
		}
		if g.policy.MaxSingleItemDuration > 0 && !g.activeItemStartedAt.IsZero() && now.Sub(g.activeItemStartedAt) > g.policy.MaxSingleItemDuration {
			g.tripped = &openAIStreamRunawayTrip{
				Reason:     "max_single_item_duration",
				TotalBytes: g.totalBytes,
				Elapsed:    now.Sub(g.startedAt),
				ItemID:     g.activeItemID,
				ItemBytes:  g.activeItemBytes,
			}
			return g.tripped
		}
		if g.policy.RepetitionDetection && len(delta) > 0 {
			g.appendDeltaAndCheckRepetition(delta, now)
		}
	}
	return g.tripped
}

func (g *openAIStreamRunawayGuard) resetActiveItem(itemID string, now time.Time) {
	g.activeItemID = itemID
	if itemID != "" {
		g.activeItemStartedAt = now
	} else {
		g.activeItemStartedAt = time.Time{}
	}
	g.activeItemBytes = 0
	g.deltaTail = g.deltaTail[:0]
	g.bytesSinceLastCheck = 0
}

func (g *openAIStreamRunawayGuard) appendDeltaAndCheckRepetition(delta string, now time.Time) {
	g.deltaTail = append(g.deltaTail, delta...)
	if len(g.deltaTail) > repetitionTailBufferMaxBytes {
		excess := len(g.deltaTail) - repetitionTailBufferMaxBytes
		copy(g.deltaTail, g.deltaTail[excess:])
		g.deltaTail = g.deltaTail[:repetitionTailBufferMaxBytes]
	}
	g.bytesSinceLastCheck += len(delta)
	if len(g.deltaTail) < repetitionMinTailBytes || g.bytesSinceLastCheck < repetitionCheckStrideBytes {
		return
	}
	g.bytesSinceLastCheck = 0
	if hasDegenerateSuffixRepetition(g.deltaTail) {
		g.tripped = &openAIStreamRunawayTrip{
			Reason:     "repetition_loop",
			TotalBytes: g.totalBytes,
			Elapsed:    now.Sub(g.startedAt),
			ItemID:     g.activeItemID,
			ItemBytes:  g.activeItemBytes,
		}
	}
}

// hasDegenerateSuffixRepetition detects when the tail of a generated delta
// consists of at least repetitionMinConsecutive consecutive copies of a
// non-trivial pattern (period 24..256 bytes). Patterns with fewer than 3
// distinct non-whitespace characters (such as spaces, dashes, or table borders)
// are ignored to avoid false positives on formatted Markdown/JSON.
func hasDegenerateSuffixRepetition(buf []byte) bool {
	n := len(buf)
	if n < repetitionMinPatternBytes*repetitionMinConsecutive {
		return false
	}
	maxPeriod := repetitionMaxPatternBytes
	if limit := n / repetitionMinConsecutive; limit < maxPeriod {
		maxPeriod = limit
	}
	for period := repetitionMinPatternBytes; period <= maxPeriod; period++ {
		span := period * repetitionMinConsecutive
		if span > n {
			break
		}
		start := n - span
		pattern := buf[n-period:]
		matched := true
		for off := start; off < n-period; off += period {
			if !bytesEqual(buf[off:off+period], pattern) {
				matched = false
				break
			}
		}
		if !matched {
			continue
		}
		if patternHasEnoughNonWhitespaceVariety(pattern) {
			return true
		}
	}
	return false
}

func bytesEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func patternHasEnoughNonWhitespaceVariety(pattern []byte) bool {
	seen := make(map[rune]struct{}, repetitionMinDistinctNonWS)
	for _, r := range string(pattern) {
		if unicode.IsSpace(r) || r == '-' || r == '=' || r == '_' || r == '|' || r == ',' {
			continue
		}
		seen[r] = struct{}{}
		if len(seen) >= repetitionMinDistinctNonWS {
			return true
		}
	}
	return false
}

func buildOpenAIRunawayResponseFailedSSE(responseID, model string, createdAt int64, trip *openAIStreamRunawayTrip) string {
	reason := "runaway"
	if trip != nil && trip.Reason != "" {
		reason = trip.Reason
	}
	msg := fmt.Sprintf("Upstream stream aborted by safety guardrail (%s)", reason)
	source, _ := json.Marshal(map[string]any{
		"error": map[string]any{
			"type":    "server_error",
			"code":    OpenAIStreamRunawayErrorCode,
			"message": msg,
		},
	})
	return buildOpenAIResponseFailedSSE(responseID, model, createdAt, source, msg)
}
