"""Event memory service fusing BetaMem, LT-Mem, and SceneLM mechanisms (self-contained in new-system/261201-episode)."""
import math
from layers import MemoryLayers

DEFAULT_REID_WEIGHTS = (0.05, 0.20, 0.45, 0.15, 0.15)
DEFAULT_RETENTION_WEIGHTS = dict(alpha=0.35, beta=0.20, gamma=0.25, delta=0.20, lam=0.15, mu=0.10)

# Likelihood pairs (P(E_t | volatile), P(E_t | static)) for Bayesian volatility update
_VOLATILITY_LIKELIHOOD = {
    'NONE': (0.20, 0.85),
    'MOVE': (0.85, 0.15),
    'APPEAR': (0.70, 0.30),
    'DISAPPEAR': (0.80, 0.20),
    'RE-APPEAR': (0.75, 0.25),
}


def update_volatility(v_prev, event_label, eps=1e-3):
    """LT-Mem Eq. (2) Bayesian evidence accumulation for entity volatility V_t in [eps, 1-eps]."""
    if not isinstance(v_prev, (int, float)) or not (0.0 <= v_prev <= 1.0):
        raise ValueError('v_prev must be in [0, 1]')
    if event_label not in _VOLATILITY_LIKELIHOOD:
        raise ValueError('unsupported event_label: ' + str(event_label))
    v = min(1.0 - eps, max(eps, float(v_prev)))
    p_vol, p_stat = _VOLATILITY_LIKELIHOOD[event_label]
    p_pos = p_vol * v
    p_neg = p_stat * (1.0 - v)
    v_next = p_pos / (p_pos + p_neg)
    return round(min(1.0 - eps, max(eps, v_next)), 6)


def check_structural_integrity(anchor_drifts_m, tau_align_m=0.30):
    """LT-Mem Structural Integrity Check: trigger SESSION_HOLD when mean anchor drift exceeds tau_align_m."""
    if not anchor_drifts_m:
        return dict(passed=False, action='SESSION_HOLD', reason='no_matched_anchors',
                    mean_anchor_drift_m=None, tau_align_m=float(tau_align_m), anchor_count=0)
    drifts = [float(d) for d in anchor_drifts_m]
    if any((not math.isfinite(d)) or d < 0.0 for d in drifts):
        raise ValueError('anchor drifts must be finite non-negative meters')
    mean_drift = sum(drifts) / len(drifts)
    passed = mean_drift <= float(tau_align_m)
    return dict(
        passed=passed,
        action='PROCEED' if passed else 'SESSION_HOLD',
        reason='ok' if passed else 'anchor_drift_exceeds_threshold',
        mean_anchor_drift_m=round(mean_drift, 6),
        tau_align_m=float(tau_align_m),
        anchor_count=len(drifts),
    )


def reid_evidence_score(e1_spatial, e2_temporal, e3_feature, e4_motion, e5_occlusion, weights=DEFAULT_REID_WEIGHTS):
    """LT-Mem Table II weighted 5-cue cross-session re-identification confidence."""
    cues = (e1_spatial, e2_temporal, e3_feature, e4_motion, e5_occlusion)
    if len(weights) != 5 or abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError('weights must be 5 numbers summing to 1')
    if any(not (0.0 <= float(c) <= 1.0) for c in cues):
        raise ValueError('all evidence cues must lie in [0, 1]')
    return round(sum(float(c) * float(w) for c, w in zip(cues, weights)), 6)


def retention_utility(task_relevance, distinctiveness, conflict_value, review_value,
                      storage_cost, access_cost, weights=DEFAULT_RETENTION_WEIGHTS):
    """BetaMem Eq. (6) cost-utility score U_i for source retention tiering."""
    w = weights
    score = (w['alpha'] * task_relevance + w['beta'] * distinctiveness +
             w['gamma'] * conflict_value + w['delta'] * review_value -
             w['lam'] * storage_cost - w['mu'] * access_cost)
    return round(float(score), 6)


def select_retention_tier(utility_score, is_open_safety_event=False):
    """Map BetaMem utility score to concrete evidence retention tier."""
    if is_open_safety_event or utility_score >= 0.65:
        return 'full_rgbd'
    if utility_score >= 0.35:
        return 'crop'
    if utility_score >= 0.15:
        return 'degraded'
    return 'summary_only'


class EventMemoryService:
    """Eight-call agent-facing memory interface with LT-Mem Live/Delta/Meta routing."""

    def __init__(self, layers):
        self.layers = layers if isinstance(layers, MemoryLayers) else MemoryLayers(layers)
        self._feedback_traces = []

    def close(self):
        self.layers.close()

    def read_memory(self, mode='live', subject=None, as_of=None, limit=50):
        """Causal query router across Live (state), Delta (episode), and Meta (statistics) views."""
        if limit < 1:
            raise ValueError('limit must be >= 1')
        if mode == 'live':
            rows = self.layers.records('state', subject)
            if as_of is not None:
                rows = [r for r in rows if r['available'] <= as_of]
            latest = {}
            for r in rows:
                latest[(r['subject'], r['field'])] = r
            items = list(latest.values())[-limit:]
            return dict(mode='live', as_of=as_of, count=len(items), records=items)
        if mode == 'delta':
            rows = self.layers.records('episode', subject)
            if as_of is not None:
                rows = [r for r in rows if r['available'] <= as_of]
            items = rows[-limit:]
            return dict(mode='delta', as_of=as_of, count=len(items), records=items)
        if mode == 'meta':
            rows = self.layers.records('meta', subject)
            if as_of is not None:
                rows = [r for r in rows if r['available'] <= as_of]
            latest = {}
            for r in rows:
                latest[r['subject']] = r
            items = list(latest.values())[-limit:]
            return dict(mode='meta', as_of=as_of, count=len(items), records=items)
        raise ValueError('mode must be one of live, delta, meta')

    def read_evidence(self, source_id, budget_bytes=None):
        """Inspect source metadata and availability separately from structured memory retrieval."""
        src = self.layers.get(source_id)
        if src.get('kind') != 'source':
            raise ValueError('record is not a source')
        status = src.get('availability_status', 'retained')
        est_bytes = src.get('size_bytes')
        if budget_bytes is not None and est_bytes is not None and est_bytes > budget_bytes:
            return dict(source_id=source_id, availability_status='budget_exceeded',
                        retention_tier=src.get('retention_tier', 'unknown'),
                        size_bytes=est_bytes, locator=None)
        if status in {'deleted', 'restricted', 'offline'}:
            return dict(source_id=source_id, availability_status=status,
                        retention_tier=src.get('retention_tier', 'summary_only'),
                        locator=None)
        return dict(source_id=source_id, availability_status=status,
                    retention_tier=src.get('retention_tier', 'full_rgbd'),
                    capture_start=src['capture_start'], capture_end=src['capture_end'],
                    available=src['available'], locator=src['locator'])

    def write_observation(self, source_record):
        """Register an immutable observation/frame source record."""
        if source_record.get('kind') != 'source':
            raise ValueError('write_observation requires kind=source')
        return self.layers.append(source_record)

    def write_execution(self, episode, state=None):
        """Record an observed execution/action episode and optional atomic state update."""
        if state is not None:
            return self.layers.transition(episode, state)
        return self.layers.commit_standalone_episode(episode)

    def write_candidate(self, episode, state=None, meta=None):
        """Commit a validated change/zone/hold/gap candidate atomically."""
        if state is not None:
            return self.layers.commit_change_transition(episode, state, meta=meta)
        return self.layers.commit_standalone_episode(episode)

    def manage_retention(self, source_id, target_tier, reason, rule_version):
        """Evaluate retention tier transition without mutating immutable ledger history."""
        if target_tier not in {'full_rgbd', 'crop', 'degraded', 'summary_only'}:
            raise ValueError('unsupported target_tier')
        src = self.layers.get(source_id)
        if src.get('kind') != 'source':
            raise ValueError('manage_retention target must be kind=source')
        return dict(
            source_id=source_id,
            previous_tier=src.get('retention_tier', 'full_rgbd'),
            target_tier=target_tier,
            reason=reason,
            rule_version=rule_version,
            ledger_mutated=False,
        )

    def manage_conflict(self, decision, episode_record):
        """Append an audited conflict-resolution episode revision."""
        if decision not in {'merge', 'select', 'coexist', 'await_observation'}:
            raise ValueError('invalid conflict resolution decision')
        rec = dict(episode_record)
        rec['conflict_resolution'] = dict(rec.get('conflict_resolution') or {}, decision=decision)
        return self.layers.commit_standalone_episode(rec)

    def report_feedback(self, decision_id, outcome, source_ids, reviewer_id, notes=''):
        """Record a failure/correction trace for offline Policy RSI without mutating memory or rules."""
        for sid in source_ids:
            if self.layers.get(sid).get('kind') != 'source':
                raise ValueError('feedback source must be kind=source')
        trace = dict(
            trace_id='trace:' + str(len(self._feedback_traces) + 1),
            decision_id=decision_id,
            outcome=outcome,
            source_ids=list(source_ids),
            reviewer_id=reviewer_id,
            notes=notes,
            memory_mutated=False,
            policy_mutated=False,
        )
        self._feedback_traces.append(trace)
        return trace
