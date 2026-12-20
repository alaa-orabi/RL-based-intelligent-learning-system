"""Exact grouped-Shapley feature importance for the deployed Tutor policy (not causal).

The explanation is a *model* statement: how far the learned table's margin for the chosen
activity moves when one group of public learner features is reset to a declared baseline. It is
not a causal claim about learning, and it says nothing about the hidden simulator.

What is explained: the Q margin `Q(chosen) - max Q(other eligible)` under the authoritative Tutor
mask. A margin of zero means the learned table had no preference among the surviving actions and
the deterministic tie-break (or the mask) made the decision; those decisions are reported as such
instead of being given a meaningless attribution.
"""
from __future__ import annotations

import copy
import itertools
import math
import random
from statistics import mean

from src.agents.tutor import (
    TABLE, TutorPolicy, _raw, tutor_actions, tutor_state_key,
)
from src.rl.adaptive import fit_priority, preference_priority
from src.rl.policy import _tie_break_priority
from src.simulator.actions import build_action_table
from src.simulator.observation import assert_no_hidden_information

TABLE = build_action_table()
GROUPS = ('mastery', 'evidence', 'recent_trend', 'budget', 'repetition', 'prerequisites_lessons', 'preferences')
BASELINES = ('neutral', 'low_mastery')
CLAIM = ('These are model explanations under the declared interventions, not causal claims '
         'about learning, and they say nothing about the hidden simulator.')


def _baseline(obs, name):
    x = copy.deepcopy(obs)
    if name == 'neutral':
        for v in x['skills'].values():
            v['mastery_estimate'] = 0.5
            v['evidence_count'] = 0
        x['recent_scores'] = {k: [] for k in x['recent_scores']}
        x['attempts_remaining'] = 20
        x['exercise_visits'] = {}
        x['completed_lessons'] = []
        x['completed_exercises'] = []
        x['preferences'] = {}
    elif name == 'low_mastery':
        for v in x['skills'].values():
            v['mastery_estimate'] = 0.2
            v['evidence_count'] = 0
        x['recent_scores'] = {k: [] for k in x['recent_scores']}
        x['preferences'] = {}
    else:
        raise ValueError('baseline must be neutral or low_mastery')
    return x


def _intervene(obs, base, group):
    x = copy.deepcopy(obs)
    if group in ('mastery', 'evidence'):
        field = 'mastery_estimate' if group == 'mastery' else 'evidence_count'
        for sid in x['skills']:
            x['skills'][sid][field] = base['skills'][sid][field]
    elif group == 'recent_trend':
        x['recent_scores'] = copy.deepcopy(base['recent_scores'])
    elif group == 'budget':
        x['attempts_remaining'] = base['attempts_remaining']
    elif group == 'repetition':
        x['exercise_visits'] = copy.deepcopy(base['exercise_visits'])
    elif group == 'prerequisites_lessons':
        x['completed_lessons'] = list(base['completed_lessons'])
        x['completed_exercises'] = list(base['completed_exercises'])
    elif group == 'preferences':
        x['preferences'] = copy.deepcopy(base['preferences'])
    else:
        raise ValueError(f'Unknown feature group: {group}')
    return x


def _apply(obs, base, groups):
    """Reset every group in `groups` to the baseline values (groups touch disjoint fields).

    A targeted shallow copy: a full deepcopy of the observation dominates the cost of exact
    Shapley over 128 coalitions, and the intervened fields are the only ones that must be fresh.
    """
    groups = frozenset(groups)
    x = dict(base)
    x['skills'] = {sid: dict(values) for sid, values in base['skills'].items()}
    x['recent_scores'] = {sid: list(values) for sid, values in base['recent_scores'].items()}
    x['exercise_visits'] = dict(base['exercise_visits'])
    x['completed_lessons'] = list(base['completed_lessons'])
    x['completed_exercises'] = list(base['completed_exercises'])
    x['preferences'] = dict(base['preferences'])
    if 'mastery' in groups:
        for sid, values in x['skills'].items():
            values['mastery_estimate'] = obs['skills'][sid]['mastery_estimate']
    if 'evidence' in groups:
        for sid, values in x['skills'].items():
            values['evidence_count'] = obs['skills'][sid]['evidence_count']
    if 'recent_trend' in groups:
        x['recent_scores'] = {sid: list(values) for sid, values in obs['recent_scores'].items()}
    if 'budget' in groups:
        x['attempts_remaining'] = obs['attempts_remaining']
    if 'repetition' in groups:
        x['exercise_visits'] = dict(obs['exercise_visits'])
    if 'prerequisites_lessons' in groups:
        x['completed_lessons'] = list(obs['completed_lessons'])
        x['completed_exercises'] = list(obs['completed_exercises'])
    if 'preferences' in groups:
        x['preferences'] = dict(obs['preferences'])
    return x


def neutralize(obs, group, baseline='neutral'):
    """Public observation with one feature group reset to the declared baseline."""
    s = _raw(obs)
    return _intervene(s, _baseline(s, baseline), group)


def _value(obs, action, policy):
    """Explained quantity: the chosen action's Q margin over the best other eligible action."""
    acts = tutor_actions(obs)
    if not acts or action not in acts:
        return 0.0
    key = tutor_state_key(obs, policy.representation)
    row = policy.q_values.get(key, {})
    vals = sorted((row.get(a, 0.0) for a in acts), reverse=True)
    return float(row.get(action, 0.0) - (vals[1] if len(vals) > 1 else 0.0))


def decision_margin(obs, action, policy):
    return _value(_raw(obs), action, policy)


def _mask(obs):
    s = _raw(obs)
    return [a for a in s['eligible_actions'] if a in TABLE and TABLE[a]['action_type'] != 'final']


def _rank_components(action, s, representation):
    return {'preference': preference_priority(s, TABLE[action]),
            'uncompleted_content': _tie_break_priority(action, s, TABLE),
            'difficulty_fit': fit_priority(action, s, TABLE) if representation == 'baseline' else 0}


def decision_diagnostics(obs, action, policy):
    """Where the decision came from: the mask, the learned values, or the deterministic tie-break."""
    s = _raw(obs)
    acts = tutor_actions(s)
    before_mask = _mask(s)
    key = tutor_state_key(s, policy.representation)
    row = policy.q_values.get(key, {})
    q = {a: row.get(a, 0.0) for a in acts}
    out = {'mask_actions': list(acts), 'eligible_before_mask': before_mask,
           'mask_narrowed': len(acts) < len(before_mask),
           'mask_removed_actions': [a for a in before_mask if a not in acts],
           'state_key': key, 'q_values': q, 'tried_actions': [a for a in acts if a in row],
           'untried_actions': [a for a in acts if a not in row],
           'mask_removed_best_q_action': False, 'tie_break': None}
    if len(acts) < 2:
        out.update(decision_source='mask_only_one_action', tie_break=None)
        return out
    best_before = max((row.get(a, 0.0) for a in before_mask), default=0.0)
    out['mask_removed_best_q_action'] = bool(
        out['mask_narrowed'] and max(q.values()) < best_before)
    best = max(q.values())
    winners = [a for a in acts if q[a] == best]
    if len(winners) == 1:
        out['decision_source'] = 'mask_removed_higher_q_action' if out['mask_removed_best_q_action'] else 'learned_q_value'
        return out
    if action not in winners:
        # Should not happen with a deterministic greedy policy; keep the diagnosis honest.
        out['decision_source'] = 'outside_greedy_set'
        return out
    components = {a: _rank_components(a, s, policy.representation) for a in winners}
    decided_by = 'catalogue_order'
    for name in ('preference', 'uncompleted_content', 'difficulty_fit'):
        mine = components[action][name]
        if all(mine > other[name] for a, other in components.items() if a != action):
            decided_by = name
            break
    untried = all(a not in row for a in winners)
    out['decision_source'] = ('mask_removed_higher_q_action' if out['mask_removed_best_q_action']
                              else 'untried_default_tie_break' if untried else 'deterministic_tie_break')
    out['tie_break'] = {'tied_actions': winners, 'tied_value': best, 'decided_by': decided_by,
                        'components': {a: components[a] for a in winners}}
    return out


def _activity_name(action):
    meta = TABLE.get(action)
    if not meta:
        return str(action)
    return meta.get('title') or action


def explain_tutor_decision(obs, action, policy, *, baselines=BASELINES):
    """Grouped Shapley attributions for one Tutor decision, with the decision source made explicit."""
    s = _raw(obs)
    assert_no_hidden_information(s)
    acts = tutor_actions(s)
    diag = decision_diagnostics(s, action, policy)
    if len(acts) == 1:
        out = {'schema': 'tutor-xai/1', 'decision': action, 'decision_source': 'mask_only_one_action',
               'forced': True, 'mask_reason': 'only_one_action_survives_authoritative_mask',
               'mask_actions': list(acts), 'eligible_before_mask': diag['eligible_before_mask'],
               'mask_narrowed': diag['mask_narrowed'], 'attributions': {}, 'baselines': {},
               'ablation': {}, 'top_features': [], 'margin': 0.0, 'attribution_applicable': False,
               'sparsity_warning': False, 'sparsity_sentence': None, 'claim': CLAIM,
               'educator_summary': (
                   f'{_activity_name(action)} was the only eligible learning activity, so the learning '
                   f'rules decided this step and the learned table was not consulted. '
                   f'No feature attribution applies.')}
        assert_no_hidden_information(out)
        return out
    if action not in acts:
        raise ValueError('chosen action is not eligible under Tutor mask')
    results = {}
    for bname in baselines:
        base = _baseline(s, bname)
        cache = {}

        def coalition_value(groups, _base=base, _cache=cache):
            key = frozenset(groups)
            if key not in _cache:
                _cache[key] = _value(_apply(s, _base, key), action, policy)
            return _cache[key]

        n = len(GROUPS)
        phi = {g: 0.0 for g in GROUPS}
        for g in GROUPS:
            others = [z for z in GROUPS if z != g]
            for r in range(n):
                weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                for subset in itertools.combinations(others, r):
                    phi[g] += weight * (coalition_value(set(subset) | {g}) - coalition_value(subset))
        full = coalition_value(GROUPS)
        baseline_value = coalition_value(())
        results[bname] = {'baseline_value': baseline_value, 'full_value': full,
                          'value_difference': full - baseline_value, 'shapley': phi,
                          'coalitions_evaluated': len(cache),
                          'efficiency_residual': sum(phi.values()) - (full - baseline_value)}
    primary = results[baselines[0]]['shapley']
    neutral_base = _baseline(s, baselines[0])
    ablation = {g: results[baselines[0]]['full_value'] - _value(_intervene(s, neutral_base, g), action, policy)
                for g in GROUPS}
    ranked = sorted(primary, key=lambda k: (-abs(primary[k]), k))
    top = ranked[:2]
    margin = results[baselines[0]]['value_difference']
    untried = action not in diag['q_values'] or action in diag['untried_actions']
    applicable = diag['decision_source'] == 'learned_q_value' and abs(margin) > 1e-12
    source = diag['decision_source']
    if source == 'learned_q_value':
        lead = (f'The Tutor selected {_activity_name(action)} because the learned values favour it in '
                f'this state (margin {margin:+.3f} over the next eligible activity)')
    elif source == 'mask_removed_higher_q_action':
        lead = (f'The learning rules restricted the eligible activities before the table was read, and '
                f'{_activity_name(action)} was the best of the remaining ones')
    elif source == 'untried_default_tie_break':
        lead = (f'No eligible activity had a learned value here, so all of them scored zero and the '
                f'deterministic rule chose {_activity_name(action)}')
    elif source == 'deterministic_tie_break':
        lead = (f'The learned values tied, so the deterministic rule chose {_activity_name(action)}')
    else:
        lead = f'The Tutor selected {_activity_name(action)}'
    factors = f'; the strongest model signals were {top[0]} and {top[1]}' if applicable else ''
    summary = f'{lead}{factors}. These are model explanations, not causal claims.'
    out = {'schema': 'tutor-xai/1', 'decision': action, 'decision_source': source, 'forced': False,
           'mask_reason': None, 'mask_actions': list(acts), 'eligible_before_mask': diag['eligible_before_mask'],
           'mask_narrowed': diag['mask_narrowed'], 'mask_removed_actions': diag['mask_removed_actions'],
           'q_values': diag['q_values'], 'tie_break': diag['tie_break'],
           'attributions': primary, 'baselines': results, 'ablation': ablation,
           'top_features': top, 'margin': margin, 'attribution_applicable': applicable,
           'sparsity_warning': untried,
           'sparsity_sentence': (f'{_activity_name(action)} has no learned value in this state; its default '
                                 f'zero may have affected the choice.' if untried else None),
           'claim': CLAIM, 'educator_summary': summary}
    assert_no_hidden_information(out)
    return out


# ---------------------------------------------------------------- validation helpers

def stability_check(obs, action, policy, delta=1e-9, explanation=None):
    """Perturb every mastery estimate by delta and ask for the same decision and top feature."""
    s = _raw(obs)
    near = copy.deepcopy(s)
    for sid in near['skills']:
        m = float(near['skills'][sid]['mastery_estimate'])
        near['skills'][sid]['mastery_estimate'] = m + delta if m + delta <= 1.0 else m - delta
    decision = policy.choose(near) if hasattr(policy, 'choose') else None
    if decision is None:
        return {'comparable': False, 'reason': 'policy has no choose()'}
    if decision.get('forced'):
        return {'comparable': False, 'reason': 'perturbed state became forced'}
    other_action = decision['action']
    first = explanation or explain_tutor_decision(s, action, policy, baselines=('neutral',))
    other = explain_tutor_decision(near, other_action, policy, baselines=('neutral',))
    a_top = first['top_features'][0] if first['top_features'] else None
    b_top = other['top_features'][0] if other['top_features'] else None
    a_sign = math.copysign(1.0, first['attributions'].get(a_top, 0.0)) if a_top else 0.0
    b_sign = math.copysign(1.0, other['attributions'].get(a_top, 0.0)) if a_top else 0.0
    return {'comparable': True, 'same_action': other_action == action, 'same_top_feature': a_top == b_top,
            'same_sign': a_sign == b_sign, 'top_feature': a_top,
            'applicable': bool(first['attribution_applicable']),
            'stable': other_action == action and a_top == b_top and a_sign == b_sign}


def faithfulness_check(obs, action, policy, rng, explanation=None, baseline='neutral'):
    """Does neutralizing the top-ranked group move the margin more than neutralizing a random group?"""
    s = _raw(obs)
    first = explanation or explain_tutor_decision(s, action, policy)
    if not first['attribution_applicable'] or not first['top_features']:
        return None
    full = _value(s, action, policy)
    top = first['top_features'][0]
    others = [g for g in GROUPS if g != top]
    random_group = rng.choice(others)
    top_reduction = full - _value(neutralize(s, top, baseline), action, policy)
    random_reduction = full - _value(neutralize(s, random_group, baseline), action, policy)
    return {'top_group': top, 'random_group': random_group, 'full_margin': full,
            'top_reduction': top_reduction, 'random_reduction': random_reduction,
            'top_wins': top_reduction > random_reduction}


def randomized_table(policy, seed=0):
    """Sanity check artefact: the same rows with their Q values shuffled across cells."""
    values = [v for key in sorted(policy.q_values) for v in policy.q_values[key].values()]
    rng = random.Random(seed)
    rng.shuffle(values)
    shuffled, cursor = {}, 0
    for key in sorted(policy.q_values):
        shuffled[key] = {}
        for action in sorted(policy.q_values[key]):
            shuffled[key][action] = values[cursor]
            cursor += 1
    return TutorPolicy(shuffled, policy.reward_config,
                       dict(policy.training_metadata, randomized='shuffled_q_values', shuffle_seed=seed),
                       policy.representation)


def randomization_check(obs, action, policy, randomized, explanation=None):
    """Do attributions change materially when the table's values are shuffled?"""
    s = _raw(obs)
    first = explanation or explain_tutor_decision(s, action, policy, baselines=('neutral',))
    other = explain_tutor_decision(s, action, randomized, baselines=('neutral',))
    groups = list(GROUPS)
    delta = sum(abs(first['attributions'][g] - other['attributions'][g]) for g in groups)
    scale = sum(abs(first['attributions'][g]) for g in groups)
    top_first = first['top_features'][0] if first['top_features'] else None
    top_other = other['top_features'][0] if other['top_features'] else None
    return {'applicable': bool(first['attribution_applicable']),
            'attribution_l1_change': delta,
            'attribution_l1_relative': (delta / scale) if scale else None,
            'top_feature_changed': top_first != top_other,
            'margin_changed': first['margin'] != other['margin'],
            'source_changed': first['decision_source'] != other['decision_source']}


def global_importance(explanations):
    """Mean |attribution| per feature group over already computed explanations."""
    per = {g: [] for g in GROUPS}
    used = 0
    for item in explanations:
        if item['forced'] or not item['attribution_applicable']:
            continue
        used += 1
        for g in GROUPS:
            per[g].append(abs(item['attributions'][g]))
    return {g: (mean(v) if v else 0.0) for g, v in per.items()}, used
