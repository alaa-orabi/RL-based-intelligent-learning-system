"""Tutor agent: selects learning activities only; assessment timing belongs to Assessor."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json, math, os, random, tempfile
from pathlib import Path
from typing import Mapping
from src.common.constants import SKILL_IDS
from src.rl.adaptive import candidate_actions, preference_priority, fit_priority
from src.rl.policy import observation_state_key, _tie_break_priority
from src.simulator.actions import build_action_table
from src.simulator.observation import assert_no_hidden_information

SCHEMA = "tutor/1"
POLICY_SCHEMA = "tutor-policy/1"
TABLE = build_action_table()

@dataclass(frozen=True)
class TutorRewardConfig:
    mastery_gain: float = 8.0
    score: float = 2.0
    newly_completed: float = 1.5
    repetition: float = 0.75
    budget_cost: float = 0.10
    forced_decision: float = 0.0
    def __post_init__(self):
        for k,v in asdict(self).items():
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v): raise ValueError(f"{k} must be finite")
        if self.mastery_gain < 0 or self.score < 0 or self.newly_completed < 0 or self.repetition < 0 or self.budget_cost < 0 or self.forced_decision != 0: raise ValueError("invalid Tutor reward signs")


def tutor_observation(obs: dict, *, memory: dict | None = None) -> dict:
    assert_no_hidden_information(obs)
    skills={}
    for sid in SKILL_IDS:
        x=obs['skills'][sid]
        skills[sid]={'mastery_estimate':float(x['mastery_estimate']),'evidence_count':int(x['evidence_count'])}
    out={'schema':SCHEMA,'skills':skills,'mastery_threshold':float(obs['mastery_threshold']),
         'recent_scores':{s:list(obs.get('recent_scores',{}).get(s,[])[-2:]) for s in SKILL_IDS},
         'completed_lessons':list(obs.get('completed_lessons',[])), 'completed_exercises':list(obs.get('completed_exercises',[])),
         'exercise_visits':dict(obs.get('exercise_visits',{})), 'attempts_remaining':int(obs['attempts_remaining']),
         'pace':float(obs.get('pace',0.0)), 'preferences':dict(obs.get('preferences',{})),
         'eligible_actions':list(obs.get('eligible_actions',[])), 'learning_status':obs.get('learning_status','active'),
         'memory':dict(memory or {})}
    assert_no_hidden_information(out); return out


def _raw(obs):
    return tutor_observation(obs) if obs.get('schema') != SCHEMA else (assert_no_hidden_information(obs) or obs)

def tutor_actions(obs: dict) -> list[str]:
    s=_raw(obs)
    if s.get('learning_status')=='terminated' or s['attempts_remaining']<=0: return []
    # Existing adaptive candidate_actions is the authoritative rule-based mask.
    eligible=[a for a in s['eligible_actions'] if a in TABLE and TABLE[a]['action_type']!='final']
    if not eligible: return []
    # The shared candidate filter also enforces challenge/checkpoint/fresh-material priorities.
    proxy=dict(s); proxy['eligible_actions']=eligible
    return list(candidate_actions(proxy,TABLE,'full'))


def tutor_state_key(obs: dict, representation: str='baseline') -> str:
    s=_raw(obs)
    skills=s['skills']; ids=list(SKILL_IDS)
    m=[min(4,int(float(skills[x]['mastery_estimate'])*5)) for x in ids]
    ev=[min(3,int(skills[x]['evidence_count'])//3) for x in ids]
    base={'m':m,'ev':ev,'b':min(3,int(s['attempts_remaining'])//10),
          'll':[int(any(TABLE[a]['action_type']=='lesson' and TABLE[a]['skill_id']==sid and TABLE[a]['content_id'] not in s['completed_lessons'] for a in s['eligible_actions'] if a in TABLE)) for sid in ids],
          'rep':min(3,max(s['exercise_visits'].values(),default=0))}
    if representation in ('trend','rich','rich_trend'): base['trend']=[0 if not s['recent_scores'][x] else (-1 if s['recent_scores'][x][-1]<.5 else 1 if s['recent_scores'][x][-1]>=.8 else 0) for x in ids]
    if representation in ('uncertainty','rich','rich_uncertainty'): base['unc']=[min(4,int((float(skills[x]['mastery_estimate'])*(1-float(skills[x]['mastery_estimate']))/(int(skills[x]['evidence_count'])+3))*20)) for x in ids]
    if representation in ('difficulty','rich'): base['diff']=[min(3,int(abs((2 if skills[x]['mastery_estimate']>=.55 else 1)-(3 if s['recent_scores'][x] and min(s['recent_scores'][x])>=.8 else 1 if s['recent_scores'][x] and s['recent_scores'][x][-1]<.5 else 2)) )) for x in ids]
    return json.dumps(base,sort_keys=True,separators=(',',':'))


def tutor_feature_vector(obs: dict, representation: str='baseline') -> list[float]:
    s=_raw(obs); out=[]
    for sid in SKILL_IDS:
        x=s['skills'][sid]; m=float(x['mastery_estimate']); n=int(x['evidence_count'])
        out.extend([m,min(1,n/12), (s['recent_scores'][sid][-1]-s['recent_scores'][sid][0]) if len(s['recent_scores'][sid])>1 else 0.0])
        if representation in ('uncertainty','rich','rich_uncertainty'): out.append(m*(1-m)/(n+3))
        if representation in ('difficulty','rich'): out.append(abs((2 if m>=.55 else 1)-(3 if s['recent_scores'][sid] and min(s['recent_scores'][sid])>=.8 else 1 if s['recent_scores'][sid] and s['recent_scores'][sid][-1]<.5 else 2)))
    out.extend([min(1,s['attempts_remaining']/40),min(1,max(s['exercise_visits'].values(),default=0)/4),float(s['pace'])])
    return [float(x) for x in out]


def tutor_reward(transition: dict, config: TutorRewardConfig | None=None) -> float:
    c=config or TutorRewardConfig()
    if transition.get('forced',False): return 0.0
    sig=transition.get('signals',transition)
    mastery=sum(float(v) for v in sig.get('mastery_delta',{}).values())
    score=sig.get('score'); retake=bool(sig.get('is_retake',False))
    r=c.mastery_gain*mastery
    if score is not None and not retake: r+=c.score*float(score)
    if sig.get('newly_completed',False): r+=c.newly_completed
    r-=c.repetition*min(4,int(sig.get('prior_visits',0)))
    r-=c.budget_cost*int(sig.get('budget_cost',1))
    if not math.isfinite(r): raise ValueError('reward must be finite')
    return float(r)

class TutorPolicy:
    def __init__(self,q_values: Mapping[str,Mapping[str,float]],reward_config: TutorRewardConfig|None=None,training_metadata: Mapping|None=None,representation='baseline'):
        self.q_values={str(k):{str(a):float(v) for a,v in vals.items()} for k,vals in q_values.items()}
        if any(not math.isfinite(v) for row in self.q_values.values() for v in row.values()): raise ValueError('Q-values must be finite')
        self.reward_config=reward_config or TutorRewardConfig(); self.training_metadata=dict(training_metadata or {}); self.representation=representation
    def choose(self,obs:dict)->dict:
        s=_raw(obs); acts=tutor_actions(s)
        if not acts: return {'action':None,'forced':False,'mask_reason':'no_eligible_learning_action'}
        if len(acts)==1: return {'action':acts[0],'forced':True,'mask_reason':'only_one_action_survives_authoritative_mask'}
        key=tutor_state_key(s,self.representation); row=self.q_values.get(key,{})
        def rank(a):
            meta=TABLE[a]
            return (row.get(a,0.0),preference_priority(s,meta),_tie_break_priority(a,s,TABLE),fit_priority(a,s,TABLE) if self.representation=='baseline' else 0)
        chosen=max(acts,key=rank)
        return {'action':chosen,'forced':False,'mask_reason':None,'q_value':row.get(chosen,0.0),'state_key':key}
    def __call__(self,obs): return self.choose(obs)['action']
    def save(self,path):
        target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
        payload={'schema_version':POLICY_SCHEMA,'representation':self.representation,'reward_config':asdict(self.reward_config),'training_metadata':self.training_metadata,'q_values':self.q_values}
        fd,tmp=tempfile.mkstemp(prefix=target.name+'.',dir=target.parent)
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump(payload,f,sort_keys=True,indent=2); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        return target
    @classmethod
    def load(cls,path):
        p=json.loads(Path(path).read_text(encoding='utf-8'))
        found=p.get('schema_version')
        if found!=POLICY_SCHEMA:
            # The shared trainer writes schema_version 1.x policies with an 'action_table' and a
            # different state key; those cannot be read as a Tutor table.
            hint=(' This looks like a shared-trainer RL policy (schema_version %r, action_table present).' % found
                  if 'action_table' in p else '')
            raise ValueError(f"Unsupported Tutor policy schema: expected {POLICY_SCHEMA!r}, found {found!r}.{hint}")
        return cls(p['q_values'],TutorRewardConfig(**p['reward_config']),p.get('training_metadata',{}),p.get('representation','baseline'))

class FirstEligibleTutor:
    """Catalogue order: the first action the authoritative mask allows."""
    def __call__(self,obs):
        a=tutor_actions(obs); return a[0] if a else None
class MaskOrderTutor(FirstEligibleTutor):
    """Explicit name for the catalogue-order baseline (what RuleTutor used to do)."""
class RandomTutor:
    def __init__(self,seed=0): self.rng=random.Random(seed)
    def __call__(self,obs):
        a=tutor_actions(obs); return self.rng.choice(a) if a else None
class RuleTutor:
    """The existing adaptive rules with no learned table.

    Inside the authoritative mask it prefers the learner's stated format, then uncompleted
    content, then the difficulty that matches the public target - exactly the tie-break a
    TutorPolicy with an empty Q table uses. It never looks at hidden simulator state.
    """
    def __call__(self,obs):
        s=_raw(obs); acts=tutor_actions(s)
        if not acts:return None
        return max(acts,key=lambda a:(preference_priority(s,TABLE[a]),_tie_break_priority(a,s,TABLE),fit_priority(a,s,TABLE)))
    def choose(self,obs):
        s=_raw(obs); acts=tutor_actions(s)
        if not acts: return {'action':None,'forced':False,'mask_reason':'no_eligible_learning_action'}
        if len(acts)==1: return {'action':acts[0],'forced':True,'mask_reason':'only_one_action_survives_authoritative_mask'}
        return {'action':self(s),'forced':False,'mask_reason':None,'decision_source':'adaptive_rules'}
