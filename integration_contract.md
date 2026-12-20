# Integration contract v1.3.0

## Public API and migration

Import the original public functions from `src.api`. The release retains all 27 callable exports and adds `export_learner_data(state)` and `delete_learner_data(learner_id, directory)`. Internal scoring records are privileged. Render forms with `get_assessment_questions(id, student_view=True)`. Student code and code-trace responses are treated as data.

The original [v1.2 contract](docs/phase1/integration_contract.md) documents the unchanged fields and call signatures. Existing v1.2 records are accepted and upgraded without reconstructing historical mastery. UUID4 decimal suffixes fit the existing ATT-{learner}-{digits} grammar. Old sequential IDs remain valid. A single private simulator episode uses deterministic local IDs. A revision check and SQLite writer lock protect live JSON replacements. A stale edit must reload the learner before it is retried.

## Curriculum and admission

| Action | Content and policy ID | Admission | Cost | Evidence |
|---|---|---|---:|---|
| Diagnostic | DIAG001 | At entry, once | 0 | One Bernoulli observation per scored item. The existing point-weighted diagnostic percentage is retained separately. |
| Lesson | LESxxx / ACT-L-LESxxx | All configured prerequisite skills have evidenced mastery at or above the configured threshold | 1 | Reading alone supplies none |
| Review | Reopen a completed LESxxx | Completed lesson, displayed alongside a remediation recommendation | 0 | None |
| Ordinary exercise | EXxxx / ACT-E-EXxxx | Linked lesson completed; retakes allowed | 1 per submitted PRACxxx item | One update per scored practice item |
| Single practice question | PRACxxx / ACT-P-PRACxxx | Same linked lesson, optional simulator action granularity | 1 | One item |
| Checkpoint | CP001 to CP003 | Linked lesson, current prerequisites and two scored ordinary practice submissions in its skill; one form per skill | 1 per form | Two distinct, equally weighted items. Checkpoint measurement gives no hidden learning gain. |
| Challenge | CH001 to CH003 | Linked lesson, current prerequisites, mastery at cutoff and at least four evidence observations; one form per skill | 1 per form | Two distinct items. The simulator applies one ordinary practice gain for the whole challenge. |
| Final | FINAL001 | All nine lessons plus two distinct ordinary exercises in each skill, or an exit evaluation after budget exhaustion | 0 | Overall and per-skill aggregate feedback. One final only. Exit mode cannot grant course completion. |

All learning actions share the 60-attempt ceiling. An exercise can stop between practice questions at the ceiling. A completed or budget-ended learner cannot generate new scored learning attempts outside the applicable final rule. Challenge and checkpoint items are disjoint from all three original banks. Configurable objectives, graph, threshold and confirmation live in `data/curriculum/settings.json`; the supplied content bank retains its original reference map. The Beta prior is (1,1). A legacy diagnostic payload without item-level results supplies a single observation per skill. Prior mean 0.5 with no observations appears as **Not yet assessed**.

## State and decision interface

Use `app.student_flow.next_recommendation(state, policy, goal_skill_ids=None)` for guided work. Internally the policy returns one action ID from a whitelisted observation. Observations contain public estimates, evidence counts, curriculum metadata, recent outcomes, remaining attempts, past exposures and pace. Hidden mastery, demographics, item keys and final item results are excluded. `recommend_next_activity` remains the low-level adapter. Educator blocks, pins and remediation operate on canonical eligible actions only. Pins expire after the targeted activity is attempted. Skill remediation expires after new scored evidence in that skill. Blocks persist until guidance is cleared. An unavailable pin stays pending. The final or exit evaluation cannot be blocked.

The recommendation includes its ID, title, skill, reason codes, one sentence of explanation, the numerical evidence behind it, an optional free-review lesson and up to three educationally eligible alternatives. If eligibility or educator guidance leaves no action, the adapter returns `None`. Canonical final eligibility is completion-based. The full recommendation policy additionally prefers sufficient evidence in every skill until the budget leaves only the final.

The optional `onboarding="default"` path creates no diagnostic result. Optional `goals` and `preferences` store enumerated values. Practice/reading and quick/steady preferences break equal Q values within the allowed set. Pace displayed in the explanation measures budgeted attempts divided by distinct completed learning activities. The default settings reproduce the study's neutral preferences.

## Storage and visibility

| Stored group | Fields and purpose |
|---|---|
| Learner | Pseudonymous code, curriculum/schema, goal skill IDs, onboarding and closed-choice pace/format; no account or contact fields |
| Progress | Per-skill alpha, beta, mean, evidence count and status; completion lists; activity history, timestamps, final status and budget |
| Attempt | Activity and assessment IDs, attempt ID, timestamp/status, bounded answers, per-skill score, available mastery snapshot and optional response-pattern flag |
| Verified submission | Link to the attempt, bounded answers, scores, per-item correctness and points used by local scoring, persisted flag and timestamp |
| Educator | Pseudonymous educator code, action, target, controlled reason, timestamp and attempt index |
| System | JSON revision and persistence metadata. SQLite coordinates writes without learner rows. |

The application generates learner codes. Free-form responses that do not parse as bounded course inputs are stored as a generic incorrect response. The local research simulator and item bank are private inputs. Student question and feedback screens omit answer keys and item rationales. Student exports include progress, preferences and educator guidance. Final feedback and exports contain aggregate skill or overall scores. The institutional view releases cohort statistics with a minimum of five distinct contributors, including per-item and per-activity checks. Item-rest discrimination is withheld for insufficient variance.

Runtime learner records belong in `.runtime/learner_states/` or the `PLS_DEMO_STATE_DIR` override. Erasure removes the saved record and its embedded audit, answers and progress. Built-in fictional templates and already exported files are independent. The app is a single-operator local demonstration. Deployment with real learners requires identity verification, role separation, access controls and an agreed retention policy.
