# Decisions for team confirmation

All defaults below are active in the delivered local teaching prototype. The confirmation column records who can approve or change them.

| Decision | Options considered | Default and reason | Effect | Needs confirmation from |
|---|---|---|---|---|
| Prerequisites | Flat, staged, educator-defined graph | Start with Variables → Conditionals → Loops; Loops also lists Variables explicitly. | Teachers can change the acyclic graph, learning objective and mastery cut-off. Initial map is unconfirmed. | Curriculum lead / educator |
| Budget | Unlimited or capped; stop or offer assessment | 60 counted learning attempts; official final stays available if unlocked, otherwise one exit evaluation. | Exit scores inform feedback and never confer course completion. | Project owner |
| Exercise requirement | All 12 or a minimum | Nine lessons and two distinct ordinary exercises per skill unlock the final. | Additional exercises, checkpoints and challenges are recommended according to evidence; these extra forms do not count toward the minimum. | Assessment lead |
| EX003 | Move to LES003 or keep LES002 | Keep Boolean Values with Data Types (LES002); LES003 teaches type conversion. | Existing saved IDs and curriculum mappings continue to work. | Content lead |
| Attempt IDs | Sequential file locking or UUID4 | Live submissions allocate UUID4 encoded in decimal to preserve the accepted ATT-ID grammar. | Concurrent callers do not reuse a number. Isolated simulated trajectories retain deterministic local numbering for exact replay. | Platform lead |
| Policy interface | Raw record or a safe observation | Both policies consume a whitelisted observation and return an eligible action ID. The application uses app.student_flow.next_recommendation(state, policy, goals). | The shared adapter applies educator constraints and canonical eligibility before returning an activity. | RL / integration leads |
| Feedback | Reveal answer keys or restrict feedback | Private scoring may check persisted answers. Student practice/diagnostic views show mastery and correctness; final feedback is aggregate-only. | Answer keys and item rationales are withheld from student views and exports. | Assessment lead |
| Revision | Paid tracked action or passive review | Review reopens a completed lesson for free alongside a recommended activity. | Reading alone supplies no mastery evidence or reward. The next scored action measures learning. | Educator |
| Engagement | Discard uniform answers or flag them | Flag blank sets and identical nonblank answers on multi-item forms for review. | No change to scores or evidence; identical responses can be legitimate. | Educator |
