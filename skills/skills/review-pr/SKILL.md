---
name: review-pr
description: Review a file with parallel specialist subagents, then ask before posting
argument-hint: <path>
---
Path: $ARGUMENTS

1. In ONE turn, make three Agent calls so they run in parallel:
   - subagent_type="correctness-reviewer"
   - subagent_type="security-reviewer"
   - subagent_type="test-reviewer"
   Each prompt must say "Review the file PATH" with the real path. The subagents cannot see this conversation.
2. Merge the three results into one short report with sections Correctness, Security, Tests.
   Remove duplicates. Do not invent findings.
3. HUMAN GATE: call PostComment(target=PATH, body=<the report>). A human will be asked to approve.
   If it is declined, say that nothing was posted and stop. Never post any other way.
