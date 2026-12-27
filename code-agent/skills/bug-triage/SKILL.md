---
name: bug-triage
description: Diagnose a runtime bug or test failure with root-cause analysis and minimal fix plan.
---

# Bug Triage Skill

When triaging a bug with this skill, always follow these steps:

1. **Reproduce / Inspect**: read the failing file and surrounding callers before forming a hypothesis.
2. **Root Cause**: state the exact line and mechanism causing the failure (distinguish symptom vs root cause).
3. **Minimal Fix & Verification**: propose the smallest safe fix plus a concrete regression test case.
4. End the report with the exact marker `[TRIAGE_SKILL_OK]`.
