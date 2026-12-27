---
name: code-review
description: Perform a structured backend & safety code review on Python files.
---

# Code Review Skill

When reviewing code with this skill, always follow these 4 steps:

1. **Read the target file(s)** first using `read_file` (never guess code you haven't read).
2. **Check 3 dimensions**:
   - **Correctness & Edge Cases**: null/empty inputs, error handling, resource cleanup.
   - **Security & Boundaries**: path traversal, secret redaction, Fail-Closed defaults.
   - **Maintainability**: single responsibility, coupling, clear naming.
3. **Output format**:
   - List findings grouped by `[HIGH]`, `[MEDIUM]`, `[LOW]` with exact `file:line` references.
   - End the review with a one-line verdict and the exact marker `[REVIEW_SKILL_OK]`.
