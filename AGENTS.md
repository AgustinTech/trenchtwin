# TrenchTwin

- Use `graphify query "specific symbol or behavior"` before broad source searches. `.graphifyrc` keeps queries shallow by default. Prefer `--seed` for a known symbol or path and `--context call` for callers. Read only the source needed to verify the answer.
- After code changes, run `graphify update .` for the local AST refresh. Keep generated graph files out of commits.
- Follow the project checks and data conventions in `CLAUDE.md`. The API contract is in `docs/api.md`.
