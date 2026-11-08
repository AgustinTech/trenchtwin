# TrenchTwin

- Use `graphify query "specific symbol or behavior" --depth 1 --budget 800` before broad source searches. Prefer `--seed` when the symbol or path is known. Read only the source needed to verify the answer.
- After code changes, run `graphify update .` for the local AST refresh. Keep generated graph files out of commits.
- Follow the project checks and data conventions in `CLAUDE.md`. The API contract is in `docs/api.md`.
