# Contributing, GitFlow & Multi-Agent Workflow

This repository follows **GitFlow** and **Conventional Commits v1.0.0** with strict file-ownership boundaries so multiple agents or developers can work concurrently without merge conflicts.

## 1. GitFlow Branching Strategy

| Branch Pattern | Base Branch | Merges Into | Purpose |
| :--- | :--- | :--- | :--- |
| `main` | — | — | Production / release-ready snapshots only (tagged `vX.Y.Z`). Direct commits blocked by `.githooks/pre-commit`. |
| `develop` | `main` | `release/*` | Integration branch for completed tickets. All feature branches start here. |
| `feature/tkt-XX-<slug>` | `develop` | `develop` (`--no-ff`) | One branch per ticket in `Tickets/`. Delete after merge. |
| `release/vX.Y.Z` | `develop` | `main` (tagged) & `develop` | Final QA, paper freeze, README polish, and submission packaging. |
| `hotfix/<slug>` | `main` | `main` (tagged) & `develop` | Emergency fixes discovered after a release tag. |

### Standard Ticket Lifecycle

```powershell
# 1. Start a ticket from an up-to-date develop branch
git checkout develop
git checkout -b feature/tkt-01-depth-estimation

# 2. Work ONLY inside the paths listed under "Owned Paths" in the ticket file
# 3. Commit incrementally using Conventional Commits
git add <owned-files>
git commit -m "feat(depth): implement Depth Anything V2 wrapper and cache"

# 4. Run your ticket's test suite before merging
py -3.12 -m pytest Source_Code/tests/test_depth.py

# 5. Merge back into develop preserving GitFlow history
git checkout develop
git merge --no-ff feature/tkt-01-depth-estimation -m "Merge branch 'feature/tkt-01-depth-estimation' into develop"
git branch -d feature/tkt-01-depth-estimation
```

## 2. Conventional Commits Rules

Enforced automatically by `.githooks/commit-msg` (configured via `git config core.hooksPath .githooks`).

Format:
```text
<type>(<scope>): <imperative summary>
```

- **Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`
- **Scopes**: `repo`, `contracts`, `depth`, `optics`, `baselines`, `bokeh`, `assets`, `pipeline`, `eval`, `ui`, `results`, `demo`, `paper`, `release`

Examples:
- `feat(bokeh): implement occlusion-aware layered depth-of-field compositor`
- `perf(bokeh): vectorize circular disk kernel gather in PyTorch`
- `test(eval): add boundary halo bleeding index regression tests`
- `docs(paper): draft methodology section and thin-lens CoC equations`

## 3. Multi-Agent Zero-Conflict Rules

1. **Read your ticket (`Tickets/TKT-XX-*.md`) completely** before touching any file.
2. **Strict Write Ownership**: Only create or modify files under your ticket's `Owned Paths (Write)`. Never edit another ticket's files or shared contracts unless explicitly authorized in a dedicated integration ticket.
3. **Immutable Wave-0 Contracts**: `Source_Code/refocus/types.py`, `Source_Code/refocus/interfaces.py`, `Source_Code/refocus/config.py`, and `Source_Code/requirements.txt` are pre-seeded on `develop` so all Wave 1 agents can code and test independently without touching shared files.
4. **Wave Synchronization**: All tickets inside a wave can execute simultaneously in separate worktrees or sequentially on separate `feature/*` branches. Wait until all prerequisite tickets in the prior wave are merged into `develop` before starting the next wave.
5. **Isolated Unit Tests**: Every ticket writes its own dedicated `Source_Code/tests/test_<module>.py` file and passes `pytest` using offline mocks when GPU/model downloads are unnecessary.
6. **Git Worktrees for True Parallel Agents** (optional, zero working-tree collision):
   ```powershell
   git worktree add ../wt-tkt-01 -b feature/tkt-01-depth-estimation develop
   git worktree add ../wt-tkt-02 -b feature/tkt-02-optics-refinement develop
   ```
   Remove worktrees after merging: `git worktree remove ../wt-tkt-01`.
