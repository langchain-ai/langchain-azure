# Repository Instructions

The SDKs under `libs/` are maintained independently by different teams.

Before changing code, check the relevant sections of [LESSONS.md](LESSONS.md)
for prior failures and validation checks.

- Before working in `libs/<sdk>/`, read and follow `libs/<sdk>/AGENTS.md` and any more specific `AGENTS.md` files along the target path.
- For changes spanning multiple SDKs, read each affected SDK's instructions and keep its conventions scoped to that SDK.
- All SDKs must support Python 3.11 through 3.14 (inclusive).
- Before changing behavior, use the relevant issues, package documentation, and
  tests to identify the expected behavior and the contracts to preserve.
- For behavior changes, describe what users or callers observe before and after
  the change in the PR description. Use a short example or table when it helps
  show the difference. Include representative inputs, outputs, or stored records
  when needed to explain or reproduce the change. Use synthetic or sanitized data.
- Keep existing persisted data usable across upgrades, including when changing
  schemas, identifiers, or serialization. In the PR description, state whether
  data written by earlier versions remains usable, whether existing records are
  rewritten, and whether a migration is required. If mixed-version deployments or
  rollback are supported, state whether older versions can use data written by
  the new version. Document and test a migration path when an incompatible change
  is necessary.
- In the same PR, update repository documentation, examples, and design documents
  affected by changes to public APIs, defaults, configuration, deployment steps,
  or other user-visible behavior.
- When changing dependencies or package metadata, check affected consumers in the
  repository, including editable installs, shared test environments, and samples.
  Verify their dependency constraints and applicable lockfiles, and run relevant
  tests with the resolved versions.
- Use the affected SDK's `Makefile` and [CONTRIBUTING.md](CONTRIBUTING.md) for
  validation commands. Follow the [review workflow](.github/skills/code-review/SKILL.md#review-workflow)
  for pull request reviews.
- When contributing a new feature, consider adding a usage example in an appropriate location under `samples/`.
- Pull request titles must follow Conventional Commits format: `type(scope): description` (scope optional), e.g. `feat(azure-ai): add streaming support`.
- For work in `samples/`, consult the `AGENTS.md` of each SDK the sample uses.
- If an applicable `AGENTS.md` is missing, follow the SDK's existing local instructions and documentation.
- Keep the root `README.md` concise and free of redundant information. Clearly present the repository's components, their responsibilities, documentation links, and quick-start code samples.
