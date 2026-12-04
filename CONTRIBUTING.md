# Welcome Contributors

Hi there! Thank you for even being interested in contributing to LangChain-Azure.
As an open-source project in a rapidly developing field, we are extremely open to contributions, whether they involve new features, improved infrastructure, better documentation, or bug fixes.


# Contribute Code

To contribute to this project, please follow the ["fork and pull request"](https://docs.github.com/en/get-started/quickstart/contributing-to-projects) workflow.

Please follow the checked-in pull request template when opening pull requests. Note related issues and tag relevant
maintainers.

Pull requests cannot land without passing the formatting, linting, and testing checks first. See [Git Hooks](#git-hooks) for how to set up local hooks that run these checks automatically, and [Testing](#testing) and
[Code Formatting](#code-formatting) and [Linting](#linting) for how to run them manually.

It's essential that we maintain great documentation and testing. If you:
- Fix a bug
  - Add a relevant unit or integration test when possible. 
- Make an improvement
  - Update unit and integration tests when relevant.
- Add a feature
  - Add unit and integration tests.

If there's something you'd like to add or change, opening a pull request is the
best way to get our attention. Please tag one of our maintainers for review. 

## Dependency Management: uv and other env/dependency managers

This project utilizes [uv](https://docs.astral.sh/uv/) as a dependency manager.

Install uv: **[documentation on how to install it](https://docs.astral.sh/uv/getting-started/installation/)**.

## Different packages

This repository contains eight packages with Azure integrations with LangChain:
- [langchain-azure-ai](https://pypi.org/project/langchain-azure-ai/)
- [langchain-azure-compute](./libs/azure-compute)
- [langchain-azure-cosmosdb](https://pypi.org/project/langchain-azure-cosmosdb/)
- [langchain-azure-dynamic-sessions](https://pypi.org/project/langchain-azure-dynamic-sessions/)
- [langchain-azure-kusto](./libs/azure-kusto)
- [langchain-sqlserver](https://pypi.org/project/langchain-sqlserver/)
- [langchain-azure-postgresql](https://pypi.org/project/langchain-azure-postgresql/)
- [langchain-azure-storage](https://pypi.org/project/langchain-azure-storage/)

Each of these has its own development environment. Docs are run from the top-level makefile, but development
is split across separate test & release flows.

## Repository Structure

If you plan on contributing to LangChain-Azure code or documentation, it can be useful
to understand the high level structure of the repository.

LangChain-Azure is organized as a [monorepo](https://en.wikipedia.org/wiki/Monorepo) that contains multiple packages.

Here's the structure visualized as a tree:

```text
.
├── libs
│   ├── azure-ai
│   ├── azure-compute
│   ├── azure-cosmosdb
│   ├── azure-dynamic-sessions
│   ├── azure-kusto
│   ├── azure-postgresql
│   ├── azure-storage
│   ├── sqlserver
```

## Local Development Dependencies

Install development requirements (for running langchain, running examples, linting, formatting, tests, and coverage):

```bash
uv sync --all-groups
```

Dependency group names vary slightly by package (for example, `libs/azure-ai` defines `dev`, `lint` including `mypy`, `test`, and `test-integration`, while other packages define `typing` or `type` and `test_integration`). Check each package's `pyproject.toml` if you want to sync individual groups.

Then verify dependency installation:

```bash
make test
```

## Git Hooks

This repository ships pre-commit and pre-push hooks under `.githooks/` that automatically enforce the same
formatting and linting checks that CI requires. **Activate them once** after cloning so problems are caught
locally before you push:

```bash
git config core.hooksPath .githooks
```

| Hook | Triggered by | What it runs |
|------|-------------|--------------|
| `pre-commit` | `git commit` | `make format && make lint_package && make lint_tests` in `libs/azure-ai` |
| `pre-push` | `git push` | `make format && make lint_package && make lint_tests` for every `libs/` package whose files are included in the push |

> **Why are these required?**  Pull requests cannot land without passing formatting, linting, and type-checking.
> The hooks run the same checks locally so you can fix issues immediately instead of discovering them in CI.

### What to do when a hook fails

1. Read the output — `ruff` and `mypy` errors include the file, line, and a description.
2. Re-run formatting manually if needed: `cd libs/<package> && make format`.
3. Fix any remaining lint or type errors reported by `make lint_package` / `make lint_tests`.
4. Stage the fixed files (`git add`) and retry your `git commit` or `git push`.

If you need to bypass a hook in exceptional circumstances (e.g. a work-in-progress commit):

```bash
git push --no-verify    # skip pre-push
git commit --no-verify  # skip pre-commit
```

> ⚠️ Using `--no-verify` does not bypass CI — the same checks will run on your pull request.

## Code Formatting

Formatting for this project is done via [ruff](https://docs.astral.sh/ruff/rules/).

To run formatting for a library, run the same command from the relevant library directory:

```bash
cd libs/{LIBRARY}
make format
```

Additionally, you can run the formatter only on the files that have been modified in your current branch as compared to the main branch using the format_diff command:

```bash
make format_diff
```

This is especially useful when you have made changes to a subset of the project and want to ensure your changes are properly formatted without affecting the rest of the codebase.

## Linting

Linting for this project is done via a combination of [ruff](https://docs.astral.sh/ruff/rules/) and [mypy](http://mypy-lang.org/).

To run linting for docs, cookbook and templates:

```bash
make lint
```

To run linting for a library, run the same command from the relevant library directory:

```bash
cd libs/{LIBRARY}
make lint
```

In addition, you can run the linter only on the files that have been modified in your current branch as compared to the main branch using the lint_diff command:

```bash
make lint_diff
```

This can be very helpful when you've made changes to only certain parts of the project and want to ensure your changes meet the linting standards without having to check the entire codebase.

We recognize linting can be annoying - if you do not want to do it, please contact a project maintainer, and they can help you with it. We do not want this to be a blocker for good code getting contributed.

## Spellcheck

Spellchecking for this project is done via [codespell](https://github.com/codespell-project/codespell).
Note that `codespell` finds common typos, so it could have false-positive (correctly spelled but rarely used) and false-negatives (not finding misspelled) words.

To check spelling for this project:

```bash
make spell_check
```

To fix spelling in place:

```bash
make spell_fix
```

If codespell is incorrectly flagging a word, you can skip spellcheck for that word by adding it to the codespell config in the `pyproject.toml` file.

```python
[tool.codespell]
...
# Add here:
ignore-words-list =...
```

## Testing

All of our packages have unit tests and integration tests, and we favor unit tests over integration tests.

Unit tests run on every pull request, so they should be fast and reliable.

Integration tests run once a day, and they require more setup, so they should be reserved for confirming interface points with external services.

### Unit Tests

Unit tests cover modular logic that does not require calls to outside APIs.
If you add new logic, please add a unit test.
In unit tests we check pre/post processing and mocking all external dependencies.

To install dependencies for unit tests:

```bash
uv sync --group test
```

To run unit tests:

```bash
make test
```

To run unit tests in Docker:

```bash
make docker_tests
```

To run a specific test:

```bash
TEST_FILE=tests/unit_tests/test_imports.py make test
```

### Docs and Samples Tests

Docs and samples have a separate CI workflow and uv environment, independent of
SDK unit tests and release checks. Changes under `libs/<sdk>/docs/`, top-level
`docs/`, or `samples/` trigger the corresponding checks. SDK changes also check
that SDK's docs and all samples; changes to shared CI infrastructure check all
docs and samples. Deleted directories are omitted from the test matrix. These
checks run on Python 3.14 only. SDK CI tests all seven SDKs on Python 3.11,
3.14, and 3.15.

The workflow runs registered offline smoke tests under
[.github/tests/docs_samples](.github/tests/docs_samples), with external service
interactions mocked and network access disabled. The environment installs the local
`langchain-azure-ai` SDK so tests exercise real tool imports and constructors.
It does not execute complete notebooks or perform generic syntax checks.
The registered suite covers the `azure-ai` models notebook, hosted-agent sample
startup and model-history checks, and durable-graph documentation checks.
Do not put tests that read repository
docs or samples in an SDK's unit-test suite: release checks run against the built
package outside the source tree.

From the repository root, run the docs and samples checks:

```bash
uv run --project .github/tests --frozen pytest .github/tests
```

To check one existing directory:

```bash
uv run --project .github/tests --frozen pytest .github/tests --docs-samples-dir libs/azure-ai/docs
```

### Integration Tests

Integration tests cover logic that requires making calls to outside APIs (often integration with other services).
If you add support for a new external API, please add a new integration test.

**Warning:** Almost no tests should be integration tests.

  Tests that require making network connections make it difficult for other 
  developers to test the code.

  Instead favor relying on `responses` library and/or mock.patch to mock
  requests using small fixtures.

To install dependencies for integration tests:

```bash
uv sync --group test --group test-integration   # libs/azure-ai
uv sync --group test --group test_integration   # other packages under libs/
```

To run integration tests:

```bash
make integration_tests
```


For detailed information on how to contribute, see [LangChain contribution guide](https://python.langchain.com/docs/contributing/).
