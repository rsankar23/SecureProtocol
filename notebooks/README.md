# SecureProtocol notebook collection

This directory contains version-controlled, offline SecureProtocol demonstrations.
It is developer documentation, not package source or a production sandbox. Notebook
tooling is optional development tooling and is excluded from the published wheel and
source distribution.

## Locked setup

SecureProtocol's published package remains on MCP 1.27.0. The runnable MCP demo
uses a separate dependency group and locked environment because LangChain's native
MCP adapter requires MCP 2.x. Use the lock that matches the Python minor version,
then install this checkout without resolving its MCP 1.x dependency a second time:

| Python | Lock file |
| --- | --- |
| 3.11 | `requirements/notebook/py311.txt` |
| 3.12 | `requirements/notebook/py312.txt` |
| 3.13 | `requirements/notebook/py313.txt` |

```bash
python3.11 -m venv .venv-notebook
. .venv-notebook/bin/activate
python -m pip install --require-hashes -r requirements/notebook/py311.txt
python -m pip install --no-deps --editable ".[notebook]"
```

Replace `3.11` and `py311.txt` with the supported interpreter and matching lock
file. The lock files pin and hash every resolved distribution. Regenerate each lock
from the separate demo group when updating notebook tooling:

```bash
uv pip compile --group notebook-demo --python-version 3.11 --generate-hashes --output-file requirements/notebook/py311.txt
uv pip compile --group notebook-demo --python-version 3.12 --generate-hashes --output-file requirements/notebook/py312.txt
uv pip compile --group notebook-demo --python-version 3.13 --generate-hashes --output-file requirements/notebook/py313.txt
```

The editable installation uses `--no-deps`, so it does not replace the locked MCP
2.x demo environment with the package's published MCP 1.27.0 dependency.

## Test environments

Run the core package suite in an MCP 1.27.0 environment because the published
package and its adapter tests target that version:

```bash
python -m pip install --editable ".[test]"
python -m pytest -q -m "not notebook_demo"
```

Run the notebook-demo and local RAG tests in the separately locked MCP 2.x
environment above:

```bash
python -m pytest -q -m notebook_demo
```

Do not combine the two environments: LangChain's native MCP adapter requires MCP
2.x, while the core adapter suite verifies the published MCP 1.27.0 boundary.

## Collection contract

- Keep Demo_Notebooks in this `notebooks/` directory. Do not place them in `src/`.
- Reserve `00-template.ipynb` for the blank `Template_Notebook`. Copy it before
  authoring a runnable demonstration.
- A tracked notebook must be valid `nbformat` 4 JSON, use a Python kernel, and
  carry the required metadata described below.
- Keep tracked notebooks output-free. Do not commit execution counts, cell outputs,
  attachments, widget state, checkpoints, or generated runtime artifacts.
- Runnable notebooks use only documented public `secureprotocol` APIs. They do not
  install packages, mutate `sys.path`, download data, or resolve dependencies while
  running.

### Filename grammar

The template filename is exactly `00-template.ipynb`. Every other notebook must
match:

```text
NN-short-kebab-case-topic.ipynb
```

`NN` is a unique two-digit sequence number. Start runnable demonstrations at `01`.
The topic is non-empty lowercase kebab case using letters, digits, and single
hyphens between words. Do not reuse a sequence number.

## Required metadata

Every Demo_Notebook requires `kernelspec`, `language_info`, and
`secureprotocol_demo` metadata. `kernelspec.language` identifies Python and
`language_info.name` is `python`.

```json
{
  "kernelspec": {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
  },
  "language_info": {
    "name": "python"
  },
  "secureprotocol_demo": {
    "schema_version": 1,
    "title": "Short human-readable title",
    "summary": "One-sentence learning objective.",
    "status": "template",
    "requires_network": false,
    "uses_subprocess": false,
    "expected_runtime_seconds": 0,
    "public_api": []
  }
}
```

`schema_version` is `1`. `title` and `summary` are non-empty plain text.
`status` is either `template` or `runnable`, and `requires_network` is always
`false`.

A template has `expected_runtime_seconds: 0`, `public_api: []`, and both
Boolean flags set to `false`. A runnable notebook has an integer
`expected_runtime_seconds` from 1 through 120 and a non-empty `public_api` list
of importable public SecureProtocol symbols that it uses. Set `uses_subprocess`
to `true` only for a documented repository-owned local fixture that meets the
subprocess rules below.

## Required cell lifecycle

Keep these sections in this order. The setup, demonstration, and teardown code
cells are required even when they are intentionally empty in the template.

1. **Title and learning objective**: state the demonstration and one learning goal.
2. **Scope and safety notice**: identify the public API and its safety limits.
3. **Prerequisites**: state the package and notebook dependency versions that a
   runnable notebook verifies before proceeding.
4. **Idempotent setup**: create an isolated temporary working directory and
   configure only repository-owned fixtures or bounded local resources.
5. **Demonstration steps**: use the declared public APIs with deterministic,
   in-memory input or a minimal non-secret repository-owned fixture.
6. **Expected observations and security boundary**: state expected results and
   the applicable security limits.
7. **Teardown**: use a cleanup path, including on failure, to stop each local
   fixture and remove the temporary working directory.

Runnable setup must be safe to repeat. It must not modify source files, package
configuration, or global environment state.

## Normalize and validate

The collection command interface is implemented by the repository-local
`secureprotocol.notebook_validation` module. Normalize a notebook before
committing it, then run static validation from the inner repository root:

```bash
python -m secureprotocol.notebook_validation normalize notebooks/01-short-topic.ipynb
python -m secureprotocol.notebook_validation validate --repository-root .
```

Normalization clears execution counts, outputs, and transient widget state while
preserving authored cells and required metadata. Validation reports structural,
metadata, Catalog, output-hygiene, and safety-policy violations. It fails before
executing a notebook when static checks find a violation. The validation module is
introduced with the collection tooling; until then, use the template and this
contract as the source of truth.

## Offline and secret rules

All demonstrations are offline. Do not make network requests, read credentials
from environment variables, prompt for secrets, embed real keys, include
secret-like sample values, or instruct readers to paste credentials. Do not add
encoded binary data, machine-specific absolute paths, saved outputs, or
execution-derived data to a tracked notebook.

Shell invocation and arbitrary subprocess commands are prohibited. A runnable
notebook may use a local subprocess only when it identifies a checked-in,
repository-owned fixture, sets `uses_subprocess` to `true`, uses an explicit
argument vector and temporary working directory, bounds its runtime, and cleans
up on success and failure.

SecureProtocol mediates supported API operations only. It does not contain
arbitrary notebook-kernel code or local subprocesses. Read the repository
[security-boundary discussion](../README.md#security-boundaries) before writing
or reviewing a demonstration.

## Cleanup policy

A runnable notebook must clean up through a `try`/`finally`-equivalent path.
Stop every fixture it creates, delete its temporary working directory, and leave
no generated files in the repository. Keep all deterministic input in memory or
in minimal, non-secret repository-owned fixtures. The notebook must retain no
runtime output after normalization.

## Local RAG-style MCP demo

`01-future-mcp-demo.ipynb` requires the locked `notebook-demo` dependency group,
including `langchain[mcp]`, LangGraph, FastMCP, MCP 2.x, and NumPy for the pinned
demo environment. Its default runner searches two bounded MCP source sets through
the same native LangChain `MCPAdapter`: the checked-in
`sample_local_rag_server.py` `search_local_knowledge` tool and an in-process
offline `search_arxiv` tool with the checked-in arXiv server's result shape. The
LangGraph merges their provenance into cited Markdown, and validation stays
offline without making an arXiv request.

The repository has no prebuilt MCP server. For a deliberate live local search,
start `notebooks/supporting_services/sample_local_rag_server.py` for the local
knowledge source and `notebooks/supporting_services/sample_fastmcp_server.py` for
the arXiv source, or use the notebook's live-only `StdioTransport` factories.
Those factories pass no environment values and apply a five-second FastMCP client
timeout. They are not part of automated execution. SecureProtocol does not
currently provide a LangChain tool adapter, so native `MCPAdapter` calls are not
mediated by SecureProtocol APIs. The notebook imports its listed public
configuration types only as accurate references, not as an adapter integration
claim.

## Catalog

The Catalog contains one entry for each `runnable` notebook. The template is not
a runnable entry. Maintain entries in numeric filename order and derive each
field from verified notebook metadata.

| Filename | Title | Purpose | Public API | Expected runtime | Local subprocess |
| --- | --- | --- | --- | --- | --- |
| 01-future-mcp-demo.ipynb | Local RAG-style LangChain and LangGraph MCP demonstration | Retrieves bounded local RAG and offline arXiv-shaped MCP records through native MCPAdapter tooling, then renders merged cited Markdown. | `secureprotocol.LaunchSpec`, `secureprotocol.LaunchPolicy`, `secureprotocol.DeadlineBudget` | 10 seconds | no |

For a runnable notebook, use its filename, metadata `title`, metadata `summary`,
comma-separated metadata `public_api` values, metadata
`expected_runtime_seconds` in seconds, and `yes` or `no` from metadata
`uses_subprocess`.
