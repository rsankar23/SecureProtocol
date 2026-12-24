# SecureProtocol

SecureProtocol is an embedded Python 3.11+ security and transaction layer for
Agents that use local Model Context Protocol (MCP) servers over `stdio`. It
mediates supported tool, resource, and prompt operations with local policy,
inspection, approvals, auditing, and bounded recovery.

## Architecture at a glance

### OSI model position

```mermaid
flowchart TB
    Agent["Embedding Agent"] --> Protocol["SecureProtocolClient"]
    Protocol -->|"MCP over stdio"| Server["Local MCP server"]

    subgraph OSI["OSI reference model"]
        direction TB
        L7["7. Application: Agent, SecureProtocol, and MCP"]
        L6["6. Presentation"]
        L5["5. Session"]
        L4["4. Transport"]
        L3["3. Network"]
        L2["2. Data Link"]
        L1["1. Physical"]
        L7 --- L6 --- L5 --- L4 --- L3 --- L2 --- L1
    end

    Protocol -. "operates here" .-> L7
```

SecureProtocol is an application-layer library. Its local `stdio` connection
is a process pipe, not a network transport or sandbox.

### In an agent framework

```mermaid
flowchart LR
    Agent["Embedding Agent"] --> Client["SecureProtocolClient: supported MCP operations"]
    Config["Trusted application configuration: policy, capability grant, deadlines, quotas"] --> Client

    subgraph Mediation["SecureProtocol mediation"]
        Client --> Policy["Policy decision"]
        Policy --> RequestInspection["Request inspection and risk tracking"]
        RequestInspection --> Dispatch["Dispatch audit and capability reservation"]
        Dispatch --> Adapter["Hardened stdio MCP adapter"]
        Adapter --> Outcome["Content-free outcome record"]
        Outcome --> ResponseInspection["Response inspection"]
    end

    Adapter -->|"MCP over stdio"| Server["Configured local MCP server"]
    ResponseInspection -->|"released result"| Agent
    ResponseInspection -->|"WithheldResult"| Agent
```

The client exposes only mediated tool, resource, and prompt operations. Policy
denials and approval requirements stop dispatch; a withheld response may have
been dispatched but is not released to the Agent.

### OpenTelemetry and observability boundary

```mermaid
flowchart LR
    Client["SecureProtocolClient"] -->|"when configured"| Recorder["AuditRecorder: secret-safe AuditEvent"]
    Recorder --> Sink["ApplicationAuditSink"]
    Sink --> Bridge["Application-provided OTel bridge"]
    Bridge --> SDK["OpenTelemetry SDK"]
    SDK --> Exporter["Configured exporter or backend"]

    Recorder --> Local["Optional built-in sinks: JSONL or in-memory"]
```

SecureProtocol does not include an OpenTelemetry dependency or emit OTel spans.
An application can configure an `ApplicationAuditSink` to translate
secret-safe `AuditEvent` metadata into its own OTel events or spans and export
them through its chosen OTel SDK configuration.

> **Security boundary — cooperative trust:** SecureProtocol protects operations
> that the embedding Agent sends through its supported API. It does not stop
> malicious Python code in the same process from bypassing the library or
> invoking an MCP server directly.
>
> **No subprocess sandbox:** MCP server mediation is **not an operating-system
> sandbox**. An allowed subprocess can still access the filesystem and network
> available to its operating-system identity. Use an OS container, VM, account,
> or platform sandbox when that isolation is required.
>
> **Recovery limit:** A timeout, cancellation, lost response, or a
> `WithheldResult` does not prove that an external effect did not occur.
> SecureProtocol records an unknown outcome and requires reconciliation rather
> than retrying it automatically.

## Contents

- [Architecture at a glance](#architecture-at-a-glance)
  - [OSI model position](#osi-model-position)
  - [In an agent framework](#in-an-agent-framework)
  - [OpenTelemetry and observability boundary](#opentelemetry-and-observability-boundary)
- [Install](#install)
- [Configure a local server](#configure-a-local-server)
- [Security boundaries](#security-boundaries)
- [Human review and authentication](#human-review-and-authentication)
- [Response withholding and cancellation](#response-withholding-and-cancellation)
- [Recovery guarantees and limits](#recovery-guarantees-and-limits)
- [Keys and protected recovery data](#keys-and-protected-recovery-data)
- [Evaluation and release gates](#evaluation-and-release-gates)
- [Retention, quotas, and latency](#retention-quotas-and-latency)

## Install

```bash
python -m pip install secureprotocol
```

SecureProtocol supports Python 3.11 and newer compatible Python releases. The
package embeds in an Agent process and only launches configured local MCP
servers over `stdio`; it does not open a network listener.

## Configure a local server

A server launch requires a `LaunchSpec` and an exact local `LaunchPolicy`.
Use an absolute executable and working directory. The policy compares resolved
paths and permits only listed complete argument vectors. The child receives
only explicitly allowlisted environment variables. Do not add keys, credentials,
or generic shell variables to that allowlist.

```python
from pathlib import Path
import sys

from secureprotocol import LaunchPolicy, LaunchSpec


def launch_configuration(server_working_directory: str) -> tuple[LaunchSpec, LaunchPolicy]:
    executable = str(Path(sys.executable).resolve())
    arguments = ("-m", "my_agent.local_mcp_server")
    working_directory = str(Path(server_working_directory).resolve())

    spec = LaunchSpec(
        executable=executable,
        arguments=arguments,
        working_directory=working_directory,
        allowed_environment_names=("LANG", "TZ"),
        max_runtime_seconds=30,
        max_message_bytes=256_000,
        max_stderr_bytes=16_384,
        max_stderr_bytes_per_second=4_096,
    )
    policy = LaunchPolicy(
        allowed_executables=(executable,),
        allowed_working_directories=(working_directory,),
        allowed_argument_vectors=(arguments,),
    )
    return spec, policy
```

The launcher uses a structured argument vector and never invokes a shell. Its
limits cover runtime, MCP message size, and stderr volume. They reduce command
injection and local resource-exhaustion risk, but they do not constrain every
operating-system capability of the child process. See [Security
boundaries](#security-boundaries).

To create a mediated client, pass the returned launch configuration and an
explicit `DeadlineBudget` to `SecureProtocolClient`. The client exposes
mediated operations only; it deliberately does not expose the raw MCP session.

## Security boundaries

### Cooperative Agent integration

The embedding Agent owns process-level trust. SecureProtocol enforces policy
only for operations that use `SecureProtocolClient`; same-process code can
bypass those controls. Treat MCP tool definitions, schemas, descriptions,
prompts, resources, and results as untrusted content. Local policy and local
effect contracts are authoritative.

### Untrusted subprocesses are not sandboxed

An MCP server is an untrusted subprocess, not a contained workload. Launch
Policy validates its executable, working directory, exact argument vector, and
allowed environment-variable *names*. SecureProtocol excludes its own key
material and unrelated Agent credentials from the environment and does not
record environment values in server identity metadata.

**This is launch hardening, not operating-system isolation.** Apply a separate
sandbox if the server must not access host files, network services, processes,
or other resources available to its operating-system account.

## Human review and authentication

Human approval is a pre-dispatch decision for exactly one operation binding. It
cannot override a policy denial, widen a capability grant, or establish that an
operation later succeeded. The binding includes the operation, canonical
arguments, server identity, policy and effect-contract versions, capability
grant, session risk digest, and expiration. A changed binding voids approval.

`EscalationHandler` is trusted application code. **The embedding application
owns reviewer authentication and authorization.** SecureProtocol records the
reviewer identity asserted by that handler; it does not authenticate reviewers
or expose an Agent-callable self-approval API. The console handler is intended
for local interaction and escapes terminal control characters in untrusted
content.

## Response withholding and cancellation

A `WithheldResult` means dispatch may have completed, but post-dispatch
inspection did not safely release the returned payload to the Agent. Inspect
the recorded content-free execution outcome using the operation identifier;
do not treat withholding as a failed or non-executed call.

```python
from secureprotocol import WithheldResult


async def handle_tool_result(client, result):
    if isinstance(result, WithheldResult):
        execution = client.get_operation_outcome(result.operation_id)
        return {
            "released": False,
            "operation_id": result.operation_id,
            "outcome": None if execution is None else execution.status.value,
            "reason": result.reason_code,
        }
    return {"released": True, "result": result}
```

Cancellation before intent persistence prevents dispatch. After intent
persistence, cancellation is ambiguous unless the adapter proves the call was
not sent. SecureProtocol keeps consumed approval and call-budget records,
records an unknown outcome when required, and opens reconciliation. It does
not automatically retry an ambiguous external operation.

## Recovery guarantees and limits

Recovery is specific to the local `OperationClass`, not a universal rollback
promise:

| Operation class | What SecureProtocol can do | Important limit |
| --- | --- | --- |
| Agent state | Restore a versioned checkpoint through the supplied `StateAdapter`. | A version conflict never overwrites newer state and becomes reconciliation. |
| Managed SQLite | Commit or roll back uncommitted changes in its transaction. | It does not make outside services atomic with SQLite. |
| Managed workspace | Discard staged changes, or apply checked changes on commit. | Conflicts and platforms without required race-safe primitives stop for reconciliation. |
| Compensatable external | Run configured, policy-checked compensation with retained protected data. | `compensated` means the configured action ran; it does not guarantee restoration of prior external state. |
| Irreversible external | Require fresh human approval before dispatch. | There is no automatic rollback or retry after an unknown outcome. |

Compensation and restoration are different guarantees. A failed compensation,
missing compensation data, unknown outcome, checkpoint failure, or unsafe
workspace state creates a durable reconciliation case. Human-selected
reconciliation actions remain subject to current policy and effect contracts;
a new side effect becomes a new operation with a new intent and approval when
required.

## Keys and protected recovery data

Applications provide `KeyProvider` and, where required, `ProtectedStorage`.
SecureProtocol does not generate or persist digest keys beside the transaction
journal. Key material must not enter MCP subprocess environments, audit events,
exceptions, or ordinary checkpoints. Missing or invalid required key material
blocks side-effecting dispatch.

```python
from secureprotocol import KeyPurpose, SecurityProviderAccess


async def audit_integrity_key(application_key_provider) -> bytes:
    providers = SecurityProviderAccess(key_provider=application_key_provider)
    return await providers.get_key(KeyPurpose.AUDIT_INTEGRITY)
```

The application key provider should obtain at least 32 bytes of key material
from the application's protected secret store. For sensitive checkpoint metadata
or compensation data, configure `ProtectedStorage`; only opaque references are
kept in the journal.

## Evaluation and release gates

Detector quality is measured against the versioned [evaluation
corpus](src/secureprotocol/detector_evaluation_corpus.json), which includes
indirect-injection cases and benign controls. Evaluation reports include
per-case outcomes, false positives, false negatives, detector versions,
configuration, and corpus version. Packaging and release are blocked when a
required report is missing or invalid, thresholds are exceeded, or a versioned
baseline regresses.

Semantic injection detection is a risk signal, not a complete security
boundary. Use it with deterministic policy, capability limits, and human review
rather than as permission to execute untrusted instructions.

## Retention, quotas, and latency

The transaction journal excludes raw payloads, arguments, credentials, and keys
by default. Configure retention and storage limits so recovery data remains
available. Retention preserves unresolved approvals and reconciliation cases,
incomplete transactions, integrity anchors, and records required for recovery.
At the journal storage limit, new side-effecting transactions stop while
authorized recovery and retention remain available.

Configure quotas for concurrent sessions and operations, payload bytes,
findings, audit events, queues, and journal size. Reaching a bound produces
backpressure or a configured fail-closed decision; queues are not unbounded.

Configure an end-to-end `DeadlineBudget` with policy, inspection, journal,
dispatch, and response stage budgets. SecureProtocol uses monotonic elapsed
time for in-process stages and a separate human-response deadline for review.
Detector concurrency and queue limits are mandatory when multiple independent
detectors run. Blocking SQLite, filesystem, console, and subprocess waits run
outside the asynchronous event loop.

Release benchmarks report p50, p95, and p99 control-plane latency for
policy-only, inspected-read, journaled-write, and approval-resume scenarios.
Configured absolute thresholds and allowed regression from the versioned
baseline block release when exceeded.

## License

SecureProtocol is distributed under the [MIT License](LICENSE).
