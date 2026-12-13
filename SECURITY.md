# Security policy

## Reporting a vulnerability

Please report suspected security issues privately through GitHub's
"Report a vulnerability" feature on this repository (Security → Advisories),
rather than opening a public issue. You should receive an acknowledgement
within a few days.

## Scope notes

RH Offline is a local desktop/CLI tool: it reads files you point it at,
runs its bundled inspection scripts as subprocesses, and writes run outputs
to a workspace folder. It makes no network requests. The main risks to
avoid are path handling bugs around user-supplied file names and unsafe
subprocess invocation — reports in those areas are especially welcome.
