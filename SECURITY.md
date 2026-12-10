# Security Policy

> Do not open public issues for anything with security implications.

Report vulnerabilities privately, so they can be fixed before they are public
knowledge. Email the maintainer:

- Josh Rickard [rickardja@live.com](mailto:rickardja@live.com)

Include as much detail as you can. A minimal reproducible example helps a fix
land faster, and a patch made with `git format-patch` is welcome.

## Scope

charter's job is to bound what an LLM agent can do, so these are in scope even
when nothing crashes:

- A control that fails open: a tool running without required approval, a run
  spending past `max_cost`, a phase outliving its timeout, an escalation that
  does not act, or a guardrail or boundary check that passes what it should
  reject.
- A way for model output, tool input or tool results to execute code, reach
  the shell, or select something the application did not register.
- Credentials or input data leaking into logs, prompts or tool content.

The built-in guardrails are documented as pattern checks rather than a
complete injection or PII defence, so a payload that a regex misses is not a
vulnerability on its own. A way to make a guardrail skip input entirely is.
