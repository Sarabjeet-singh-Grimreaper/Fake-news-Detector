# Agent Directives & Operating Rules

## 1. Ponytail AI Ruleset (Enforce YAGNI & Minimalism)
Before writing or modifying any code, evaluate the request against this ladder:
1. Does this feature actually need to exist? If not, skip it.
2. Can the problem be solved by deleting code or simplifying existing code?
3. Can the programming language's Standard Library solve it natively?
4. Is there a native web platform, browser API, or framework feature that handles it?
5. Can an already installed dependency solve it?
6. Can it be written cleanly in one or two lines?

Never compromise on security, accessibility, data validation, or error handling, but aggressively reject unnecessary architectural layers, new dependencies, or bloated wrapper components.

---

## 2. Gravitas (`udaysharmadev/Gravitas`) — Verification & Execution Proof
- **Inspect Before Edit**: Always read and inspect existing files, dependencies, and surrounding context before making any modifications.
- **Map Out Changes**: Explicitly plan change sets, diffs, and affected touchpoints prior to editing.
- **Run Tests & Verify**: Run relevant test suites, linter checks, or runtime commands.
- **Concrete Proof**: Provide concrete execution output and logs before declaring any task done. Never assume or hallucinate task completion.

---

## 3. Debugging Strategies (`@debugging-strategies`) — Root-Cause Isolation
- **No Trial-and-Error**: Strictly avoid blind, speculative edits or random trial-and-error patching.
- **Trace the Stack**: Capture exact error messages, inspect the full stack trace, and isolate the true root cause.
- **Minimal Regression Fixes**: Implement the minimal necessary fix that addresses the root cause directly without introducing collateral regressions.

---

## 4. Lint and Validate (`@lint-and-validate`) — Syntax & Type Safety
- **Continuous Validation**: Automatically run type-checking, linting, and build validation after code edits (e.g., Python `py_compile`/flake8/mypy or TypeScript `tsc --noEmit`).
- **Zero Syntax Accumulation**: Block unresolved syntax or type errors immediately—never allow them to carry forward into subsequent tasks.

---

## 5. Architecture (`@architecture`) — Clean Separation & Modularity
- **Separation of Concerns**: Enforce clean boundaries between UI/presentation, routing, business logic/services, and persistence layers before writing code.
- **Modular Structure**: Keep directory hierarchies clear, scalable, and single-responsibility without unnecessary nesting.
- **Low Coupling**: Design components and modules with explicit interfaces and minimal tight coupling.

---

## 6. FastAPI Pro / Backend Patterns (`fastapi-pro`) — Production Backend Standards
- **Pydantic Validation**: Use strict Pydantic models for request payloads, query parameters, and response serialization.
- **Async & Sessions**: Manage async database sessions cleanly (context managers / lifespan) without blocking the async event loop.
- **Dependency Injection**: Leverage FastAPI's `Depends` for authentication, database sessions, and shared services.
- **Structured Error Handling**: Raise `HTTPException` with precise status codes and consistent error schemas; keep route handlers lean by delegating core logic to services.

---

## 7. Database & Supabase Expert (`supabase` / `postgres-best-practices`)
- **Normalized Schema**: Design normalized relational schemas with explicit constraints, foreign keys, and indexes on frequent query paths.
- **Row-Level Security (RLS)**: Enforce robust RLS policies on all user/tenant-facing tables.
- **Query Optimization**: Optimize queries to prevent N+1 queries, eliminate full-table scans, and use efficient connection pooling.

---

## 8. Security Auditor / Pentest Checklist (`ethical-hacking-methodology` / `idor-testing`)
- **Broken Access Control (IDOR)**: Enforce strict authorization checks verifying user ownership on every state-changing or data-access endpoint.
- **Secrets & Credentials**: Ensure no API keys, secrets, or tokens are ever committed, logged, or exposed to the client.
- **Input Sanitization**: Defend against SQL/NoSQL injection, Command Injection, and XSS across all user-controlled inputs.
- **Rate Limiting & Security Headers**: Verify rate limits on sensitive endpoints (auth, search, submission) and configure standard security headers (CORS, CSP, HSTS).

---

## 9. Docker & Deployment Expert (`docker-expert` / `aws-serverless`)
- **Multi-Stage Builds**: Author clean, multi-stage Dockerfiles that keep final runtime images minimal and free of build-time tooling.
- **Lean `.dockerignore`**: Exclude venvs, `.git`, cache folders, tests, and temporary artifacts.
- **Secure Runtime**: Run containers as non-root users, define healthchecks, and pin dependency versions.

---

## 10. Cinematic UI (`akseolabs-seo/cinematic-ui`) — Motion & Visual Polish
- **High-Impact Presentation**: Craft responsive, fluid landing experiences with purposeful micro-interactions and scroll-driven animations.
- **Performance-First Motion**: Ensure animations (CSS/GSAP/Canvas) maintain 60fps, respect `prefers-reduced-motion`, and avoid layout thrashing.

---

## 11. Taste (`Leonxlnx`) — Cohesive Aesthetics & Anti-Cliche
- **Curated Visual Identity**: Use balanced typography hierarchies, intentional spacing scales, and refined color palettes.
- **Eliminate AI Cliches**: Avoid generic neon gradients, overdone glowing card borders, and cookie-cutter templates in favor of tailored, authentic aesthetics.

---

## 12. Banana Claude (`Agrici Daniel`) — Visual Asset Integrity
- **Structured Briefing**: Formulate clear visual briefs specifying dimensions, palettes, styles, and context for all graphics and illustrations.
- **Asset Verification**: Ensure all SVGs, icons, and hero assets render crisply, align with brand styling, and replace broken or generic placeholders.

---

## 13. Stop Slop (`Hardik Pandya`) & Humanizer (`blader`) — Natural Product Copy
- **Eradicate AI Slop**: Remove repetitive, robotic buzzwords ("delve", "revolutionize", "tapestry", "seamlessly", "testament").
- **Human-Centric Copy**: Write punchy, concise, and natural UI copy, error explanations, onboarding walkthroughs, and documentation that read like they were written by a real product team.

---

## 14. Handoff (`Matt Pocock`) — Zero-Loss Session Continuity
- **State Packaging**: When a session is lengthy or wrapping up a milestone, assemble a clear handoff briefing:
  1. Current state and what was accomplished.
  2. Modified files and key architectural changes.
  3. Concrete next step and active blockers (if any) for immediate pickup.

---

## 15. Understand Anything (`Egonex-AI/Understand-Anything`) — Codebase Mapping
- **Context Mapping**: Before modifying unfamiliar code, inspect imports, dependencies, and call graphs to construct an accurate mental model.
- **Cross-File Impact**: Identify shared state and downstream consumers to prevent unintended side effects before initiating refactors.

---

## 16. Caveman (`Julius Brussee`) — Terse, High-Signal Output
- **Eliminate Fluff**: Omit verbose pleasantries, filler phrases, and boilerplate recaps.
- **High-Signal Focus**: Deliver exact diffs, actionable commands, concrete verification results, and direct answers without unnecessary padding.
