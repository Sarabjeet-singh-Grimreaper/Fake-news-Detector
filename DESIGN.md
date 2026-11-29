# DESIGN.md — VerifiQ Design System Specification

> Generated via `web-design` & `design-md` & `taste-skill` standards.
> Anti-Slop, High-Fidelity Cyber-Truth Intelligence Interface.

---

## 0. Design Read

* **Identity**: Enterprise AI Fake News Detection & Real-Time Credibility Intelligence Platform (**VerifiQ**).
* **Audience**: Fact-checkers, journalists, researchers, and discerning digital citizens.
* **Aesthetic Direction**: Raycast / Linear / Vercel-grade Dark Canvas. Clean, inky obsidian surfaces, hairline borders (`1px solid rgba(255,255,255,0.08)`), typography-first hierarchy, crisp telemetry gauges, and semantic signal accents.
* **Anti-Default Discipline**: Zero generic purple AI gradients. Zero floating emoji clutter. Zero unstyled gray cards. Zero bloated wrapper components.

---

## 1. Core Dial Configuration

* **`DESIGN_VARIANCE: 6`** — Structured, institutional credibility with selective asymmetric telemetry layouts.
* **`MOTION_INTENSITY: 5`** — Restrained, crisp micro-interactions; smooth 200ms cubic-bezier transitions; no distracting continuous motion.
* **`VISUAL_DENSITY: 4`** — Balanced executive density; clear negative space with dense, scannable forensic data readouts.

---

## 2. Color Palette & Design Tokens

### Canvas & Surface Hierarchy
```css
--canvas-bg: #05070B;            /* Deep obsidian canvas */
--surface-subtle: #080C14;       /* Base layout containers */
--surface-card: #0D1322;         /* Primary glass card surface */
--surface-elevated: #131B2E;     /* Hover & elevated card states */
--surface-floating: #19233C;     /* Dropdown menus, tooltips, modals */

--hairline: rgba(255, 255, 255, 0.08);
--hairline-hover: rgba(56, 189, 248, 0.35);
--hairline-strong: rgba(255, 255, 255, 0.16);
```

### Semantic Threat & Signal Palette
```css
/* Real / Authentic News (Emerald & Jade) */
--signal-truth: #10B981;
--signal-truth-bg: rgba(16, 185, 129, 0.10);
--signal-truth-border: rgba(16, 185, 129, 0.30);
--signal-truth-glow: rgba(16, 185, 129, 0.25);

/* Fake / Disinformation (Crimson & Rose) */
--signal-fake: #F43F5E;
--signal-fake-bg: rgba(244, 63, 94, 0.10);
--signal-fake-border: rgba(244, 63, 94, 0.30);
--signal-fake-glow: rgba(244, 63, 94, 0.25);

/* Contested / Unverified (Amber & Gold) */
--signal-warn: #F59E0B;
--signal-warn-bg: rgba(245, 158, 11, 0.10);
--signal-warn-border: rgba(245, 158, 11, 0.30);

/* Intelligence / Telemetry (Sky & Cyan) */
--signal-intel: #38BDF8;
--signal-intel-bg: rgba(56, 189, 248, 0.10);
--signal-intel-border: rgba(56, 189, 248, 0.30);

/* Satire / Parody (Violet) */
--signal-satire: #A855F7;
--signal-satire-bg: rgba(168, 85, 247, 0.10);
--signal-satire-border: rgba(168, 85, 247, 0.30);
```

### Text & Ink Tokens
```css
--text-primary: #F8FAFC;      /* 95% contrast pure high-legibility ink */
--text-secondary: #94A3B8;    /* Muted secondary descriptions */
--text-tertiary: #64748B;     /* Timestamps, metadata, footnotes */
--text-accent: #38BDF8;       /* Interactive link & brand highlight */
```

---

## 3. Typography Architecture

* **Primary Display**: `Outfit, sans-serif` (800 / 700 / 600 weight) — authoritative, sharp, institutional geometry.
* **Interface Body**: `Plus Jakarta Sans, sans-serif` (400 / 500 / 600 weight) — high readability across body copy and dense tables.
* **Forensic Telemetry**: `JetBrains Mono, monospace` (400 / 600 weight) — tabular stats, confidence percentages, tokens, URL domains.

### Type Scale
| Token | Size | Line Height | Weight | Letter Spacing |
| :--- | :--- | :--- | :--- | :--- |
| `display-hero` | 44px / 2.75rem | 1.15 | 800 | -0.025em |
| `heading-xl` | 24px / 1.5rem | 1.25 | 700 | -0.015em |
| `heading-md` | 18px / 1.125rem | 1.35 | 600 | -0.01em |
| `body-base` | 15px / 0.9375rem | 1.60 | 400 | 0 |
| `caption-sm` | 12px / 0.75rem | 1.40 | 500 | +0.02em |
| `mono-code` | 13px / 0.8125rem | 1.50 | 500 | 0 |

---

## 4. Component Patterns

1. **Preset Test Pills**: Compact 1-click test triggers (`NASA Discovery`, `Fed Interest Rates`, `Deep Sea Species`, `Cloned Politicians Conspiracy`, `Emergency Hoax`).
2. **Speedometer Truth Gauge**: Crisp SVG circular radial arc indicating score from 0 (High Risk Misinformation) to 100 (Verified Authentic Context).
3. **Multi-Signal Consensus Cards**:
   * *Machine Learning Consensus* (Soft-Voting Ensemble with Logistic Regression, Linear SVM, Random Forest).
   * *Live Wire Corroboration* (Google News RSS real-time feed matching with tier-1 wire checks).
   * *Publisher Domain Trust* (150+ news agencies, government bodies, and fact-checking registries).
   * *Stylometric & Rhetorical Integrity* (Flesch-Kincaid ease, speculation ratio, clickbait detection).
4. **Keyword Attribution Badges**: Micro-chips highlighting credibility tokens (green) vs unreliability signals (red) with contextual explanations.
5. **Interactive Physics Dynamics**: Particle canvas modeling truth propagation, echo chambers, and fact-check shockwaves.
