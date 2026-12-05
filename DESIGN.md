# CausalTwin: design brief

## Who and what
- **Audience:** hackathon judges watching a 3-minute demo on a projector, then plant engineers.
- **Primary job:** make one story readable at a glance: *alarm → real cause → tested fix → proof*.
- **References:** calm light SaaS pages (lots of air, a few strong elements), editorial dashboards (warm-neutral surfaces, one dark accent panel), "human-designed" checklist (a focused palette, a deliberate typeface, asymmetric layout, specific copy, little motion).

## Colour: every colour means one causal status, everywhere
| Token | Hex | Means |
|---|---|---|
| Paper | `#F2F4F1` | page background (cool mineral white, not cream) |
| Surface | `#FFFFFF` | the few raised panels |
| Ink | `#17231F` | text, axes, neutral nodes |
| Muted | `#5F6B66` | secondary text |
| Line | `#DCE1DC` | hairlines, grids |
| Coolant | `#0E6F66` | verified cause, the recommended action, "good" |
| Signal | `#B87D0A` | symptom, observational-only edge, warning |
| Fault | `#C4352B` | failure, refuted edge, risk |
| Shift | `#3454C4` | the regime change (new edge after t=7000) |

There's no decorative colour. If something is teal, it's proven or it's the action.

## Type
- **Display:** Archivo at an expanded width (118%), weights 700–800. It reads like a machine nameplate. Used for the hero diagnosis, section titles and big numbers.
- **Body:** IBM Plex Sans 400/500/600, an engineering face. Numbers are tabular.
- Sentence case everywhere. No all-caps eyebrows and no emoji.

## Layout
```
┌ CausalTwin                                   Spindle 7, minute 12 000 ┐
│                                                                       │
│  It's the coolant line,              ┌───────────────────────────┐    │
│  not the bearing.                    │ Do this now               │    │
│  (diagnosis, display type)           │ Raise coolant flow 75%    │    │
│                                      │ 88% → 39% risk            │    │
│  [Coolant ↓]──▶[Bearing ↑]──▶[88%]   └───────────────────────────┘    │
│  Vibration: symptom, 0-pt effect                                      │
├ 1 Live alarm  2 Find the cause  3 Test a fix  4 Act  5 Proof ─────────┤
│  left-aligned content, asymmetric columns (3:2), hairline dividers    │
└───────────────────────────────────────────────────────────────────────┘
```
- Left-aligned and asymmetric: a 7:5 hero and 3:2 working columns.
- The tabs are numbered because the demo *is* a sequence.
- Only the action panel is filled (teal). Everything else is flat on paper, separated by space and hairlines rather than identical cards.

## Principles
1. **Spend boldness once:** the hero diagnosis and its cause → effect chain. Everything else stays quiet.
2. **Colour is data:** teal, amber, red and blue keep the same meaning in text, charts and the graph.
3. **Copy says what's true, plainly:** "Vibration is a symptom", not "AI-powered insights".
4. **Glass, lightly.** Panels are frosted glass (white at 55%, 14px blur) over four faint pools of the status colours, so the page has depth without new colours.
5. **Motion only answers the pointer.** The box under the cursor lifts and zooms slightly (≈1.04×, 0.22 s). Nothing moves on its own, and `prefers-reduced-motion` turns it off.
