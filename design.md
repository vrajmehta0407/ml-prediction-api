# Design: Predictify

## Concept
A Pinterest-style board. Every part of the service (endpoints, latency, model card, deploy steps) is a "pin" you can scan, filter and search.

## Palette
| Role | Name | Hex |
|------|------|-----|
| Main 1 | Deep Teal | `#0F3D3E` |
| Main 2 | Blush | `#F7D9D0` |
| Out-of-the-box accent | Electric Violet | `#7C4DFF` |
| Support | Mist / Cream | `#CFE5E0` / `#FFF8F5` |

Use teal for authority, blush for warmth. Violet is reserved for actions and live data only.

## Typography
Bricolage Grotesque, weights 400, 600, 800. Scale: 12 / 14 / 16 / 22 / 35. Sentence case, no all caps.

## Layout
- Sticky header: logo, rounded search, primary action.
- Filter chips: all, api, infra, model, ops.
- Masonry grid: 4 columns desktop, 2 tablet, 1 mobile (CSS columns).
- Pins: 28px radius, 22px padding, uneven heights by content.

## Components
Hero pin, live predict pin, code pin, mini bar chart pin, checklist pin, status badge.

## Interaction
Chip filtering, live text search, hover lift (respects reduced motion), mock prediction.

## Accessibility
Visible focus rings, contrast above 4.5:1 on text, dark mode via `prefers-color-scheme`.

## Copy rules
Plain verbs ("Try a prediction"), errors say what to fix.
