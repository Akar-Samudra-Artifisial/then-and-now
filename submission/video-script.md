# Demo video script — target 2:40 (≤ 3:00)

Narration ≈ 140 words/minute. Do **not** use photos from `web/lib/mock/` (possible copyright). Use only gallery photos (USGS / LoC) or a USGS photo for the live upload.

| Time | Screen | Narration (EN) |
|---|---|---|
| 0:00–0:10 | Home page hero, then slider on Chaney (1911 ↔ today) dragged slowly | "This glacier lost four hundred metres in a hundred years. We can tell you exactly where the camera stood in 1911 — and measure it, from a single old photo." (30 words) |
| 0:10–0:25 | Home page, title "A century of ice, seen from one spot", scroll to gallery | "Then & Now takes a historic glacier photograph, recovers the camera pose by matching its skyline to a terrain model, renders today's view from the same spot, and measures the retreat in metres." (33 words) |
| 0:25–0:55 | `/try`: upload a USGS photo (e.g. Shepard 1913), drop the pin on the map, caption field filled | "Upload a photo, drop a pin where it was taken — or type a caption and let a vision model on Nebius Token Factory suggest the place. [TODO after key: show the real Nebius response: places recognised + confidence]. Our backend calls the Nebius Token Factory inference API directly, with a Nemotron vision model [TODO confirm model ID]. The pin stays yours to move." (62 words) |
| 0:55–1:25 | Pose step: skyline overlay appears, status "auto"; then a second photo that returns "needs_click" and the peak-click UI (pick peak from list, click summit) | "We detect the skyline in the photo and match it against a skyline rendered from the elevation model. When the match is confident, the pose is automatic. When it isn't, you click one peak — that's all. A stability guard re-checks the pin, because a pin a hundred metres off already breaks most matches." (53 words) |
| 1:25–1:45 | "Today" render + compare slider (Shepard 1913 vs render), skyline overlay toggle | "Now we render today's terrain from exactly that camera: same angle, same lens. Slide, and the skyline lines up." (20 words) |
| 1:45–2:15 | Retreat step: ice-front polyline appears (Nebius suggestion), user drags one point, press "Measure retreat", RetreatPanel shows "319 m" with interval | "Next, Nebius Token Factory suggests where the ice front ends in the old photo. It's only a starting point — you check and edit it. [TODO after key: show real suggestion + model confidence]. Press Measure retreat: the front is raycast onto the terrain and compared with the 2015 glacier outline. Shepard: three hundred nineteen metres, plus or minus about fifteen." (57 words) |
| 2:15–2:30 | Gallery page: cards Chaney 408 m, Grinnell 424 m, Swiftcurrent 286 m, one qualitative card (Jackson 1941, LoC) | "Four gallery glaciers are measured: two hundred eighty-six to four hundred twenty-four metres. Where the geometry isn't good enough, we say 'retreated' and refuse to invent a number." (30 words) |
| 2:30–2:50 | Evaluation page/README table: "8/9 auto poses correct (95% CI 52–100%)", limitation list; end card with repo + credits "USGS, Library of Congress / Marion Post Wolcott" | "We tested on twenty-seven ground-truth photos: eight of nine automatic poses are right with the guard — but the interval is wide, and we publish it. The eighty-percent precision target was not reached. Honest numbers, open code. Glaciers are our clearest climate witnesses, and any old photo can now become a measurement. Then & Now." (50 words) |

**Narration word count:** 30 + 33 + 62 + 53 + 20 + 57 + 30 + 50 = **335 words** → ≈ 2:24 spoken at 140 wpm, plus ~20 s of silent UI moments → **estimated total ≈ 2:45** (rule: under 3:00; target ≤ 2:50). Re-time after recording; if over 2:50 cut the Gallery row first.

## Judging criteria covered in the video
Technological Implementation → 0:25–1:45 and 1:45–2:15 (pose matching, guard, raycast, Nebius direct call). Presentation & Documentation → live walkthrough + honest numbers slide (2:30). Potential Impact → opening hook and closing line. Quality of the Idea → hook 0:00–0:25.

## Production notes (rules)
- Upload **public on YouTube**; length strictly < 3:00; must show the project running (the `/try` flow is live screen capture, not slides).
- **No music**, or only royalty-free music with a licence you can show; no third-party trademarks/copyrighted material (no logos beyond the plain word "Nebius", no mock photos from `web/lib/mock/`). Photos only from the gallery (USGS / LoC public domain) with credits on screen.
- The audio **must explain how Nebius is used** (rows 0:25 and 1:45 do). Re-record those rows with a real key before submitting. `[TODO after key]`

## Notes
- The Nebius moments (0:25–0:55 and 1:45–2:15) are only shown truthfully with a real key. Until then record those rows with the app's `skipped` state **and do not claim VLM accuracy**; re-record after the key arrives. `[TODO after key]`
- Do not quote the 76 % hybrid / AUROC 0.86 numbers in the video unless you add "simulated clicks, station known" on screen.
- Retreat intervals shown: Shepard −18/+11 m (`data/gallery/shepard_1913_2005.json`).
