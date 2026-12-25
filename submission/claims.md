# Claims → sources

Status: **V** = verified against file; **P** = placeholder (needs Nebius key / user input).

| Claim (in devpost/video) | Source | Status |
|---|---|---|
| 27 GT photos, 20 pairs | docs/evaluation.md:415,449 | V |
| Auto threshold 0.4376 | pipeline/src/thennow/threshold.json:3; README.md:32 | V |
| 8/9 auto poses with guard, CI 52–100 %, coverage 33 % (9/27) | docs/evaluation.md:454 (row "Frozen threshold + pin guard"), :425–445 | V |
| 9/12 without guard (75 %, CI 47–91 %) | docs/evaluation.md:30 | V |
| AUROC 0.86 (**not 0.91**) | docs/evaluation.md:31; data/eval/results.json `pose.summary.all.auroc_conf`=0.859 | V |
| Hybrid 76 % @ 1.24 clicks (**not 79 % @ 1.3**; 79 % is the "2–3 clicks" column, 27 photos) | docs/evaluation.md:32,170; results.json `hybrid_correct`=0.762, `hybrid_mean_clicks`=1.24 | V |
| Pin 100 m off: 32 % ok, 56 % gross error (n=108) | docs/evaluation.md:33 | V |
| Retreat Chaney 408 (−18/+12), Grinnell 424 (−38/+35, lateral), Shepard 319 (−18/+11), Swiftcurrent 286 (±10) | data/gallery/*.json `retreat`; docs/evaluation.md:37 | V |
| Gem/Salamander, Jackson qualitative | data/gallery/grinnell_gem_salamander_1911_2008.json, jackson_1941_2019.json `retreat.status` | V |
| Sky IoU 0.916–0.995 | docs/evaluation.md:36; data/gallery/*.json `render.alignment` | V |
| Precision target ≥80 % lower bound NOT met | docs/evaluation.md:425–430, Limitations | V |
| Pose pipeline (DP skyline, 50 km ray-march, top-5, Nelder–Mead) | README.md:30–33 | V |
| Retreat method (raycast, 200 MC samples, 2015 outline) | README.md:37–46 | V |
| Direct Nebius Token Factory client | pipeline/src/thennow/vlm.py:20–23,63–64 | V (code only) |
| Default model `nvidia/Nemotron-3.5-Super-VL` | vlm.py:23; README.md:95 | V as default; **official ID unconfirmed** `[TODO konfirmasi model ID]` |
| Locate (caption→location) exists | pipeline/src/thennow/locate.py:73; api/src/tnapi/main.py:357; web/components/try/LocateStep.tsx:56 | V (code) |
| Ice-front suggestion exists | pipeline/src/thennow/icefront.py:188; api/src/tnapi/main.py:501; RetreatStep.tsx:64,210 | V (code) |
| VLM locate / ice-front accuracy | docs/evaluation.md §5; results.json `meta.pending` | P `[TODO after key]` |
| VLM has actually run on a live key | none | P `[TODO after key]` |
| Public repo URL | https://github.com/Akar-Samudra-Artifisial/then-and-now | V |
| Hosted demo URL, first-commit dates | none | P |
| Apache-2.0 licence | LICENSE:1–2 | V |
| Photo credits (USGS; Marion Post Wolcott/LoC) | NOTICE | V |
| Work dated Dec 2026 | file timestamps 2026-12-25, no git, CHANGELOG "Unreleased" | V weak; check public repo history |

## Discrepancy with the brief
The brief quoted "hybrid 79 % @ 1.3 clicks (26 photos)" and "AUROC 0.91". Current `docs/evaluation.md`/`results.json` (27 photos) give hybrid **76 % @ 1.24** and AUROC **0.86**; 0.91 appears only as a per-photo value (evaluation.md:130). The drafts use the file values. Update if a newer evaluation exists.

## Judging criteria → where the draft answers
| Criterion (equal weight) | devpost.md | video |
|---|---|---|
| Stage 1: theme fit + reasonable Nebius use | "Where Nebius Token Factory is used", "Nebius & NVIDIA" | 0:25, 1:45 rows |
| Technological Implementation | How we built it; Accomplishments (CV numbers); Challenges | 0:25–2:15 |
| Presentation & Documentation | Limitations; Credits; testing-instructions.md; docs/evaluation.md | 2:30 honest-numbers row |
| Potential Impact | Inspiration; What's next | opening hook, closing line |
| Quality of the Idea | What it does; What we learned | 0:00–0:25 |
