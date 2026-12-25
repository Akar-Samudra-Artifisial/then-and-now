# GT orientasi kamera tambahan (USGS Glacier NP) — `data/gt/`

Anotator: agent (visual), bukan matcher. Alat: `scripts/gt_solve.py` (pembungkus `label_panorama.py` + `gt_sanity.py` repo spike; spike tidak diubah).

## Metodologi
1. Foto = USGS Glacier Field Station / USGS Photographic Library (domain publik) dari manifest spike; foto mentah tetap di `../then-and-now-spike/data/photos/` (tidak disalin).
2. Render grid piksel + panorama DEM dari titik kamera resmi (`show`), identifikasi puncak/col (nama `peaks.csv` atau `max@az`/`min@az` dari DEM), tambah 3–4 GCP (`add`, snap ±25 px ke skyline), fit yaw/pitch/roll/fov (`check`).
3. Diterima hanya bila residu ≤0,5° (`finalize` menjalankan `gt_sanity`), lalu sky_iou render DEM pada pose GT dihitung terhadap skyline foto (`scripts/evaluate.py --gt-sky-iou`). sky_iou ≥0,85 → diterima. Di bawah 0,85 **tidak ditolak otomatis** (IoU juga turun bila skyline foto salah terdeteksi karena awan/kabut/tepi salju), tetapi entri `decisions.json` wajib berisi `"visual_check": {"result": "pass"|"fail", "note": "..."}` hasil inspeksi overlay GCP vs skyline DEM (apakah tiap GCP benar di skyline DEM, bukan tertutup punggungan dekat): hanya `pass` diterima, `fail` → ditolak, tanpa `visual_check` → status `needs_visual_check` (dokumen ditulis untuk diperiksa, belum dipakai sebagai GT). Tanpa melihat output matcher.
4. Format per foto `data/gt/<id>.json`: kunci `peaks` (kompatibel `_load_gt`) + `gcps`, `pair_id`, `glacier`, `era`, `station_*`, `source_url`, `credit`, `residual_deg`, `annotator: "agent-visual"`. Ringkasan semua 34 foto: `manifest.json`; keputusan: `decisions.json`.

## Mengapa pool kecil
Koleksi USGS GNP repeat photography hanya 57 pasangan; semuanya sudah ada di manifest spike (dicek via API ScienceBase, DOI 10.5066/P9CQDA7S). Foto historis USGS Library tidak punya titik kamera resmi. Setelah menyingkirkan hak tidak jelas, `exclude`, galeri, dan 55 foto yang sudah dicoba, tersisa 34 foto (31 modern, 3 historic).

## Hasil
1 dari 34 diterima: `swiftcurrent_1900_2013_modern` (3 GCP setelah 1 dari 4 titik dibuang sanity, residu maks 0,138°; sky_iou pada pose GT 0,898). `clements_1928_2014_modern` sempat diterima (3 GCP, residu maks 0,449°) lalu **ditolak audit GT**: ketiga GCP (Mount Gould el 6,4°, min@21.5 3,8°, Bishops Cap 7,2°) berada di bawah skyline DEM (~8,5°), jadi puncaknya tertutup punggungan dekat dan salah identifikasi; sky_iou pada pose GT 0,347. Pose matcher (sky_iou 0,983) tidak dipakai sebagai GT. File JSON-nya disimpan dengan `"status": "rejected"` sebagai catatan; `scripts/evaluate.py` hanya membaca foto berstatus `accepted` di `manifest.json`. 33 ditolak, semuanya dengan alasan konkret di `decisions.json`/`manifest.json`: (a) tanpa skyline/foto dekat/udara/panorama jahitan/hak tidak jelas; (b) fit dicoba tetapi residu >0,5° atau overlay tidak cocok (Grinnell 1887/1888/1900/1915/1920-3, Sperry 1930 2008 & 2009); (c) <3 fitur skyline teridentifikasi unik. Tidak ada lagi entri `unfitted`. Target ≥40 foto tidak tercapai karena pool.

## Keterbatasan
Fit pinhole 3 titik hanya 2 derajat bebas (sanity lemah); identifikasi visual subjektif; koordinat stasiun modern dipakai juga untuk foto historis.
