# Then & Now — web

Next.js 16 + Tailwind 4 + MapLibre frontend for the Then & Now API (`../api`, contract in `../docs/api.md`).

## Run

```bash
pnpm install
# API mode (default): start the API first, see ../README.md
pnpm dev                          # calls http://localhost:8000
NEXT_PUBLIC_API_URL=https://api.example.org pnpm dev

# Demo mode: bundled sample data, no API needed (banner shown on every page)
NEXT_PUBLIC_USE_MOCK=1 pnpm dev
```

Open http://localhost:3000. Checks: `pnpm lint`, `pnpm build`.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `NEXT_PUBLIC_API_URL` (alias `NEXT_PUBLIC_API_BASE`) | `http://localhost:8000` | API base URL |
| `NEXT_PUBLIC_USE_MOCK` | unset | `1`/`true` = demo data from `lib/mock/`; anything else = real API |

`NEXT_PUBLIC_*` values are inlined at build time, so set them before `pnpm build`.
