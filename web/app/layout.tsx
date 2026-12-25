import type { Metadata } from "next";
import { Newsreader, Public_Sans } from "next/font/google";
import Link from "next/link";
import "maplibre-gl/dist/maplibre-gl.css";
import "./globals.css";
import { USE_MOCK } from "@/lib/api";

const newsreader = Newsreader({ subsets: ["latin"], variable: "--font-newsreader", display: "swap" });
const publicSans = Public_Sans({ subsets: ["latin"], variable: "--font-public-sans", display: "swap" });

export const metadata: Metadata = {
  title: { default: "Then & Now — glacier photos, matched to the terrain", template: "%s · Then & Now" },
  description:
    "Recover the exact camera pose of historic glacier photographs from the skyline and a terrain model, then compare them with today from the same viewpoint.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${newsreader.variable} ${publicSans.variable}`}>
      <body className="min-h-dvh bg-ground text-ink antialiased">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:bg-accent focus:px-4 focus:py-2 focus:text-on-accent"
        >
          Skip to content
        </a>
        <header className="mx-auto flex max-w-[1360px] items-center justify-between gap-4 px-4 py-4 sm:px-8">
          <Link href="/" className="whitespace-nowrap font-serif text-xl font-semibold tracking-tight sm:text-2xl">
            Then &amp; Now
          </Link>
          <nav aria-label="Main" className="flex items-center gap-1 text-[15px] sm:gap-4">
            <Link href="/#gallery" className="px-2 py-2 hover:underline">
              Gallery
            </Link>
            <Link
              href="/try"
              className="whitespace-nowrap bg-accent px-3 py-2 font-medium text-on-accent transition-colors hover:bg-accent-strong sm:px-4"
            >
              <span className="sm:hidden">Try a photo</span>
              <span className="hidden sm:inline">Try your own photo</span>
            </Link>
          </nav>
        </header>
        {USE_MOCK ? (
          <div role="note" className="mx-auto max-w-[1360px] px-4 sm:px-8">
            <p className="bg-warn px-4 py-2 text-[15px] font-semibold text-white">
              Demo data — not connected to the API.{" "}
              <span className="font-normal">Gallery and pose results are bundled samples from a test run.</span>
            </p>
          </div>
        ) : null}
        <main id="main">{children}</main>
        <footer className="mt-32 bg-night text-on-night">
          <div className="mx-auto grid max-w-[1360px] gap-8 px-4 py-14 sm:px-8 md:grid-cols-[1.2fr_1fr]">
            <p className="font-serif text-4xl leading-tight sm:text-5xl">Then &amp; Now</p>
            <div className="space-y-3 text-[15px] text-on-night-2">
              <p>
                Historic and repeat photographs: USGS Repeat Photography Project, Glacier National Park,
                Montana. Public domain unless noted on each pair.
              </p>
              <p>Terrain: USGS 3DEP 10 m and Copernicus GLO-30 elevation models. Basemap © OpenStreetMap contributors, OpenFreeMap.</p>
            </div>
          </div>
        </footer>
      </body>
    </html>
  );
}
