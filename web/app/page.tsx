import Link from "next/link";
import { GalleryList } from "@/components/GalleryList";
import { HeroCompare } from "@/components/HeroCompare";
import { buttonPrimary } from "@/components/Status";

const STEPS = [
  {
    title: "Read the caption",
    body: "A vision-language model reads the archive caption and the photo for place names, then proposes where the camera stood. You can also drop a pin yourself.",
  },
  {
    title: "Match the skyline to the terrain",
    body: "The ridge line is traced in the photo and compared with skylines rendered from a 10 m elevation model around that spot, giving heading, tilt, roll and field of view.",
  },
  {
    title: "Ask for one peak when unsure",
    body: "When two poses fit almost equally well, you mark a single named peak in the photo. That click picks the right candidate; two or three clicks fix the rest.",
  },
  {
    title: "Compare from the identical viewpoint",
    body: "With the pose known, the historic photo and the present-day view line up frame for frame, and the terrain model labels every summit in sight.",
  },
];

export default function Home() {
  return (
    <>
      <section className="mx-auto grid max-w-[1360px] items-end gap-10 px-4 pt-10 sm:px-8 lg:grid-cols-[5fr_7fr] lg:pt-16">
        <div className="pb-2">
          <h1 className="font-serif text-5xl leading-[0.98] tracking-tight sm:text-7xl xl:text-[5.5rem]">
            A century of ice, seen from one spot
          </h1>
          <p className="mt-6 max-w-[46ch] text-lg leading-relaxed">
            Then &amp; Now finds exactly where and how a historic glacier photograph was taken, from its skyline and a
            terrain model, so today&rsquo;s view lines up with the past frame for frame.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link href="/try" className={buttonPrimary}>
              Try your own photo
            </Link>
            <Link
              href="#gallery"
              className="inline-flex min-h-11 items-center px-2 font-medium text-accent underline underline-offset-4"
            >
              Browse the glaciers
            </Link>
          </div>
          <p className="mt-8 text-[15px] text-ink-2">Glacier National Park, Montana · USGS repeat photography, 1908–2015</p>
        </div>
        <HeroCompare />
      </section>

      <section aria-labelledby="how-heading" className="mx-auto mt-32 max-w-[1360px] px-4 sm:px-8">
        <div className="grid gap-12 lg:grid-cols-[7fr_5fr]">
          <div>
            <h2 id="how-heading" className="font-serif text-4xl leading-tight sm:text-5xl">
              How a photo finds its camera
            </h2>
            <ol className="mt-10 grid gap-10 sm:grid-cols-2">
              {STEPS.map((s) => (
                <li key={s.title}>
                  <h3 className="text-xl font-semibold">{s.title}</h3>
                  <p className="mt-2 text-[17px] leading-relaxed">{s.body}</p>
                </li>
              ))}
            </ol>
          </div>
          <figure className="m-0 self-start bg-night">
            {/* eslint-disable-next-line @next/next/no-img-element -- static pipeline output */}
            <img
              src="/mock/blackfoot_and_jackson_1914_2009_modern_overlay.jpg"
              alt="Pipeline overlay on a 2009 photo of Blackfoot Mountain: the traced skyline in green and the terrain-model skyline in red."
              className="w-full"
              loading="lazy"
            />
            <figcaption className="p-4 text-sm text-on-night-2">
              Raw output from the matcher on Blackfoot Mountain, 2009. Here the first guess is off; one peak click fixes
              it.
            </figcaption>
          </figure>
        </div>
      </section>

      <section id="gallery" aria-labelledby="gallery-heading" className="mx-auto mt-32 max-w-[1360px] scroll-mt-8 px-4 sm:px-8">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <h2 id="gallery-heading" className="font-serif text-4xl leading-tight sm:text-5xl">
            Glaciers, then and now
          </h2>
          <p className="max-w-[44ch] text-[17px]">
            Each pair was rephotographed from the original station. Open one to compare at the recovered pose.
          </p>
        </div>
        <div className="mt-12">
          <GalleryList />
        </div>
      </section>
    </>
  );
}
