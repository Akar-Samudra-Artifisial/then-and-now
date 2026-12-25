import { TryFlow } from "@/components/try/TryFlow";

export const metadata = { title: "Try your own photo" };

export default function TryPage() {
  return (
    <div className="mx-auto max-w-[1360px] px-4 pt-8 sm:px-8">
      <h1 className="max-w-[20ch] font-serif text-5xl leading-[1.02] tracking-tight sm:text-7xl">
        Find where your photo was taken
      </h1>
      <p className="mt-4 max-w-[62ch] text-lg">
        Upload a mountain photo from Glacier National Park. We locate it, recover the camera pose from the skyline, and
        ask for a single peak click only when the match is uncertain.
      </p>
      <div className="mt-12">
        <TryFlow />
      </div>
    </div>
  );
}
