import { Suspense, use } from "react";
import { GalleryDetailView } from "@/components/GalleryDetailView";

export const metadata = { title: "Glacier pair" };

function Detail({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  return <GalleryDetailView id={decodeURIComponent(id)} />;
}

export default function GalleryPage({ params }: PageProps<"/g/[id]">) {
  return (
    <Suspense fallback={<p className="mx-auto max-w-[1360px] px-4 py-16 sm:px-8">Loading glacier pair…</p>}>
      <Detail params={params} />
    </Suspense>
  );
}
