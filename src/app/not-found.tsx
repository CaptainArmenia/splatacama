import Link from "next/link";

export default function NotFound() {
  return (
    <main className="flex min-h-dvh flex-col items-center justify-center gap-6 bg-mist px-6 text-center">
      <h1 className="font-serif text-4xl font-medium">Este lugar no está en el mapa</h1>
      <Link href="/" className="rounded-full bg-clay px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-clay-deep">
        Volver al mapa
      </Link>
    </main>
  );
}
