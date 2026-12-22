import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Newsreader } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

// For names, stories and testimonies
const newsreader = Newsreader({
  variable: "--font-newsreader",
  subsets: ["latin"],
  style: ["normal", "italic"],
});

const title = "Splatacama";
const description = "Pircas, majadas y aguadas de la costa del desierto de Atacama, reconstruidas en 3D y contadas por la comunidad changa.";

export const metadata: Metadata = {
  metadataBase: new URL("https://splatacama.vercel.app"),
  title: { default: `${title} · Patrimonio chango en 3D`, template: `%s · ${title}` },
  description,
  openGraph: { siteName: title, locale: "es_CL", type: "website", title: `${title} · Patrimonio chango en 3D`, description },
};

export const viewport: Viewport = {
  themeColor: "#d9dedb",
  viewportFit: "cover",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="es">
      <body
        className={`${geistSans.variable} ${geistMono.variable} ${newsreader.variable} antialiased`}
      >
        {children}
      </body>
    </html>
  );
}
