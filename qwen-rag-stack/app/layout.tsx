import type { Metadata, Viewport } from "next";
import { headers } from "next/headers";
// Self-hosted: the edge CSP only allows fonts from 'self'.
import "@fontsource/be-vietnam-pro/400.css";
import "@fontsource/be-vietnam-pro/500.css";
import "@fontsource/be-vietnam-pro/600.css";
import "@fontsource/be-vietnam-pro/700.css";
import "./globals.css";

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f3f7f7" },
    { media: "(prefers-color-scheme: dark)", color: "#0f1a1b" },
  ],
};

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const host = requestHeaders.get("host") ?? "localhost:5173";
  const local = /^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host);
  const origin = new URL(`${local ? "http" : "https"}://${host}`);
  const title = "MedAI — Meddies Health AI";
  const description = "Hiểu triệu chứng, chủ động chăm sóc. Trợ lý thông tin sức khỏe bằng tiếng Việt.";
  const image = new URL("/og.png", origin).href;
  return {
    title, description, metadataBase: origin,
    icons: { icon: "/favicon.svg", shortcut: "/favicon.svg" },
    openGraph: { title, description, type: "website", locale: "vi_VN", images: [{ url: image, alt: "MedAI — Hiểu triệu chứng, chủ động chăm sóc." }] },
    twitter: { card: "summary_large_image", title, description, images: [image] },
  };
}

// Applies the saved theme before first paint so a manual light/dark choice never flashes.
const THEME_SCRIPT = `try{var t=localStorage.getItem("meddies.theme.v1");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="vi" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} /></head>
      <body>{children}</body>
    </html>
  );
}
