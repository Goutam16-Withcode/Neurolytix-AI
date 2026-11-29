import type { Metadata } from "next";
import localFont from "next/font/local";
import "./globals.css";

const outfit = localFont({
  src: "./fonts/outfit.woff2",
  variable: "--font-outfit",
  weight: "400 900",
  display: "swap",
});

const jakarta = localFont({
  src: "./fonts/jakarta.woff2",
  variable: "--font-jakarta",
  weight: "300 700",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Neurolytix AI — Autonomous Data Science, AutoML & Decision Intelligence",
  description:
    "End-to-End Autonomous Data Science Studio: Multi-format Ingestion, Dynamic EDA, Real AutoML Tournament, Live Inference & Agentic RAG JEV Consensus.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${outfit.variable} ${jakarta.variable} dark antialiased`}>
      <body className="min-h-screen bg-[#030712] text-[#F8FAFC] font-sans selection:bg-blue-600/30 selection:text-blue-200">
        {children}
      </body>
    </html>
  );
}
