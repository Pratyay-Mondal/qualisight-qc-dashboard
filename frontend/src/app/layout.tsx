import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "QualiSight Edge | Visual Quality Control",
  description: "Real-time edge quality inspection and defect telemetry for Industrie 4.0.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
