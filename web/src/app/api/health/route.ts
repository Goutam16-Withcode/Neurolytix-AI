import { NextResponse } from 'next/server';

const BACKEND_URL =
  process.env.NEUROLYTIX_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  'http://127.0.0.1:8000';

export const dynamic = 'force-dynamic';

export async function GET() {
  const start = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);

  try {
    const res = await fetch(`${BACKEND_URL}/api/health`, {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    });
    const latencyMs = Date.now() - start;

    if (!res.ok) {
      return NextResponse.json({ online: false, latencyMs });
    }

    const data = await res.json();
    return NextResponse.json({
      online: true,
      datasetName: data.dataset_name,
      rows: data.rows,
      columns: data.columns,
      latencyMs,
    });
  } catch {
    return NextResponse.json({ online: false, latencyMs: 0 });
  } finally {
    clearTimeout(timer);
  }
}
