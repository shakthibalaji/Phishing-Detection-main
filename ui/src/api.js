// ui/src/api.js
const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export async function health() {
  const r = await fetch(`${API_BASE}/health`);
  if (!r.ok) throw new Error(`Health failed (${r.status})`);
  return r.json();
}

export async function predictUrl(url) {
  const r = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });

  const data = await r.json().catch(() => ({}));

  if (!r.ok) {
    const msg = data?.detail || data?.error || `Request failed (${r.status})`;
    throw new Error(msg);
  }
  return data;
}