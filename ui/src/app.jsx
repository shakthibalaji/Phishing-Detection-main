// ui/src/App.jsx
import { useMemo, useState } from "react";
import { predictUrl } from "./api";
import "./app.css";

function Badge({ children, tone = "neutral" }) {
  return <span className={`badge badge--${tone}`}>{children}</span>;
}

function clamp01(x) {
  if (typeof x !== "number" || Number.isNaN(x)) return 0;
  return Math.max(0, Math.min(1, x));
}

function pct(x) {
  const v = clamp01(x);
  return `${Math.round(v * 100)}%`;
}

function normalizeExplanation(expl) {
  if (!expl) return [];
  if (Array.isArray(expl)) return expl.filter(Boolean);
  if (typeof expl === "string") return [{ title: "Explanation", message: expl, severity: "low" }];
  return [];
}

function normalizeSignals(signals) {
  if (!signals) return [];
  if (Array.isArray(signals)) return signals.filter(Boolean);
  return [];
}

export default function App() {
  const [url, setUrl] = useState("https://chatgpt.com");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const [result, setResult] = useState(null);

  const explanation = useMemo(
    () => normalizeExplanation(result?.explanation || result?.explanations),
    [result]
  );

  const modelSignals = useMemo(
    () => normalizeSignals(result?.model_signals || result?.signals),
    [result]
  );

  const confidence = useMemo(() => {
    // prefer "confidence" from API, else compute from probs
    if (typeof result?.confidence === "number") return clamp01(result.confidence);
    const legit = typeof result?.legit_prob === "number" ? result.legit_prob : null;
    const phish = typeof result?.phishing_prob === "number" ? result.phishing_prob : null;
    if (legit != null && phish != null) return clamp01(Math.max(legit, phish));
    return 0;
  }, [result]);

  const label = result?.label || (result?.is_phishing ? "PHISHING" : "LEGITIMATE");

  const labelTone = label === "PHISHING" ? "danger" : label === "LEGITIMATE" ? "success" : "neutral";

  async function onCheck() {
    setErr("");
    setLoading(true);
    setResult(null);
    try {
      const data = await predictUrl(url);
      setResult(data);
    } catch (e) {
      setErr(e?.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  function onExample(v) {
    setUrl(v);
    setErr("");
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // ignore
    }
  }

  return (
    <div className="page">
      <div className="bgGlow" />
      <div className="container">
        <header className="header">
          <div className="logo" />
          <div className="titleWrap">
            <h1>PhishGuard</h1>
            <p>Paste a link → detect phishing vs legitimate, with easy human reasons.</p>
          </div>
        </header>

        <section className="card card--input">
          <div className="inputRow">
            <input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://example.com/login"
              className="input"
            />
            <button onClick={onCheck} className="btn" disabled={loading}>
              {loading ? "Checking…" : "Check URL"}
            </button>
          </div>

          <div className="hint">
            Tip: Always verify the real domain spelling. Phishing can still use HTTPS.
          </div>

          <div className="examples">
            <span className="examples__label">Try:</span>
            <button className="chip" onClick={() => onExample("example.com/login")}>example.com/login</button>
            <button className="chip" onClick={() => onExample("https://accounts.google.com")}>accounts.google.com</button>
            <button className="chip" onClick={() => onExample("http://192.168.0.1/verify")}>192.168.0.1/verify</button>
          </div>
        </section>

        {err && (
          <section className="card card--error">
            <div className="errorTitle">Request failed</div>
            <div className="errorMsg">{err}</div>
            <div className="errorTip">
              If the API is running, check CORS + API base URL in <code>ui/src/api.js</code>.
            </div>
          </section>
        )}

        <div className="grid">
          <section className="card">
            <div className="cardHeader">
              <div>
                <div className="cardTitle">Result</div>
                <div className="subTitle">What we think this link is</div>
              </div>
              {result && <Badge tone={labelTone}>{label}</Badge>}
            </div>

            <div className="rowBetween">
              <div className="muted">Confidence</div>
              <div className="confidence">{pct(confidence)}</div>
            </div>

            <div className="field">
              <div className="fieldLabel">Normalized URL</div>
              <div className="fieldValue">
                <span className="mono">{result?.normalized_url || "—"}</span>
                {result?.normalized_url && (
                  <button className="miniBtn" onClick={() => copy(result.normalized_url)}>
                    Copy
                  </button>
                )}
              </div>
            </div>

            <div className="divider" />

            <div className="cardTitle">Easy explanation</div>

            {!result && !loading && (
              <div className="muted">Run a check to see the explanation.</div>
            )}

            {loading && <div className="muted">Analyzing…</div>}

            {result && explanation.length === 0 && (
              <div className="muted">
                No explanation returned by the API. (UI expects <code>explanation: []</code>)
              </div>
            )}

            {explanation.length > 0 && (
              <ol className="explainList">
                {explanation.map((e, i) => {
                  const sev = (e.severity || "low").toLowerCase();
                  const tone = sev === "high" ? "danger" : sev === "medium" ? "warn" : "neutral";
                  return (
                    <li key={i} className="explainItem">
                      <div className="explainTop">
                        <div className="explainTitle">{e.title || "Reason"}</div>
                        <Badge tone={tone}>{sev.toUpperCase()}</Badge>
                      </div>
                      <div className="explainMsg">{e.message || ""}</div>
                    </li>
                  );
                })}
              </ol>
            )}
          </section>

          <section className="card">
            <div className="cardHeader">
              <div>
                <div className="cardTitle">Model signals (technical)</div>
                <div className="subTitle">Top features that influenced the score</div>
              </div>
            </div>

            {!result && !loading && (
              <div className="muted">After checking a URL, signals will appear here.</div>
            )}

            {loading && <div className="muted">Collecting signals…</div>}

            {result && modelSignals.length === 0 && (
              <div className="muted">No signals returned.</div>
            )}

            {modelSignals.length > 0 && (
              <div className="signals">
                {modelSignals.slice(0, 12).map((s, i) => {
                  const dir = (s.direction || "").toLowerCase();
                  const tone = dir.includes("higher") || dir.includes("risk") ? "danger" : "success";
                  return (
                    <div className="signal" key={i}>
                      <div className="signalLeft">
                        <div className="mono">{s.feature}</div>
                        <div className="mutedSmall">weight: {Number(s.weight).toFixed(4)}</div>
                      </div>
                      <Badge tone={tone}>{s.direction || "signal"}</Badge>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="footNote">
              This is a decision-assist tool — not a guarantee. Always verify the domain before logging in.
            </div>
          </section>
        </div>

        <footer className="footer">
          Built for hackathon demo • Keep your eye on the real domain name.
        </footer>
      </div>
    </div>
  );
}