// The agent panel's debate log, shown under a signal card when the backend ran
// the panel (reply.panel, built by src/agents/panel_log.py). Collapsed behind
// an "Explain more" button; opens to the step-by-step record: retrieval, the
// optimist and pessimist arguments, the market expert's read of the price
// data, the skeptic's verdict on every quote, and the supervisor's decision.
//
// Imported by SignalCard.jsx. Reads the `panel` object only; renders nothing
// it was not given.

import { useState } from "react";
import { truncate } from "../lib/format";

function pct(v) {
  return typeof v === "number" ? `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%` : "n/a";
}

function rate(r) {
  return typeof r === "number" ? `${Math.round(r * 100)}% of quotes verified` : "no quotes cited";
}

function Claims({ claims }) {
  if (!Array.isArray(claims) || claims.length === 0) return null;
  return (
    <ul className="debate__claims">
      {claims.map((c, i) => {
        const state = c.verified === true ? "ok" : c.verified === false ? "bad" : "unaudited";
        return (
          <li key={i} className={`debate__claim debate__claim--${state}`}>
            <span className="debate__claim-mark t-micro" aria-hidden="true">
              {state === "ok" ? "VERIFIED" : state === "bad" ? "REJECTED" : "CITED"}
            </span>
            <span className="debate__claim-text t-body-sm">“{truncate(c.text ?? "", 220)}”</span>
            <span className="debate__claim-src t-micro">
              {c.section ?? "—"} · {c.chunk_id ?? "—"}
            </span>
            {c.verified === false && c.reason ? (
              <span className="debate__claim-reason t-micro">{c.reason}</span>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}

function Step({ n, title, meta, children }) {
  return (
    <section className="debate__step">
      <header className="debate__step-head">
        <span className="debate__step-n t-meta">{String(n).padStart(2, "0")}</span>
        <h4 className="debate__step-title t-ui">{title}</h4>
        {meta ? <span className="debate__step-meta t-micro">{meta}</span> : null}
      </header>
      <div className="debate__step-body">{children}</div>
    </section>
  );
}

function Analyst({ agent }) {
  const open = agent?.opening;
  const reb = agent?.rebuttal;
  return (
    <div className={`debate__analyst debate__analyst--${agent?.id}`}>
      <div className="debate__analyst-head">
        <span className="debate__analyst-name t-meta">{agent?.label}</span>
        <span className="debate__analyst-conf t-micro">
          conf {typeof open?.confidence === "number" ? open.confidence.toFixed(2) : "—"} ·{" "}
          {rate(agent?.verification_rate)}
        </span>
      </div>
      {open ? (
        <>
          <p className="debate__label t-micro">OPENING</p>
          <p className="debate__thesis t-body-sm">{open.thesis}</p>
          {!reb && <Claims claims={open.claims} />}
        </>
      ) : null}
      {reb ? (
        <>
          <p className="debate__label t-micro">REBUTTAL</p>
          <p className="debate__thesis t-body-sm">{reb.thesis}</p>
          <Claims claims={reb.claims} />
        </>
      ) : null}
    </div>
  );
}

export default function DebateLog({ panel, source }) {
  // Open by default: the panel is the point of this mode, so it should be the
  // first thing a reader sees, not something to hunt for.
  const [open, setOpen] = useState(true);
  if (!panel) return null;

  const market = panel.market;
  const ctx = panel.price_context;
  const skeptic = panel.skeptic ?? { total: 0, verified: 0 };
  const sup = panel.supervisor ?? {};
  let n = 0;

  return (
    <div className="debate">
      <button
        type="button"
        className="debate__toggle t-meta"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="debate__toggle-icon" aria-hidden="true">
          {open ? "−" : "+"}
        </span>
        EXPLAIN MORE · HOW THE AGENT PANEL GOT HERE
        {source ? (
          <span className="debate__source t-micro">
            {source === "live" ? "LIVE RUN" : "SAVED RUN"}
          </span>
        ) : null}
      </button>

      {open && (
        <div className="debate__log">
          <p className="debate__note t-micro">
            A multi-agent review of the same filing. It can disagree with the single-model call
            above. In our 75-filing evaluation the panel did not beat the single model on accuracy,
            so treat this as an explanation of the reasoning, not a better prediction.
          </p>

          <Step
            n={++n}
            title="Retrieval"
            meta={`${panel.chunks_retrieved ?? 0} excerpts from ${panel.fiscal_quarter ?? "the filing"}`}
          >
            {Array.isArray(panel.queries) && panel.queries.length > 0 ? (
              <ul className="debate__queries">
                {panel.queries.map((q, i) => (
                  <li key={i} className="t-body-sm">
                    {q}
                  </li>
                ))}
              </ul>
            ) : null}
          </Step>

          <Step n={++n} title="Optimist vs pessimist" meta="same excerpts, opposite briefs">
            {(panel.agents ?? []).map((a) => (
              <Analyst key={a.id} agent={a} />
            ))}
          </Step>

          {market ? (
            <Step
              n={++n}
              title="Market expert"
              meta="reads price data from before the filing"
            >
              <div className="debate__analyst debate__analyst--market">
                <div className="debate__analyst-head">
                  <span className="debate__analyst-name t-meta">
                    Expects a {market.view} reaction
                  </span>
                  <span className="debate__analyst-conf t-micro">
                    conf {typeof market.confidence === "number" ? market.confidence.toFixed(2) : "—"}
                  </span>
                </div>
                <p className="debate__thesis t-body-sm">{market.thesis}</p>
                {Array.isArray(market.price_points) && market.price_points.length > 0 ? (
                  <ul className="debate__points t-micro">
                    {market.price_points.map((p, i) => (
                      <li key={i}>{p}</li>
                    ))}
                  </ul>
                ) : null}
                {ctx ? (
                  <p className="debate__ctx t-micro">
                    As of {ctx.as_of}: 21d {pct(ctx.ret_21d)} · 63d {pct(ctx.ret_63d)} ·{" "}
                    {pct(ctx.pct_from_52w_high)} from 52w high
                  </p>
                ) : null}
                <Claims claims={market.claims} />
              </div>
            </Step>
          ) : null}

          <Step
            n={++n}
            title="Skeptic"
            meta={`${skeptic.verified} of ${skeptic.total} quotes verified against the filing`}
          >
            <p className="debate__thesis t-body-sm">
              Every quote above was checked against the excerpt it cites. Rejected quotes never
              reach the supervisor.
            </p>
          </Step>

          <Step
            n={++n}
            title="Supervisor"
            meta={`${sup.signal ?? "—"} · conf ${typeof sup.confidence === "number" ? sup.confidence.toFixed(2) : "—"}`}
          >
            <p className="debate__thesis t-body-sm">{sup.reasoning}</p>
          </Step>
        </div>
      )}
    </div>
  );
}
