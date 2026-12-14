import { useEffect, useState } from "react";
import { useLlmActions, useLlmStatus, useRegistries } from "../api/hooks";
import { Badge, Card, ErrorNotice, Loading, PageHead, SourceBadge, useNotifyError } from "../components/ui";
import { useUi } from "../state/ui";

export function SettingsPage() {
  const status = useLlmStatus();
  const reg = useRegistries();
  const act = useLlmActions();
  const notify = useUi((s) => s.notify);
  const onError = useNotifyError();
  const [provider, setProvider] = useState("none");
  const [model, setModel] = useState("");
  const [egress, setEgress] = useState("redacted");
  useEffect(() => {
    if (status.data) { setProvider(status.data.active_provider); setEgress(status.data.egress); }
  }, [status.data]);
  if (status.isLoading) return <Loading />;
  if (status.isError || !status.data) return <ErrorNotice error={status.error} />;
  const s = status.data;

  return (
    <>
      <PageHead title="Settings" subtitle="LLM provider, data egress and the installed plugins. API keys are read from backend/.env and are never sent to the browser." />
      <div className="grid g2">
        <Card title="LLM gateway">
          <div className="stack">
            <div className="row">
              <Badge tone={s.breaker_open ? "bad" : "ok"}>{s.breaker_open ? "Circuit breaker open" : "Circuit closed"}</Badge>
              <Badge tone="outline">Calls this session: {s.calls_this_session}</Badge>
              <Badge tone="outline">Replay cache {s.replay_cache ? "on" : "off"}</Badge>
            </div>
            <div className="row" style={{ alignItems: "flex-end" }}>
              <label className="field">Provider
                <select value={provider} onChange={(e) => setProvider(e.target.value)}>
                  <option value="none">None (deterministic)</option>
                  {s.providers.map((p) => <option key={p.name} value={p.name} disabled={!p.configured}>{p.name}{p.configured ? "" : " (no key)"}</option>)}
                </select>
              </label>
              <label className="field">Model (blank = default)<input value={model} onChange={(e) => setModel(e.target.value)} placeholder={s.active_model || "provider default"} /></label>
              <label className="field">Egress
                <select value={egress} onChange={(e) => setEgress(e.target.value)}>
                  <option value="off">Off: nothing leaves the machine</option>
                  <option value="redacted">Redacted: issue summaries, no rows</option>
                  <option value="stats">Stats: counts only</option>
                </select>
              </label>
            </div>
            <div className="row">
              <button className="btn btn-primary" disabled={act.configure.isPending} onClick={() => act.configure.mutate({ provider, model: model || undefined, egress }, { onSuccess: () => notify("LLM settings updated for this session."), onError })}>Apply</button>
              <button className="btn" disabled={act.test.isPending} onClick={() => act.test.mutate(undefined, {
                onSuccess: (r) => notify(r.ok ? `Connected: ${r.provider}/${r.model} in ${r.latency_ms} ms.` : `Not connected: ${r.error}`, !r.ok), onError })}>Test connection</button>
              <button className="btn" onClick={() => act.reset.mutate(undefined, { onError })}>Reset breaker</button>
            </div>
            <div className="small muted">Runtime changes last until the backend restarts. Set defaults in <span className="mono">backend/.env</span>.</div>
          </div>
        </Card>
        <Card title="Providers" pad={false}>
          <table>
            <thead><tr><th>Provider</th><th>Default model</th><th>Key</th><th>Role</th></tr></thead>
            <tbody>{s.providers.map((p) => (
              <tr key={p.name}><td>{p.name}</td><td className="mono small">{p.model}</td><td>{p.configured ? <Badge tone="ok">Configured</Badge> : <Badge>Missing</Badge>}</td>
                <td>{p.is_active ? <SourceBadge source="live" /> : p.is_fallback ? <Badge tone="warn">Fallback</Badge> : ""}</td></tr>
            ))}</tbody>
          </table>
        </Card>
      </div>
      <div style={{ marginTop: 16 }}>
        <Card title="Installed plugins" actions={<span className="small muted">Add a feature by adding one file to the matching package</span>}>
          {reg.isLoading ? <Loading /> : reg.isError || !reg.data ? <ErrorNotice error={reg.error} /> : (
            <div className="grid g3">
              <div><h3 style={{ marginBottom: 6 }}>Validators ({reg.data.validators.length})</h3><div className="small mono">{reg.data.validators.join(", ")}</div></div>
              <div><h3 style={{ marginBottom: 6 }}>Fix codes ({reg.data.fix_codes.length})</h3><div className="small mono">{reg.data.fix_codes.map((f) => f.key).join(", ")}</div></div>
              <div><h3 style={{ marginBottom: 6 }}>Agent tools ({reg.data.tools.length})</h3><div className="small mono">{reg.data.tools.map((t) => `${t.name} (T${t.tier})`).join(", ")}</div></div>
              <div><h3 style={{ marginBottom: 6 }}>Agents</h3><div className="small mono">{reg.data.agents.join(", ")}</div></div>
              <div><h3 style={{ marginBottom: 6 }}>LLM providers</h3><div className="small mono">{reg.data.llm_providers.join(", ")}</div></div>
              <div><h3 style={{ marginBottom: 6 }}>Synthetic problems ({reg.data.synthetic_injectors.length})</h3><div className="small mono">{reg.data.synthetic_injectors.map((i) => i.key).join(", ")}</div></div>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
