import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { useLocation } from "react-router-dom";
import { request } from "../api/client";
import { Card, ErrorNotice, Loading, PageHead } from "../components/ui";

interface Section { id: string; title: string; text: string; keywords: string[] }

/** Minimal renderer for the curated file: paragraphs, "- " bullets, "1. " steps, **bold**, `code`, [kb:id] links. */
function Inline({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[kb:[a-z0-9-]+\])/g);
  return <>{parts.map((p, i) => p.startsWith("**") ? <strong key={i}>{p.slice(2, -2)}</strong>
    : p.startsWith("`") ? <code key={i}>{p.slice(1, -1)}</code>
      : p.startsWith("[kb:") ? <a key={i} className="kb-cite" href={`#${p.slice(4, -1)}`}>{p.slice(4, -1)}</a> : <span key={i}>{p}</span>)}</>;
}

function Body({ text }: { text: string }) {
  const blocks: JSX.Element[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (list) {
      const items = list.items.map((it, i) => <li key={i}><Inline text={it} /></li>);
      blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
      list = null;
    }
  };
  text.split("\n").forEach((raw) => {
    const ln = raw.trim();
    const bullet = ln.match(/^- (.*)$/), step = ln.match(/^\d+\. (.*)$/);
    if (bullet || step) {
      const ordered = !!step;
      if (!list || list.ordered !== ordered) { flush(); list = { ordered, items: [] }; }
      list.items.push((bullet ?? step)![1]);
    } else {
      flush();
      if (ln) blocks.push(<p key={blocks.length}><Inline text={ln} /></p>);
    }
  });
  flush();
  return <div className="kb-body">{blocks}</div>;
}

export function MethodologyPage() {
  const q = useQuery({ queryKey: ["knowledge"], queryFn: () => request<{ sections: Section[] }>("/api/knowledge"), staleTime: Infinity });
  const loc = useLocation();
  useEffect(() => {
    if (q.data && loc.hash) document.getElementById(loc.hash.slice(1))?.scrollIntoView({ block: "start" });
  }, [q.data, loc.hash]);
  if (q.isLoading) return <Loading />;
  if (q.isError || !q.data) return <ErrorNotice error={q.error} />;
  return (
    <>
      <PageHead title="Methodology" subtitle="What the workbench measures, how, and why. The Insights Agent answers concept questions only from these sections and cites them." />
      <div className="kb-layout">
        <nav className="kb-toc">{q.data.sections.map((s) => <a key={s.id} href={`#${s.id}`}>{s.title}</a>)}</nav>
        <div>{q.data.sections.map((s) => (
          <div key={s.id} id={s.id} className="kb-section">
            <Card title={<div className="row" style={{ justifyContent: "space-between", width: "100%" }}><h2>{s.title}</h2><span className="mono small muted">kb:{s.id}</span></div>}>
              <Body text={s.text} />
            </Card>
          </div>
        ))}</div>
      </div>
    </>
  );
}
