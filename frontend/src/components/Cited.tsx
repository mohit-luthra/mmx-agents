import { Link } from "react-router-dom";

/** Answer text with [kb:<id>] citations rendered as links to the Methodology page. */
export function Cited({ text }: { text: string }) {
  const parts = text.split(/(\[kb:[a-z0-9-]+\])/g);
  return <>{parts.map((p, i) => p.startsWith("[kb:")
    ? <Link key={i} className="kb-cite" to={`/methodology#${p.slice(4, -1)}`} title="Open this section of the Methodology">{p.slice(4, -1)}</Link>
    : <span key={i}>{p}</span>)}</>;
}
