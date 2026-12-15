import type { RoiRow } from "../api/types";

/** Plain-language decision label (design 20.2), same wording as the backend's decision_label. */
export function decisionLabel(r: Pick<RoiRow, "p_profitable" | "label">): string {
  const n = Math.round(r.p_profitable * 10);
  return `${n} in 10 chance this spend makes money`;
}
