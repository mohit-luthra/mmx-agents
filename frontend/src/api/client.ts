import type { ApiErrorBody } from "./types";

/** Every backend error arrives as {code, message, fix}; network failures are normalised to the same shape. */
export class ApiError extends Error {
  code: string;
  fix?: string;
  status: number;
  detail?: Record<string, unknown>;

  constructor(status: number, body: ApiErrorBody) {
    super(body.message);
    this.status = status;
    this.code = body.code;
    this.fix = body.fix;
    this.detail = body.detail;
  }
}

const TIMEOUT_MS = 120_000; // optimizer and two LLM calls can take a while; the backend has its own timeouts

export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  let res: Response;
  try {
    const isForm = init.body instanceof FormData;
    res = await fetch(path, {
      ...init,
      signal: ctrl.signal,
      headers: isForm ? init.headers : { "Content-Type": "application/json", ...(init.headers ?? {}) },
    });
  } catch (e) {
    const aborted = e instanceof DOMException && e.name === "AbortError";
    throw new ApiError(0, {
      code: aborted ? "TIMEOUT" : "NETWORK",
      message: aborted ? "The server took too long to respond." : "Cannot reach the backend.",
      fix: "Check that the backend is running on http://127.0.0.1:8000.",
    });
  } finally {
    clearTimeout(timer);
  }
  const text = await res.text();
  const body = text ? safeJson(text) : null;
  if (!res.ok) {
    const b = (body ?? {}) as Partial<ApiErrorBody>;
    throw new ApiError(res.status, { code: b.code ?? `HTTP_${res.status}`, message: b.message ?? res.statusText, fix: b.fix, detail: b.detail });
  }
  return body as T;
}

function safeJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

export const post = <T>(path: string, body?: unknown) => request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });
