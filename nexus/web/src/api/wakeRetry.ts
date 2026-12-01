export interface WakeStatus {
  waking: boolean;
  attempt: number;
  maxAttempts: number;
}

type WakeListener = (status: WakeStatus) => void;

const listeners = new Set<WakeListener>();
let currentStatus: WakeStatus = { waking: false, attempt: 0, maxAttempts: 3 };

function emitWakeStatus(next: WakeStatus): void {
  currentStatus = next;
  listeners.forEach((cb) => cb(next));
}

export function subscribeWakeStatus(listener: WakeListener): () => void {
  listeners.add(listener);
  listener(currentStatus);
  return () => {
    listeners.delete(listener);
  };
}

export function clearWakeStatus(): void {
  if (currentStatus.waking) {
    emitWakeStatus({ waking: false, attempt: 0, maxAttempts: 3 });
  }
}

export function isRemoteApiConfigured(): boolean {
  return Boolean((import.meta.env.VITE_API_BASE_URL ?? "").trim());
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      if (signal) signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    if (signal) signal.addEventListener("abort", onAbort, { once: true });
  });
}

function isGatewayWakeStatus(status: number, bodyTextOrJson: unknown): boolean {
  if (status === 502 || status === 504) return true;
  if (status === 503 && bodyTextOrJson && typeof bodyTextOrJson === "object") {
    const rec = bodyTextOrJson as Record<string, unknown>;
    const detail = (rec.detail ?? rec.error) as Record<string, unknown> | undefined;
    if (detail?.code === "MODEL_MODE_UNAVAILABLE" || detail?.code === "SURROGATE_UNAVAILABLE") {
      return false;
    }
  }
  return false;
}

export async function fetchWithWakeRetry(
  url: string,
  init: RequestInit | undefined,
  opts?: {
    timeoutMs?: number;
    maxWakeAttempts?: number;
    baseDelayMs?: number;
  },
): Promise<Response> {
  const timeoutMs = opts?.timeoutMs ?? 25_000;
  const maxAttempts = opts?.maxWakeAttempts ?? 3;
  const baseDelayMs = opts?.baseDelayMs ?? 1500;
  const method = (init?.method ?? "GET").toUpperCase();
  const canRetryNetwork = method === "GET" && isRemoteApiConfigured();

  for (let attempt = 0; attempt <= maxAttempts; attempt += 1) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    const extSignal = init?.signal;
    const onExtAbort = () => ctrl.abort();
    if (extSignal) {
      if (extSignal.aborted) {
        clearTimeout(timer);
        throw new DOMException("Aborted", "AbortError");
      }
      extSignal.addEventListener("abort", onExtAbort, { once: true });
    }

    try {
      const res = await fetch(url, { ...init, signal: ctrl.signal });
      clearTimeout(timer);
      if (extSignal) extSignal.removeEventListener("abort", onExtAbort);

      if (res.ok) {
        clearWakeStatus();
        return res;
      }

      if (attempt < maxAttempts && method === "GET" && (res.status === 502 || res.status === 504)) {
        let parsed: unknown = null;
        try {
          parsed = await res.clone().json();
        } catch {
          parsed = null;
        }
        if (isGatewayWakeStatus(res.status, parsed)) {
          const nextAttempt = attempt + 1;
          emitWakeStatus({ waking: true, attempt: nextAttempt, maxAttempts });
          await sleepWithAbort(baseDelayMs * Math.pow(2, attempt), extSignal ?? undefined);
          continue;
        }
      }

      clearWakeStatus();
      return res;
    } catch (err) {
      clearTimeout(timer);
      if (extSignal) extSignal.removeEventListener("abort", onExtAbort);
      if (extSignal?.aborted) {
        clearWakeStatus();
        throw err;
      }
      if (attempt < maxAttempts && canRetryNetwork) {
        const nextAttempt = attempt + 1;
        emitWakeStatus({ waking: true, attempt: nextAttempt, maxAttempts });
        await sleepWithAbort(baseDelayMs * Math.pow(2, attempt), extSignal ?? undefined);
        continue;
      }
      clearWakeStatus();
      throw err;
    }
  }
  clearWakeStatus();
  throw new Error("Backend wake retries exhausted.");
}
