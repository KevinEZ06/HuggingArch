import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, fetchJson } from "./api";

function html(status: number): Response {
  return new Response("<html>Bad gateway</html>", { status, headers: { "content-type": "text/html" } });
}
function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("fetchJson and the edge", () => {
  it("sends a request again when the edge could not reach the server", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(html(502))
      .mockResolvedValueOnce(json(503, { reason: "still_computing", retry_after_s: 1 }))
      .mockResolvedValueOnce(html(524))
      .mockResolvedValueOnce(json(200, { ok: true }));
    vi.stubGlobal("fetch", fetchMock);
    const answer = fetchJson<{ ok: boolean }>("/inference/estimate-parallel-sweep");
    await vi.advanceTimersByTimeAsync(10_000);
    await expect(answer).resolves.toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("does not retry the server's own error", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(404, { detail: "no such model" }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(fetchJson("/inference/estimate")).rejects.toBeInstanceOf(ApiError);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
