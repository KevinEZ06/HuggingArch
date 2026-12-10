import { useEffect, useState } from "react";
import { consumeAuthHash, loadAuth } from "../auth";

function nextUrl(): string {
  const p = new URLSearchParams(window.location.search);
  return p.get("next") || "/";
}

export function AuthVerify() {
  const [err, setErr] = useState("");
  // The server failed, not the link: the tokens are still in the URL.
  const [retry, setRetry] = useState(false);

  useEffect(() => {
    document.title = "Verify · HuggingArch";
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      window.location.href = nextUrl();
    };
    const t = window.setTimeout(() => {
      if (!done) {
        setRetry(true);
        setErr("Timed out waiting for verification. Your link is still valid for a while — try again.");
      }
    }, 6000);
    // What the link carried, read before the exchange can scrub it.
    const hash = new URLSearchParams((window.location.hash || "").replace(/^#\/?/, ""));
    const linkError = hash.get("error_description") || hash.get("error");
    void (async () => {
      const { session, failure } = await consumeAuthHash();
      if (session) {
        finish();
        return;
      }
      const a = await loadAuth();
      if (a.user) {
        finish();
        return;
      }
      if (done) return;
      done = true;
      window.clearTimeout(t);
      // Not the link's fault: the server failed or asked us to slow down.
      const serverFault = failure !== null
        && (failure.status === 0 || failure.status === 429 || failure.status >= 500);
      setRetry(serverFault);
      setErr(linkError
        ? `The sign-in link was refused: ${linkError.replace(/\+/g, " ")}. Request a new one.`
        : serverFault
          ? `Sign-in could not be completed on our side (${failure.detail}). Your link is still valid for a while — try again shortly.`
          : failure
            ? `The sign-in link could not be completed: ${failure.detail}. Request a new one.`
            : "This page completes sign-in from the link in your email, and this address carries no sign-in token. Open the link from the email again, or sign in.");
    })();
    return () => {
      window.clearTimeout(t);
      document.title = "HuggingArch";
    };
  }, []);

  if (err) {
    return (
      <div className="min-h-screen flex items-center justify-center px-4 bg-gray-50">
        <div className="max-w-md w-full bg-white rounded-xl shadow-sm border border-gray-200 p-8 text-center">
          <div className="w-12 h-12 mx-auto rounded-full bg-red-100 flex items-center justify-center text-red-600">✕</div>
          <p className="mt-4 text-sm text-red-700">{err}</p>
          {retry && (
            <button type="button" onClick={() => window.location.reload()} className="mt-4 px-4 py-2 bg-amber-500 hover:bg-amber-600 text-white text-sm font-medium rounded-lg">
              Try again
            </button>
          )}
          <a href="/auth/login.html" className="block mt-4 text-sm text-amber-600 hover:underline">Back to sign in</a>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex items-center justify-center px-4 bg-gray-50">
      <div className="max-w-md w-full bg-white rounded-xl shadow-sm border border-gray-200 p-8 text-center">
        <div className="w-12 h-12 mx-auto rounded-full border-4 border-amber-200 border-t-amber-500 animate-spin" />
        <p className="mt-4 text-sm text-gray-600">Completing sign-in…</p>
      </div>
    </div>
  );
}
