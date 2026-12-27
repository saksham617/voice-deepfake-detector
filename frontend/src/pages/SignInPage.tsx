import { useState, type FormEvent } from "react";
import { ShieldIcon } from "../components/icons";
import { startSession } from "../services/auth";

const MIN_PASSWORD_LENGTH = 10; // backend/accounts.py MIN_PASSWORD

interface SignInPageProps {
  signupOpen: boolean;
  onSignedIn: (email: string) => void;
}

const inputClass =
  "mt-1.5 w-full rounded-xl border border-line bg-panel-raised px-3.5 py-2.5 text-sm text-ink outline-none focus:border-safe";

export function SignInPage({ signupOpen, onSignedIn }: SignInPageProps) {
  const [creating, setCreating] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onSignedIn(await startSession(creating ? "signup" : "login", email, password));
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };

  return (
    <main className="grid min-h-screen place-items-center bg-canvas px-4 font-plexSans">
      <div className="w-full max-w-sm">
        <div className="mb-6 flex items-center justify-center gap-2.5">
          <span className="grid h-8 w-8 place-items-center rounded-md bg-safe-dim text-safe">
            <ShieldIcon className="h-4 w-4" />
          </span>
          <span className="text-lg font-semibold text-ink">VoiceGuard</span>
        </div>

        <form onSubmit={submit} className="rounded-2xl border border-line bg-panel p-6">
          <h1 className="text-lg font-semibold text-ink">
            {creating ? "Create an account" : "Sign in"}
          </h1>
          <p className="mt-1 text-sm text-ink-dim">Only you can see your reports and contacts.</p>

          <label className="mt-5 block text-sm text-ink-dim">
            Email
            <input
              type="email"
              required
              autoFocus
              autoComplete="username"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className={inputClass}
            />
          </label>
          <label className="mt-4 block text-sm text-ink-dim">
            Password
            <input
              type="password"
              required
              minLength={creating ? MIN_PASSWORD_LENGTH : undefined}
              autoComplete={creating ? "new-password" : "current-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className={inputClass}
            />
          </label>
          {creating && (
            <p className="mt-1.5 text-xs text-ink-faint">
              At least {MIN_PASSWORD_LENGTH} characters. It can't be reset by email yet, so save it
              somewhere safe.
            </p>
          )}

          {error && (
            <p role="alert" className="mt-4 text-sm text-high">
              {error}
            </p>
          )}

          <button
            type="submit"
            disabled={busy}
            className="mt-5 w-full rounded-xl bg-safe px-4 py-3 text-sm font-semibold text-canvas transition-opacity hover:opacity-90 disabled:opacity-60"
          >
            {busy ? "Please wait…" : creating ? "Create account" : "Sign in"}
          </button>
        </form>

        {signupOpen && (
          <p className="mt-4 text-center text-sm text-ink-dim">
            {creating ? "Already have an account?" : "New here?"}{" "}
            <button
              type="button"
              onClick={() => {
                setCreating(!creating);
                setError(null);
              }}
              className="font-medium text-ink underline underline-offset-2"
            >
              {creating ? "Sign in" : "Create an account"}
            </button>
          </p>
        )}
      </div>
    </main>
  );
}
