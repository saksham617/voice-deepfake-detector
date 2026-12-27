import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { USE_MOCK } from "../config";
import { SignInPage } from "../pages/SignInPage";
import {
  endSession,
  getAuthConfig,
  getSignedInEmail,
  getToken,
  SIGNED_OUT_EVENT,
} from "../services/auth";

interface Account {
  /** Null when the server doesn't use accounts. */
  email: string | null;
  signOut: () => Promise<void>;
}

const AccountContext = createContext<Account>({ email: null, signOut: async () => {} });
export const useAccount = () => useContext(AccountContext);

type View = "loading" | "sign-in" | "app";

/**
 * Shows the app, or the sign-in page if the server requires an account. This only decides what
 * to display: the server checks the session on every request.
 */
export function AuthGate({ children }: { children: ReactNode }) {
  const [view, setView] = useState<View>(USE_MOCK ? "app" : "loading");
  const [email, setEmail] = useState<string | null>(null);
  const [signupOpen, setSignupOpen] = useState(false);

  useEffect(() => {
    if (USE_MOCK) return;
    let current = true;

    const check = async () => {
      const config = await getAuthConfig();
      if (!current) return;
      setSignupOpen(config?.signup_open ?? false);
      // An unreachable server also lands in the app, where each page reports the problem itself.
      if (!config?.login_required) return setView("app");
      if (!getToken()) return setView("sign-in");
      const signedInAs = await getSignedInEmail(); // an expired session fires SIGNED_OUT_EVENT
      if (!current || !getToken()) return;
      setEmail(signedInAs);
      setView("app");
    };

    const onSignedOut = () => {
      setEmail(null);
      setView("sign-in");
    };

    void check();
    window.addEventListener(SIGNED_OUT_EVENT, onSignedOut);
    return () => {
      current = false;
      window.removeEventListener(SIGNED_OUT_EVENT, onSignedOut);
    };
  }, []);

  if (view === "loading") return <div className="min-h-screen bg-canvas" />;
  if (view === "sign-in") {
    return (
      <SignInPage
        signupOpen={signupOpen}
        onSignedIn={(signedInAs) => {
          setEmail(signedInAs);
          setView("app");
        }}
      />
    );
  }
  return (
    <AccountContext.Provider value={{ email, signOut: endSession }}>
      {children}
    </AccountContext.Provider>
  );
}
