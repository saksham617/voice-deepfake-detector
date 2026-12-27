/**
 * Login session: where the token is kept, and the `fetch` that sends it.
 *
 * The token lives in localStorage and goes in a header, not a cookie, because the site and the
 * backend are on different domains and browsers increasingly block cookies between them.
 */

import { API_BASE_URL } from "../config";

const TOKEN_KEY = "voiceguard.token";
/** Fired when the session ends, so AuthGate can show the sign-in page. */
export const SIGNED_OUT_EVENT = "voiceguard:signed-out";

export interface AuthConfig {
  login_required: boolean;
  signup_open: boolean;
}

export const getToken = (): string | null => localStorage.getItem(TOKEN_KEY);

export function signOutLocally(): void {
  localStorage.removeItem(TOKEN_KEY);
  window.dispatchEvent(new Event(SIGNED_OUT_EVENT));
}

/** `fetch` for the backend: adds the session token and notices when it has expired. */
export async function apiFetch(url: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(url, { ...init, headers });
  // Ignore a late reply to an old token, which must not end a session that has just begun.
  if (response.status === 401 && getToken() === token) signOutLocally();
  return response;
}

/** Null when the server can't be reached or doesn't have accounts. */
export async function getAuthConfig(): Promise<AuthConfig | null> {
  try {
    const response = await fetch(`${API_BASE_URL}/auth/config`);
    return response.ok ? ((await response.json()) as AuthConfig) : null;
  } catch {
    return null;
  }
}

export async function getSignedInEmail(): Promise<string | null> {
  try {
    const response = await apiFetch(`${API_BASE_URL}/auth/me`);
    return response.ok ? ((await response.json()) as { email: string | null }).email : null;
  } catch {
    return null;
  }
}

/** Signs in or creates an account. Throws an Error whose message can be shown to the user. */
export async function startSession(
  action: "login" | "signup",
  email: string,
  password: string,
): Promise<string> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/auth/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || typeof body?.token !== "string") {
    throw new Error(
      typeof body?.detail === "string" ? body.detail : "Something went wrong. Please try again.",
    );
  }
  localStorage.setItem(TOKEN_KEY, body.token);
  return body.email;
}

export async function endSession(): Promise<void> {
  // Sign out here even if the server can't be told; the token expires there on its own.
  await apiFetch(`${API_BASE_URL}/auth/logout`, { method: "POST" }).catch(() => {});
  signOutLocally();
}
