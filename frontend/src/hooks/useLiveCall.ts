/**
 * useLiveCall — streams microphone audio to the backend's live-call socket
 * (backend/api/websocket.py) and exposes the rolling risk it sends back.
 *
 * The browser can't hear a phone call directly, so the call has to be on
 * speaker near the microphone. The backend files one report per finished call.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE_URL } from "../config";
import { getToken, signOutLocally } from "../services/auth";
import workletUrl from "../../live-call/static/js/pcm-worklet.js?url";

export type LiveCallStatus = "idle" | "connecting" | "live" | "ended";
export type RiskLevel = "NONE" | "LOW" | "MEDIUM" | "HIGH";

export interface LiveScore {
  /** Rolling risk, 0-100. */
  risk: number;
  level: RiskLevel;
}

const STREAM_URL = `${API_BASE_URL.replace(/^http/, "ws")}/live-call/ws/stream`;
const HISTORY_LENGTH = 60;
/** Close code the server uses when the session has expired (backend/api/auth.py). */
const WS_UNAUTHORIZED = 4401;

export function useLiveCall() {
  const [status, setStatus] = useState<LiveCallStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<LiveScore[]>([]);
  const [hearingSpeech, setHearingSpeech] = useState(false);
  const [alerted, setAlerted] = useState(false);
  /** Releases the current call's mic and socket; null when no call is running. */
  const stopRef = useRef<(() => void) | null>(null);

  const stop = useCallback(() => {
    stopRef.current?.();
    stopRef.current = null;
    setHearingSpeech(false);
    setStatus((s) => (s === "live" || s === "connecting" ? "ended" : s));
  }, []);

  const start = useCallback(async () => {
    stopRef.current?.();
    setError(null);
    setHistory([]);
    setAlerted(false);
    setHearingSpeech(false);
    setStatus("connecting");

    let active = true;
    let stream: MediaStream | null = null;
    let ctx: AudioContext | null = null;
    let ws: WebSocket | null = null;

    const release = () => {
      active = false;
      stream?.getTracks().forEach((track) => track.stop());
      void ctx?.close().catch(() => {});
      if (ws?.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "end" })); // the server finishes up and closes
      } else {
        ws?.close();
      }
    };
    stopRef.current = release;

    const fail = (message: string) => {
      if (!active) return;
      setError(message);
      stop();
    };

    try {
      // The browser's voice clean-up would alter the very traces the model looks for.
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (err) {
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      fail(
        denied
          ? "Microphone access was denied. Allow it in your browser settings and try again."
          : "Could not access the microphone. Please check your device and try again.",
      );
      return;
    }
    if (!active) {
      stream.getTracks().forEach((track) => track.stop()); // ended while asking for permission
      return;
    }

    try {
      ctx = new AudioContext();
      await ctx.audioWorklet.addModule(workletUrl);
      if (!active) return;
      const node = new AudioWorkletNode(ctx, "pcm-worklet");
      ctx.createMediaStreamSource(stream).connect(node);
      node.connect(ctx.destination); // keeps the worklet running; it outputs silence

      const { sampleRate } = ctx;
      const socket = new WebSocket(STREAM_URL);
      ws = socket;
      node.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
        if (active && socket.readyState === WebSocket.OPEN) socket.send(event.data);
      };
      socket.onopen = () => {
        if (!active) return socket.close();
        const token = getToken();
        if (token) socket.send(JSON.stringify({ type: "auth", token })); // must come first
        socket.send(JSON.stringify({ type: "config", input_sample_rate: sampleRate }));
        setStatus("live");
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        if (!active) return;
        const msg = JSON.parse(event.data);
        if (msg.type === "vad_skip") setHearingSpeech(false);
        if (msg.type !== "score") return;
        setHearingSpeech(true);
        const score = { risk: Math.round(msg.risk.score * 100), level: msg.risk.level };
        setHistory((h) => [...h, score].slice(-HISTORY_LENGTH));
        if (msg.alert) setAlerted(true);
      };
      socket.onclose = (event) => {
        if (event.code === WS_UNAUTHORIZED) signOutLocally();
        fail("Lost the connection to the analysis server. Check that it's running and try again.");
      };
    } catch {
      fail("This browser couldn't start live audio analysis. Please try a recent browser.");
    }
  }, [stop]);

  // Release the mic if the user leaves the page mid-call.
  useEffect(() => () => stopRef.current?.(), []);

  return { status, error, history, hearingSpeech, alerted, start, stop };
}
