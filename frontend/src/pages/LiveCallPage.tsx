import { CircularGauge } from "../components/CircularGauge";
import { AlertIcon, PhoneIcon } from "../components/icons";
import { TIER_STYLES, type RiskTier } from "../components/VerdictCard";
import { useLiveCall, type RiskLevel } from "../hooks/useLiveCall";

/** The backend decides the level (config.yaml `risk`); the page only colours it. */
const LEVEL_TIER: Record<RiskLevel, RiskTier> = {
  NONE: "safe",
  LOW: "safe",
  MEDIUM: "medium",
  HIGH: "high",
};

const LEVEL_LABEL: Record<RiskLevel, string> = {
  NONE: "No sign of AI",
  LOW: "Low risk",
  MEDIUM: "Elevated risk",
  HIGH: "High risk",
};

export function LiveCallPage() {
  const { status, error, history, hearingSpeech, alerted, start, stop } = useLiveCall();
  const running = status === "live" || status === "connecting";
  const latest = history.length > 0 ? history[history.length - 1] : null;
  const styles = TIER_STYLES[latest ? LEVEL_TIER[latest.level] : "safe"];

  const statusLabel = {
    idle: "Ready",
    connecting: "Connecting",
    live: hearingSpeech ? "Analyzing" : "Listening for speech",
    ended: "Call ended",
  }[status];

  return (
    <div className="min-h-full bg-canvas px-4 py-8 sm:px-8">
      <div className="mx-auto max-w-5xl">
        <header className="mb-6">
          <h2 className="flex items-center gap-2 text-xl font-semibold text-ink">
            Live call
            <span className="rounded-full border border-line bg-panel px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-medium">
              Beta
            </span>
          </h2>
          <p className="mt-1 text-sm text-ink-dim">
            Put your phone call on speaker near this device's microphone to check
            the voice as you talk.
          </p>
        </header>

        <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[360px_1fr]">
          {/* Left column: call control */}
          <section className="rounded-2xl border border-line bg-panel p-5">
            <h3 className="mb-4 text-sm font-semibold text-ink">Call status</h3>

            <div className="flex flex-col items-center gap-4 rounded-xl border border-line bg-panel-raised px-6 py-8 text-center">
              <span className="grid h-12 w-12 place-items-center rounded-full bg-safe-dim text-safe">
                <PhoneIcon className="h-5 w-5" />
              </span>
              <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-dim">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    running ? "bg-high animate-glowpulse" : "bg-ink-faint"
                  }`}
                />
                {statusLabel}
              </span>
              <p className="text-xs text-ink-dim">
                {running
                  ? "The first result takes about 5 seconds of speech."
                  : "Your microphone is only used while a call is being monitored."}
              </p>
            </div>

            {running ? (
              <button
                type="button"
                onClick={stop}
                className="mt-4 w-full rounded-xl bg-high px-4 py-3 text-sm font-semibold text-canvas transition-opacity hover:opacity-90"
              >
                Stop monitoring
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void start()}
                className="mt-4 w-full rounded-xl bg-safe px-4 py-3 text-sm font-semibold text-canvas transition-opacity hover:opacity-90"
              >
                Start monitoring
              </button>
            )}

            {error && (
              <p role="alert" className="mt-3 text-sm text-high">
                {error}
              </p>
            )}
          </section>

          {/* Right column: risk gauge + timeline */}
          <section className="space-y-4">
            {alerted && (
              <div
                role="alert"
                className="flex items-start gap-3 rounded-2xl border border-line bg-high-dim p-4 text-high"
              >
                <AlertIcon className="mt-0.5 h-5 w-5 shrink-0" />
                <div>
                  <p className="text-sm font-semibold">This voice is likely AI-generated</p>
                  <p className="mt-1 text-sm text-ink-dim">
                    Don't share codes, passwords or money. Hang up and call the person back on a
                    number you already know.
                  </p>
                </div>
              </div>
            )}

            <div className="flex items-center gap-6 rounded-2xl border border-line bg-panel p-6">
              <CircularGauge value={latest?.risk ?? 0} strokeColorClass={styles.stroke} />
              <div className="min-w-0">
                <p className="text-[11px] font-medium uppercase tracking-wider text-ink-faint">
                  Current risk
                </p>
                <p className={`mt-1 text-xl font-semibold ${styles.text}`}>
                  {latest ? LEVEL_LABEL[latest.level] : "Waiting for speech"}
                </p>
                <p className="mt-1 text-sm text-ink-dim">
                  Synthetic-voice score:{" "}
                  <span className="font-plexMono text-ink">{latest?.risk ?? "–"}</span>/100
                </p>
              </div>
            </div>

            <div className="rounded-2xl border border-line bg-panel p-5">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-ink">Risk timeline</h3>
                <span className="text-[11px] text-ink-faint">one bar per second of speech</span>
              </div>
              <div className="flex h-32 items-end gap-1">
                {history.length === 0 ? (
                  <div className="flex h-full w-full items-center justify-center text-xs text-ink-faint">
                    No call data yet.
                  </div>
                ) : (
                  history.map(({ risk, level }, i) => {
                    const barTier = LEVEL_TIER[level];
                    const barColor =
                      barTier === "safe" ? "bg-safe" : barTier === "medium" ? "bg-medium" : "bg-high";
                    return (
                      <div
                        key={i}
                        className={`min-w-[4px] flex-1 rounded-t-sm ${barColor}`}
                        style={{ height: `${Math.max(4, risk)}%` }}
                        title={`${risk}/100`}
                      />
                    );
                  })
                )}
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
