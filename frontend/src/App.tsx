import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  FileCheck2,
  Inbox,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import CrossDomainView from "./components/CrossDomainView";
import GovernanceView from "./components/GovernanceView";
import QueueView from "./components/QueueView";
import UnderwritingView from "./components/UnderwritingView";
import type { LoanRecord, UnderwriteConfig } from "./types";

type NavKey = "underwriting" | "queue" | "cross_domain" | "governance";

const NAV_ITEMS: { key: NavKey; label: string; icon: typeof FileCheck2; subtitle: string }[] = [
  {
    key: "underwriting",
    label: "Underwriting Desk",
    icon: FileCheck2,
    subtitle: "Loan intake, adverse-action gating & recourse",
  },
  {
    key: "queue",
    label: "Escalation Queue",
    icon: Inbox,
    subtitle: "Blocked notices awaiting underwriter review",
  },
  {
    key: "cross_domain",
    label: "Clinical & CSV Audit",
    icon: Layers,
    subtitle: "Cross-domain screening & custom CSV upload",
  },
  {
    key: "governance",
    label: "Model Governance",
    icon: BarChart3,
    subtitle: "RQ1–RQ4 empirical stability benchmarks",
  },
];

export default function App() {
  const [nav, setNav] = useState<NavKey>("underwriting");
  const [modelKey, setModelKey] = useState("random_forest");
  const [sigma, setSigma] = useState(0.14);
  const [nProbes, setNProbes] = useState(6);

  const [config, setConfig] = useState<UnderwriteConfig | null>(null);
  const [activePreset, setActivePreset] = useState("borderline");
  const [applicantName, setApplicantName] = useState("Rohan Kulkarni");
  const [loanPurpose, setLoanPurpose] = useState("Small Business Expansion");
  const [features, setFeatures] = useState<Record<string, number>>({});
  const [evalResult, setEvalResult] = useState<LoanRecord | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [queueItems, setQueueItems] = useState<LoanRecord[]>([]);

  const runEvaluate = useCallback(
    async (
      name: string,
      purpose: string,
      feats: Record<string, number>,
      mKey: string,
      sig: number,
      probes: number,
      logToQueue: boolean
    ) => {
      setEvaluating(true);
      try {
        const res = await fetch("/api/underwrite/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            applicant_name: name,
            loan_purpose: purpose,
            model_key: mKey,
            sigma: sig,
            n_probes: probes,
            log_to_queue: logToQueue,
            features: feats,
          }),
        });
        const data: LoanRecord = await res.json();
        setEvalResult(data);
        if (logToQueue) {
          const qRes = await fetch(`/api/queue?model_key=${mKey}&sigma=${sig}`);
          const qData = await qRes.json();
          setQueueItems(qData.items || []);
        }
      } finally {
        setEvaluating(false);
      }
    },
    []
  );

  // Load config + initial preset + queue on model/sigma change
  useEffect(() => {
    let cancelled = false;
    fetch(`/api/underwrite/config?model_key=${modelKey}`)
      .then((r) => r.json())
      .then(async (cfg: UnderwriteConfig) => {
        if (cancelled) return;
        setConfig(cfg);
        const preset = cfg.presets[activePreset] || cfg.presets.borderline;
        setApplicantName(preset.applicant_name);
        setLoanPurpose(preset.loan_purpose);
        setFeatures(preset.features);

        const qRes = await fetch(`/api/queue?model_key=${modelKey}&sigma=${sigma}`);
        const qData = await qRes.json();
        if (!cancelled) setQueueItems(qData.items || []);

        await runEvaluate(
          preset.applicant_name,
          preset.loan_purpose,
          preset.features,
          modelKey,
          sigma,
          nProbes,
          false
        );
      });
    return () => {
      cancelled = true;
    };
  }, [modelKey, sigma]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleSelectPreset = (presetKey: string) => {
    if (!config) return;
    const p = config.presets[presetKey];
    if (!p) return;
    setActivePreset(presetKey);
    setApplicantName(p.applicant_name);
    setLoanPurpose(p.loan_purpose);
    setFeatures(p.features);
    runEvaluate(p.applicant_name, p.loan_purpose, p.features, modelKey, sigma, nProbes, false);
  };

  const handleEvaluateClick = (logToQueue: boolean, overrideFeatures?: Record<string, number>) => {
    const used = overrideFeatures || features;
    if (overrideFeatures) setFeatures(overrideFeatures);
    runEvaluate(applicantName, loanPurpose, used, modelKey, sigma, nProbes, logToQueue);
  };

  const handleResolveQueue = async (loanId: string, action: "approve" | "deny", note: string) => {
    const res = await fetch(`/api/queue/${loanId}/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action,
        officer_note: note,
        model_key: modelKey,
        sigma,
      }),
    });
    if (res.ok) {
      const updated: LoanRecord = await res.json();
      setQueueItems((prev) => prev.map((it) => (it.loan_id === loanId ? updated : it)));
    }
  };

  const escalatedCount = queueItems.filter((i) => i.compliance_status.startsWith("Escalated")).length;
  const activeNav = NAV_ITEMS.find((n) => n.key === nav)!;

  return (
    <div className="min-h-screen flex bg-[#F6F5F1] text-[#141413]">
      {/* Sticky Editorial Left Navigation Rail */}
      <aside className="w-60 shrink-0 sticky top-0 h-screen bg-white border-r border-[#E6E4DD] flex flex-col justify-between overflow-y-auto">
        <div>
          {/* Geometric Brand Lockup */}
          <div className="px-5 py-5 border-b border-[#E6E4DD] flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-[#14533D] flex items-center justify-center text-white">
              <ShieldCheck className="w-4 h-4" strokeWidth={2.2} />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-[#141413]">VeritasCredit</div>
              <div className="text-[11px] text-[#8C8A82]">Adverse-Action Compliance</div>
            </div>
          </div>

          {/* Primary Navigation */}
          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = nav === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setNav(item.key)}
                  className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                    isActive
                      ? "bg-[#F0F7F4] text-[#14533D] font-semibold"
                      : "text-[#57564F] hover:bg-[#FAF9F6] hover:text-[#141413]"
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="w-4 h-4" strokeWidth={1.85} />
                    {item.label}
                  </span>
                  {item.key === "queue" && escalatedCount > 0 && (
                    <span className="font-mono text-[11px] px-1.5 py-0.5 rounded-full bg-[#FFFBEB] text-[#92400E] border border-[#FDE68A]">
                      {escalatedCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Policy Controls at Bottom of Rail */}
        <div className="p-4 border-t border-[#E6E4DD] space-y-4 bg-[#FAF9F6]">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Underwriting Policy
          </div>

          <div>
            <label className="block text-xs font-medium text-[#57564F] mb-1">
              Scoring Model
            </label>
            <select
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs bg-white border border-[#DFDDD4] rounded-lg focus:outline-none focus:border-[#14533D]"
            >
              {(config?.models || [{ key: "random_forest", name: "Random Forest" }]).map((m) => (
                <option key={m.key} value={m.key}>
                  {m.name.split(" (")[0]}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-[#57564F] font-medium">Verification Jitter (σ)</span>
              <span className="font-mono font-semibold text-[#141413]">{sigma.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.04}
              max={0.35}
              step={0.02}
              value={sigma}
              onChange={(e) => setSigma(parseFloat(e.target.value))}
              className="w-full accent-[#14533D] cursor-pointer"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-[#57564F] font-medium">Stress Probes (N)</span>
              <span className="font-mono font-semibold text-[#141413]">{nProbes}</span>
            </div>
            <input
              type="range"
              min={4}
              max={12}
              step={2}
              value={nProbes}
              onChange={(e) => setNProbes(parseInt(e.target.value, 10))}
              className="w-full accent-[#14533D] cursor-pointer"
            />
          </div>
        </div>
      </aside>

      {/* Main Content Workspace */}
      <main className="flex-1 min-w-0 flex flex-col">
        {/* Clean Editorial Header */}
        <header className="bg-white border-b border-[#E6E4DD] px-8 py-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold text-[#141413] tracking-tight">
              {activeNav.label}
            </h1>
            <p className="text-xs text-[#57564F]">{activeNav.subtitle}</p>
          </div>

          <div className="flex items-center gap-2.5 text-xs">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#F0FDF4] text-[#166534] border border-[#BBF7D0] font-medium">
              <Activity className="w-3.5 h-3.5" />
              Reason-Code Pressure Gate Active
            </span>
          </div>
        </header>

        <div className="p-6 lg:p-8 max-w-[1380px] w-full">
          {nav === "underwriting" && config && (
            <UnderwritingView
              config={config}
              modelKey={modelKey}
              sigma={sigma}
              nProbes={nProbes}
              activePreset={activePreset}
              applicantName={applicantName}
              loanPurpose={loanPurpose}
              features={features}
              result={evalResult}
              loading={evaluating}
              onSelectPreset={handleSelectPreset}
              onChangeName={setApplicantName}
              onChangePurpose={setLoanPurpose}
              onChangeFeature={(name, val) => setFeatures((prev) => ({ ...prev, [name]: val }))}
              onEvaluate={handleEvaluateClick}
            />
          )}

          {nav === "queue" && (
            <QueueView
              items={queueItems}
              modelKey={modelKey}
              sigma={sigma}
              onResolve={handleResolveQueue}
            />
          )}

          {nav === "cross_domain" && <CrossDomainView modelKey={modelKey} sigma={sigma} />}

          {nav === "governance" && <GovernanceView />}
        </div>
      </main>
    </div>
  );
}
