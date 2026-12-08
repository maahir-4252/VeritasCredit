import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Compass,
  FileCheck2,
  Inbox,
  Layers,
  Menu,
  ShieldCheck,
  SlidersHorizontal,
  X,
} from "lucide-react";
import CrossDomainView from "./components/CrossDomainView";
import GovernanceView from "./components/GovernanceView";
import GuidedTourPanel, { TOUR_STEPS } from "./components/GuidedTourPanel";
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
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [tourOpen, setTourOpen] = useState(false);
  const [tourStep, setTourStep] = useState(0);
  const [modelKey, setModelKey] = useState("random_forest");
  const [sigma, setSigma] = useState(0.14);
  const [nProbes, setNProbes] = useState(6);
  const [liveAutoEval, setLiveAutoEval] = useState(true);

  const [config, setConfig] = useState<UnderwriteConfig | null>(null);
  const [activePreset, setActivePreset] = useState("borderline");
  const [applicantName, setApplicantName] = useState("Rohan Kulkarni");
  const [loanPurpose, setLoanPurpose] = useState("Small Business Expansion");
  const [features, setFeatures] = useState<Record<string, number>>({});
  const [evalResult, setEvalResult] = useState<LoanRecord | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [queueItems, setQueueItems] = useState<LoanRecord[]>([]);

  const debounceRef = useRef<number | null>(null);
  const skipNextAutoRef = useRef(false);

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
      if (Object.keys(feats).length === 0) return;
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
        skipNextAutoRef.current = true;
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

  // Real-time debounced re-evaluation when inputs or stress probe count change
  useEffect(() => {
    if (!liveAutoEval || Object.keys(features).length === 0) return;
    if (skipNextAutoRef.current) {
      skipNextAutoRef.current = false;
      return;
    }
    if (debounceRef.current) window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => {
      runEvaluate(applicantName, loanPurpose, features, modelKey, sigma, nProbes, false);
    }, 420);
    return () => {
      if (debounceRef.current) window.clearTimeout(debounceRef.current);
    };
  }, [features, nProbes, liveAutoEval]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleSelectPreset = (presetKey: string) => {
    if (!config) return;
    const p = config.presets[presetKey];
    if (!p) return;
    skipNextAutoRef.current = true;
    setActivePreset(presetKey);
    setApplicantName(p.applicant_name);
    setLoanPurpose(p.loan_purpose);
    setFeatures(p.features);
    runEvaluate(p.applicant_name, p.loan_purpose, p.features, modelKey, sigma, nProbes, false);
  };

  const handleEvaluateClick = (logToQueue: boolean, overrideFeatures?: Record<string, number>) => {
    const used = overrideFeatures || features;
    if (overrideFeatures) {
      skipNextAutoRef.current = true;
      setFeatures(overrideFeatures);
    }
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

  const executeTourStepAction = (stepId: string) => {
    if (!config) return;
    if (stepId === "intro" || stepId === "intake_form" || stepId === "decision_gate") {
      setNav("underwriting");
      handleSelectPreset("borderline");
    } else if (stepId === "live_income_edit") {
      setNav("underwriting");
      const base = config.presets.borderline.features;
      const updated = { ...base, annual_income_k: 85 };
      skipNextAutoRef.current = true;
      setActivePreset("borderline");
      setApplicantName(config.presets.borderline.applicant_name);
      setLoanPurpose(config.presets.borderline.loan_purpose);
      setFeatures(updated);
      runEvaluate(
        config.presets.borderline.applicant_name,
        config.presets.borderline.loan_purpose,
        updated,
        modelKey,
        sigma,
        nProbes,
        false
      );
    } else if (stepId === "path_approval") {
      setNav("underwriting");
      if (evalResult?.improvement_plan?.found && evalResult.improvement_plan.recommended_features) {
        handleEvaluateClick(false, evalResult.improvement_plan.recommended_features);
      } else {
        handleSelectPreset("borderline");
      }
    } else if (stepId === "prime_case") {
      setNav("underwriting");
      handleSelectPreset("prime");
    } else if (stepId === "escalation_queue") {
      setNav("queue");
    } else if (stepId === "clinical_csv") {
      setNav("cross_domain");
    } else if (stepId === "governance") {
      setNav("governance");
    }
  };

  const handleSelectTourStep = (idx: number) => {
    const clamped = Math.max(0, Math.min(TOUR_STEPS.length - 1, idx));
    setTourStep(clamped);
    executeTourStepAction(TOUR_STEPS[clamped].id);
  };

  const SidebarContent = (
    <div className="flex flex-col justify-between h-full">
      <div>
        <div className="px-5 py-5 border-b border-[#E6E4DD] flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-[#14533D] flex items-center justify-center text-white">
              <ShieldCheck className="w-4 h-4" strokeWidth={2.2} />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-[#141413]">VeritasCredit</div>
              <div className="text-[11px] text-[#8C8A82]">Adverse-Action Compliance</div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 rounded-lg text-[#57564F] hover:bg-[#F6F5F1]"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = nav === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => {
                  setNav(item.key);
                  setMobileMenuOpen(false);
                }}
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
    </div>
  );

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#F6F5F1] text-[#141413]">
      {/* Desktop Sticky Navigation Rail */}
      <aside className="hidden lg:flex w-64 shrink-0 sticky top-0 h-screen bg-white border-r border-[#E6E4DD] flex-col overflow-y-auto">
        {SidebarContent}
      </aside>

      {/* Mobile Slide-Out Navigation Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/30"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] h-full bg-white border-r border-[#E6E4DD] overflow-y-auto shadow-xl">
            {SidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Workspace */}
      <main className="flex-1 min-w-0 flex flex-col">
        <header className="bg-white border-b border-[#E6E4DD] px-4 sm:px-6 lg:px-8 py-3.5 sm:py-4 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-20 lg:static">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-[#E6E4DD] bg-[#FAF9F6] text-[#141413] hover:bg-[#ECEAE3] shrink-0"
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="min-w-0">
              <h1 className="text-base sm:text-lg font-semibold text-[#141413] tracking-tight truncate">
                {activeNav.label}
              </h1>
              <p className="text-xs text-[#57564F] truncate hidden sm:block">
                {activeNav.subtitle}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs shrink-0">
            <button
              type="button"
              onClick={() => {
                const next = !tourOpen;
                setTourOpen(next);
                if (next) handleSelectTourStep(0);
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border font-semibold cursor-pointer transition-colors ${
                tourOpen
                  ? "bg-[#14533D] text-white border-[#14533D]"
                  : "bg-[#FAF9F6] text-[#14533D] border-[#14533D]/30 hover:bg-[#F0F7F4]"
              }`}
            >
              <Compass className="w-3.5 h-3.5" />
              <span>{tourOpen ? "Tour Active" : "Guided Tour"}</span>
            </button>

            <span className="inline-flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-full bg-[#F0FDF4] text-[#166534] border border-[#BBF7D0] font-medium">
              <Activity className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Reason-Code Pressure Gate Active</span>
              <span className="md:hidden">Gate Active</span>
            </span>
          </div>
        </header>

        <div className="p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto">
          <div className={tourOpen ? "grid grid-cols-1 lg:grid-cols-12 gap-6 items-start" : ""}>
            {tourOpen && (
              <div className="lg:col-span-4 lg:sticky lg:top-6">
                <GuidedTourPanel
                  stepIndex={tourStep}
                  onSelectStep={handleSelectTourStep}
                  onTriggerAction={executeTourStepAction}
                  onClose={() => setTourOpen(false)}
                />
              </div>
            )}

            <div className={tourOpen ? "lg:col-span-8 min-w-0" : ""}>
              {nav === "underwriting" && config && (
                <UnderwritingView
                  config={config}
                  modelKey={modelKey}
                  sigma={sigma}
                  nProbes={nProbes}
                  liveAutoEval={liveAutoEval}
                  onToggleLiveAutoEval={setLiveAutoEval}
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
          </div>
        </div>
      </main>
    </div>
  );
}
