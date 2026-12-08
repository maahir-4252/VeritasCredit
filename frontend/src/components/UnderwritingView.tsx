import { useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileText,
  Lock,
  Radio,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import type { FeatureSchemaItem, LoanRecord, UnderwriteConfig } from "../types";

interface Props {
  config: UnderwriteConfig;
  modelKey: string;
  sigma: number;
  nProbes: number;
  liveAutoEval: boolean;
  onToggleLiveAutoEval: (v: boolean) => void;
  activePreset: string;
  applicantName: string;
  loanPurpose: string;
  features: Record<string, number>;
  result: LoanRecord | null;
  loading: boolean;
  onSelectPreset: (presetKey: string) => void;
  onChangeName: (v: string) => void;
  onChangePurpose: (v: string) => void;
  onChangeFeature: (name: string, val: number) => void;
  onEvaluate: (logToQueue: boolean, overrideFeatures?: Record<string, number>) => void;
}

const FIELD_META: Record<string, { label: string; unit?: string; group: "financial" | "bureau" }> = {
  annual_income_k: { label: "Annual Income", unit: "$k", group: "financial" },
  loan_amount_k: { label: "Loan Principal", unit: "$k", group: "financial" },
  savings_balance_k: { label: "Liquid Savings", unit: "$k", group: "financial" },
  debt_to_income: { label: "Debt-to-Income", unit: "ratio", group: "financial" },
  monthly_payment_k: { label: "Est. Monthly Pmt", unit: "$k", group: "financial" },
  employment_years: { label: "Employer Tenure", unit: "yrs", group: "financial" },
  credit_score: { label: "Bureau Score", unit: "pts", group: "bureau" },
  bureau_risk_index: { label: "Bureau Risk Index", unit: "idx", group: "bureau" },
  credit_utilization: { label: "Credit Utilization", unit: "%", group: "bureau" },
  late_payments_2yr: { label: "Late Pmts (24m)", unit: "cnt", group: "bureau" },
  num_open_accounts: { label: "Open Credit Lines", unit: "cnt", group: "bureau" },
  age: { label: "Applicant Age", unit: "yrs", group: "bureau" },
  is_homeowner: { label: "Homeowner", group: "bureau" },
  has_collateral: { label: "Pledged Collateral", group: "bureau" },
};

const PURPOSES = [
  "Small Business Expansion",
  "Debt Consolidation",
  "Home Renovation",
  "Auto Refinance",
  "Education Financing",
];

function prettyFeatureName(name: string): string {
  return FIELD_META[name]?.label || name.replace(/_/g, " ");
}

export default function UnderwritingView({
  config,
  sigma,
  nProbes,
  liveAutoEval,
  onToggleLiveAutoEval,
  activePreset,
  applicantName,
  loanPurpose,
  features,
  result,
  loading,
  onSelectPreset,
  onChangeName,
  onChangePurpose,
  onChangeFeature,
  onEvaluate,
}: Props) {
  const [formTab, setFormTab] = useState<"financial" | "bureau">("financial");
  const [chartTab, setChartTab] = useState<"bars" | "envelope">("bars");
  const [logToQueue, setLogToQueue] = useState(true);

  const schemaMap = new Map<string, FeatureSchemaItem>(config.schema.map((s) => [s.name, s]));
  const visibleFields = Object.entries(FIELD_META)
    .filter(([, meta]) => meta.group === formTab)
    .map(([name]) => name);

  const topAudit = (result?.feature_audit || []).slice(0, 8);
  const maxMag = Math.max(
    0.05,
    ...topAudit.map((r) => Math.max(Math.abs(r["SHAP Base"]), Math.abs(r["LIME Base"])))
  );

  return (
    <div className="space-y-5 sm:space-y-6">
      {/* Top Applicant Preset & Live Mode Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 bg-white border border-[#E6E4DD] rounded-xl px-4 sm:px-5 py-3.5 shadow-[0_1px_2px_rgba(20,20,19,0.03)]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-[#8C8A82] mr-1">
            Sample Case
          </span>
          {Object.entries(config.presets).map(([key, preset]) => {
            const active = activePreset === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => onSelectPreset(key)}
                className={`px-3 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-colors cursor-pointer ${
                  active
                    ? "bg-[#14533D] text-white"
                    : "bg-[#F6F5F1] text-[#57564F] hover:bg-[#ECEAE3] hover:text-[#141413]"
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs text-[#57564F]">
          <button
            type="button"
            onClick={() => onToggleLiveAutoEval(!liveAutoEval)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-medium cursor-pointer transition-colors ${
              liveAutoEval
                ? "bg-[#F0FDF4] text-[#166534] border-[#BBF7D0]"
                : "bg-[#F6F5F1] text-[#57564F] border-[#E6E4DD]"
            }`}
          >
            <Radio className={`w-3 h-3 ${liveAutoEval ? "animate-pulse" : ""}`} />
            {liveAutoEval ? "Real-Time Sync On" : "Manual Evaluate"}
          </button>
          <span className="hidden sm:inline text-[#D4D2C9]">|</span>
          <span>
            <strong className="text-[#141413] font-semibold">
              {config.active_model.name.split(" (")[0]}
            </strong>{" "}
            <span className="font-mono text-[#8C8A82]">(AUC {config.active_model.auc.toFixed(3)})</span>
          </span>
          <span className="hidden sm:inline text-[#D4D2C9]">|</span>
          <span className="font-mono">
            σ={sigma.toFixed(2)} · {nProbes} probes
          </span>
        </div>
      </div>

      {/* Main Responsive 2-Column Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 sm:gap-6 items-start">
        {/* Left: Application Form */}
        <div className="xl:col-span-5 bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-6 shadow-[0_1px_2px_rgba(20,20,19,0.03)]">
          <div className="flex items-center justify-between mb-4 sm:mb-5">
            <div>
              <h2 className="text-base font-semibold text-[#141413]">Loan Application</h2>
              <p className="text-xs text-[#57564F] mt-0.5">
                Edit any field to see real-time AI scoring &amp; reason-code stability.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 mb-5">
            <div>
              <label className="block text-xs font-medium text-[#57564F] mb-1.5">
                Applicant Name
              </label>
              <input
                type="text"
                value={applicantName}
                onChange={(e) => onChangeName(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg focus:outline-none focus:border-[#14533D]"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-[#57564F] mb-1.5">
                Loan Purpose
              </label>
              <select
                value={loanPurpose}
                onChange={(e) => onChangePurpose(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg focus:outline-none focus:border-[#14533D]"
              >
                {PURPOSES.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Segmented Section Tabs */}
          <div className="flex border-b border-[#E6E4DD] mb-4 gap-5 overflow-x-auto">
            <button
              type="button"
              onClick={() => setFormTab("financial")}
              className={`pb-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                formTab === "financial"
                  ? "border-[#14533D] text-[#14533D]"
                  : "border-transparent text-[#8C8A82] hover:text-[#141413]"
              }`}
            >
              Financials &amp; Terms
            </button>
            <button
              type="button"
              onClick={() => setFormTab("bureau")}
              className={`pb-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                formTab === "bureau"
                  ? "border-[#14533D] text-[#14533D]"
                  : "border-transparent text-[#8C8A82] hover:text-[#141413]"
              }`}
            >
              Credit Bureau &amp; Assets
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 mb-5">
            {visibleFields.map((fname) => {
              const meta = FIELD_META[fname];
              const schema = schemaMap.get(fname);
              const val = features[fname] ?? 0;

              if (schema?.type === "Binary") {
                const isYes = Math.round(val) >= 1;
                return (
                  <div key={fname}>
                    <label className="block text-xs font-medium text-[#57564F] mb-1.5">
                      {meta.label}
                    </label>
                    <div className="grid grid-cols-2 bg-[#F6F5F1] p-1 rounded-lg border border-[#E6E4DD]">
                      <button
                        type="button"
                        onClick={() => onChangeFeature(fname, 0)}
                        className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                          !isYes ? "bg-white text-[#141413] shadow-xs" : "text-[#57564F]"
                        }`}
                      >
                        No
                      </button>
                      <button
                        type="button"
                        onClick={() => onChangeFeature(fname, 1)}
                        className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                          isYes ? "bg-white text-[#14533D] shadow-xs font-semibold" : "text-[#57564F]"
                        }`}
                      >
                        Yes
                      </button>
                    </div>
                  </div>
                );
              }

              return (
                <div key={fname}>
                  <label className="block text-xs font-medium text-[#57564F] mb-1.5">
                    {meta.label}
                  </label>
                  <div className="flex items-center bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg focus-within:border-[#14533D] overflow-hidden">
                    <input
                      type="number"
                      step={schema?.type === "Discrete" ? 1 : fname === "debt_to_income" ? 0.01 : 0.5}
                      min={schema?.min}
                      max={schema?.max}
                      value={Number.isFinite(val) ? val : 0}
                      onChange={(e) => onChangeFeature(fname, parseFloat(e.target.value) || 0)}
                      className="w-full px-3 py-2 text-sm bg-transparent tabular-nums focus:outline-none"
                    />
                    {meta.unit && (
                      <span className="px-2.5 text-xs font-mono text-[#8C8A82] bg-[#F2F0EA] h-full py-2 border-l border-[#E6E4DD] shrink-0">
                        {meta.unit}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center justify-between pt-3 border-t border-[#E6E4DD] gap-3">
            <label className="flex items-center gap-2 text-xs text-[#57564F] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={logToQueue}
                onChange={(e) => setLogToQueue(e.target.checked)}
                className="accent-[#14533D] rounded"
              />
              Log to Escalation Queue
            </label>

            <button
              type="button"
              disabled={loading}
              onClick={() => onEvaluate(logToQueue)}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-[#14533D] hover:bg-[#0F3F2E] text-white text-sm font-semibold transition-colors disabled:opacity-60 cursor-pointer"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  Updating...
                </>
              ) : (
                <>
                  Submit &amp; Run Gate
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right: Decision & Compliance Sheet */}
        <div className="xl:col-span-7 space-y-5">
          {result ? (
            <div className="bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-6 shadow-[0_1px_2px_rgba(20,20,19,0.03)]">
              {/* Decision Header */}
              <div className="flex flex-wrap items-center justify-between gap-2.5 pb-4 border-b border-[#E6E4DD]">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${
                      result.pred_label === 0
                        ? "bg-[#F0FDF4] text-[#166534] border-[#BBF7D0]"
                        : "bg-[#FEF2F2] text-[#991B1B] border-[#FECACA]"
                    }`}
                  >
                    {result.pred_label === 0 ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5" />
                    )}
                    {result.pred_label === 0 ? "DECISION: APPROVED" : "DECISION: DENIED"}
                  </span>

                  <span
                    className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${
                      result.gate_passed
                        ? "bg-[#F0FDF4] text-[#166534] border-[#BBF7D0]"
                        : "bg-[#FFFBEB] text-[#92400E] border-[#FDE68A]"
                    }`}
                  >
                    {result.gate_passed ? (
                      <ShieldCheck className="w-3.5 h-3.5" />
                    ) : (
                      <Lock className="w-3.5 h-3.5" />
                    )}
                    {result.gate_passed ? "GATE: AUTO-ISSUED" : "GATE: BLOCKED FOR REVIEW"}
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  {loading && <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#14533D]" />}
                  <span className="font-mono text-xs text-[#8C8A82]">{result.loan_id}</span>
                </div>
              </div>

              {/* 3 Tabular Stat Blocks */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 sm:gap-4 my-4 sm:my-5">
                <div className="bg-[#FAF9F6] border border-[#E6E4DD] rounded-lg p-3.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
                    Default Risk
                  </div>
                  <div className="text-2xl font-bold tabular-nums text-[#141413] mt-1">
                    {(result.prob_default * 100).toFixed(1)}%
                  </div>
                  <div className="text-xs text-[#57564F] mt-0.5">Threshold: 50.0%</div>
                </div>

                <div className="bg-[#FAF9F6] border border-[#E6E4DD] rounded-lg p-3.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
                    Explanation Trust
                  </div>
                  <div className="text-2xl font-bold tabular-nums text-[#141413] mt-1">
                    {result.trust_score.toFixed(0)}{" "}
                    <span className="text-sm font-medium text-[#8C8A82]">/ 100</span>
                  </div>
                  <div className="text-xs text-[#57564F] mt-0.5">
                    SHAP {result.shap_cos.toFixed(2)} · LIME {result.lime_cos.toFixed(2)}
                  </div>
                </div>

                <div className="bg-[#FAF9F6] border border-[#E6E4DD] rounded-lg p-3.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
                    Decision Hold Rate
                  </div>
                  <div className="text-2xl font-bold tabular-nums text-[#141413] mt-1">
                    {(result.pred_preservation * 100).toFixed(0)}%
                  </div>
                  <div className="text-xs text-[#57564F] mt-0.5">
                    Across {nProbes} stress probes
                  </div>
                </div>
              </div>

              {/* Compliance Gate Diagnosis */}
              <div
                className={`rounded-lg px-4 py-3 text-xs sm:text-sm border mb-5 ${
                  result.gate_passed
                    ? "bg-[#F0FDF4] border-[#BBF7D0] text-[#166534]"
                    : "bg-[#FEF2F2] border-[#FECACA] text-[#991B1B]"
                }`}
              >
                <span className="font-semibold">
                  {result.gate_passed ? "Compliance Gate Passed: " : "Automated Notice Blocked: "}
                </span>
                {result.gate_reason}
              </div>

              {/* Official Customer Notice + Path to Approval */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="border border-[#DFDDD4] rounded-lg p-4 bg-[#FAF9F6]">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#57564F] mb-2">
                    <FileText className="w-3.5 h-3.5 text-[#14533D]" />
                    {result.pred_label === 1
                      ? result.gate_passed
                        ? "Official Adverse-Action Notice"
                        : "Adverse-Action Draft (Held)"
                      : "Official Approval Summary"}
                  </div>
                  <div className="text-xs text-[#57564F] mb-2.5">
                    <strong className="text-[#141413]">{result.applicant_name}</strong> ·{" "}
                    {result.loan_purpose}
                  </div>
                  <ul className="space-y-2 text-xs text-[#141413]">
                    {result.reason_codes.map((rc, i) => (
                      <li
                        key={i}
                        className="leading-relaxed bg-white border border-[#E6E4DD] rounded-md px-2.5 py-1.5"
                      >
                        {rc}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="border border-[#DFDDD4] rounded-lg p-4 bg-white">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#57564F] mb-2">
                    Actionable Path to Approval
                  </div>
                  {result.pred_label === 1 && result.improvement_plan?.found ? (
                    <>
                      <p className="text-xs text-[#57564F] mb-2.5">
                        Recommended adjustments lower default risk from{" "}
                        <strong className="tabular-nums text-[#141413]">
                          {((result.improvement_plan.orig_prob || 0) * 100).toFixed(1)}%
                        </strong>{" "}
                        to{" "}
                        <strong className="tabular-nums text-[#166534]">
                          {((result.improvement_plan.new_prob || 0) * 100).toFixed(1)}%
                        </strong>
                        :
                      </p>
                      <div className="space-y-1.5 mb-3">
                        {result.improvement_plan.changes?.map((ch) => (
                          <div
                            key={ch.Feature}
                            className="flex flex-wrap items-center justify-between gap-1 text-xs bg-[#FAF9F6] border border-[#E6E4DD] rounded px-2.5 py-1.5"
                          >
                            <span className="font-medium text-[#141413]">
                              {prettyFeatureName(ch.Feature)}
                            </span>
                            <span className="font-mono text-[#57564F]">
                              {ch.Current} →{" "}
                              <strong className="text-[#14533D]">{ch.Recommended}</strong>
                            </span>
                          </div>
                        ))}
                      </div>
                      {result.improvement_plan.recommended_features && (
                        <button
                          type="button"
                          onClick={() =>
                            onEvaluate(false, result.improvement_plan!.recommended_features)
                          }
                          className="w-full py-2 px-3 rounded-lg border border-[#14533D] text-[#14533D] hover:bg-[#14533D] hover:text-white text-xs font-semibold transition-colors cursor-pointer"
                        >
                          Simulate Recommended Changes
                        </button>
                      )}
                    </>
                  ) : result.pred_label === 0 ? (
                    <p className="text-xs text-[#57564F] leading-relaxed">
                      Applicant qualifies for automated approval with a{" "}
                      <strong className="text-[#166534] tabular-nums">
                        {((0.5 - result.prob_default) * 100).toFixed(1)} pp
                      </strong>{" "}
                      safety buffer below the rejection threshold.
                    </p>
                  ) : (
                    <p className="text-xs text-[#57564F]">
                      {result.improvement_plan?.message ||
                        "No sparse adjustment found within 3 changes."}
                    </p>
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="bg-white border border-[#E6E4DD] rounded-xl p-10 text-center text-sm text-[#57564F]">
              Loading initial underwriting evaluation...
            </div>
          )}
        </div>
      </div>

      {/* Full-Width Reason-Code Stability Audit */}
      {result && (
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-6 shadow-[0_1px_2px_rgba(20,20,19,0.03)]">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="text-base font-semibold text-[#141413]">
                Reason-Code Stability Under Verification Pressure
              </h3>
              <p className="text-xs text-[#57564F]">
                Compares clean attributions against {nProbes} realistic perturbations (σ ={" "}
                {sigma.toFixed(2)}) across SHAP and LIME.
              </p>
            </div>
            <div className="inline-flex self-start bg-[#F6F5F1] p-1 rounded-lg border border-[#E6E4DD]">
              <button
                type="button"
                onClick={() => setChartTab("bars")}
                className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                  chartTab === "bars" ? "bg-white text-[#141413] shadow-xs" : "text-[#57564F]"
                }`}
              >
                Attribution Table
              </button>
              <button
                type="button"
                onClick={() => setChartTab("envelope")}
                className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                  chartTab === "envelope" ? "bg-white text-[#141413] shadow-xs" : "text-[#57564F]"
                }`}
              >
                Matplotlib Envelope
              </button>
            </div>
          </div>

          {chartTab === "bars" ? (
            <div className="overflow-x-auto -mx-4 px-4 sm:mx-0 sm:px-0">
              <table className="w-full min-w-[680px] text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-[#E6E4DD] text-[#8C8A82] uppercase tracking-wider">
                    <th className="py-2.5 pr-4 font-semibold">Feature</th>
                    <th className="py-2.5 px-3 font-semibold">Regime</th>
                    <th className="py-2.5 px-3 font-semibold">Value</th>
                    <th className="py-2.5 px-3 font-semibold w-44">SHAP Contribution</th>
                    <th className="py-2.5 px-3 font-semibold">SHAP Flips</th>
                    <th className="py-2.5 px-3 font-semibold w-44">LIME Contribution</th>
                    <th className="py-2.5 pl-3 font-semibold">LIME Flips</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F0EFE9]">
                  {topAudit.map((row) => {
                    const sW = Math.min(100, (Math.abs(row["SHAP Base"]) / maxMag) * 100);
                    const lW = Math.min(100, (Math.abs(row["LIME Base"]) / maxMag) * 100);
                    return (
                      <tr key={row.Feature} className="hover:bg-[#FAF9F6]">
                        <td className="py-2.5 pr-4 font-medium text-[#141413] whitespace-nowrap">
                          {prettyFeatureName(row.Feature)}
                        </td>
                        <td className="py-2.5 px-3 whitespace-nowrap">
                          <span className="px-2 py-0.5 rounded bg-[#F6F5F1] border border-[#E6E4DD] text-[11px] text-[#57564F]">
                            {row.Type}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 font-mono tabular-nums text-[#57564F]">
                          {Number(row["Input Value"]).toFixed(2)}
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="flex items-center gap-2">
                            <div className="w-20 h-2 bg-[#F2F0EA] rounded-full overflow-hidden shrink-0">
                              <div
                                className={`h-full rounded-full ${
                                  row["SHAP Base"] >= 0 ? "bg-[#B91C1C]" : "bg-[#14533D]"
                                }`}
                                style={{ width: `${sW}%` }}
                              />
                            </div>
                            <span className="font-mono tabular-nums text-[11px]">
                              {row["SHAP Base"] >= 0 ? "+" : ""}
                              {row["SHAP Base"].toFixed(3)}
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 px-3 font-mono tabular-nums">
                          <span
                            className={
                              row["SHAP Sign Flips"] > 0
                                ? "text-[#B91C1C] font-semibold"
                                : "text-[#8C8A82]"
                            }
                          >
                            {(row["SHAP Sign Flips"] * 100).toFixed(0)}%
                          </span>
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="flex items-center gap-2">
                            <div className="w-20 h-2 bg-[#F2F0EA] rounded-full overflow-hidden shrink-0">
                              <div
                                className={`h-full rounded-full ${
                                  row["LIME Base"] >= 0 ? "bg-[#C2410C]" : "bg-[#0F766E]"
                                }`}
                                style={{ width: `${lW}%` }}
                              />
                            </div>
                            <span className="font-mono tabular-nums text-[11px]">
                              {row["LIME Base"] >= 0 ? "+" : ""}
                              {row["LIME Base"].toFixed(3)}
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 pl-3 font-mono tabular-nums">
                          <span
                            className={
                              row["LIME Sign Flips"] > 0
                                ? "text-[#B91C1C] font-semibold"
                                : "text-[#8C8A82]"
                            }
                          >
                            {(row["LIME Sign Flips"] * 100).toFixed(0)}%
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            result.stability_chart_b64 && (
              <div className="flex justify-center">
                <img
                  src={`data:image/png;base64,${result.stability_chart_b64}`}
                  alt="Reason-Code Stability Envelope"
                  className="w-full max-w-5xl rounded-lg border border-[#E6E4DD]"
                />
              </div>
            )
          )}
        </div>
      )}
    </div>
  );
}
