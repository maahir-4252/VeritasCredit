import { ChevronLeft, ChevronRight, Compass, Play, X } from "lucide-react";

export interface TourStep {
  id: string;
  title: string;
  badge: string;
  whatItDoes: string;
  details: { heading: string; text: string }[];
  actionLabel: string;
}

export const TOUR_STEPS: TourStep[] = [
  {
    id: "intro",
    title: "1. What VeritasCredit Does",
    badge: "OVERVIEW",
    whatItDoes:
      "This is a smart bank loan checker. It predicts if a customer should get a loan, explains why, and tests if the AI's reason stays honest when numbers change slightly.",
    details: [
      {
        heading: "Left Sidebar (Controls)",
        text: "Switch screens at the top, or change the AI model, shaking strength (σ), and test count (N) at the bottom.",
      },
      {
        heading: "Reason-Code Pressure Gate",
        text: "Before any automatic rejection letter goes out, our gate tests whether the AI's reasons flip under minor real-world noise.",
      },
    ],
    actionLabel: "Load Borderline Case",
  },
  {
    id: "intake_form",
    title: "2. Loan Application Form",
    badge: "UNDERWRITING DESK",
    whatItDoes:
      "Enter or edit a customer's financial numbers (income, loan size, savings) and credit bureau profile (credit score, card usage, late payments).",
    details: [
      {
        heading: "Sample Case Buttons",
        text: "Click Borderline Case, High-Risk Case, or Prime Approved at the top to test realistic applicants in one click.",
      },
      {
        heading: "Real-Time Sync On",
        text: "Whenever you edit any number, the app automatically re-scores and re-checks stability in real time.",
      },
    ],
    actionLabel: "Focus Financials Tab",
  },
  {
    id: "decision_gate",
    title: "3. Decision & Safety Gate",
    badge: "COMPLIANCE CHECK",
    whatItDoes:
      "For borderline applicant Rohan Kulkarni (50.8% risk -> Denied), half of our 6 shaken probes flip the answer, so the safety gate BLOCKS the automatic letter.",
    details: [
      {
        heading: "3 Key Tiles",
        text: "Default Risk shows chance of missed payments. Explanation Trust (0–100) measures SHAP & LIME steadiness. Decision Hold shows % of probes keeping the same answer.",
      },
      {
        heading: "Adverse-Action Draft (Held)",
        text: "Shows customer-friendly reason codes like [RC-103] Late Payments and [RC-106] Income, held safely until a manager reviews.",
      },
    ],
    actionLabel: "Inspect Borderline Result",
  },
  {
    id: "live_income_edit",
    title: "4. Live Real-Time Update",
    badge: "REAL-TIME DEMO",
    whatItDoes:
      "Watch what happens when we raise Rohan's Annual Income from $22.2k to $85k—without clicking Submit, the decision flips live to APPROVED & AUTO-ISSUED!",
    details: [
      {
        heading: "Automatic Re-Scoring",
        text: "Default Risk drops below 50%, Explanation Trust jumps, and Decision Hold climbs to 100%.",
      },
      {
        heading: "Why This Matters",
        text: "Shows loan officers instantly how sensitive an applicant is to income verification changes.",
      },
    ],
    actionLabel: "Simulate Income -> $85k",
  },
  {
    id: "path_approval",
    title: "5. Actionable Path to Approval",
    badge: "COUNTERFACTUAL FIX",
    whatItDoes:
      "For any denied applicant, the app calculates the smallest realistic improvement (like raising Bureau Score by ~4 points) needed to turn Denied into Approved.",
    details: [
      {
        heading: "Simulate Recommended Changes",
        text: "Clicking this button applies the exact suggested fix to the form and verifies the new Approved outcome live.",
      },
      {
        heading: "Attribution Table & Stress Envelope",
        text: "Scroll down to compare SHAP vs. LIME side-by-side—SHAP bars stay tight under pressure while LIME wobbles wider.",
      },
    ],
    actionLabel: "Reset & Apply Suggested Fix",
  },
  {
    id: "prime_case",
    title: "6. Prime Approved (Gate Passed)",
    badge: "AUTO-ISSUED",
    whatItDoes:
      "When an applicant like Priya Nair is safely away from the 50/50 edge, 100% of shaken tests agree and the gate clears her notice automatically.",
    details: [
      {
        heading: "No Unnecessary Delays",
        text: "Clear approvals and clear denials flow straight through; only risky, flipping explanations get held for review.",
      },
    ],
    actionLabel: "Load Prime Approved",
  },
  {
    id: "escalation_queue",
    title: "7. Escalation Queue & Officer Review",
    badge: "HUMAN OVERSIGHT",
    whatItDoes:
      "Every blocked case lands here. A human manager clicks a case, reads why the AI wobbled, verifies real documents, and clicks Approve Override or Confirm Denial.",
    details: [
      {
        heading: "Filter, Search & Export CSV",
        text: "Filter by Escalated or Auto-Issued, search by Loan ID (e.g. LN-2026-1001), or export the full audit ledger.",
      },
      {
        heading: "Live Badge Counter",
        text: "Resolving a case immediately updates the Escalation Queue counter and compliance status.",
      },
    ],
    actionLabel: "Open Escalation Queue",
  },
  {
    id: "clinical_csv",
    title: "8. Clinical & Custom CSV Audit",
    badge: "BEYOND BANKING",
    whatItDoes:
      "Tests the exact same stability gate on hospital cancer biopsy data, diabetes risk data, or ANY spreadsheet (.csv) you upload.",
    details: [
      {
        heading: "Auto-Profiler",
        text: "Automatically detects each column's data type, trains the model, and plots Safe (green) vs. Flagged (red) cases.",
      },
    ],
    actionLabel: "Open Clinical & CSV Audit",
  },
  {
    id: "governance",
    title: "9. Model Governance (Research Proof)",
    badge: "2,304 EXPERIMENTS",
    whatItDoes:
      "Shows all our Trustworthy AI research graphs comparing 4 AI models, SHAP vs. LIME, 6 shaking levels, 5 feature types, and the zero-shake random-seed test.",
    details: [
      {
        heading: "4 Research Sub-Tabs",
        text: "Explore Stability Curves, Feature-Type Vulnerability, Trustworthy AI Gap & Zero-Noise Stochasticity, and download PNGs/CSVs.",
      },
    ],
    actionLabel: "Open Model Governance",
  },
];

interface Props {
  stepIndex: number;
  onSelectStep: (idx: number) => void;
  onTriggerAction: (stepId: string) => void;
  onClose: () => void;
}

export default function GuidedTourPanel({
  stepIndex,
  onSelectStep,
  onTriggerAction,
  onClose,
}: Props) {
  const step = TOUR_STEPS[stepIndex];
  const isFirst = stepIndex === 0;
  const isLast = stepIndex === TOUR_STEPS.length - 1;

  return (
    <div className="bg-white border border-[#14533D]/30 rounded-xl shadow-[0_8px_24px_rgba(20,83,61,0.10)] overflow-hidden">
      <div className="bg-[#0F5132] text-white px-4 py-3 flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-semibold tracking-wide">
          <Compass className="w-4 h-4 text-[#86EFAC]" />
          Guided Step-by-Step Tour ({stepIndex + 1} / {TOUR_STEPS.length})
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded hover:bg-white/10 text-white/80 hover:text-white cursor-pointer"
          aria-label="Close guided tour"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Progress bar */}
      <div className="h-1 bg-[#E6E4DD]">
        <div
          className="h-full bg-[#16A34A] transition-all duration-300"
          style={{ width: `${((stepIndex + 1) / TOUR_STEPS.length) * 100}%` }}
        />
      </div>

      <div className="p-4 space-y-3.5">
        <span className="inline-block px-2.5 py-0.5 rounded-full bg-[#D6F5E3] text-[#0F6B43] text-[10px] font-bold uppercase tracking-wider">
          {step.badge}
        </span>

        <div>
          <h3 className="text-base font-bold text-[#141413]">{step.title}</h3>
          <p className="text-xs text-[#57564F] leading-relaxed mt-1">{step.whatItDoes}</p>
        </div>

        <div className="space-y-2">
          {step.details.map((d) => (
            <div
              key={d.heading}
              className="bg-[#FAF9F6] border border-[#E6E4DD] border-l-4 border-l-[#14533D] rounded-r-lg p-2.5"
            >
              <div className="text-xs font-semibold text-[#14533D]">{d.heading}</div>
              <div className="text-[11px] text-[#57564F] leading-relaxed mt-0.5">{d.text}</div>
            </div>
          ))}
        </div>

        <button
          type="button"
          onClick={() => onTriggerAction(step.id)}
          className="w-full inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-[#F0F7F4] hover:bg-[#D6F5E3] text-[#14533D] border border-[#14533D]/25 text-xs font-semibold transition-colors cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" />
          Run Live Demo Step: {step.actionLabel}
        </button>

        <div className="flex items-center justify-between pt-2 border-t border-[#E6E4DD]">
          <button
            type="button"
            disabled={isFirst}
            onClick={() => onSelectStep(stepIndex - 1)}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#DFDDD4] text-xs font-medium text-[#57564F] hover:bg-[#F6F5F1] disabled:opacity-40 cursor-pointer"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            Prev
          </button>

          <div className="flex gap-1">
            {TOUR_STEPS.map((s, idx) => (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectStep(idx)}
                className={`w-2 h-2 rounded-full cursor-pointer transition-colors ${
                  idx === stepIndex ? "bg-[#14533D]" : "bg-[#D4D2C9] hover:bg-[#8C8A82]"
                }`}
                aria-label={`Go to step ${idx + 1}`}
              />
            ))}
          </div>

          <button
            type="button"
            disabled={isLast}
            onClick={() => onSelectStep(stepIndex + 1)}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#14533D] hover:bg-[#0F3F2E] text-white text-xs font-semibold disabled:opacity-40 cursor-pointer"
          >
            Next
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
