import { useMemo, useState } from "react";
import { CheckCircle2, Download, Lock, Search, ShieldCheck, XCircle } from "lucide-react";
import type { LoanRecord } from "../types";

interface Props {
  items: LoanRecord[];
  modelKey: string;
  sigma: number;
  onResolve: (loanId: string, action: "approve" | "deny", note: string) => Promise<void>;
}

export default function QueueView({ items, onResolve }: Props) {
  const [filter, setFilter] = useState<"all" | "escalated" | "auto" | "resolved">("all");
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [officerNote, setOfficerNote] = useState("Verified applicant income & credit bureau report manually.");
  const [resolving, setResolving] = useState(false);

  const stats = useMemo(() => {
    const total = items.length;
    const auto = items.filter((r) => r.compliance_status.startsWith("Auto-Issued")).length;
    const escalated = items.filter((r) => r.compliance_status.startsWith("Escalated")).length;
    const resolved = items.filter((r) => r.compliance_status.startsWith("Human-")).length;
    return { total, auto, escalated, resolved };
  }, [items]);

  const filtered = useMemo(() => {
    return items.filter((r) => {
      if (filter === "escalated" && !r.compliance_status.startsWith("Escalated")) return false;
      if (filter === "auto" && !r.compliance_status.startsWith("Auto-Issued")) return false;
      if (filter === "resolved" && !r.compliance_status.startsWith("Human-")) return false;
      if (query.trim()) {
        const q = query.toLowerCase();
        return (
          r.loan_id.toLowerCase().includes(q) ||
          r.applicant_name.toLowerCase().includes(q) ||
          r.loan_purpose.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [items, filter, query]);

  const selected = useMemo(() => {
    if (selectedId) {
      const found = items.find((r) => r.loan_id === selectedId);
      if (found) return found;
    }
    return items.find((r) => r.compliance_status.startsWith("Escalated")) || items[0] || null;
  }, [items, selectedId]);

  const exportCsv = () => {
    const headers = [
      "Loan ID",
      "Applicant",
      "Purpose",
      "Decision",
      "Default Prob",
      "Trust Score",
      "SHAP Cosine",
      "LIME Cosine",
      "Status",
    ];
    const lines = [
      headers.join(","),
      ...items.map((r) =>
        [
          r.loan_id,
          `"${r.applicant_name}"`,
          `"${r.loan_purpose}"`,
          `"${r.decision}"`,
          r.prob_default.toFixed(4),
          r.trust_score.toFixed(1),
          r.shap_cos.toFixed(3),
          r.lime_cos.toFixed(3),
          `"${r.compliance_status}"`,
        ].join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "veritascredit_compliance_ledger.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleAction = async (action: "approve" | "deny") => {
    if (!selected) return;
    setResolving(true);
    try {
      await onResolve(selected.loan_id, action, officerNote);
    } finally {
      setResolving(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* 4 Operational KPI Tiles */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
            Applications Screened
          </div>
          <div className="text-2xl font-bold tabular-nums mt-1">{stats.total}</div>
          <div className="text-xs text-[#57564F] mt-0.5">Live underwriting pipeline</div>
        </div>
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
            Auto-Issued Notices
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#166534] mt-1">{stats.auto}</div>
          <div className="text-xs text-[#57564F] mt-0.5">Reason codes verified</div>
        </div>
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
            Escalated (Held)
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#92400E] mt-1">{stats.escalated}</div>
          <div className="text-xs text-[#57564F] mt-0.5">Blocked by XAI pressure gate</div>
        </div>
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
            Human-Resolved
          </div>
          <div className="text-2xl font-bold tabular-nums text-[#14533D] mt-1">{stats.resolved}</div>
          <div className="text-xs text-[#57564F] mt-0.5">Finalized by officer</div>
        </div>
      </div>

      {/* Queue Table + Officer Review Drawer */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-7 bg-white border border-[#E6E4DD] rounded-xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  ["all", "All"],
                  ["escalated", "Escalated"],
                  ["auto", "Auto-Issued"],
                  ["resolved", "Resolved"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setFilter(k)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer ${
                    filter === k
                      ? "bg-[#14533D] text-white"
                      : "bg-[#F6F5F1] text-[#57564F] hover:bg-[#ECEAE3]"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1.5 bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg px-2.5 py-1.5">
                <Search className="w-3.5 h-3.5 text-[#8C8A82]" />
                <input
                  type="text"
                  placeholder="Search ID or applicant..."
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  className="text-xs bg-transparent focus:outline-none w-40"
                />
              </div>
              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#DFDDD4] text-xs font-medium text-[#141413] hover:bg-[#F6F5F1] cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Export CSV
              </button>
            </div>
          </div>

          <div className="overflow-x-auto max-h-[460px] -mx-4 px-4 sm:mx-0 sm:px-0">
            <table className="w-full min-w-[520px] text-left text-xs border-collapse">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-[#E6E4DD] text-[#8C8A82] uppercase tracking-wider">
                  <th className="py-2.5 pr-2 font-semibold">Loan ID</th>
                  <th className="py-2.5 px-2 font-semibold">Applicant</th>
                  <th className="py-2.5 px-2 font-semibold">Decision</th>
                  <th className="py-2.5 px-2 font-semibold">Risk</th>
                  <th className="py-2.5 px-2 font-semibold">Trust</th>
                  <th className="py-2.5 pl-2 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EFE9]">
                {filtered.map((r) => {
                  const isSel = selected?.loan_id === r.loan_id;
                  const isEsc = r.compliance_status.startsWith("Escalated");
                  const isAuto = r.compliance_status.startsWith("Auto-Issued");
                  const shortStatus = isAuto ? "Auto-Issued" : isEsc ? "Escalated" : r.compliance_status;
                  return (
                    <tr
                      key={r.loan_id}
                      onClick={() => setSelectedId(r.loan_id)}
                      className={`cursor-pointer transition-colors ${
                        isSel ? "bg-[#F0F7F4]" : "hover:bg-[#FAF9F6]"
                      }`}
                    >
                      <td className="py-2.5 pr-2 font-mono font-medium text-[#141413] whitespace-nowrap">
                        {r.loan_id}
                      </td>
                      <td className="py-2.5 px-2">
                        <div className="font-medium text-[#141413]">{r.applicant_name}</div>
                        <div className="text-[11px] text-[#8C8A82]">{r.loan_purpose}</div>
                      </td>
                      <td className="py-2.5 px-2 font-medium text-[#141413] whitespace-nowrap">
                        {r.decision.replace(" (High Default Risk)", "")}
                      </td>
                      <td className="py-2.5 px-2 font-mono tabular-nums text-[#57564F]">
                        {(r.prob_default * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-2 font-mono tabular-nums font-semibold text-[#141413]">
                        {r.trust_score.toFixed(0)}
                      </td>
                      <td className="py-2.5 pl-2 whitespace-nowrap">
                        <span
                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold border ${
                            isAuto
                              ? "bg-[#F0FDF4] text-[#166534] border-[#BBF7D0]"
                              : isEsc
                              ? "bg-[#FFFBEB] text-[#92400E] border-[#FDE68A]"
                              : "bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]"
                          }`}
                        >
                          {isAuto ? (
                            <ShieldCheck className="w-3 h-3" />
                          ) : isEsc ? (
                            <Lock className="w-3 h-3" />
                          ) : (
                            <CheckCircle2 className="w-3 h-3" />
                          )}
                          {shortStatus}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right: Officer Review Panel */}
        <div className="xl:col-span-5 bg-white border border-[#E6E4DD] rounded-xl p-5">
          {selected ? (
            <div className="space-y-4">
              <div className="flex items-start justify-between border-b border-[#E6E4DD] pb-3.5">
                <div>
                  <div className="font-mono text-xs text-[#8C8A82]">{selected.loan_id}</div>
                  <h3 className="text-base font-semibold text-[#141413] mt-0.5">
                    {selected.applicant_name}
                  </h3>
                  <div className="text-xs text-[#57564F]">{selected.loan_purpose}</div>
                </div>
                <span className="font-mono text-xs px-2.5 py-1 rounded bg-[#F6F5F1] border border-[#E6E4DD]">
                  Trust {selected.trust_score.toFixed(0)}/100
                </span>
              </div>

              <div
                className={`rounded-lg p-3 text-xs border ${
                  selected.gate_passed
                    ? "bg-[#F0FDF4] border-[#BBF7D0] text-[#166534]"
                    : "bg-[#FFFBEB] border-[#FDE68A] text-[#92400E]"
                }`}
              >
                <div className="font-semibold mb-0.5">Compliance Gate Log</div>
                {selected.gate_reason}
              </div>

              <div className="grid grid-cols-3 gap-2.5 text-center">
                <div className="bg-[#FAF9F6] border border-[#E6E4DD] rounded-lg p-2.5">
                  <div className="text-[10px] uppercase text-[#8C8A82] font-semibold">SHAP Cos</div>
                  <div className="text-sm font-mono font-bold mt-0.5">{selected.shap_cos.toFixed(3)}</div>
                </div>
                <div className="bg-[#FAF9F6] border border-[#E6E4DD] rounded-lg p-2.5">
                  <div className="text-[10px] uppercase text-[#8C8A82] font-semibold">LIME Cos</div>
                  <div className="text-sm font-mono font-bold mt-0.5">{selected.lime_cos.toFixed(3)}</div>
                </div>
                <div className="bg-[#FAF9F6] border border-[#E6E4DD] rounded-lg p-2.5">
                  <div className="text-[10px] uppercase text-[#8C8A82] font-semibold">LIME Flips</div>
                  <div className="text-sm font-mono font-bold mt-0.5">
                    {(selected.lime_flips * 100).toFixed(0)}%
                  </div>
                </div>
              </div>

              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-[#8C8A82] mb-2">
                  Provisional Reason Codes
                </div>
                <ul className="space-y-1.5 text-xs">
                  {selected.reason_codes.map((rc, i) => (
                    <li key={i} className="bg-[#FAF9F6] border border-[#E6E4DD] rounded px-3 py-1.5">
                      {rc}
                    </li>
                  ))}
                </ul>
              </div>

              {selected.fragile_reasons.length > 0 && (
                <div className="text-xs bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] rounded-lg px-3 py-2">
                  <strong>Unstable Features Under Jitter:</strong>{" "}
                  <span className="font-mono">{selected.fragile_reasons.join(", ")}</span>
                </div>
              )}

              <div className="pt-2 border-t border-[#E6E4DD] space-y-3">
                <div>
                  <label className="block text-xs font-medium text-[#57564F] mb-1">
                    Underwriter Verification Note
                  </label>
                  <input
                    type="text"
                    value={officerNote}
                    onChange={(e) => setOfficerNote(e.target.value)}
                    className="w-full px-3 py-2 text-xs bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg focus:outline-none focus:border-[#14533D]"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <button
                    type="button"
                    disabled={resolving}
                    onClick={() => handleAction("approve")}
                    className="inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg bg-[#14533D] hover:bg-[#0F3F2E] text-white text-xs font-semibold transition-colors cursor-pointer disabled:opacity-60"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Approve Override
                  </button>
                  <button
                    type="button"
                    disabled={resolving}
                    onClick={() => handleAction("deny")}
                    className="inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-lg border border-[#DFDDD4] bg-white hover:bg-[#FEF2F2] hover:text-[#991B1B] hover:border-[#FECACA] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-60"
                  >
                    <XCircle className="w-3.5 h-3.5" />
                    Confirm Denial
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="text-sm text-[#57564F]">Select a loan application to review.</div>
          )}
        </div>
      </div>
    </div>
  );
}
