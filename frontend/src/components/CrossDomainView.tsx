import { useEffect, useState } from "react";
import { RefreshCw, UploadCloud } from "lucide-react";
import type { PortfolioAuditRow } from "../types";

interface Props {
  modelKey: string;
  sigma: number;
}

interface AuditPayload {
  dataset_name: string;
  model_name: string;
  test_accuracy: number;
  test_roc_auc: number;
  rows: PortfolioAuditRow[];
  scatter_chart_b64: string;
  feature_schema?: { feature: string; type: string; std: number }[];
}

export default function CrossDomainView({ modelKey, sigma }: Props) {
  const [mode, setMode] = useState<"breast_cancer" | "diabetes_risk" | "custom">("breast_cancer");
  const [data, setData] = useState<AuditPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvColumns, setCsvColumns] = useState<string[]>([]);
  const [targetCol, setTargetCol] = useState("");

  useEffect(() => {
    if (mode === "custom") return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetch(`/api/domain/audit?dataset_key=${mode}&model_key=${modelKey}&sigma=${sigma}`, {
      method: "POST",
    })
      .then((res) => res.json())
      .then((json) => {
        if (!cancelled) setData(json);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [mode, modelKey, sigma]);

  const handleFileChange = async (file: File | null) => {
    setCsvFile(file);
    setError(null);
    if (!file) {
      setCsvColumns([]);
      setTargetCol("");
      return;
    }
    try {
      const firstChunk = await file.slice(0, 8192).text();
      const firstLine = firstChunk.split(/\r?\n/)[0] || "";
      const cols = firstLine
        .split(",")
        .map((c) => c.trim().replace(/^"|"$/g, ""))
        .filter(Boolean);
      setCsvColumns(cols);
      if (cols.length > 0) {
        setTargetCol(cols[cols.length - 1]);
      }
    } catch {
      setCsvColumns([]);
    }
  };

  const handleUploadAudit = async () => {
    if (!csvFile) return;
    setLoading(true);
    setError(null);
    const fd = new FormData();
    fd.append("file", csvFile);
    if (targetCol.trim()) fd.append("target_col", targetCol.trim());
    fd.append("model_key", modelKey);
    fd.append("sigma", String(sigma));
    try {
      const res = await fetch("/api/custom-csv/audit", { method: "POST", body: fd });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Upload audit failed");
      setData(json);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5 sm:space-y-6">
      <div className="bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-[#141413]">
            Cross-Domain Screening &amp; Bring-Your-Own-CSV Audit
          </h2>
          <p className="text-xs text-[#57564F] mt-0.5">
            Verify that Explainability Under Pressure protects clinical triage models or any custom tabular dataset.
          </p>
        </div>

        <div className="inline-flex flex-wrap bg-[#F6F5F1] p-1 rounded-lg border border-[#E6E4DD] self-start">
          {(
            [
              ["breast_cancer", "Clinical Oncology"],
              ["diabetes_risk", "Diabetes Triage"],
              ["custom", "Upload Custom CSV"],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => setMode(k)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer ${
                mode === k ? "bg-white text-[#141413] shadow-xs" : "text-[#57564F]"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {mode === "custom" && (
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-5 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
            <div>
              <label className="block text-xs font-medium text-[#57564F] mb-1.5">
                Tabular CSV Dataset
              </label>
              <label className="flex items-center gap-2 px-3 py-2 border border-dashed border-[#C7C4BA] rounded-lg bg-[#FAF9F6] text-xs text-[#57564F] cursor-pointer hover:border-[#14533D]">
                <UploadCloud className="w-4 h-4 text-[#14533D] shrink-0" />
                <span className="truncate">{csvFile ? csvFile.name : "Choose .csv file..."}</span>
                <input
                  type="file"
                  accept=".csv"
                  className="hidden"
                  onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
                />
              </label>
            </div>
            <div>
              <label className="block text-xs font-medium text-[#57564F] mb-1.5">
                Target Column
              </label>
              {csvColumns.length > 0 ? (
                <select
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg focus:outline-none focus:border-[#14533D]"
                >
                  {csvColumns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  placeholder="Defaults to last CSV column"
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  className="w-full px-3 py-2 text-xs bg-[#FAF9F6] border border-[#DFDDD4] rounded-lg focus:outline-none focus:border-[#14533D]"
                />
              )}
            </div>
            <div>
              <button
                type="button"
                disabled={!csvFile || loading}
                onClick={handleUploadAudit}
                className="w-full py-2.5 px-4 rounded-lg bg-[#14533D] hover:bg-[#0F3F2E] text-white text-xs font-semibold transition-colors disabled:opacity-50 cursor-pointer"
              >
                Auto-Profile &amp; Run Compliance Screen
              </button>
            </div>
          </div>
          {error && (
            <div className="text-xs bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] rounded-lg px-3 py-2">
              {error}
            </div>
          )}
        </div>
      )}

      {loading && (
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-10 flex items-center justify-center gap-2 text-sm text-[#57564F]">
          <RefreshCw className="w-4 h-4 animate-spin" />
          Screening portfolio under verification noise (σ = {sigma.toFixed(2)})...
        </div>
      )}

      {!loading && data && (
        <div className="space-y-5 sm:space-y-6">
          {data.feature_schema && data.feature_schema.length > 0 && (
            <div className="bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-5">
              <h3 className="text-sm font-semibold text-[#141413] mb-3">
                Auto-Profiled Feature Regimes ({data.feature_schema.length} features)
              </h3>
              <div className="flex flex-wrap gap-2">
                {data.feature_schema.map((item) => (
                  <span
                    key={item.feature}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#FAF9F6] border border-[#E6E4DD] text-xs"
                  >
                    <strong className="text-[#141413]">{item.feature}</strong>
                    <span className="text-[#14533D] font-mono text-[11px]">{item.type}</span>
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 sm:gap-6 items-start">
            <div className="lg:col-span-7 bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-5">
              <div className="mb-3">
                <h3 className="text-sm font-semibold text-[#141413]">{data.dataset_name}</h3>
                <p className="text-xs text-[#57564F]">
                  {data.model_name} · Test Accuracy{" "}
                  <strong className="font-mono">{data.test_accuracy.toFixed(3)}</strong> · ROC-AUC{" "}
                  <strong className="font-mono">{data.test_roc_auc.toFixed(3)}</strong>
                </p>
              </div>
              <img
                src={`data:image/png;base64,${data.scatter_chart_b64}`}
                alt="Portfolio Compliance Scatter"
                className="w-full rounded-lg border border-[#F0EFE9]"
              />
            </div>

            <div className="lg:col-span-5 bg-white border border-[#E6E4DD] rounded-xl p-4 sm:p-5">
              <h3 className="text-sm font-semibold text-[#141413] mb-3">
                Screened Decisions ({data.rows.length} cases)
              </h3>
              <div className="overflow-x-auto max-h-[380px]">
                <table className="w-full min-w-[340px] text-left text-xs border-collapse">
                  <thead className="sticky top-0 bg-white">
                    <tr className="border-b border-[#E6E4DD] text-[#8C8A82]">
                      <th className="py-2 pr-2 font-semibold">Case</th>
                      <th className="py-2 px-2 font-semibold">P(Risk)</th>
                      <th className="py-2 px-2 font-semibold">Trust</th>
                      <th className="py-2 pl-2 font-semibold">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F0EFE9]">
                    {data.rows.map((r) => (
                      <tr key={r["Case ID"]}>
                        <td className="py-2 pr-2 font-mono">#{r["Case ID"]}</td>
                        <td className="py-2 px-2 font-mono tabular-nums">
                          {r["P(Risk)"].toFixed(3)}
                        </td>
                        <td className="py-2 px-2 font-mono font-semibold">{r["Trust Score"]}</td>
                        <td className="py-2 pl-2 whitespace-nowrap">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                              r["Audit Status"] === "Certified"
                                ? "bg-[#F0FDF4] text-[#166534]"
                                : r["Audit Status"].startsWith("FLAGGED")
                                ? "bg-[#FEF2F2] text-[#991B1B]"
                                : "bg-[#FFFBEB] text-[#92400E]"
                            }`}
                          >
                            {r["Audit Status"]}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
