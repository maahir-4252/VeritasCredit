import { useEffect, useState } from "react";
import { Download } from "lucide-react";

interface GovernanceSummary {
  n_evaluations: number;
  pred_preservation_020: number;
  shap_020: { cosine: number; top3: number; sign_flip: number };
  lime_020: { cosine: number; top3: number; sign_flip: number };
  datasets: { key: string; name: string }[];
  model_performance: {
    dataset_name: string;
    model_name: string;
    test_accuracy: number;
    test_roc_auc: number;
  }[];
}

export default function GovernanceView() {
  const [summary, setSummary] = useState<GovernanceSummary | null>(null);
  const [subTab, setSubTab] = useState<"curves" | "features" | "stochasticity" | "exports">("curves");
  const [dataset, setDataset] = useState("all");
  const [metric, setMetric] = useState("cosine_similarity");
  const [sigma, setSigma] = useState("0.20");
  const [samePredOnly, setSamePredOnly] = useState(true);

  useEffect(() => {
    fetch("/api/governance/summary")
      .then((r) => r.json())
      .then(setSummary)
      .catch(() => {});
  }, []);

  const curvesUrl = `/api/governance/plot?kind=curves&dataset=${dataset}&metric=${metric}&sigma=${sigma}&same_pred_only=${samePredOnly}`;
  const heatmapUrl = `/api/governance/plot?kind=heatmap&dataset=${dataset}&metric=${metric}&sigma=${sigma}&same_pred_only=${samePredOnly}`;
  const featuresUrl = `/api/governance/plot?kind=feature_types&dataset=${dataset}&sigma=${sigma}`;
  const gapUrl = `/api/governance/plot?kind=gap&dataset=${dataset}`;
  const stochUrl = `/api/governance/plot?kind=stochasticity`;

  return (
    <div className="space-y-6">
      {/* Research Headline Metrics */}
      {summary && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
              Stress Evaluations
            </div>
            <div className="text-2xl font-bold tabular-nums mt-1">
              {summary.n_evaluations.toLocaleString()}
            </div>
            <div className="text-xs text-[#57564F] mt-0.5">3 datasets × 4 models × 6 σ</div>
          </div>
          <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
              Prediction Hold (σ=0.20)
            </div>
            <div className="text-2xl font-bold tabular-nums mt-1">
              {(summary.pred_preservation_020 * 100).toFixed(1)}%
            </div>
            <div className="text-xs text-[#57564F] mt-0.5">Decisions stayed identical</div>
          </div>
          <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
              SHAP Stability (ŷ&apos;=ŷ)
            </div>
            <div className="text-2xl font-bold tabular-nums text-[#14533D] mt-1">
              {summary.shap_020.cosine.toFixed(3)}
            </div>
            <div className="text-xs text-[#57564F] mt-0.5">
              Top-3 {summary.shap_020.top3.toFixed(3)} · Flips {(summary.shap_020.sign_flip * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-white border border-[#E6E4DD] rounded-xl p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C8A82]">
              LIME Stability (ŷ&apos;=ŷ)
            </div>
            <div className="text-2xl font-bold tabular-nums text-[#92400E] mt-1">
              {summary.lime_020.cosine.toFixed(3)}
            </div>
            <div className="text-xs text-[#57564F] mt-0.5">
              Top-3 {summary.lime_020.top3.toFixed(3)} · Flips {(summary.lime_020.sign_flip * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      )}

      {/* Sub-navigation + Filters */}
      <div className="bg-white border border-[#E6E4DD] rounded-xl p-3.5 sm:p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="inline-flex flex-wrap bg-[#F6F5F1] p-1 rounded-lg border border-[#E6E4DD]">
          {(
            [
              ["curves", "Stability Curves & Heatmaps"],
              ["features", "Feature-Type Vulnerability"],
              ["stochasticity", "Trustworthy Gap & σ=0"],
              ["exports", "Model Metrics & Exports"],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => setSubTab(k)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium cursor-pointer ${
                subTab === k ? "bg-white text-[#141413] shadow-xs" : "text-[#57564F]"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        {(subTab === "curves" || subTab === "features") && (
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <select
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg bg-[#FAF9F6] border border-[#DFDDD4]"
            >
              <option value="all">All 3 Datasets</option>
              {summary?.datasets.map((d) => (
                <option key={d.key} value={d.key}>
                  {d.name}
                </option>
              ))}
            </select>

            {subTab === "curves" && (
              <select
                value={metric}
                onChange={(e) => setMetric(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg bg-[#FAF9F6] border border-[#DFDDD4]"
              >
                <option value="cosine_similarity">Cosine Similarity</option>
                <option value="spearman_corr">Spearman Rank Corr</option>
                <option value="top3_jaccard">Top-3 Jaccard</option>
                <option value="sign_flip_rate">Sign-Flip Rate</option>
                <option value="rel_l2_shift">Relative L2 Shift</option>
              </select>
            )}

            <select
              value={sigma}
              onChange={(e) => setSigma(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg bg-[#FAF9F6] border border-[#DFDDD4]"
            >
              {["0.10", "0.20", "0.35"].map((s) => (
                <option key={s} value={s}>
                  σ = {s}
                </option>
              ))}
            </select>

            {subTab === "curves" && (
              <label className="flex items-center gap-1.5 text-[#57564F] cursor-pointer">
                <input
                  type="checkbox"
                  checked={samePredOnly}
                  onChange={(e) => setSamePredOnly(e.target.checked)}
                  className="accent-[#14533D]"
                />
                Same-prediction only (ŷ&apos; = ŷ)
              </label>
            )}
          </div>
        )}
      </div>

      {subTab === "curves" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 bg-white border border-[#E6E4DD] rounded-xl p-5">
            <h3 className="text-sm font-semibold mb-3">
              Model Architecture × Perturbation Strength Decay (Matplotlib / Seaborn)
            </h3>
            <img src={curvesUrl} alt="Stability Curves" className="w-full rounded-lg border border-[#F0EFE9]" />
          </div>
          <div className="lg:col-span-5 bg-white border border-[#E6E4DD] rounded-xl p-5">
            <h3 className="text-sm font-semibold mb-3">
              Model × Explainer Comparison Matrix (σ = {sigma})
            </h3>
            <img src={heatmapUrl} alt="Model Explainer Heatmap" className="w-full rounded-lg border border-[#F0EFE9]" />
          </div>
        </div>
      )}

      {subTab === "features" && (
        <div className="bg-white border border-[#E6E4DD] rounded-xl p-5">
          <h3 className="text-sm font-semibold mb-1">
            Feature-Type Vulnerability Analysis (RQ4)
          </h3>
          <p className="text-xs text-[#57564F] mb-4">
            Skewed &amp; Discrete features suffer brittle quartile bin jumps under LIME (~26–29% sign flips at σ=0.20), while Binary flips trigger sharp Tree/SHAP shifts.
          </p>
          <img src={featuresUrl} alt="Feature Type Vulnerability" className="w-full rounded-lg border border-[#F0EFE9]" />
        </div>
      )}

      {subTab === "stochasticity" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white border border-[#E6E4DD] rounded-xl p-5">
            <h3 className="text-sm font-semibold mb-3">
              The Trustworthy AI Gap: Predictions Hold While Explanations Shift
            </h3>
            <img src={gapUrl} alt="Trustworthy AI Gap" className="w-full rounded-lg border border-[#F0EFE9]" />
          </div>
          <div className="bg-white border border-[#E6E4DD] rounded-xl p-5">
            <h3 className="text-sm font-semibold mb-3">
              Zero-Noise Stochasticity Test (σ = 0.0, Varying Seeds)
            </h3>
            <img src={stochUrl} alt="Zero Noise Stochasticity" className="w-full rounded-lg border border-[#F0EFE9]" />
          </div>
        </div>
      )}

      {subTab === "exports" && summary && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 bg-white border border-[#E6E4DD] rounded-xl p-5">
            <h3 className="text-sm font-semibold mb-3">Baseline Classifier Performance</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-[#E6E4DD] text-[#8C8A82]">
                    <th className="py-2 pr-3 font-semibold">Dataset</th>
                    <th className="py-2 px-3 font-semibold">Model</th>
                    <th className="py-2 px-3 font-semibold">Test Acc</th>
                    <th className="py-2 pl-3 font-semibold">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F0EFE9]">
                  {summary.model_performance.map((row, idx) => (
                    <tr key={idx}>
                      <td className="py-2 pr-3 font-medium">{row.dataset_name}</td>
                      <td className="py-2 px-3 text-[#57564F]">{row.model_name}</td>
                      <td className="py-2 px-3 font-mono tabular-nums">{row.test_accuracy.toFixed(3)}</td>
                      <td className="py-2 pl-3 font-mono tabular-nums font-semibold">
                        {row.test_roc_auc.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="lg:col-span-5 bg-white border border-[#E6E4DD] rounded-xl p-5 space-y-3">
            <h3 className="text-sm font-semibold mb-2">Download Datasets &amp; Slide Figures</h3>
            {[
              ["stability_benchmark.csv", "Full Stability Benchmark (CSV)"],
              ["feature_type_vulnerability.csv", "Feature-Type Vulnerability (CSV)"],
              ["zero_noise_stochasticity.csv", "Zero-Noise Stochasticity (CSV)"],
              ["fig1_stability_curves_cosine.png", "Fig 1: Stability Curves (PNG)"],
              ["fig2_model_explainer_heatmap.png", "Fig 2: Model × Explainer Heatmap (PNG)"],
              ["fig3_feature_type_vulnerability.png", "Fig 3: Feature-Type Vulnerability (PNG)"],
              ["fig4_trustworthy_ai_gap.png", "Fig 4: Trustworthy AI Gap (PNG)"],
              ["fig5_zero_noise_stochasticity.png", "Fig 5: Zero-Noise Stochasticity (PNG)"],
            ].map(([fname, label]) => (
              <a
                key={fname}
                href={`/api/governance/download/${fname}`}
                download={fname}
                className="flex items-center justify-between px-3 py-2 rounded-lg bg-[#FAF9F6] border border-[#E6E4DD] hover:border-[#14533D] text-xs font-medium text-[#141413] transition-colors"
              >
                <span>{label}</span>
                <Download className="w-3.5 h-3.5 text-[#57564F]" />
              </a>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
