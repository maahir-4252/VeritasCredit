export interface ModelOption {
  key: string;
  name: string;
}

export interface PresetProfile {
  label: string;
  applicant_name: string;
  loan_purpose: string;
  features: Record<string, number>;
}

export interface FeatureSchemaItem {
  name: string;
  type: string;
  description: string;
  min: number;
  max: number;
}

export interface UnderwriteConfig {
  models: ModelOption[];
  active_model: {
    key: string;
    name: string;
    accuracy: number;
    auc: number;
  };
  presets: Record<string, PresetProfile>;
  schema: FeatureSchemaItem[];
}

export interface FeatureAuditItem {
  Feature: string;
  Type: string;
  "Input Value": number;
  "SHAP Base": number;
  "SHAP Std (Pressure)": number;
  "SHAP Sign Flips": number;
  "LIME Base": number;
  "LIME Std (Pressure)": number;
  "LIME Sign Flips": number;
  "Combined Instability": number;
}

export interface ImprovementChange {
  Feature: string;
  Type: string;
  Current: number;
  Recommended: number;
  Delta: number;
}

export interface LoanRecord {
  loan_id: string;
  applicant_name: string;
  loan_purpose: string;
  decision: string;
  pred_label: number;
  prob_default: number;
  trust_score: number;
  verdict: string;
  pred_preservation: number;
  shap_cos: number;
  lime_cos: number;
  shap_top3: number;
  lime_top3: number;
  lime_flips: number;
  gate_passed: boolean;
  compliance_status: string;
  gate_reason: string;
  reason_codes: string[];
  stable_reasons: string[];
  fragile_reasons: string[];
  features: Record<string, number>;
  feature_audit?: FeatureAuditItem[];
  improvement_plan?: {
    found: boolean;
    orig_prob?: number;
    new_prob?: number;
    changes?: ImprovementChange[];
    recommended_features?: Record<string, number>;
    message?: string;
  };
  stability_chart_b64?: string;
}

export interface PortfolioAuditRow {
  "Case ID": number;
  Decision: string;
  "P(Risk)": number;
  "Pred Preserved": boolean;
  "SHAP Cosine": number;
  "LIME Cosine": number;
  "SHAP Top3": number;
  "LIME Top3": number;
  "LIME Sign Flips": number;
  "Trust Score": number;
  "Audit Status": string;
}
