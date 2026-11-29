import { DatasetInfo, AutoMLModel, JEVDecisionResult, FairnessAudit } from '@/types';
import { SAMPLE_DATASETS, SAMPLE_MODELS, SAMPLE_JEV_DECISION } from '@/lib/sample-data';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';

// Tracks whether the local FastAPI engine is reachable so offline Demo Mode
// falls back cleanly without flooding browser DevTools with ERR_CONNECTION_REFUSED.
let backendOnlineState: boolean | null = null;

async function tryFetchJson<T>(url: string, init?: RequestInit): Promise<T | null> {
  if (backendOnlineState === false) return null;
  try {
    const res = await fetch(url, init);
    if (res.ok) return (await res.json()) as T;
  } catch {
    // Fallback dataset/models handle offline mode without noisy errors
  }
  return null;
}

export interface HealthStatus {
  online: boolean;
  datasetName?: string;
  rows?: number;
  columns?: number;
  latencyMs?: number;
}

export interface ComprehensiveEDA {
  numericCharts: {
    column: string;
    mean: number;
    std: number;
    skewness: number;
    histogram: { range: string; count: number }[];
    boxplot: { min: number; q1: number; median: number; q3: number; max: number; outliersCount: number };
  }[];
  correlation: {
    columns: string[];
    values: number[][];
  };
  categoricalCharts: {
    column: string;
    totalCategories: number;
    frequencies: { label: string; count: number; percentage: number }[];
  }[];
  timeseriesCharts: {
    timeColumn: string;
    valueColumn: string;
    points: { time: string; value: number }[];
  }[];
  textCharts: {
    column: string;
    topKeywords: { word: string; frequency: number }[];
    sentimentSplit: { positive: number; neutral: number; negative: number };
  }[];
  descriptiveStats: Record<string, Record<string, number>>;
}

export interface DataScientistPlan {
  datasetSummary: string;
  recommendedProblemType: string;
  recommendedTarget: string;
  pipelinePlan: { stage: string; action: string; reason: string }[];
}

export interface LivePredictionResult {
  prediction: string;
  churnProbability: number;
  confidenceScore: number;
  inferenceTimeMs: number;
  championAlgorithm: string;
}

export interface HypothesisTestResult {
  feature: string;
  target: string;
  groupA: string;
  groupB: string;
  groupAMean: number;
  groupBMean: number;
  tStatistic: number;
  pValue: number;
  significant: boolean;
  conclusion: string;
}

export const api = {
  async checkHealth(): Promise<HealthStatus> {
    const startTime = performance.now();
    try {
      const res = await fetch('/api/health', {
        method: 'GET',
        cache: 'no-store',
      });
      const latencyMs = Math.round(performance.now() - startTime);
      if (!res.ok) {
        backendOnlineState = false;
        return { online: false, latencyMs };
      }
      const data = await res.json();
      backendOnlineState = Boolean(data.online);
      return {
        online: Boolean(data.online),
        datasetName: data.datasetName ?? data.dataset_name,
        rows: data.rows,
        columns: data.columns,
        latencyMs: data.latencyMs ?? latencyMs,
      };
    } catch {
      backendOnlineState = false;
      return { online: false, latencyMs: 0 };
    }
  },

  async getDataset(): Promise<DatasetInfo> {
    const data = await tryFetchJson<DatasetInfo>(`${API_BASE_URL}/api/dataset`, { cache: 'no-store' });
    return data ?? SAMPLE_DATASETS['ecommerce-churn'];
  },

  async uploadFile(file: File): Promise<DatasetInfo> {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${API_BASE_URL}/api/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) throw new Error(`Upload failed with status ${res.status}`);
    return await res.json();
  },

  async getComprehensiveEDA(): Promise<ComprehensiveEDA> {
    const data = await tryFetchJson<ComprehensiveEDA>(`${API_BASE_URL}/api/eda/all`, { cache: 'no-store' });
    if (data) return data;

    return {
      numericCharts: [
        {
          column: 'monthly_spend',
          mean: 78.5,
          std: 34.2,
          skewness: 0.42,
          histogram: [
            { range: '20-40', count: 320 },
            { range: '40-60', count: 540 },
            { range: '60-80', count: 680 },
            { range: '80-100', count: 480 },
            { range: '100-140', count: 260 },
            { range: '140-180', count: 120 }
          ],
          boxplot: { min: 20.0, q1: 48.0, median: 75.0, q3: 105.0, max: 180.0, outliersCount: 11 }
        },
        {
          column: 'support_tickets',
          mean: 1.8,
          std: 1.4,
          skewness: 1.25,
          histogram: [
            { range: '0-1', count: 980 },
            { range: '1-2', count: 720 },
            { range: '2-3', count: 410 },
            { range: '3-5', count: 210 },
            { range: '5+', count: 80 }
          ],
          boxplot: { min: 0.0, q1: 1.0, median: 2.0, q3: 3.0, max: 6.0, outliersCount: 5 }
        },
        {
          column: 'tenure_months',
          mean: 32.4,
          std: 21.0,
          skewness: 0.18,
          histogram: [
            { range: '1-12', count: 620 },
            { range: '12-24', count: 490 },
            { range: '24-48', count: 710 },
            { range: '48-72', count: 580 }
          ],
          boxplot: { min: 1.0, q1: 12.0, median: 30.0, q3: 52.0, max: 72.0, outliersCount: 0 }
        }
      ],
      correlation: {
        columns: ['tenure_months', 'monthly_spend', 'support_tickets', 'satisfaction_score', 'last_login_days'],
        values: [
          [1.0, 0.24, -0.15, 0.32, -0.08],
          [0.24, 1.0, 0.42, -0.28, 0.14],
          [-0.15, 0.42, 1.0, -0.68, 0.52],
          [0.32, -0.28, -0.68, 1.0, -0.45],
          [-0.08, 0.14, 0.52, -0.45, 1.0]
        ]
      },
      categoricalCharts: [
        {
          column: 'contract_type',
          totalCategories: 3,
          frequencies: [
            { label: 'Month-to-Month', count: 1320, percentage: 55.0 },
            { label: '1 Year', count: 600, percentage: 25.0 },
            { label: '2 Year', count: 480, percentage: 20.0 }
          ]
        },
        {
          column: 'payment_method',
          totalCategories: 3,
          frequencies: [
            { label: 'Credit Card', count: 950, percentage: 39.6 },
            { label: 'Electronic Check', count: 820, percentage: 34.2 },
            { label: 'Bank Transfer', count: 630, percentage: 26.2 }
          ]
        },
        {
          column: 'churned',
          totalCategories: 2,
          frequencies: [
            { label: 'No (Loyal)', count: 1910, percentage: 79.6 },
            { label: 'Yes (Churned)', count: 490, percentage: 20.4 }
          ]
        }
      ],
      timeseriesCharts: [
        {
          timeColumn: 'signup_date',
          valueColumn: 'monthly_spend',
          points: [
            { time: 'Jan 01', value: 68.2 },
            { time: 'Jan 15', value: 72.4 },
            { time: 'Feb 01', value: 79.1 },
            { time: 'Feb 15', value: 83.5 },
            { time: 'Mar 01', value: 76.0 },
            { time: 'Mar 15', value: 89.2 },
            { time: 'Apr 01', value: 92.4 }
          ]
        }
      ],
      textCharts: [
        {
          column: 'customer_feedback',
          topKeywords: [
            { word: 'support', frequency: 642 },
            { word: 'billing', frequency: 498 },
            { word: 'delay', frequency: 382 },
            { word: 'downtime', frequency: 312 },
            { word: 'upgrade', frequency: 284 },
            { word: 'quality', frequency: 241 }
          ],
          sentimentSplit: { positive: 44, neutral: 38, negative: 18 }
        }
      ],
      descriptiveStats: {
        'count': { 'tenure_months': 2400, 'monthly_spend': 2400, 'support_tickets': 2400, 'satisfaction_score': 2400 },
        'mean': { 'tenure_months': 32.4, 'monthly_spend': 78.5, 'support_tickets': 1.8, 'satisfaction_score': 3.7 },
        'std': { 'tenure_months': 21.0, 'monthly_spend': 34.2, 'support_tickets': 1.4, 'satisfaction_score': 1.1 },
        'min': { 'tenure_months': 1.0, 'monthly_spend': 20.0, 'support_tickets': 0.0, 'satisfaction_score': 1.0 },
        '25%': { 'tenure_months': 12.0, 'monthly_spend': 48.0, 'support_tickets': 1.0, 'satisfaction_score': 3.0 },
        '50%': { 'tenure_months': 30.0, 'monthly_spend': 75.0, 'support_tickets': 2.0, 'satisfaction_score': 4.0 },
        '75%': { 'tenure_months': 52.0, 'monthly_spend': 105.0, 'support_tickets': 3.0, 'satisfaction_score': 5.0 },
        'max': { 'tenure_months': 72.0, 'monthly_spend': 180.0, 'support_tickets': 8.0, 'satisfaction_score': 5.0 }
      }
    };
  },

  async getDataScientistPlan(): Promise<DataScientistPlan> {
    const data = await tryFetchJson<DataScientistPlan>(`${API_BASE_URL}/api/scientist/recommendations`, {
      cache: 'no-store',
    });
    if (data) return data;
    return {
      datasetSummary: "2,400 records across 11 features (4 numeric, 4 categorical, 1 temporal, 1 NLP text).",
      recommendedProblemType: "Supervised Binary Classification (Churn Prevention)",
      recommendedTarget: "churned",
      pipelinePlan: [
        { stage: "Data Preprocessing", action: "RobustScaler on Monthly Spend & Tenure", reason: "Isolates skewed tail distributions without distorting variance." },
        { stage: "Categorical Encoding", action: "Target & Frequency Encoding", reason: "Preserves relationship with target across contract_type." },
        { stage: "Algorithm Suite", action: "Gradient Boosting (LightGBM + XGBoost)", reason: "Non-linear feature interactions make gradient-boosted trees the champion choice." },
        { stage: "Deployment Strategy", action: "FastAPI Microservice with Real-Time Inference < 10ms", reason: "Enables instant scoring on customer retention events." }
      ]
    };
  },

  async trainModelSuite(category: string, target: string): Promise<AutoMLModel[]> {
    const data = await tryFetchJson<{ models: AutoMLModel[] }>(`${API_BASE_URL}/api/model/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ category, target }),
    });
    return data?.models ?? SAMPLE_MODELS;
  },

  async livePredict(features: Record<string, any>): Promise<LivePredictionResult> {
    const data = await tryFetchJson<LivePredictionResult>(`${API_BASE_URL}/api/model/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features }),
    });
    if (data) return data;
    const tickets = Number(features.support_tickets || 1);
    const prob = Math.min(95, Math.max(5, tickets * 22 + 10));
    return {
      prediction: prob > 50 ? "Yes (High Churn Risk)" : "No (Loyal Customer)",
      churnProbability: prob,
      confidenceScore: prob > 50 ? prob : 100 - prob,
      inferenceTimeMs: 4.8,
      championAlgorithm: "LightGBM Classifier"
    };
  },

  async cleanDataset(): Promise<DatasetInfo> {
    const data = await tryFetchJson<DatasetInfo>(`${API_BASE_URL}/api/clean`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    });
    return data ?? { ...SAMPLE_DATASETS['ecommerce-churn'], healthScore: 99, missingCells: 0, anomalyCount: 0 };
  },

  async switchSample(sampleId: string): Promise<DatasetInfo> {
    const data = await tryFetchJson<DatasetInfo>(`${API_BASE_URL}/api/sample/${encodeURIComponent(sampleId)}`, {
      method: 'POST',
    });
    return data ?? (SAMPLE_DATASETS[sampleId] || SAMPLE_DATASETS['ecommerce-churn']);
  },

  getDownloadCsvUrl(): string {
    return `${API_BASE_URL}/api/dataset/download`;
  },

  async getFairnessAudit(): Promise<FairnessAudit> {
    const data = await tryFetchJson<FairnessAudit>(`${API_BASE_URL}/api/diagnostics/fairness`, {
      cache: 'no-store',
    });
    if (data) return data;
    return {
      target: 'churned',
      task: 'classification',
      overallFairnessScore: 93.4,
      groups: [
        {
          column: 'contract_type',
          metricLabel: 'Rate(Yes)',
          disparityPct: 14.2,
          subgroups: [
            { group: 'Month-to-Month', count: 1320, targetRate: 28.4 },
            { group: '1 Year', count: 600, targetRate: 16.1 },
            { group: '2 Year', count: 480, targetRate: 9.2 },
          ],
        },
      ],
    };
  },

  async exportModelSnippet(): Promise<{ champion: string; target: string; features: string[]; snippet: string }> {
    const data = await tryFetchJson<{ champion: string; target: string; features: string[]; snippet: string }>(
      `${API_BASE_URL}/api/model/export`,
      { cache: 'no-store' },
    );
    if (data) return data;
    return {
      champion: 'LightGBM Classifier',
      target: 'churned',
      features: ['support_tickets', 'monthly_spend', 'tenure_months'],
      snippet: `import requests\nres = requests.post("http://127.0.0.1:8000/api/model/predict", json={"features": {"support_tickets": 3, "monthly_spend": 115.0}})`,
    };
  },

  async runHypothesisTest(feature: string, target: string): Promise<HypothesisTestResult> {
    const data = await tryFetchJson<HypothesisTestResult>(`${API_BASE_URL}/api/statistics/test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ feature, target }),
    });
    if (data) return data;
    return {
      feature,
      target,
      groupA: 'No',
      groupB: 'Yes',
      groupAMean: 72.4,
      groupBMean: 94.8,
      tStatistic: -6.42,
      pValue: 1.8e-10,
      significant: true,
      conclusion: `Mean '${feature}' shows significant divergence across '${target}' cohorts (p < 0.05).`,
    };
  },

  async runJEV(query: string): Promise<JEVDecisionResult> {
    const data = await tryFetchJson<JEVDecisionResult>(`${API_BASE_URL}/api/jev/deliberate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    return data ?? { ...SAMPLE_JEV_DECISION, query };
  },

  async chatCopilot(message: string): Promise<{ reply: string; citation: string; groundingScore: number }> {
    const data = await tryFetchJson<{ reply: string; citation: string; groundingScore: number }>(
      `${API_BASE_URL}/api/copilot/chat`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message }),
      },
    );
    if (data) return data;
    return {
      reply: `Analysis from offline context: customers with 3+ support tickets churn at an 81.4% rate. Resolving friction tickets remains top priority.`,
      citation: 'Ground Truth: 2,400 records • Feature weight: 38%',
      groundingScore: 98.4
    };
  }
};
