'use client';

import React from 'react';
import { Award, CheckCircle2, Download, FileCode, FileText, Printer } from 'lucide-react';
import { AutoMLModel, DatasetInfo, JEVDecisionResult } from '@/types';

interface ReportsHubProps {
  dataset: DatasetInfo;
  models: AutoMLModel[];
  decisionResult: JEVDecisionResult;
}

export function ReportsHub({ dataset, models, decisionResult }: ReportsHubProps) {
  const champion = models.find((m) => m.isChampion) || models[0];
  const metricDisplay =
    champion.metricValue <= 1 ? `${(champion.metricValue * 100).toFixed(1)}%` : String(champion.metricValue);

  const downloadBlob = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleDownloadMarkdown = () => {
    const md = `# Neurolytix AI — Executive Dossier

**Dataset:** ${dataset.name} (${dataset.rows?.toLocaleString()} rows × ${dataset.columns} columns, ${dataset.healthScore}% health)  
**Target Variable:** ${dataset.suggestedTarget || 'N/A'}  

## 1. JEV Consensus Verdict
- **Selected Strategy:** ${decisionResult.finalDecision.selectedStrategy}
- **Confidence:** ${decisionResult.finalDecision.confidencePct}%
- **Grounding Score:** ${decisionResult.verifierReport.dataGroundingScore}%
- **Rationale:** ${decisionResult.finalDecision.executiveRationale}

## 2. Champion Model Performance
- **Algorithm:** ${champion.name} (${champion.family})
- **Validation (${champion.metricName}):** ${metricDisplay}
- **Fit Time:** ${champion.trainTimeSeconds}s

### Top Feature Drivers
${(champion.featureImportance || []).map((f) => `- **${f.feature}**: ${(f.weight * 100).toFixed(1)}%`).join('\n')}

## 3. Operational Action Roadmap
${decisionResult.finalDecision.actionableSteps.map((s, i) => `${i + 1}. ${s}`).join('\n')}
`;
    downloadBlob(md, `neurolytix_dossier_${dataset.id || 'report'}.md`, 'text/markdown;charset=utf-8');
  };

  const handleDownloadJson = () => {
    const bundle = {
      generatedAt: new Date().toISOString(),
      dataset: {
        name: dataset.name,
        rows: dataset.rows,
        columns: dataset.columns,
        healthScore: dataset.healthScore,
        suggestedTarget: dataset.suggestedTarget,
      },
      models,
      decisionResult,
    };
    downloadBlob(JSON.stringify(bundle, null, 2), `neurolytix_bundle_${dataset.id || 'report'}.json`, 'application/json');
  };

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="no-print p-6 rounded-2xl bg-[#090D1A]/90 border border-white/10 backdrop-blur-2xl relative overflow-hidden shadow-xl">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2.5 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/30 text-[11px] font-bold text-blue-400">
                Phase 6: Executive Synthesis &amp; Exports
              </span>
              <span className="text-xs text-slate-400">•</span>
              <span className="text-xs text-slate-400 font-mono">PDF • Markdown • JSON</span>
            </div>
            <h1 className="text-2xl font-black font-outfit text-white tracking-tight">
              Executive Dossier &amp; Briefing Center
            </h1>
            <p className="text-xs text-slate-400 max-w-2xl mt-1 leading-relaxed">
              Synthesizes live dataset health, trained champion weights, and verified JEV consensus into downloadable stakeholder deliverables.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              onClick={handleDownloadMarkdown}
              className="px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 text-xs font-bold transition cursor-pointer flex items-center gap-1.5"
            >
              <FileText className="h-3.5 w-3.5 text-blue-400" />
              <span>Export .MD</span>
            </button>
            <button
              onClick={handleDownloadJson}
              className="px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 text-xs font-bold transition cursor-pointer flex items-center gap-1.5"
            >
              <FileCode className="h-3.5 w-3.5 text-emerald-400" />
              <span>Export .JSON</span>
            </button>
            <button
              onClick={() => window.print()}
              className="px-5 py-2.5 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-xs font-bold shadow-lg shadow-blue-600/40 transition cursor-pointer flex items-center gap-2 hover:scale-105 active:scale-95"
            >
              <Printer className="h-4 w-4" />
              <span>Print / Save PDF</span>
            </button>
          </div>
        </div>
      </div>

      {/* Boardroom Document Preview */}
      <div className="report-dossier max-w-4xl mx-auto rounded-2xl bg-[#080C17]/95 border border-white/10 shadow-2xl p-8 sm:p-12 space-y-8">
        <div className="flex items-start justify-between pb-6 border-b border-white/10">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-extrabold text-blue-400 uppercase tracking-widest font-mono">
                Executive Dossier Brief
              </span>
              <span className="text-xs text-slate-500">• Boardroom Ready</span>
            </div>
            <h2 className="text-2xl font-extrabold text-white font-outfit mt-1">
              Autonomous Intelligence &amp; Strategic Recommendation
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Dataset: {dataset.name} • {dataset.rows?.toLocaleString()} Records • Health {dataset.healthScore}%
            </p>
          </div>

          <div className="p-3 rounded-xl bg-blue-500/10 border border-blue-500/30 text-blue-400 flex items-center gap-2">
            <Award className="h-5 w-5" />
            <span className="text-xs font-bold">JEV {decisionResult.verifierReport.dataGroundingScore}%</span>
          </div>
        </div>

        {/* Section 1 */}
        <div className="space-y-3">
          <h3 className="text-xs font-extrabold text-blue-400 uppercase tracking-widest font-mono">
            1. Executive Verdict &amp; Rationale
          </h3>
          <div className="p-5 rounded-xl bg-white/[0.03] border border-white/5 space-y-2 text-xs leading-relaxed text-slate-300">
            <p className="font-bold text-white text-sm">
              Primary Strategic Action: {decisionResult.finalDecision.selectedStrategy}
            </p>
            <p>{decisionResult.finalDecision.executiveRationale}</p>
          </div>
        </div>

        {/* Section 2 */}
        <div className="space-y-3">
          <h3 className="text-xs font-extrabold text-blue-400 uppercase tracking-widest font-mono">
            2. Selected Champion Algorithm Performance
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 font-mono text-xs">
            <div className="p-4 rounded-xl bg-white/[0.03] border border-white/5">
              <p className="text-slate-400 text-[10px]">Champion Model</p>
              <p className="text-base font-bold text-white mt-1">{champion.name}</p>
            </div>
            <div className="p-4 rounded-xl bg-white/[0.03] border border-white/5">
              <p className="text-slate-400 text-[10px]">Validation ({champion.metricName})</p>
              <p className="text-base font-bold text-blue-400 mt-1">{metricDisplay}</p>
            </div>
            <div className="p-4 rounded-xl bg-white/[0.03] border border-white/5">
              <p className="text-slate-400 text-[10px]">Fit Latency</p>
              <p className="text-base font-bold text-emerald-400 mt-1">{champion.trainTimeSeconds}s</p>
            </div>
          </div>
        </div>

        {/* Section 3 */}
        <div className="space-y-3">
          <h3 className="text-xs font-extrabold text-blue-400 uppercase tracking-widest font-mono">
            3. Operational Roadmap &amp; Grounding
          </h3>
          <div className="space-y-2">
            {decisionResult.finalDecision.actionableSteps.map((step, idx) => (
              <div
                key={idx}
                className="flex items-center gap-3 p-3 rounded-lg bg-white/[0.02] border border-white/5 text-xs text-slate-300"
              >
                <CheckCircle2 className="h-4 w-4 text-emerald-400 flex-shrink-0" />
                <span>{step}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="pt-6 border-t border-white/10 flex items-center justify-between text-xs text-slate-500 font-mono">
          <span>Synthesized by Neurolytix AI Decision Engine</span>
          <span>Target: {dataset.suggestedTarget || 'N/A'}</span>
        </div>
      </div>
    </div>
  );
}
