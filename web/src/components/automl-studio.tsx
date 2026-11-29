'use client';

import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  BarChart,
  Check,
  Clock,
  Code2,
  Copy,
  Cpu,
  MessageSquare,
  Play,
  Rocket,
  RotateCw,
  Send,
  Trophy,
} from 'lucide-react';
import { AutoMLModel, DatasetInfo } from '@/types';
import { api, LivePredictionResult } from '@/lib/api';
import confetti from 'canvas-confetti';

interface AutoMLStudioProps {
  dataset: DatasetInfo;
  models: AutoMLModel[];
  proMode: boolean;
  onModelsTrained?: (models: AutoMLModel[]) => void;
  onNextStep?: () => void;
}

export function AutoMLStudio({
  dataset,
  models: initialModels,
  onModelsTrained,
  onNextStep,
}: AutoMLStudioProps) {
  const [modelCategory, setModelCategory] = useState<'tabular' | 'timeseries' | 'nlp'>('tabular');
  const [selectedTarget, setSelectedTarget] = useState<string>(dataset.suggestedTarget || dataset.columnList?.[0]?.name || 'churned');
  const [models, setModels] = useState<AutoMLModel[]>(initialModels);
  const [isTraining, setIsTraining] = useState(false);
  const [trainProgress, setTrainProgress] = useState(100);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [activeModel, setActiveModel] = useState<AutoMLModel>(initialModels[0]);

  // Dynamic Live Inference Feature Values synced to active dataset
  const featureColumns = useMemo(() => {
    return (dataset.columnList || []).filter(
      (c) =>
        c.name !== selectedTarget &&
        (c.type === 'numeric' || c.type === 'categorical' || (modelCategory === 'nlp' && c.type === 'text')) &&
        !(c.name.toLowerCase().includes('id') && c.uniqueCount > dataset.rows * 0.6)
    ).slice(0, 6);
  }, [dataset.columnList, dataset.rows, selectedTarget, modelCategory]);

  const [featureValues, setFeatureValues] = useState<Record<string, string | number>>({});
  const [predictionResult, setPredictionResult] = useState<LivePredictionResult | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [snippet, setSnippet] = useState<string>('');
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  useEffect(() => {
    setSelectedTarget(dataset.suggestedTarget || dataset.columnList?.[0]?.name || 'churned');
    if (dataset.id === 'saas-revenue') setModelCategory('timeseries');
    else if (dataset.id === 'support-tickets') setModelCategory('nlp');
    else setModelCategory('tabular');
  }, [dataset.id, dataset.suggestedTarget, dataset.columnList]);

  useEffect(() => {
    const defaults: Record<string, string | number> = {};
    for (const col of featureColumns) {
      if (col.type === 'numeric') {
        defaults[col.name] = col.mean ?? col.median ?? col.min ?? 0;
      } else {
        defaults[col.name] = String(col.sampleValues?.[0] ?? '');
      }
    }
    setFeatureValues(defaults);
    setPredictionResult(null);
  }, [featureColumns]);

  const handleStartTraining = async () => {
    setIsTraining(true);
    setTrainError(null);
    setTrainProgress(20);

    const progressTimer = setInterval(() => {
      setTrainProgress((p) => (p >= 88 ? 88 : p + 18));
    }, 250);

    try {
      const realModels = await api.trainModelSuite(modelCategory, selectedTarget);
      clearInterval(progressTimer);
      setTrainProgress(100);
      setModels(realModels);
      if (realModels.length > 0) {
        setActiveModel(realModels[0]);
      }
      onModelsTrained?.(realModels);
      const exp = await api.exportModelSnippet();
      setSnippet(exp.snippet);
      try {
        confetti({ particleCount: 45, spread: 55, origin: { y: 0.65 } });
      } catch {
        // ignore confetti errors
      }
    } catch (e: unknown) {
      clearInterval(progressTimer);
      setTrainError(e instanceof Error ? e.message : 'Training failed for selected target.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleLivePredict = async () => {
    setPredicting(true);
    try {
      const result = await api.livePredict(featureValues);
      setPredictionResult(result);
    } finally {
      setPredicting(false);
    }
  };

  const displaySnippet =
    snippet ||
    `curl -X POST http://127.0.0.1:8000/api/model/predict \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify({ features: featureValues })}'`;

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="p-6 rounded-2xl bg-[#090D1A]/90 border border-white/10 backdrop-blur-2xl relative overflow-hidden shadow-xl">
        <div className="absolute top-0 right-0 w-96 h-96 bg-gradient-to-br from-blue-600/15 via-blue-700/10 to-transparent blur-3xl pointer-events-none" />

        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
          <div>
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2.5 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/30 text-[11px] font-bold text-blue-400">
                Phase 4: Real AutoML Tournament &amp; Live Inference
              </span>
              <span className="text-xs text-slate-400">•</span>
              <span className="text-xs text-slate-400 font-mono">LightGBM • XGBoost • HistGBR • RF</span>
            </div>
            <h1 className="text-2xl font-black font-outfit text-white tracking-tight">
              Multi-Algorithm Studio &amp; Deployment Simulator
            </h1>
            <p className="text-xs text-slate-400 max-w-2xl mt-1 leading-relaxed">
              Trains real <strong>scikit-learn, LightGBM, XGBoost, Time-Series Lag, and TF-IDF NLP</strong> pipelines directly on{' '}
              <strong>{dataset.name}</strong> and persists the Champion model for live REST predictions.
            </p>
          </div>

          <div className="flex items-center gap-2.5 self-start md:self-auto">
            {onNextStep && (
              <button
                onClick={onNextStep}
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-xs font-bold shadow-lg shadow-blue-600/40 transition cursor-pointer hover:scale-105 active:scale-95"
              >
                <span>Next: JEV Decision Room</span>
                <ArrowRight className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* Suite + Target Controls */}
        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4 relative z-10">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => setModelCategory('tabular')}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold transition cursor-pointer ${
                modelCategory === 'tabular'
                  ? 'bg-blue-600 text-white shadow-md shadow-blue-600/30'
                  : 'bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white border border-white/5'
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              <span>Tabular ML</span>
            </button>

            <button
              onClick={() => setModelCategory('timeseries')}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold transition cursor-pointer ${
                modelCategory === 'timeseries'
                  ? 'bg-blue-600 text-white shadow-md shadow-blue-600/30'
                  : 'bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white border border-white/5'
              }`}
            >
              <Clock className="h-3.5 w-3.5" />
              <span>Time-Series Lags</span>
            </button>

            <button
              onClick={() => setModelCategory('nlp')}
              className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold transition cursor-pointer ${
                modelCategory === 'nlp'
                  ? 'bg-blue-600 text-white shadow-md shadow-blue-600/30'
                  : 'bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white border border-white/5'
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5" />
              <span>TF-IDF NLP</span>
            </button>

            <div className="flex items-center gap-2 ml-1 pl-3 border-l border-white/10">
              <span className="text-[11px] text-slate-400 font-mono">Target:</span>
              <select
                value={selectedTarget}
                onChange={(e) => setSelectedTarget(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg bg-[#05070F] border border-white/15 text-xs text-white font-mono focus:outline-none focus:border-blue-500"
              >
                {(dataset.columnList || []).map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.type})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <button
            onClick={() => void handleStartTraining()}
            disabled={isTraining}
            className="flex items-center gap-2 px-5 py-2 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-xs font-bold shadow-md shadow-blue-600/40 transition cursor-pointer disabled:opacity-50"
          >
            {isTraining ? <RotateCw className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            <span>{isTraining ? `Training ${trainProgress}%...` : 'Train Real Models'}</span>
          </button>
        </div>

        {trainError && <p className="mt-3 text-xs text-rose-400 font-mono">{trainError}</p>}
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Leaderboard + Explainability */}
        <div className="lg:col-span-2 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-white font-outfit flex items-center gap-2">
              <Trophy className="h-4 w-4 text-amber-400" />
              <span>Algorithm Leaderboard Tournament</span>
            </h3>
            <span className="text-xs text-slate-400">Click any row to inspect weights</span>
          </div>

          <div className="rounded-2xl bg-[#090D1A]/90 border border-white/10 overflow-x-auto shadow-xl">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#0B1020] border-b border-white/10 text-slate-400 font-bold uppercase tracking-wider text-[10px]">
                <tr>
                  <th className="py-3 px-4">Algorithm</th>
                  <th className="py-3 px-4">Family</th>
                  <th className="py-3 px-4">Metric</th>
                  <th className="py-3 px-4">Score</th>
                  <th className="py-3 px-4 text-right">Fit Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-slate-300">
                {models.map((model, idx) => {
                  const isSelected = activeModel?.id === model.id;
                  return (
                    <tr
                      key={model.id}
                      onClick={() => setActiveModel(model)}
                      className={`hover:bg-white/5 transition cursor-pointer ${isSelected ? 'bg-blue-600/20 font-medium' : ''}`}
                    >
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2">
                          <span className="text-slate-500 font-bold font-sans">#{idx + 1}</span>
                          <span className="font-bold text-white font-sans">{model.name}</span>
                          {model.isChampion && (
                            <span className="text-[9px] font-bold px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                              Champion
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-4">
                        <span className="px-2 py-0.5 rounded bg-white/5 text-slate-300 text-[11px]">{model.family}</span>
                      </td>
                      <td className="py-3 px-4 text-slate-400 font-sans">{model.metricName}</td>
                      <td className="py-3 px-4 font-bold text-blue-400 text-sm">
                        {model.metricValue <= 1 ? `${(model.metricValue * 100).toFixed(1)}%` : model.metricValue}
                      </td>
                      <td className="py-3 px-4 text-right text-slate-400">{model.trainTimeSeconds}s</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Feature Importance + Confusion Matrix */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {activeModel?.featureImportance && activeModel.featureImportance.length > 0 && (
              <div className="p-5 rounded-2xl bg-[#090D1A]/90 border border-white/10 space-y-3 shadow-xl">
                <h4 className="text-xs font-bold text-white uppercase tracking-wider flex items-center gap-2">
                  <BarChart className="h-3.5 w-3.5 text-blue-400" />
                  <span>Feature Importance: {activeModel.name}</span>
                </h4>
                <div className="space-y-2.5">
                  {activeModel.featureImportance.map((fi) => (
                    <div key={fi.feature} className="space-y-1 text-xs font-mono">
                      <div className="flex justify-between text-slate-300">
                        <span className="truncate max-w-[170px]">{fi.feature}</span>
                        <span className="text-blue-400 font-bold">{(fi.weight * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-white/10 overflow-hidden">
                        <div className="h-full bg-blue-500 rounded-full" style={{ width: `${Math.min(100, fi.weight * 100)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeModel?.confusionMatrix && (
              <div className="p-5 rounded-2xl bg-[#090D1A]/90 border border-white/10 space-y-3 shadow-xl">
                <h4 className="text-xs font-bold text-white uppercase tracking-wider">
                  Confusion Matrix: {activeModel.name}
                </h4>
                <div className="grid grid-cols-2 gap-3 font-mono text-center text-xs">
                  <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-300">
                    <p className="text-[10px] text-slate-400">True Positive</p>
                    <p className="text-base font-black mt-1">{activeModel.confusionMatrix.tp}</p>
                  </div>
                  <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300">
                    <p className="text-[10px] text-slate-400">False Positive</p>
                    <p className="text-base font-black mt-1">{activeModel.confusionMatrix.fp}</p>
                  </div>
                  <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300">
                    <p className="text-[10px] text-slate-400">False Negative</p>
                    <p className="text-base font-black mt-1">{activeModel.confusionMatrix.fn}</p>
                  </div>
                  <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-300">
                    <p className="text-[10px] text-slate-400">True Negative</p>
                    <p className="text-base font-black mt-1">{activeModel.confusionMatrix.tn}</p>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Col: Dynamic Live Inference Simulator */}
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-white font-outfit flex items-center gap-2">
              <Rocket className="h-4 w-4 text-blue-400" />
              <span>Dynamic Live Inference</span>
            </h3>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
              Schema-Synced
            </span>
          </div>

          <div className="p-5 rounded-2xl bg-[#090D1A]/90 border border-white/10 space-y-4 shadow-xl">
            <div className="space-y-3 text-xs">
              {featureColumns.map((col) => {
                const val = featureValues[col.name] ?? '';
                if (col.type === 'numeric') {
                  const minV = col.min ?? 0;
                  const maxV = col.max && col.max > minV ? col.max : minV + 100;
                  const stepV = maxV - minV <= 10 ? 0.1 : 1;
                  return (
                    <div key={col.name}>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span className="font-mono">{col.name}</span>
                        <span className="font-mono font-bold text-blue-400">{val}</span>
                      </div>
                      <input
                        type="range"
                        min={minV}
                        max={maxV}
                        step={stepV}
                        value={Number(val) || minV}
                        onChange={(e) => setFeatureValues((p) => ({ ...p, [col.name]: Number(e.target.value) }))}
                        className="w-full accent-blue-500 cursor-pointer"
                      />
                    </div>
                  );
                }
                if (col.type === 'categorical' && col.sampleValues?.length) {
                  const opts = Array.from(new Set(col.sampleValues.map(String)));
                  return (
                    <div key={col.name}>
                      <label className="text-slate-300 font-mono block mb-1">{col.name}</label>
                      <select
                        value={String(val)}
                        onChange={(e) => setFeatureValues((p) => ({ ...p, [col.name]: e.target.value }))}
                        className="w-full p-2 rounded-xl bg-[#05070F] border border-white/10 text-white text-xs focus:outline-none focus:border-blue-500"
                      >
                        {opts.map((o) => (
                          <option key={o} value={o}>
                            {o}
                          </option>
                        ))}
                      </select>
                    </div>
                  );
                }
                return (
                  <div key={col.name}>
                    <label className="text-slate-300 font-mono block mb-1">{col.name}</label>
                    <input
                      type="text"
                      value={String(val)}
                      onChange={(e) => setFeatureValues((p) => ({ ...p, [col.name]: e.target.value }))}
                      className="w-full p-2 rounded-xl bg-[#05070F] border border-white/10 text-white text-xs focus:outline-none focus:border-blue-500"
                    />
                  </div>
                );
              })}

              <button
                onClick={() => void handleLivePredict()}
                disabled={predicting}
                className="w-full py-2.5 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white font-bold text-xs shadow-md shadow-blue-600/30 transition flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
              >
                {predicting ? <RotateCw className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                <span>Run Real-Time Inference</span>
              </button>
            </div>

            {predictionResult && (
              <div className="p-4 rounded-xl bg-white/[0.03] border border-white/10 space-y-2 font-mono text-xs">
                <div className="flex justify-between items-center">
                  <span className="text-slate-400">Predicted ({selectedTarget}):</span>
                  <span className="font-bold text-amber-300 font-sans">{predictionResult.prediction}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-400">Confidence:</span>
                  <span className="font-bold text-emerald-400">{predictionResult.confidenceScore}%</span>
                </div>
                <div className="flex justify-between items-center text-[10px] text-slate-500 pt-1 border-t border-white/5">
                  <span>{predictionResult.championAlgorithm}</span>
                  <span className="text-emerald-400">⚡ {predictionResult.inferenceTimeMs}ms</span>
                </div>
              </div>
            )}

            {/* Production Snippet */}
            <div className="pt-2">
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider flex items-center gap-1.5 font-bold">
                  <Code2 className="h-3 w-3 text-blue-400" />
                  <span>REST / Python Snippet</span>
                </span>
                <button
                  type="button"
                  onClick={() => {
                    void navigator.clipboard?.writeText(displaySnippet);
                    setCopiedSnippet(true);
                    setTimeout(() => setCopiedSnippet(false), 1500);
                  }}
                  className="text-[10px] font-mono text-blue-400 hover:text-blue-300 flex items-center gap-1 cursor-pointer"
                >
                  {copiedSnippet ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                  <span>{copiedSnippet ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
              <pre className="p-2.5 rounded-lg bg-[#05070F] border border-white/5 text-[10px] text-slate-300 font-mono overflow-x-auto whitespace-pre-wrap break-all">
                {displaySnippet}
              </pre>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
