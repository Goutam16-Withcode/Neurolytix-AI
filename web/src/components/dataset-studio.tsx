'use client';

import React, { useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Download,
  RotateCw,
  Search,
  Sparkles,
  Table,
  UploadCloud,
} from 'lucide-react';
import { DatasetInfo } from '@/types';
import { api } from '@/lib/api';

interface DatasetStudioProps {
  dataset: DatasetInfo;
  onSelectDataset: (dataset: DatasetInfo) => void;
  onNextStep?: () => void;
}

const BENCHMARK_BUTTONS = [
  { id: 'ecommerce-churn', label: 'Customer Churn (Tabular)' },
  { id: 'medical-risk', label: 'Cardiovascular Risk (Clinical)' },
  { id: 'saas-revenue', label: 'SaaS Monthly ARR (Time-Series)' },
  { id: 'support-tickets', label: 'Support Tickets (NLP)' },
];

export function DatasetStudio({ dataset, onSelectDataset, onNextStep }: DatasetStudioProps) {
  const [cleaned, setCleaned] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [switching, setSwitching] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [colSearch, setColSearch] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setUploadError(null);

    try {
      const newDataset = await api.uploadFile(file);
      onSelectDataset(newDataset);
      setCleaned(false);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Upload failed. Ensure FastAPI backend is running on port 8000.';
      setUploadError(message);
    } finally {
      setUploading(false);
    }
  };

  const handleSwitchBenchmark = async (id: string) => {
    setSwitching(id);
    setUploadError(null);
    try {
      const ds = await api.switchSample(id);
      onSelectDataset(ds);
      setCleaned(false);
    } finally {
      setSwitching(null);
    }
  };

  const handleAutoClean = async () => {
    setCleaning(true);
    try {
      const cleanedDataset = await api.cleanDataset();
      onSelectDataset(cleanedDataset);
      setCleaned(true);
    } catch {
      setCleaned(true);
    } finally {
      setCleaning(false);
    }
  };

  const filteredCols = useMemo(() => {
    const q = colSearch.trim().toLowerCase();
    if (!q) return dataset.columnList || [];
    return (dataset.columnList || []).filter(
      (c) => c.name.toLowerCase().includes(q) || c.type.toLowerCase().includes(q)
    );
  }, [dataset.columnList, colSearch]);

  return (
    <div className="space-y-6">
      {/* Top Banner & Sample Dataset Bar */}
      <div className="p-6 rounded-2xl bg-[#090D1A]/90 border border-white/10 backdrop-blur-2xl relative overflow-hidden shadow-xl">
        <div className="absolute top-0 right-0 w-96 h-96 bg-gradient-to-br from-blue-600/15 via-blue-700/10 to-transparent blur-3xl pointer-events-none" />

        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
          <div>
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2.5 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/30 text-[11px] font-bold text-blue-400">
                Phase 1: Ingest &amp; Health Scanner
              </span>
              <span className="text-xs text-slate-400">•</span>
              <span className="text-xs text-slate-400 font-mono">Multi-Format Parser</span>
            </div>
            <h1 className="text-2xl font-black font-outfit text-white tracking-tight">
              Dataset Ingestion &amp; Auto-Type Inference
            </h1>
            <p className="text-xs text-slate-400 max-w-2xl mt-1 leading-relaxed">
              Drop any CSV, Excel, Parquet, or JSON file. The FastAPI engine automatically infers{' '}
              <strong>Numeric, Categorical, Temporal Time-Series, and NLP Text</strong> schemas.
            </p>
          </div>

          <div className="flex items-center gap-2.5 self-start md:self-auto">
            <a
              href={api.getDownloadCsvUrl()}
              className="flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 text-xs font-bold transition"
            >
              <Download className="h-3.5 w-3.5 text-blue-400" />
              <span>Export CSV</span>
            </a>
            {onNextStep && (
              <button
                onClick={onNextStep}
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-xs font-bold shadow-lg shadow-blue-600/40 transition cursor-pointer hover:scale-105 active:scale-95"
              >
                <span>Next: Automated EDA</span>
                <ArrowRight className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* Synchronized Benchmark Switcher */}
        <div className="mt-5 flex flex-wrap items-center gap-2 text-xs relative z-10">
          <span className="text-slate-400 font-medium">Switch synced benchmark:</span>
          {BENCHMARK_BUTTONS.map((b) => (
            <button
              key={b.id}
              onClick={() => void handleSwitchBenchmark(b.id)}
              disabled={switching === b.id}
              className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition cursor-pointer border ${
                dataset.id === b.id
                  ? 'bg-blue-600 text-white border-blue-500 shadow-md shadow-blue-600/30'
                  : 'bg-white/5 hover:bg-white/10 text-slate-300 border-white/10'
              }`}
            >
              {switching === b.id ? 'Loading...' : b.label}
            </button>
          ))}
        </div>

        {/* Drag & Drop Zone */}
        <div
          onClick={() => fileInputRef.current?.click()}
          className="mt-5 border-2 border-dashed border-white/15 hover:border-blue-500/50 bg-[#080B14] rounded-2xl p-6 text-center transition cursor-pointer group"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.xlsx,.xls,.parquet,.json"
            onChange={handleFileUpload}
            className="hidden"
          />
          {uploading ? (
            <div className="flex flex-col items-center">
              <RotateCw className="h-8 w-8 text-blue-400 animate-spin mb-2" />
              <p className="text-xs font-bold text-white">Uploading &amp; parsing via FastAPI backend...</p>
            </div>
          ) : (
            <>
              <UploadCloud className="mx-auto h-8 w-8 text-blue-400 mb-2 group-hover:scale-110 transition" />
              <p className="text-xs font-bold text-white">
                Drop your dataset here or browse files (CSV, Excel, Parquet, or JSON)
              </p>
              <p className="text-[11px] text-slate-500 mt-1 font-mono">
                Active: {dataset.name} • Suggested Target: {dataset.suggestedTarget} ({dataset.suggestedTask})
              </p>
            </>
          )}
        </div>

        {uploadError && (
          <div className="mt-3 p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-400 text-xs flex items-center gap-2">
            <AlertCircle className="h-4 w-4 flex-shrink-0" />
            <span>{uploadError}</span>
          </div>
        )}
      </div>

      {/* Cleaning Summary Toast Banner */}
      {dataset.cleaningSummary && (
        <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs flex flex-wrap items-center justify-between gap-2 font-mono">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            <span>
              Auto-Clean Complete: imputed {dataset.cleaningSummary.imputedCells} missing cells, dropped{' '}
              {dataset.cleaningSummary.droppedDuplicates} duplicates, capped {dataset.cleaningSummary.cappedOutliers} IQR outliers.
            </span>
          </div>
        </div>
      )}

      {/* Dataset Health & Inferred Types Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <div className="p-4 rounded-xl bg-[#090D1A]/90 border border-white/10 shadow-lg">
          <p className="text-xs font-medium text-slate-400">Integrity Health</p>
          <p className="text-2xl font-extrabold text-blue-400 font-outfit mt-1">{dataset.healthScore}%</p>
          <p className="text-[11px] text-slate-500 mt-1">
            {dataset.missingCells === 0 ? 'Zero missing cells' : `${dataset.missingCells} missing cells`}
          </p>
        </div>

        <div className="p-4 rounded-xl bg-[#090D1A]/90 border border-white/10 shadow-lg">
          <p className="text-xs font-medium text-slate-400">Dimensions</p>
          <p className="text-2xl font-extrabold text-white font-outfit mt-1">
            {dataset.rows?.toLocaleString()} × {dataset.columns}
          </p>
          <p className="text-[11px] text-slate-500 mt-1">Total rows × columns</p>
        </div>

        <div className="p-4 rounded-xl bg-[#090D1A]/90 border border-white/10 shadow-lg">
          <p className="text-xs font-medium text-slate-400">Anomalies Detected</p>
          <p className="text-2xl font-extrabold text-rose-400 font-outfit mt-1">{dataset.anomalyCount}</p>
          <p className="text-[11px] text-slate-500 mt-1">IQR outliers isolated</p>
        </div>

        <div className="p-4 rounded-xl bg-[#090D1A]/90 border border-white/10 shadow-lg flex flex-col justify-between">
          <p className="text-xs font-medium text-slate-400">Auto-Clean &amp; Impute</p>
          <button
            onClick={() => void handleAutoClean()}
            disabled={cleaning}
            className={`w-full py-2 px-3 rounded-lg text-xs font-bold transition flex items-center justify-center gap-1.5 cursor-pointer ${
              cleaned
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                : 'bg-blue-600 hover:bg-blue-500 text-white shadow-md shadow-blue-600/30'
            }`}
          >
            {cleaning ? (
              <>
                <RotateCw className="h-4 w-4 animate-spin" />
                <span>Cleaning...</span>
              </>
            ) : cleaned ? (
              <>
                <CheckCircle2 className="h-4 w-4" />
                <span>Re-Run Clean ✓</span>
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                <span>1-Click Auto Clean</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Column Schema Profiler */}
      <div className="rounded-2xl bg-[#090D1A]/90 border border-white/10 p-5 shadow-xl space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h3 className="text-sm font-bold text-white font-outfit">
            Inferred Feature Schema ({filteredCols.length}/{dataset.columnList?.length || 0})
          </h3>
          <div className="relative w-full sm:w-64">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={colSearch}
              onChange={(e) => setColSearch(e.target.value)}
              placeholder="Filter column or type..."
              className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-[#05070F] border border-white/10 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {filteredCols.map((col) => (
            <div
              key={col.name}
              className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10 text-xs space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-white truncate">{col.name}</span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-500/15 text-blue-300 border border-blue-500/20">
                  {col.type}
                </span>
              </div>
              <div className="flex justify-between text-[11px] text-slate-400 font-mono">
                <span>unique: {col.uniqueCount}</span>
                <span className={col.missingCount > 0 ? 'text-amber-400' : ''}>nulls: {col.missingCount}</span>
              </div>
              {col.mean !== undefined && (
                <div className="text-[10.5px] text-slate-500 font-mono">
                  mean {col.mean} • range [{col.min}, {col.max}]
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Raw Data Preview Table */}
      <div className="rounded-2xl bg-[#090D1A]/90 overflow-hidden border border-white/10 space-y-4 p-5 shadow-xl">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Table className="h-4 w-4 text-blue-400" />
            <h3 className="text-sm font-bold text-white font-outfit">
              Data Preview ({dataset.previewRows?.length || 0} sample records)
            </h3>
          </div>
          <span className="text-xs text-slate-500 font-mono">{dataset.sizeKb} KB in memory</span>
        </div>

        <div className="overflow-x-auto rounded-xl border border-white/10">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#0B1020] border-b border-white/10 text-slate-300 font-bold">
              <tr>
                {dataset.columnList?.map((col) => (
                  <th key={col.name} className="py-2.5 px-3 whitespace-nowrap">
                    <div>{col.name}</div>
                    <span className="text-[10px] font-normal text-blue-400 font-mono">{col.type}</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-slate-300 font-mono">
              {dataset.previewRows?.map((row, idx) => (
                <tr key={idx} className="hover:bg-white/5 transition">
                  {dataset.columnList?.map((col) => (
                    <td key={col.name} className="py-2.5 px-3 whitespace-nowrap">
                      {row[col.name] !== undefined && row[col.name] !== null ? String(row[col.name]) : 'NaN'}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
