'use client';

import React, { useEffect, useState } from 'react';
import { AuthProvider, useAuth } from '@/context/auth-context';
import { FrontPage } from '@/components/front-page';
import { AuthModal } from '@/components/auth-modal';
import { Navigation } from '@/components/navigation';
import { DatasetStudio } from '@/components/dataset-studio';
import { EDAStudio } from '@/components/eda-studio';
import { ScientistStudio } from '@/components/scientist-studio';
import { AutoMLStudio } from '@/components/automl-studio';
import { DecisionRoom } from '@/components/decision-room';
import { ReportsHub } from '@/components/reports-hub';
import { AICopilotDrawer } from '@/components/ai-copilot-drawer';
import { SAMPLE_DATASETS, SAMPLE_JEV_DECISION, SAMPLE_MODELS } from '@/lib/sample-data';
import { AutoMLModel, DatasetInfo, JEVDecisionResult } from '@/types';
import { api, HealthStatus } from '@/lib/api';
import { AlertTriangle, CornerDownLeft, Search } from 'lucide-react';

function StudioApp() {
  const { user, loginAsGuest } = useAuth();
  const [currentView, setCurrentView] = useState<'front' | 'studio'>('front');
  const [activeTab, setActiveTab] = useState<string>('data');
  const [completedTabs, setCompletedTabs] = useState<string[]>(['data']);
  const [dataset, setDataset] = useState<DatasetInfo>(SAMPLE_DATASETS['ecommerce-churn']);
  const [models, setModels] = useState<AutoMLModel[]>(SAMPLE_MODELS);
  const [decisionResult, setDecisionResult] = useState<JEVDecisionResult>(SAMPLE_JEV_DECISION);
  const [isCopilotOpen, setIsCopilotOpen] = useState<boolean>(false);
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [paletteQuery, setPaletteQuery] = useState<string>('');
  const [backendHealth, setBackendHealth] = useState<HealthStatus>({ online: false, latencyMs: 0 });

  useEffect(() => {
    const pingBackend = async () => {
      const status = await api.checkHealth();
      setBackendHealth(status);
    };

    void pingBackend();
    const interval = setInterval(pingBackend, 6000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (e.key === 'Escape') {
        setPaletteOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const goToTab = (tab: string) => {
    setCompletedTabs((prev) => Array.from(new Set([...prev, activeTab])));
    setActiveTab(tab);
  };

  const handleTrySample = async (sampleKey?: string) => {
    if (!user) loginAsGuest();
    const key = sampleKey || 'ecommerce-churn';
    setCurrentView('studio');
    setActiveTab('data');
    const ds = await api.switchSample(key);
    setDataset(ds);
  };

  if (currentView === 'front') {
    return (
      <>
        <FrontPage
          onLaunchStudio={(initialTab) => {
            if (!user) loginAsGuest();
            if (initialTab) setActiveTab(initialTab);
            setCurrentView('studio');
          }}
          onTrySample={(sampleKey) => void handleTrySample(sampleKey)}
        />
        <AuthModal onSuccess={() => setCurrentView('studio')} />
      </>
    );
  }

  const paletteCommands = [
    { id: 'data', label: 'Phase 1 · Dataset Ingestion & Auto-Clean', run: () => goToTab('data') },
    { id: 'eda', label: 'Phase 2 · Dynamic EDA Studio', run: () => goToTab('eda') },
    { id: 'scientist', label: 'Phase 3 · Data Scientist & Fairness Audit', run: () => goToTab('scientist') },
    { id: 'automl', label: 'Phase 4 · AutoML Tournament & Live Inference', run: () => goToTab('automl') },
    { id: 'jev', label: 'Phase 5 · JEV Multi-Agent Decision Room', run: () => goToTab('jev') },
    { id: 'reports', label: 'Phase 6 · Executive Dossier & PDF Export', run: () => goToTab('reports') },
    { id: 'copilot', label: 'Open AI Data Copilot Drawer', run: () => setIsCopilotOpen(true) },
    { id: 'home', label: 'Return to Landing Page', run: () => setCurrentView('front') },
  ].filter((c) => !paletteQuery.trim() || c.label.toLowerCase().includes(paletteQuery.toLowerCase()));

  return (
    <div className="min-h-screen flex flex-col bg-[#030712] text-[#F8FAFC] selection:bg-blue-600/30 selection:text-blue-200 relative overflow-hidden">
      <div className="no-print pointer-events-none absolute -top-40 right-0 w-[700px] h-[700px] bg-gradient-to-br from-blue-600/20 via-blue-700/10 to-transparent blur-[140px] rounded-full" />
      <div className="no-print pointer-events-none absolute bottom-0 right-1/4 w-[650px] h-[650px] bg-gradient-to-t from-blue-600/20 via-indigo-700/15 to-transparent blur-[150px] rounded-full" />

      <div className="no-print">
        <Navigation
          activeTab={activeTab}
          setActiveTab={goToTab}
          completedTabs={completedTabs}
          dataset={dataset}
          onOpenCopilot={() => setIsCopilotOpen(true)}
          onOpenPalette={() => setPaletteOpen(true)}
          backendHealth={backendHealth}
          onBackToHome={() => setCurrentView('front')}
        />
      </div>

      {!backendHealth.online && (
        <div className="no-print bg-amber-500/10 border-b border-amber-500/20 px-4 py-2 text-amber-300 text-xs">
          <div className="max-w-7xl mx-auto flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-400 flex-shrink-0" />
              <span>
                <strong>FastAPI Backend Offline:</strong> Running with local previews. Start live Python ML engine:{' '}
                <code className="bg-amber-500/20 px-2 py-0.5 rounded font-mono text-amber-200 font-bold">
                  python -m uvicorn server:app --port 8000 --reload
                </code>
              </span>
            </div>
            <span className="text-[11px] font-semibold text-amber-400 animate-pulse font-mono">Auto-Reconnecting...</span>
          </div>
        </div>
      )}

      <main className="flex-1 py-6 px-4 sm:px-6 lg:px-8 relative z-10">
        <div className="max-w-7xl mx-auto space-y-6">
          {activeTab === 'data' && (
            <DatasetStudio
              dataset={dataset}
              onSelectDataset={(newDs) => setDataset(newDs)}
              onNextStep={() => goToTab('eda')}
            />
          )}

          {activeTab === 'eda' && (
            <EDAStudio dataset={dataset} onNextStep={() => goToTab('scientist')} />
          )}

          {activeTab === 'scientist' && (
            <ScientistStudio dataset={dataset} onNextStep={() => goToTab('automl')} />
          )}

          {activeTab === 'automl' && (
            <AutoMLStudio
              dataset={dataset}
              models={models}
              proMode={true}
              onModelsTrained={(trained) => setModels(trained)}
              onNextStep={() => goToTab('jev')}
            />
          )}

          {activeTab === 'jev' && (
            <DecisionRoom
              dataset={dataset}
              initialResult={decisionResult}
              onDecisionUpdated={(res) => setDecisionResult(res)}
              onNextStep={() => goToTab('reports')}
            />
          )}

          {activeTab === 'reports' && (
            <ReportsHub dataset={dataset} models={models} decisionResult={decisionResult} />
          )}
        </div>
      </main>

      <AICopilotDrawer
        isOpen={isCopilotOpen}
        onClose={() => setIsCopilotOpen(false)}
        dataset={dataset}
      />

      {paletteOpen && (
        <div
          className="no-print fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-start justify-center pt-24 px-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setPaletteOpen(false);
          }}
        >
          <div className="w-full max-w-lg rounded-2xl bg-[#080C17] border border-white/15 shadow-2xl overflow-hidden">
            <div className="flex items-center gap-2.5 px-4 py-3 border-b border-white/10">
              <Search className="h-4 w-4 text-slate-400" />
              <input
                autoFocus
                type="text"
                value={paletteQuery}
                onChange={(e) => setPaletteQuery(e.target.value)}
                placeholder="Jump to studio phase or action..."
                className="w-full bg-transparent text-sm text-white placeholder-slate-500 focus:outline-none"
              />
            </div>
            <div className="p-2 max-h-80 overflow-y-auto space-y-1">
              {paletteCommands.map((cmd) => (
                <button
                  key={cmd.id}
                  type="button"
                  onClick={() => {
                    cmd.run();
                    setPaletteOpen(false);
                    setPaletteQuery('');
                  }}
                  className="w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-left text-xs font-semibold text-slate-200 hover:bg-blue-600/20 hover:text-white transition cursor-pointer"
                >
                  <span>{cmd.label}</span>
                  <CornerDownLeft className="h-3.5 w-3.5 text-slate-500" />
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      <AuthModal onSuccess={() => setCurrentView('studio')} />
    </div>
  );
}

export default function Home() {
  return (
    <AuthProvider>
      <StudioApp />
    </AuthProvider>
  );
}
