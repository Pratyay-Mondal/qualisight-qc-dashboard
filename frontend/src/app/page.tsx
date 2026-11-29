"use client";

import {
  Activity, AlertTriangle, ArrowDownToLine, Bot, Camera, Check, CircleHelp, Languages,
  Cpu, Gauge, Layers3, Play, Radio, Settings2, ShieldCheck, Sparkles, Square, UploadCloud, X,
} from "lucide-react";
import Image from "next/image";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { ChangeEvent, DragEvent, ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const WS = API.replace(/^http/, "ws");
const DEFECT_TYPES = ["scratch", "dent", "misalignment", "solder_bridge"] as const;

type Detection = { class: string; confidence: number; bbox: number[] };
type Inspection = {
  id: string; timestamp: string; part_id: string; engine: string; inference_backend: string; latency_ms: number;
  passed: boolean; detections: Detection[]; image: string;
};
type Health = {
  models?: { yolo26_pytorch?: { available: boolean }; yolo26_onnx?: { available: boolean } };
  ollama?: { ready: boolean; url?: string; models?: string[] }; sample_count?: number;
};
type LlmSettings = { mode: "demo" | "ollama" | "cloud"; model: string; base_url: string; api_key: string };
type Report = { mode: string; model: string; report: Record<string, string> };
type Language = "en" | "de";
type Telemetry = {
  total: number;
  passed: number;
  latencyTotal: number;
  defectCounts: Record<string, number>;
};

const initialSettings: LlmSettings = {
  mode: "ollama", model: "gemma4:latest", base_url: "http://localhost:11434", api_key: "",
};
const translations = {
  en: {
    brandSub: "Visual quality intelligence", languageLabel: "Deutsch",
    websocket: "WebSocket", connected: "Connected", paused: "Paused", pytorchMode: "PyTorch Mode",
    demoMode: "Demo Mode · Configure LLM", ollamaReady: "Ollama Ready", ollamaOffline: "Ollama Offline",
    cloudReady: "Cloud API Ready", cloudKeyRequired: "Cloud Key Required", llmSettings: "LLM Settings",
    shiftReport: "Shift 8D Report", generating: "Generating…", line: "Production intelligence / Line 04",
    pageTitle: "Visual Quality Control", pageDescription: "Edge inspection telemetry · CNC & electronics assembly · Werk 01",
    shift: "SHIFT A", kpiRegion: "Production KPIs", totalInspected: "Total inspected",
    syntheticParts: "synthetic reference parts", firstPassYield: "First-pass yield",
    awaitingInspection: "Awaiting inspection", passed: "passed", rejected: "rejected",
    defectRate: "Defect rate", detectionsSession: "detections in current session",
    edgeLatency: "Edge inference latency", conveyorInspection: "Conveyor inspection",
    detectionViewport: "Station 02 · Visual detection viewport", confidence: "Confidence threshold",
    feedSpeed: "Feed speed", liveConveyor: "Live sample conveyor", conveyorPaused: "Conveyor paused",
    cvFallback: "Synthetic CV fallback", cvAnalyzer: "synthetic CV",
    syntheticGroundTruth: "Synthetic ground truth",
    yoloLoaded: "YOLO26 ONNX file present", pytorchLoaded: "YOLO26 PyTorch file present",
    yoloOnnx: "YOLO26 ONNX Runtime", yoloPytorch: "YOLO26 PyTorch", batch: "Batch",
    syntheticDetector: "Synthetic CV detector", dropImage: "Drop image to inspect",
    viewportReady: "Inspection viewport ready", startOrUpload: "Start the conveyor feed or upload an image to begin",
    pass: "PASS", reject: "REJECT", pauseConveyor: "Pause conveyor", startConveyor: "Start simulated conveyor",
    uploadImage: "Upload image", defectTrend: "Defect rate trend", rollingReject: "Rolling first-pass reject rate",
    rejectRate: "Reject rate", defectDistribution: "Defect distribution", paretoSession: "Pareto · Current session",
    detected: "detected", auditLog: "Inspection audit log", showing: "Showing", of: "of", recentParts: "recent parts",
    searchAudit: "Search part or defect", filterAudit: "Filter inspection log", allOutcomes: "All outcomes", passOnly: "PASS only",
    rejectOnly: "REJECT only", exportCsv: "Export CSV", timestamp: "Timestamp", partBatch: "Part / batch",
    outcome: "Outcome", defectClass: "Defect class", confidenceColumn: "Confidence", latency: "Latency",
    noFilterMatch: "No inspections match the selected filters.",
    noEvents: "No inspection events yet — start the simulated conveyor.",
    qualityCopilot: "Quality Engineer Copilot",
    copilotDescription: "Generate a structured 8D shift handover using current defect telemetry. AI recommendations are hypotheses; validate against the line and lot evidence.",
    generateReport: "Generate Shift Root-Cause Report", generatingReport: "Generating report…",
    d1_team: "D1 · Team", d2_problem: "D2 · Problem statement", d3_containment: "D3 · Containment",
    d4_root_cause: "D4 · Root-cause hypothesis", d5_corrective_action: "D5 · Corrective action",
    d6_validation: "D6 · Validation", d7_prevention: "D7 · Prevention", d8_handover: "D8 · Shift handover",
    connectionMode: "Connection mode", demoOption: "Demo fallback (no LLM required)",
    ollamaOption: "Local Ollama", cloudOption: "OpenAI-compatible cloud API", modelName: "Model name",
    baseUrl: "API base URL", apiKey: "API key", browserOnly: "Stored only in this browser",
    cloudKeyNotice: "Cloud API keys are stored in this browser's localStorage and sent only with each report request to your configured backend. ",
    demoAvailable: "Demo mode is available immediately.", cancel: "Cancel", saveSettings: "Save settings",
    ollamaDetected: "Ollama models detected", settingsSaved: "LLM settings saved in this browser.",
    chooseImage: "Choose a supported image file.", inspectionFailed: "Inspection failed.",
    inspectionComplete: "Inspection complete", inspectionRequestFailed: "Inspection request failed.",
    reportFailed: "Report generation failed.", reportRequestFailed: "Could not generate report.",
    saveFailed: "Could not save settings to browser storage.", cloudPlaceholder: "gpt-4o-mini",
    ollamaPlaceholder: "gemma4:latest", openAiPlaceholder: "https://api.openai.com/v1",
    saveLanguageFailed: "Could not save your language preference in this browser.",
    defectNames: { scratch: "scratch", dent: "dent", misalignment: "misalignment", solder_bridge: "solder bridge" },
  },
  de: {
    brandSub: "Visuelle Qualitätsintelligenz", languageLabel: "English",
    websocket: "WebSocket", connected: "Verbunden", paused: "Pausiert", pytorchMode: "PyTorch-Modus",
    demoMode: "Demomodus · LLM konfigurieren", ollamaReady: "Ollama bereit", ollamaOffline: "Ollama nicht verfügbar",
    cloudReady: "Cloud-API bereit", cloudKeyRequired: "Cloud-Schlüssel erforderlich", llmSettings: "LLM-Einstellungen",
    shiftReport: "8D-Schichtbericht", generating: "Wird erstellt…", line: "Produktionsdaten / Linie 04",
    pageTitle: "Visuelle Qualitätskontrolle", pageDescription: "Edge-Prüfdaten · CNC & Elektronikmontage · Werk 01",
    shift: "SCHICHT A", kpiRegion: "Produktionskennzahlen", totalInspected: "Geprüfte Teile",
    syntheticParts: "synthetische Referenzteile", firstPassYield: "Erstausbeute",
    awaitingInspection: "Warte auf Prüfung", passed: "i.O.", rejected: "n.i.O.",
    defectRate: "Fehlerquote", detectionsSession: "Erkennungen in dieser Sitzung",
    edgeLatency: "Edge-Inferenzlatenz", conveyorInspection: "Förderbandprüfung",
    detectionViewport: "Station 02 · Visuelle Prüfansicht", confidence: "Konfidenzschwelle",
    feedSpeed: "Taktfrequenz", liveConveyor: "Live-Prüfung", conveyorPaused: "Förderband pausiert",
    cvFallback: "Synthetischer CV-Fallback", cvAnalyzer: "synthetische CV-Erkennung",
    syntheticGroundTruth: "Synthetische Ground-Truth-Daten",
    yoloLoaded: "YOLO26-ONNX-Datei vorhanden", pytorchLoaded: "YOLO26-PyTorch-Datei vorhanden",
    yoloOnnx: "YOLO26 ONNX Runtime", yoloPytorch: "YOLO26 PyTorch", batch: "Charge",
    syntheticDetector: "Synthetische CV-Erkennung", dropImage: "Bild zur Prüfung ablegen",
    viewportReady: "Prüfansicht bereit", startOrUpload: "Förderband starten oder Bild zur Prüfung hochladen",
    pass: "i.O.", reject: "N.I.O.", pauseConveyor: "Förderband pausieren", startConveyor: "Simulation starten",
    uploadImage: "Bild hochladen", defectTrend: "Fehlerquotenverlauf", rollingReject: "Rollierende Ausschussquote",
    rejectRate: "Ausschussquote", defectDistribution: "Fehlerverteilung", paretoSession: "Pareto · Aktuelle Sitzung",
    detected: "erkannt", auditLog: "Prüfprotokoll", showing: "Anzeige", of: "von", recentParts: "letzte Teile",
    searchAudit: "Teil oder Fehler suchen", filterAudit: "Prüfprotokoll filtern", allOutcomes: "Alle Ergebnisse", passOnly: "Nur i.O.",
    rejectOnly: "Nur n.i.O.", exportCsv: "CSV exportieren", timestamp: "Zeitstempel", partBatch: "Teil / Charge",
    outcome: "Ergebnis", defectClass: "Fehlerklasse", confidenceColumn: "Konfidenz", latency: "Latenz",
    noFilterMatch: "Keine Prüfergebnisse für diese Filter.",
    noEvents: "Noch keine Prüfdaten — starten Sie die Förderbandsimulation.",
    qualityCopilot: "Qualitätsingenieur-Copilot",
    copilotDescription: "Erstellt einen strukturierten 8D-Schichtbericht anhand der aktuellen Fehlerdaten. KI-Empfehlungen sind Hypothesen und müssen anhand von Linie und Chargennachweisen geprüft werden.",
    generateReport: "Schichtbericht zur Ursachenanalyse erstellen", generatingReport: "Bericht wird erstellt…",
    d1_team: "D1 · Team", d2_problem: "D2 · Problembeschreibung", d3_containment: "D3 · Sofortmaßnahmen",
    d4_root_cause: "D4 · Vermutete Ursache", d5_corrective_action: "D5 · Korrekturmaßnahmen",
    d6_validation: "D6 · Wirksamkeitsprüfung", d7_prevention: "D7 · Vorbeugung", d8_handover: "D8 · Schichtübergabe",
    connectionMode: "Verbindungsmodus", demoOption: "Demo-Fallback (kein LLM erforderlich)",
    ollamaOption: "Lokales Ollama", cloudOption: "OpenAI-kompatible Cloud-API", modelName: "Modellname",
    baseUrl: "API-Basis-URL", apiKey: "API-Schlüssel", browserOnly: "Nur in diesem Browser gespeichert",
    cloudKeyNotice: "Cloud-API-Schlüssel werden im localStorage dieses Browsers gespeichert und nur mit jeder Berichtsanfrage an Ihr konfiguriertes Backend gesendet. ",
    demoAvailable: "Der Demomodus ist sofort verfügbar.", cancel: "Abbrechen", saveSettings: "Einstellungen speichern",
    ollamaDetected: "Erkannte Ollama-Modelle", settingsSaved: "LLM-Einstellungen in diesem Browser gespeichert.",
    chooseImage: "Bitte wählen Sie eine unterstützte Bilddatei.", inspectionFailed: "Prüfung fehlgeschlagen.",
    inspectionComplete: "Prüfung abgeschlossen", inspectionRequestFailed: "Prüfanfrage fehlgeschlagen.",
    reportFailed: "Berichtserstellung fehlgeschlagen.", reportRequestFailed: "Bericht konnte nicht erstellt werden.",
    saveFailed: "Einstellungen konnten nicht im Browser gespeichert werden.", cloudPlaceholder: "gpt-4o-mini",
    ollamaPlaceholder: "gemma4:latest", openAiPlaceholder: "https://api.openai.com/v1",
    saveLanguageFailed: "Die Spracheinstellung konnte nicht in diesem Browser gespeichert werden.",
    defectNames: { scratch: "Kratzer", dent: "Delle", misalignment: "Fehlausrichtung", solder_bridge: "Lötbrücke" },
  },
} as const;

const reportLabels = {
  en: {
    d1_team: "D1 · Team", d2_problem: "D2 · Problem statement", d3_containment: "D3 · Containment",
    d4_root_cause: "D4 · Root-cause hypothesis", d5_corrective_action: "D5 · Corrective action",
    d6_validation: "D6 · Validation", d7_prevention: "D7 · Prevention", d8_handover: "D8 · Shift handover",
  },
  de: {
    d1_team: "D1 · Team", d2_problem: "D2 · Problembeschreibung", d3_containment: "D3 · Sofortmaßnahmen",
    d4_root_cause: "D4 · Vermutete Ursache", d5_corrective_action: "D5 · Korrekturmaßnahmen",
    d6_validation: "D6 · Wirksamkeitsprüfung", d7_prevention: "D7 · Vorbeugung", d8_handover: "D8 · Schichtübergabe",
  },
};

function timeLabel(value: string, language: Language) {
  return new Date(value).toLocaleTimeString(language === "de" ? "de-DE" : "en-GB", {
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

export default function Dashboard() {
  const [language, setLanguage] = useState<Language>("en");
  const [health, setHealth] = useState<Health | null>(null);
  const [connected, setConnected] = useState(false);
  const [streamWanted, setStreamWanted] = useState(false);
  const [engine, setEngine] = useState<"onnx" | "pytorch">("onnx");
  const [threshold, setThreshold] = useState(0.35);
  const [fps, setFps] = useState(2);
  const [records, setRecords] = useState<Inspection[]>([]);
  const [telemetry, setTelemetry] = useState<Telemetry>({
    total: 0, passed: 0, latencyTotal: 0, defectCounts: Object.fromEntries(DEFECT_TYPES.map((name) => [name, 0])),
  });
  const [current, setCurrent] = useState<Inspection | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [llmSettings, setLlmSettings] = useState<LlmSettings>(initialSettings);
  const [settingsDraft, setSettingsDraft] = useState<LlmSettings>(initialSettings);
  const [report, setReport] = useState<Report | null>(null);
  const [reportBusy, setReportBusy] = useState(false);
  const [auditFilter, setAuditFilter] = useState<"all" | "pass" | "reject">("all");
  const [auditSearch, setAuditSearch] = useState("");
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const t = translations[language];
  const locale = language === "de" ? "de-DE" : "en-US";
  const formatNumber = (value: number, digits = 1) =>
    value.toLocaleString(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const inferenceLabels: Record<string, string> = {
    synthetic_ground_truth: t.syntheticGroundTruth,
    "synthetic_ground_truth+yolo26_onnx": `${t.syntheticGroundTruth} · ${t.yoloOnnx}`,
    "synthetic_ground_truth+yolo26_pytorch": `${t.syntheticGroundTruth} · ${t.yoloPytorch}`,
    synthetic_cv_fallback: t.cvFallback,
    "yolo26_onnx+synthetic_cv": `${t.yoloOnnx} + ${t.cvAnalyzer}`,
    "yolo26_pytorch+synthetic_cv": `${t.yoloPytorch} + ${t.cvAnalyzer}`,
  };

  const addRecord = useCallback((item: Inspection) => {
    setCurrent(item);
    setRecords((rows) => [item, ...rows].slice(0, 500));
    setTelemetry((value) => {
      const defectCounts = { ...value.defectCounts };
      item.detections.forEach((detection) => {
        if (detection.class in defectCounts) defectCounts[detection.class] += 1;
      });
      return {
        total: value.total + 1,
        passed: value.passed + (item.passed ? 1 : 0),
        latencyTotal: value.latencyTotal + item.latency_ms,
        defectCounts,
      };
    });
  }, []);

  useEffect(() => {
    const savedLanguage = localStorage.getItem("qualisight-language");
    if (savedLanguage === "de" || savedLanguage === "en") setLanguage(savedLanguage);
  }, []);

  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);

  function toggleLanguage() {
    const nextLanguage: Language = language === "en" ? "de" : "en";
    setLanguage(nextLanguage);
    setReport(null);
    try {
      localStorage.setItem("qualisight-language", nextLanguage);
    } catch {
      setError(translations[nextLanguage].saveLanguageFailed);
    }
  }

  useEffect(() => {
    try {
      const saved = localStorage.getItem("qualisight-llm-settings");
      if (saved) {
        const settings = { ...initialSettings, ...JSON.parse(saved) };
        if (settings.model === "qwen2.5:7b") {
          settings.model = settings.mode === "cloud" ? "gpt-4o-mini" : "gemma4:latest";
        }
        setLlmSettings(settings);
      }
    } catch { setLlmSettings(initialSettings); }
  }, []);

  useEffect(() => {
    let active = true;
    const refresh = async () => {
      try {
        const response = await fetch(`${API}/api/health`, { cache: "no-store" });
        if (!response.ok) throw new Error(`Health check failed (${response.status})`);
        const data = await response.json();
        if (active) setHealth(data);
      } catch {
        if (active) setHealth(null);
      }
    };
    void refresh();
    const timer = window.setInterval(refresh, 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  useEffect(() => {
    const ollamaUrl = health?.ollama?.url;
    if (
      llmSettings.mode === "ollama" &&
      llmSettings.base_url === "http://localhost:11434" &&
      ollamaUrl &&
      ollamaUrl !== llmSettings.base_url
    ) {
      setLlmSettings((settings) => ({ ...settings, base_url: ollamaUrl }));
    }
  }, [health, llmSettings.mode, llmSettings.base_url]);

  useEffect(() => {
    if (!streamWanted) {
      socketRef.current?.close();
      socketRef.current = null;
      setConnected(false);
      return;
    }
    let disposed = false;
    let retryTimer: number;
    let socket: WebSocket;
    const connect = () => {
      if (disposed) return;
      socket = new WebSocket(`${WS}/ws/stream`);
      socketRef.current = socket;
      socket.onopen = () => {
        setConnected(true);
        socket.send(JSON.stringify({ fps, engine, confidence_threshold: threshold }));
      };
      socket.onmessage = (event) => {
        const message = JSON.parse(event.data);
        if (message.type === "inspection") addRecord(message.data as Inspection);
        if (message.type === "error") setError(message.message);
      };
      socket.onerror = () => setConnected(false);
      socket.onclose = () => {
        setConnected(false);
        if (!disposed) retryTimer = window.setTimeout(connect, 1500);
      };
    };
    connect();
    return () => {
      disposed = true;
      window.clearTimeout(retryTimer);
      socket?.close();
    };
  }, [streamWanted, engine, fps, threshold, addRecord]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(""), 3000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const total = telemetry.total;
  const defects = Object.values(telemetry.defectCounts).reduce((sum, value) => sum + value, 0);
  const rejected = total - telemetry.passed;
  const yieldRate = total ? ((total - rejected) / total) * 100 : 100;
  const defectRate = total ? (rejected / total) * 100 : 0;
  const avgLatency = total ? telemetry.latencyTotal / total : 0;
  const defectCounts = telemetry.defectCounts;
  const trend = useMemo(() => {
    const recent = records.slice(0, 50).reverse();
    return Array.from({ length: Math.ceil(recent.length / 5) }, (_, index) => {
      const batch = recent.slice(index * 5, index * 5 + 5);
      const rate = batch.length ? (batch.filter((row) => !row.passed).length / batch.length) * 100 : 0;
      return { batch: `${index + 1}`, defectRate: Number(rate.toFixed(1)) };
    });
  }, [records]);
  const visibleRecords = useMemo(() => {
    const query = auditSearch.trim().toLocaleLowerCase();
    return records.filter((row) => {
      const matchesOutcome = auditFilter === "all" || (auditFilter === "pass" ? row.passed : !row.passed);
      const searchable = `${row.part_id} ${row.detections.map((detection) => detection.class).join(" ")}`.toLocaleLowerCase();
      return matchesOutcome && (!query || searchable.includes(query));
    }).slice(0, 20);
  }, [records, auditFilter, auditSearch]);
  const chartData = DEFECT_TYPES.map((name) => ({ name: t.defectNames[name], count: defectCounts[name] }));

  async function inspectFile(file?: File) {
    if (!file) return;
    setError("");
    if (!file.type.startsWith("image/")) { setError(t.chooseImage); return; }
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch(`${API}/api/inspect?engine=${engine}&confidence_threshold=${threshold}`, { method: "POST", body: form });
      if (!response.ok) throw new Error((await response.json()).detail ?? t.inspectionFailed);
      addRecord(await response.json() as Inspection);
      setToast(`${t.inspectionComplete} · ${file.name}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t.inspectionRequestFailed);
    }
  }
  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    void inspectFile(event.target.files?.[0]);
    event.target.value = "";
  }
  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    void inspectFile(event.dataTransfer.files[0]);
  }
  async function generateReport() {
    setReportBusy(true); setError("");
    try {
      const response = await fetch(`${API}/api/ai-report`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          telemetry: { total_inspected: total, rejected_parts: rejected, defect_counts: defectCounts, average_latency_ms: Number(avgLatency.toFixed(2)) },
          language,
          ...llmSettings,
        }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? t.reportFailed);
      setReport(body as Report);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t.reportRequestFailed);
    } finally { setReportBusy(false); }
  }
  function saveSettings() {
    try {
      localStorage.setItem("qualisight-llm-settings", JSON.stringify(settingsDraft));
      setLlmSettings(settingsDraft);
      setSettingsOpen(false);
      setToast(t.settingsSaved);
    } catch { setError(t.saveFailed); }
  }
  function openSettings() {
    setSettingsDraft(llmSettings);
    setSettingsOpen(true);
  }
  const llmReady = llmSettings.mode === "demo" || (llmSettings.mode === "ollama" ? !!health?.ollama?.ready : !!llmSettings.api_key);
  const llmLabel = llmSettings.mode === "demo" ? t.demoMode : llmSettings.mode === "ollama" ? health?.ollama?.ready ? t.ollamaReady : t.ollamaOffline : llmSettings.api_key ? t.cloudReady : t.cloudKeyRequired;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><Activity size={20} strokeWidth={2.5} /></div>
          <div><div className="brand-name">QualiSight <span style={{ color: "var(--cyan)" }}>Edge</span></div><div className="brand-sub">{t.brandSub}</div></div>
        </div>
        <div className="header-right">
          <div className="status-row">
            <div className="status-pill"><span className={`status-dot ${connected ? "" : "off"}`} />{t.websocket} {connected ? t.connected : t.paused}</div>
            <div className="status-pill"><span className={`status-dot ${engine === "onnx" ? "" : "warn"}`} /><Cpu size={13} />{engine === "onnx" ? "ONNX Runtime CPU" : t.pytorchMode}</div>
            <div className="status-pill"><span className={`status-dot ${llmReady ? "" : "warn"}`} /><Sparkles size={12} />{llmLabel}</div>
          </div>
          <div className="header-actions">
            <button className="language-toggle" title={t.languageLabel} aria-label={`${t.languageLabel} (${language.toUpperCase()})`} onClick={toggleLanguage}><Languages size={17} /><span>{language === "en" ? "DE" : "EN"}</span></button>
            <button className="icon-button" title={t.llmSettings} aria-label={t.llmSettings} onClick={openSettings}><Settings2 size={16} /></button>
            <button className="button primary" onClick={generateReport} disabled={reportBusy}><Sparkles size={14} />{reportBusy ? t.generating : t.shiftReport}</button>
          </div>
        </div>
      </header>
      <main className="main">
        <div className="page-heading">
          <div><div className="eyebrow">{t.line}</div><h1>{t.pageTitle}</h1><div className="heading-note">{t.pageDescription}</div></div>
          <div className="shift-tag">◷ &nbsp; {t.shift} &nbsp;·&nbsp; {new Date().toLocaleDateString(language === "de" ? "de-DE" : "en-GB", { weekday: "short", day: "2-digit", month: "short" }).toUpperCase()}</div>
        </div>

        {error && <div className="error-banner" role="alert">{error}<button className="icon-button" style={{ float: "right", width: 24, height: 22, marginTop: -4 }} onClick={() => setError("")}><X size={13} /></button></div>}

        <section className="kpi-grid" aria-label={t.kpiRegion}>
          <Kpi icon={<Layers3 size={15} />} label={t.totalInspected} value={total.toLocaleString(locale)} foot={`${health?.sample_count ?? 15} ${t.syntheticParts}`} />
          <Kpi icon={<ShieldCheck size={15} />} label={t.firstPassYield} value={total ? formatNumber(yieldRate) : "—"} unit={total ? "%" : ""} foot={total ? `${telemetry.passed} ${t.passed} · ${rejected} ${t.rejected}` : t.awaitingInspection} />
          <Kpi icon={<AlertTriangle size={15} />} label={t.defectRate} value={total ? formatNumber(defectRate) : "—"} unit={total ? "%" : ""} foot={`${defects} ${t.detectionsSession}`} />
          <Kpi icon={<Gauge size={15} />} label={t.edgeLatency} value={avgLatency ? formatNumber(avgLatency) : "—"} unit={avgLatency ? "ms" : ""} foot={avgLatency ? `~${(1000 / avgLatency).toFixed(0)} FPS · ${engine.toUpperCase()}` : t.awaitingInspection} />
        </section>

        <section className="dashboard-grid">
          <article className="card panel">
            <div className="panel-head inspection-head">
              <div><div className="panel-title">{t.conveyorInspection}</div><div className="panel-kicker">{t.detectionViewport}</div></div>
              <div className="stream-controls">
                <div className="mode-toggle"><button className={engine === "onnx" ? "active" : ""} onClick={() => setEngine("onnx")}>ONNX Edge</button><button className={engine === "pytorch" ? "active" : ""} onClick={() => setEngine("pytorch")}>PyTorch</button></div>
              </div>
            </div>
            <div className="panel-body">
              <div className="viewport" onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }} onDragLeave={() => setIsDragging(false)} onDrop={onDrop} style={{ outline: isDragging ? "2px solid var(--cyan)" : "none" }}>
                {current ? <>
                  <Image src={current.image} alt={`${t.conveyorInspection} ${current.part_id}`} fill unoptimized sizes="(max-width: 800px) 100vw, 65vw" style={{ objectFit: "contain" }} />
                  <svg className="overlay" viewBox="0 0 640 480" preserveAspectRatio="none">
                    {current.detections.map((detection, index) => {
                      const [x1, y1, x2, y2] = detection.bbox;
                      const defectName = t.defectNames[detection.class as keyof typeof t.defectNames] ?? detection.class;
                      return <g key={`${detection.class}-${index}`}><rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke="#ff9e65" strokeWidth="3" /><rect x={x1} y={Math.max(4, y1 - 30)} width={Math.max(165, defectName.length * 9 + 65)} height="25" rx="3" fill="#351b17" /><text x={x1 + 7} y={Math.max(21, y1 - 13)} fill="#ffb28a" fontSize="14" fontWeight="600" fontFamily="Arial">{defectName.toUpperCase()} · {(detection.confidence * 100).toFixed(0)}%</text></g>;
                    })}
                  </svg>
                  {connected && <div className="scanline" />}
                  <div className={`result-badge ${current.passed ? "pass" : "reject"}`}>{current.passed ? `✓ ${t.pass}` : `× ${t.reject}`}</div>
                  <div className="viewport-id">{current.part_id} · {current.latency_ms.toFixed(1)} ms</div>
                </> : <div className="viewport-placeholder"><Camera size={28} /><strong>{isDragging ? t.dropImage : t.viewportReady}</strong><span>{t.startOrUpload}</span></div>}
              </div>
              <div className="controls-row">
                <div><div className="slider-label"><span>{t.confidence}</span><strong>{formatNumber(threshold, 2)}</strong></div><input aria-label={t.confidence} type="range" min="0.1" max="0.9" step="0.05" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} /></div>
                <label className="fps-control">{t.feedSpeed}<select aria-label={t.feedSpeed} value={fps} onChange={(event) => setFps(Number(event.target.value))}><option value={0.5}>0.5 FPS</option><option value={1}>1 FPS</option><option value={2}>2 FPS</option><option value={3}>3 FPS</option><option value={5}>5 FPS</option></select></label>
              </div>
              <div className="feed-meta">
                <span><span className={`status-dot ${connected ? "" : "off"}`} />{connected ? t.liveConveyor : t.conveyorPaused}</span>
                <span><Cpu size={12} />{current?.inference_backend ? inferenceLabels[current.inference_backend] ?? current.inference_backend : engine === "onnx" ? "ONNX Runtime CPU" : "PyTorch"}</span>
                <span><CircleHelp size={12} />{engine === "onnx" ? health?.models?.yolo26_onnx?.available ? t.yoloLoaded : t.syntheticDetector : health?.models?.yolo26_pytorch?.available ? t.pytorchLoaded : t.syntheticDetector}</span>
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 14 }}>
                <button className="button primary" onClick={() => { setError(""); setStreamWanted((value) => !value); }}>{streamWanted ? <><Square size={13} />{t.pauseConveyor}</> : <><Play size={13} />{t.startConveyor}</>}</button>
                <button className="button" onClick={() => fileInput.current?.click()}><UploadCloud size={14} />{t.uploadImage}</button>
                <input ref={fileInput} type="file" accept="image/*" hidden onChange={onFileChange} />
              </div>
            </div>
          </article>

          <div className="right-column">
            <article className="card panel">
              <div className="panel-head"><div><div className="panel-title">{t.defectTrend}</div><div className="panel-kicker">{t.rollingReject}</div></div><div className="chart-legend"><span className="legend-dot" />{t.rejectRate}</div></div>
              <div className="chart-body"><ResponsiveContainer width="100%" height="100%"><AreaChart data={trend} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}><defs><linearGradient id="rateFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#66d9c2" stopOpacity={0.25} /><stop offset="95%" stopColor="#66d9c2" stopOpacity={0} /></linearGradient></defs><CartesianGrid stroke="#28353b" strokeDasharray="3 4" vertical={false} /><XAxis dataKey="batch" tick={{ fill: "#c0cdd1", fontSize: 12 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: "#c0cdd1", fontSize: 12 }} axisLine={false} tickLine={false} unit="%" /><Tooltip contentStyle={{ background: "#182329", border: "1px solid #34434a", borderRadius: 6, color: "#e7eeef", fontSize: 14 }} formatter={(value) => [`${Number(value).toLocaleString(locale)}%`, t.rejectRate]} labelFormatter={(value) => `${t.batch} ${value}`} /><Area type="monotone" dataKey="defectRate" stroke="#66d9c2" strokeWidth={2} fill="url(#rateFill)" /></AreaChart></ResponsiveContainer></div>
            </article>
            <article className="card panel">
              <div className="panel-head"><div><div className="panel-title">{t.defectDistribution}</div><div className="panel-kicker">{t.paretoSession}</div></div><span className="tag defect">{defects} {t.detected}</span></div>
              <div className="chart-body pareto"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={{ top: 8, right: 8, left: -20, bottom: 0 }}><CartesianGrid stroke="#28353b" strokeDasharray="3 4" vertical={false} /><XAxis dataKey="name" tick={{ fill: "#c0cdd1", fontSize: 12 }} axisLine={false} tickLine={false} /><YAxis allowDecimals={false} tick={{ fill: "#c0cdd1", fontSize: 12 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#182329", border: "1px solid #34434a", borderRadius: 6, color: "#e7eeef", fontSize: 14 }} /><Bar dataKey="count" fill="#e9a95a" radius={[4,4,0,0]} maxBarSize={34} /></BarChart></ResponsiveContainer></div>
            </article>
          </div>
        </section>

        <section className="bottom-grid">
          <article className="card panel">
            <div className="panel-head audit-head"><div><div className="panel-title">{t.auditLog}</div><div className="panel-kicker">{t.showing} {visibleRecords.length} {t.of} {records.length} {t.recentParts}</div></div><div className="audit-controls"><input aria-label={t.searchAudit} placeholder={t.searchAudit} value={auditSearch} onChange={(event) => setAuditSearch(event.target.value)} /><select aria-label={t.filterAudit} value={auditFilter} onChange={(event) => setAuditFilter(event.target.value as "all" | "pass" | "reject")}><option value="all">{t.allOutcomes}</option><option value="pass">{t.passOnly}</option><option value="reject">{t.rejectOnly}</option></select><a className="button subtle" href={`${API}/api/export-csv`}><ArrowDownToLine size={13} />{t.exportCsv}</a></div></div>
            <div className="table-wrap"><table><thead><tr><th>{t.timestamp}</th><th>{t.partBatch}</th><th>{t.outcome}</th><th>{t.defectClass}</th><th>{t.confidenceColumn}</th><th>{t.latency}</th></tr></thead><tbody>
              {visibleRecords.map((row) => <tr key={row.id}><td className="mono">{timeLabel(row.timestamp, language)}</td><td className="mono">{row.part_id}</td><td><span className={`tag ${row.passed ? "pass" : "reject"}`}>{row.passed ? t.pass : t.reject}</span></td><td>{row.detections.length ? row.detections.map((d, index) => <span className="tag defect" key={index} style={{ marginRight: 4 }}>{t.defectNames[d.class as keyof typeof t.defectNames] ?? d.class}</span>) : "—"}</td><td>{row.detections.length ? `${Math.round(Math.max(...row.detections.map((d) => d.confidence)) * 100)}%` : "—"}</td><td className="mono">{formatNumber(row.latency_ms)} ms</td></tr>)}
              {!visibleRecords.length && <tr><td className="empty-row" colSpan={6}>{records.length ? t.noFilterMatch : t.noEvents}</td></tr>}
            </tbody></table></div>
          </article>
          <article className="card assistant-card">
            <div className="assistant-head"><div className="assistant-icon"><Bot size={18} /></div><div><strong>{t.qualityCopilot}</strong><p>{llmLabel}</p></div><span style={{ marginLeft: "auto", color: "var(--cyan)" }}><Radio size={15} /></span></div>
            <p className="assistant-description">{t.copilotDescription}</p>
            <button className="button primary" style={{ width: "100%" }} onClick={generateReport} disabled={reportBusy}><Sparkles size={13} />{reportBusy ? t.generatingReport : t.generateReport}</button>
            {report && <div className="report"><h3>8D · {report.model}</h3>{report.report.priority && <div className="report-priority">● &nbsp;{report.report.priority}</div>}{Object.entries(report.report).filter(([key]) => key !== "priority").map(([key, value]) => <div className="report-item" key={key}><strong>{reportLabels[language][key as keyof typeof reportLabels.en] ?? key.replaceAll("_", " ")}</strong><p>{value}</p></div>)}</div>}
          </article>
        </section>
      </main>
      {settingsOpen && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) setSettingsOpen(false); }}><div className="modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <div className="modal-head"><strong id="settings-title">{t.llmSettings}</strong><button className="icon-button" aria-label={language === "de" ? "Einstellungen schließen" : "Close settings"} onClick={() => setSettingsOpen(false)}><X size={15} /></button></div>
        <div className="modal-body">
          <label className="form-field">{t.connectionMode}<select value={settingsDraft.mode} onChange={(event) => {
            const mode = event.target.value as LlmSettings["mode"];
            setSettingsDraft((current) => ({
              ...current,
              mode,
              base_url: mode === "ollama" ? health?.ollama?.url ?? "http://localhost:11434" : mode === "cloud" && (current.base_url === "http://localhost:11434" || current.base_url === health?.ollama?.url) ? "https://api.openai.com/v1" : current.base_url,
              model: mode === "cloud" && current.model === "gemma4:latest" ? "gpt-4o-mini" : current.model,
            }));
          }}><option value="demo">{t.demoOption}</option><option value="ollama">{t.ollamaOption}</option><option value="cloud">{t.cloudOption}</option></select></label>
          <label className="form-field">{t.modelName}<input value={settingsDraft.model} onChange={(event) => setSettingsDraft({ ...settingsDraft, model: event.target.value })} placeholder={settingsDraft.mode === "cloud" ? t.cloudPlaceholder : t.ollamaPlaceholder} /></label>
          {settingsDraft.mode !== "demo" && <label className="form-field">{t.baseUrl}<input value={settingsDraft.base_url} onChange={(event) => setSettingsDraft({ ...settingsDraft, base_url: event.target.value })} placeholder={settingsDraft.mode === "ollama" ? health?.ollama?.url ?? "http://localhost:11434" : t.openAiPlaceholder} /></label>}
          {settingsDraft.mode === "cloud" && <label className="form-field">{t.apiKey}<input type="password" autoComplete="new-password" value={settingsDraft.api_key} onChange={(event) => setSettingsDraft({ ...settingsDraft, api_key: event.target.value })} placeholder={t.browserOnly} /></label>}
          <p className="form-hint">
            {settingsDraft.mode === "ollama" && health?.ollama?.models?.length
              ? `${t.ollamaDetected}: ${health.ollama.models.join(", ")}. `
              : ""}
            {settingsDraft.mode === "cloud"
              ? t.cloudKeyNotice
              : ""}
            {t.demoAvailable}
          </p>
        </div>
        <div className="modal-footer"><button className="button subtle" onClick={() => setSettingsOpen(false)}>{t.cancel}</button><button className="button primary" onClick={saveSettings}><Check size={13} />{t.saveSettings}</button></div>
      </div></div>}
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}

function Kpi({ icon, label, value, unit, foot }: { icon: ReactNode; label: string; value: string; unit?: string; foot: string }) {
  return <article className="card kpi"><div className="kpi-top"><span>{label}</span><span className="kpi-icon">{icon}</span></div><div className="kpi-value">{value}<span className="kpi-unit">{unit}</span></div><div className="kpi-foot">{foot}</div></article>;
}
