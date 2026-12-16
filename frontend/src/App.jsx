import React, {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import axios from "axios";
import {
  Activity,
  AlertCircle,
  ArrowLeft,
  ArrowUpFromLine,
  CheckCircle2,
  ChartNoAxesCombined,
  Clock3,
  Cpu,
  FileImage,
  Gauge,
  Info,
  Layers3,
  Microscope,
  RefreshCw,
  ShieldAlert,
  UploadCloud,
  X,
} from "lucide-react";

import "./App.css";
import "./PerformanceDashboard.css";

const API_BASE = "http://127.0.0.1:8000";
const MAX_FILE_SIZE = 25 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png"];

const SAMPLE_IMAGES = [1, 2, 3, 4, 5].map((number) => ({
  number,
  name: `Sample ${String(number).padStart(2, "0")}`,
  url: `/samples/test_sample_${number}.jpg`,
}));

// These values are used as a fallback if the API has not returned results.
// Live values from the /metrics endpoint take priority whenever available.
const RECORDED_RESULTS = {
  "Standard U-Net": {
    test_dice: 0.7590983390808106,
    test_iou: 0.6628443018595378,
    test_loss: 0.20537079095840455,
    test_accuracy: 0.9280940755208333,
    test_precision: 0.805816364204368,
    test_recall: 0.7236723305056647,
    test_f1: 0.7625384983364418,
    params: 1942577,
    inference_time_ms: 8.970370000024559,
  },
  "Attention U-Net": {
    test_dice: 0.5962427786986033,
    test_iou: 0.4891003648440043,
    test_loss: 0.2841436274846395,
    test_accuracy: 0.90354248046875,
    test_precision: 0.8735230054550011,
    test_recall: 0.46233147485959425,
    test_f1: 0.6046424747412416,
    params: 1965189,
    inference_time_ms: 8.871937500080094,
  },
};

function formatNumber(value) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }

  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString() : value;
}

function formatFixed(value, digits = 2) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }

  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") {
    return "—";
  }

  const number = Number(value);

  if (!Number.isFinite(number)) {
    return value;
  }

  // The API returns ratios (0–1); this also supports percentage values (0–100).
  const percentage = number <= 1 ? number * 100 : number;
  return `${percentage.toFixed(2)}%`;
}

function getHistory(model, key) {
  const history = model?.history || model?.training_history || {};
  const aliases = {
    train_loss: ["train_loss", "training_loss"],
    val_loss: ["val_loss", "validation_loss"],
    train_dice: ["train_dice"],
    val_dice: ["val_dice", "validation_dice"],
    train_iou: ["train_iou"],
    val_iou: ["val_iou", "validation_iou"],
  };

  for (const alias of aliases[key] || [key]) {
    if (Array.isArray(history[alias])) {
      return history[alias];
    }
  }

  return [];
}

function getModelMetric(model, key) {
  if (!model) {
    return undefined;
  }

  const shortKey = key.startsWith("test_") ? key.slice(5) : key;
  return model[key] ?? model[shortKey];
}

function LearningCurve({ title, standard, attention, percent = false }) {
  const values = [...standard, ...attention]
    .map(Number)
    .filter(Number.isFinite);

  if (values.length === 0) {
    return (
      <article className="pv-chart-card">
        <h3>{title}</h3>
        <p className="pv-chart-empty">
          Training history is not available from the backend yet.
        </p>
      </article>
    );
  }

  const width = 620;
  const height = 220;
  const left = 46;
  const right = 16;
  const top = 16;
  const bottom = 32;
  const minValue = Math.min(0, ...values);
  const maxValue = Math.max(...values) * 1.08 || 1;

  const getX = (index, length) =>
    left +
    (length <= 1 ? 0 : (index * (width - left - right)) / (length - 1));

  const getY = (value) =>
    height -
    bottom -
    ((Number(value) - minValue) / (maxValue - minValue || 1)) *
      (height - top - bottom);

  const getLinePoints = (series) =>
    series
      .map((value, index) => `${getX(index, series.length)},${getY(value)}`)
      .join(" ");

  const epochCount = Math.max(standard.length, attention.length);

  return (
    <article className="pv-chart-card">
      <div className="pv-chart-heading">
        <h3>{title}</h3>
        <div className="pv-legend">
          <span>
            <i className="pv-dot pv-dot-a" />
            Standard U-Net
          </span>
          <span>
            <i className="pv-dot pv-dot-b" />
            Attention U-Net
          </span>
        </div>
      </div>

      <svg
        className="pv-line-chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={title}
      >
        {[0, 1, 2, 3, 4].map((tick) => {
          const value = minValue + ((maxValue - minValue) * tick) / 4;
          const y = getY(value);

          return (
            <g key={tick}>
              <line
                x1={left}
                x2={width - right}
                y1={y}
                y2={y}
                stroke="#e6eceb"
                strokeDasharray="4 5"
              />
              <text
                x={left - 8}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fill="#788985"
              >
                {percent ? (value * 100).toFixed(0) : value.toFixed(2)}
              </text>
            </g>
          );
        })}

        {standard.length > 0 && (
          <polyline
            points={getLinePoints(standard)}
            fill="none"
            stroke="#159b82"
            strokeWidth="3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {attention.length > 0 && (
          <polyline
            points={getLinePoints(attention)}
            fill="none"
            stroke="#6389b9"
            strokeWidth="3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        <text x={left} y={height - 8} fontSize="10" fill="#788985">
          Epoch 1
        </text>
        <text
          x={width - right}
          y={height - 8}
          textAnchor="end"
          fontSize="10"
          fill="#788985"
        >
          Epoch {epochCount}
        </text>
      </svg>
    </article>
  );
}

function AdditionalMetricCard({ title, standardValue, attentionValue }) {
  return (
    <article className="pv-pending-card">
      <span>{title}</span>

      <div className="pv-metric-comparison">
        <small>Standard U-Net</small>
        <strong>{formatPercent(standardValue)}</strong>
      </div>

      <div className="pv-metric-comparison">
        <small>Attention U-Net</small>
        <strong>{formatPercent(attentionValue)}</strong>
      </div>
    </article>
  );
}

function PerformanceDashboard({
  onBack,
  data,
  loading,
  error,
  onRefresh,
}) {
  const models = data?.models || data?.results || data || RECORDED_RESULTS;

  const standard =
    models["Standard U-Net"] ||
    models.unet ||
    RECORDED_RESULTS["Standard U-Net"];

  const attention =
    models["Attention U-Net"] ||
    models.attention_unet ||
    RECORDED_RESULTS["Attention U-Net"];

  const getHistoryPair = (key) => [
    getHistory(standard, key),
    getHistory(attention, key),
  ];

  const [trainLossStandard, trainLossAttention] =
    getHistoryPair("train_loss");
  const [valLossStandard, valLossAttention] = getHistoryPair("val_loss");
  const [valDiceStandard, valDiceAttention] = getHistoryPair("val_dice");
  const [valIouStandard, valIouAttention] = getHistoryPair("val_iou");

  const additionalMetrics = [
    { title: "Accuracy", key: "test_accuracy" },
    { title: "Precision", key: "test_precision" },
    { title: "Recall", key: "test_recall" },
    { title: "F1 Score", key: "test_f1" },
  ];

  return (
    <main className="page-content pv-performance-page">
      <button
        className="text-button pv-back-button"
        onClick={onBack}
        type="button"
      >
        <ArrowLeft size={16} />
        Back to segmentation
      </button>

      <section className="pv-performance-hero">
        <div>
          <p className="eyebrow">
            MODEL EVALUATION · HELD-OUT TEST RESULTS
          </p>
          <h1>Model performance</h1>
          <p>
            Compare segmentation quality, computational complexity and
            training behaviour across both architectures.
          </p>
        </div>

        <button
          className="secondary-button"
          onClick={onRefresh}
          disabled={loading}
          type="button"
        >
          <RefreshCw size={16} className={loading ? "spin" : ""} />
          Refresh results
        </button>
      </section>

      {error && (
        <div className="error-message" role="alert">
          <AlertCircle size={17} />
          {error}
        </div>
      )}

      {loading && (
        <p className="pv-loading">Loading evaluation results…</p>
      )}

      <section className="pv-model-score-grid">
        <article className="pv-score-card">
          <span className="pv-card-kicker">STANDARD ARCHITECTURE</span>
          <h2>Standard U-Net</h2>
          <strong className="pv-big-score">
            {formatPercent(getModelMetric(standard, "test_dice"))}
          </strong>
          <span className="pv-score-caption">Test Dice coefficient</span>
          <div className="pv-score-meta">
            <span>Test IoU</span>
            <strong>
              {formatPercent(getModelMetric(standard, "test_iou"))}
            </strong>
          </div>
        </article>

        <article className="pv-score-card pv-score-card-accent">
          <span className="pv-card-kicker">ATTENTION ARCHITECTURE</span>
          <h2>Attention U-Net</h2>
          <strong className="pv-big-score">
            {formatPercent(getModelMetric(attention, "test_dice"))}
          </strong>
          <span className="pv-score-caption">Test Dice coefficient</span>
          <div className="pv-score-meta">
            <span>Test IoU</span>
            <strong>
              {formatPercent(getModelMetric(attention, "test_iou"))}
            </strong>
          </div>
        </article>
      </section>

      <section className="pv-section-block">
        <div className="section-heading">
          <div>
            <p className="eyebrow">QUANTITATIVE COMPARISON</p>
            <h2>Test metrics</h2>
          </div>
          <span className="section-caption">
            Standard U-Net / Attention U-Net
          </span>
        </div>

        <div className="pv-comparison-grid">
          <article className="pv-chart-card">
            <h3>Segmentation quality</h3>

            {[
              [
                "Dice score",
                getModelMetric(standard, "test_dice"),
                getModelMetric(attention, "test_dice"),
              ],
              [
                "Intersection over Union",
                getModelMetric(standard, "test_iou"),
                getModelMetric(attention, "test_iou"),
              ],
            ].map(([label, standardValue, attentionValue]) => (
              <div className="pv-bar-row" key={label}>
                <div className="pv-bar-title">
                  <strong>{label}</strong>
                  <span>
                    {formatPercent(standardValue)} / {formatPercent(attentionValue)}
                  </span>
                </div>

                <div className="pv-bar-track">
                  <div
                    className="pv-bar-a"
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, Number(standardValue) * 100),
                      )}%`,
                    }}
                  />
                </div>

                <div className="pv-bar-track">
                  <div
                    className="pv-bar-b"
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, Number(attentionValue) * 100),
                      )}%`,
                    }}
                  />
                </div>
              </div>
            ))}
          </article>

          <article className="pv-chart-card">
            <h3>Model complexity &amp; speed</h3>

            <div className="pv-fact-labels">
              <span>Metric</span>
              <span>Standard</span>
              <span>Attention</span>
            </div>

            <div className="pv-fact-row">
              <span>
                <Cpu size={15} /> Parameters
              </span>
              <strong>
                {formatNumber(standard.params ?? standard.parameters)}
              </strong>
              <strong>
                {formatNumber(attention.params ?? attention.parameters)}
              </strong>
            </div>

            <div className="pv-fact-row">
              <span>
                <Clock3 size={15} /> Inference
              </span>
              <strong>
                {formatFixed(standard.inference_time_ms)} ms
              </strong>
              <strong>
                {formatFixed(attention.inference_time_ms)} ms
              </strong>
            </div>

            <div className="pv-fact-row">
              <span>
                <Gauge size={15} /> Test loss
              </span>
              <strong>{formatFixed(standard.test_loss, 4)}</strong>
              <strong>{formatFixed(attention.test_loss, 4)}</strong>
            </div>
          </article>
        </div>
      </section>

      <section className="pv-section-block">
        <div className="section-heading">
          <div>
            <p className="eyebrow">TRAINING ANALYSIS</p>
            <h2>Learning curves</h2>
          </div>
          <span className="section-caption">
            Based on history returned by /metrics
          </span>
        </div>

        <div className="pv-charts-grid">
          <LearningCurve
            title="Training loss"
            standard={trainLossStandard}
            attention={trainLossAttention}
          />
          <LearningCurve
            title="Validation loss"
            standard={valLossStandard}
            attention={valLossAttention}
          />
          <LearningCurve
            title="Validation Dice"
            standard={valDiceStandard}
            attention={valDiceAttention}
            percent
          />
          <LearningCurve
            title="Validation IoU"
            standard={valIouStandard}
            attention={valIouAttention}
            percent
          />
        </div>
      </section>

      <section className="pv-section-block">
        <div className="section-heading">
          <div>
            <p className="eyebrow">ADDITIONAL METRICS</p>
            <h2>Pixel-level evaluation</h2>
          </div>
          <span className="section-caption">Held-out test dataset</span>
        </div>

        <div className="pv-pending-grid">
          {additionalMetrics.map(({ title, key }) => (
            <AdditionalMetricCard
              key={key}
              title={title}
              standardValue={getModelMetric(standard, key)}
              attentionValue={getModelMetric(attention, key)}
            />
          ))}
        </div>
      </section>

      <p className="pv-disclaimer">
        <Info size={16} />
        These are research evaluation results, not a clinical performance
        guarantee. Dataset-level metrics cannot be inferred from a single
        uploaded image.
      </p>
    </main>
  );
}

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [modelType, setModelType] = useState("attention_unet");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [backendHealth, setBackendHealth] = useState(null);
  const [aboutData, setAboutData] = useState(null);
  const [performance, setPerformance] = useState(null);
  const [performanceLoading, setPerformanceLoading] = useState(false);
  const [performanceError, setPerformanceError] = useState("");
  const [showPerformance, setShowPerformance] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const fileInputRef = useRef(null);

  const fetchStatus = useCallback(async () => {
    try {
      const [healthResponse, aboutResponse] = await Promise.all([
        axios.get(`${API_BASE}/health`),
        axios.get(`${API_BASE}/about`),
      ]);

      setBackendHealth(healthResponse.data);
      setAboutData(aboutResponse.data);
    } catch (requestError) {
      console.warn("Could not reach PolypVision API", requestError);
      setBackendHealth({ status: "offline", available_models: [] });
    }
  }, []);

  const fetchPerformance = useCallback(async () => {
    setPerformanceLoading(true);
    setPerformanceError("");

    try {
      const response = await axios.get(`${API_BASE}/metrics`);
      setPerformance(response.data);
    } catch (requestError) {
      setPerformance(null);
      setPerformanceError(
        requestError.response?.data?.detail ||
          "Could not load model metrics. Check that the backend /metrics endpoint is running.",
      );
    } finally {
      setPerformanceLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const openPerformance = () => {
    setShowPerformance(true);
    fetchPerformance();
  };

  const clearSelection = () => {
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleFileSelect = (file) => {
    if (!file) {
      return;
    }

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setError("Please choose a JPG, JPEG or PNG image.");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setError("The selected image is larger than the 25 MB limit.");
      return;
    }

    setError("");
    setResult(null);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragActive(false);
    handleFileSelect(event.dataTransfer.files?.[0]);
  };

  const loadSample = async (sample) => {
    setError("");

    try {
      const response = await fetch(sample.url);

      if (!response.ok) {
        throw new Error("Sample image request failed.");
      }

      const blob = await response.blob();
      const sampleFile = new File(
        [blob],
        `test_sample_${sample.number}.jpg`,
        { type: blob.type || "image/jpeg" },
      );

      handleFileSelect(sampleFile);
    } catch {
      setError(
        `Could not load ${sample.name}. Check frontend/public/samples/.`,
      );
    }
  };

  const handleSegment = async () => {
    if (!selectedFile) {
      setError("Choose an image before starting segmentation.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("model_type", modelType);

    try {
      const response = await axios.post(
        `${API_BASE}/predict`,
        formData,
        {
          headers: {
            "Content-Type": "multipart/form-data",
          },
        },
      );

      setResult(response.data);
    } catch (requestError) {
      setError(
        requestError.response?.data?.detail ||
          "Prediction failed. Check that the backend is running and the selected model is available.",
      );
    } finally {
      setLoading(false);
    }
  };

  const healthIsGood = ["healthy", "ok", "online"].includes(
    backendHealth?.status,
  );

  if (showPerformance) {
    return (
      <div className="app-shell">
        <header className="site-header">
          <div className="header-inner">
            <a
              className="brand"
              href="#top"
              onClick={(event) => {
                event.preventDefault();
                setShowPerformance(false);
              }}
            >
              <span className="brand-mark">
                <Microscope size={22} />
              </span>
              <span className="brand-copy">
                <span className="brand-name">PolypVision</span>
                <span className="brand-subtitle">
                  Research prototype · B.Tech CSE (AI &amp; ML)
                </span>
              </span>
            </a>

            <span
              className={`api-status ${
                healthIsGood ? "is-online" : "is-offline"
              }`}
            >
              <span className="status-dot" />
              API {healthIsGood ? "Connected" : "Not connected"}
            </span>
          </div>
        </header>

        <PerformanceDashboard
          onBack={() => setShowPerformance(false)}
          data={performance}
          loading={performanceLoading}
          error={performanceError}
          onRefresh={fetchPerformance}
        />
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="header-inner">
          <a className="brand" href="#top" aria-label="PolypVision home">
            <span className="brand-mark">
              <Microscope size={22} strokeWidth={1.8} />
            </span>
            <span className="brand-copy">
              <span className="brand-name">PolypVision</span>
              <span className="brand-subtitle">
                Research prototype · B.Tech CSE (AI &amp; ML)
              </span>
            </span>
          </a>

          <div className="header-actions">
            <button
              className="secondary-button pv-performance-button"
              type="button"
              onClick={openPerformance}
            >
              <ChartNoAxesCombined size={16} />
              Model Performance
            </button>

            <span
              className={`api-status ${
                healthIsGood ? "is-online" : "is-offline"
              }`}
            >
              <span className="status-dot" />
              API {healthIsGood ? "Connected" : "Not connected"}
            </span>

            <button
              className="icon-button"
              type="button"
              onClick={fetchStatus}
              aria-label="Refresh API status"
            >
              <RefreshCw size={17} />
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="page-content">
        <section className="intro-section">
          <div className="intro-copy">
            <p className="eyebrow">
              DEEP LEARNING · MEDICAL IMAGE SEGMENTATION
            </p>
            <h1>Colorectal polyp segmentation</h1>
            <p className="intro-description">
              An academic research application for exploring pixel-level polyp
              segmentation with U-Net and Attention U-Net architectures.
            </p>
          </div>

          <div className="dataset-note">
            <span className="dataset-icon">
              <Activity size={19} />
            </span>
            <div>
              <span className="note-label">Research dataset</span>
              <strong>Kvasir-SEG</strong>
              <span className="note-detail">
                Colonoscopy images with segmentation masks
              </span>
            </div>
          </div>
        </section>

        <section className="summary-grid" aria-label="Project overview">
          <article className="summary-card">
            <span className="summary-label">Primary architecture</span>
            <strong>Attention U-Net</strong>
            <span className="summary-detail">
              Encoder–decoder with attention gates
            </span>
          </article>

          <article className="summary-card">
            <span className="summary-label">Comparison model</span>
            <strong>Baseline U-Net</strong>
            <span className="summary-detail">
              Standard skip connections
            </span>
          </article>

          <article className="summary-card">
            <span className="summary-label">Evaluation metric</span>
            <strong>Dice coefficient</strong>
            <span className="summary-detail">
              Pixel-level overlap measurement
            </span>
          </article>

          <article className="summary-card">
            <span className="summary-label">Optimization</span>
            <strong>BCE + Dice loss</strong>
            <span className="summary-detail">
              Training configuration to be verified
            </span>
          </article>
        </section>

        <section className="workspace-section">
          <div className="section-heading">
            <div>
              <p className="eyebrow">SEGMENTATION WORKSPACE</p>
              <h2>Test an image</h2>
            </div>
            <span className="section-caption">
              Upload an image or choose a benchmark sample
            </span>
          </div>

          <div className="workspace-grid">
            <section className="panel input-panel">
              <div className="panel-heading">
                <div className="panel-heading-icon">
                  <UploadCloud size={18} />
                </div>
                <div>
                  <h3>Input image</h3>
                  <p>JPG or PNG · Maximum 25 MB</p>
                </div>
              </div>

              <div
                className={`drop-zone ${dragActive ? "drag-active" : ""} ${
                  previewUrl ? "has-preview" : ""
                }`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                role="button"
                tabIndex={0}
                aria-label="Choose or drop a colonoscopy image"
              >
                <input
                  ref={fileInputRef}
                  className="visually-hidden"
                  type="file"
                  accept="image/jpeg,image/png"
                  onChange={(event) =>
                    handleFileSelect(event.target.files?.[0])
                  }
                />

                {previewUrl ? (
                  <div className="upload-preview">
                    <img
                      src={previewUrl}
                      alt="Selected colonoscopy image preview"
                    />
                    <div className="selected-file">
                      <FileImage size={16} />
                      <span>{selectedFile?.name}</span>
                      <small>
                        {(selectedFile.size / 1024).toFixed(1)} KB
                      </small>
                    </div>
                  </div>
                ) : (
                  <div className="drop-prompt">
                    <span className="upload-symbol">
                      <ArrowUpFromLine size={23} />
                    </span>
                    <strong>Drop an image here</strong>
                    <span>
                      or <em>browse files</em>
                    </span>
                    <small>
                      Use a colonoscopy image in JPG or PNG format.
                    </small>
                  </div>
                )}
              </div>

              {selectedFile && (
                <button
                  className="text-button clear-button"
                  type="button"
                  onClick={clearSelection}
                >
                  <X size={14} />
                  Remove selected image
                </button>
              )}

              <div className="sample-section">
                <div className="subsection-heading">
                  <span>Benchmark samples</span>
                  <span className="subtle-text">Optional</span>
                </div>
                <div className="sample-list">
                  {SAMPLE_IMAGES.map((sample) => (
                    <button
                      key={sample.number}
                      className="sample-button"
                      type="button"
                      onClick={() => loadSample(sample)}
                    >
                      {sample.name}
                    </button>
                  ))}
                </div>
              </div>

              <div className="model-section">
                <div className="subsection-heading">
                  <span>Segmentation model</span>
                </div>
                <div className="model-options">
                  <button
                    type="button"
                    className={`model-option ${
                      modelType === "attention_unet" ? "selected" : ""
                    }`}
                    onClick={() => setModelType("attention_unet")}
                    aria-pressed={modelType === "attention_unet"}
                  >
                    <span className="model-radio">
                      {modelType === "attention_unet" && <span />}
                    </span>
                    <span>
                      <strong>Attention U-Net</strong>
                      <small>Attention-gated skip features</small>
                    </span>
                  </button>

                  <button
                    type="button"
                    className={`model-option ${
                      modelType === "unet" ? "selected" : ""
                    }`}
                    onClick={() => setModelType("unet")}
                    aria-pressed={modelType === "unet"}
                  >
                    <span className="model-radio">
                      {modelType === "unet" && <span />}
                    </span>
                    <span>
                      <strong>Baseline U-Net</strong>
                      <small>Standard encoder–decoder</small>
                    </span>
                  </button>
                </div>
              </div>

              {error && (
                <div className="error-message" role="alert">
                  <AlertCircle size={17} />
                  <span>{error}</span>
                </div>
              )}

              <button
                className="primary-button"
                type="button"
                onClick={handleSegment}
                disabled={!selectedFile || loading}
              >
                {loading ? (
                  <>
                    <RefreshCw className="spin" size={17} />
                    Processing image…
                  </>
                ) : (
                  <>
                    <Layers3 size={17} />
                    Run segmentation
                  </>
                )}
              </button>

              <p className="button-footnote">
                The selected image is processed by the local research API.
              </p>
            </section>

            <section className="panel results-panel">
              <div className="panel-heading results-heading">
                <div className="panel-heading-icon">
                  <Layers3 size={18} />
                </div>
                <div>
                  <h3>Segmentation result</h3>
                  <p>Visual comparison of the input and predicted output</p>
                </div>
                {result && (
                  <span className="inference-time">
                    <Clock3 size={14} />
                    {formatNumber(result.inference_time_ms)} ms
                  </span>
                )}
              </div>

              {result ? (
                <>
                  <div className="result-images">
                    <ResultImage title="Original image" src={previewUrl} />
                    <ResultImage
                      title="Predicted mask"
                      src={result.mask_base64}
                    />
                    <ResultImage
                      title="Overlay"
                      src={result.overlay_base64}
                    />
                  </div>

                  <div className="result-details">
                    <div className="result-details-heading">
                      <div>
                        <span className="detail-label">Selected model</span>
                        <strong>{result.model_name || modelType}</strong>
                      </div>
                      <div>
                        <span className="detail-label">
                          Predicted mask area
                        </span>
                        <strong>
                          {formatPercent(result.polyp_area_percentage)}
                        </strong>
                      </div>
                    </div>
                  </div>

                  <div className="result-stat-grid">
                    <ResultStat
                      label="Foreground pixels"
                      value={formatNumber(result.polyp_pixel_count)}
                    />
                    <ResultStat
                      label="Input dimensions"
                      value={
                        Array.isArray(result.input_size)
                          ? `${result.input_size.join(" × ")} px`
                          : "—"
                      }
                    />
                    <ResultStat
                      label="Inference time"
                      value={`${formatNumber(result.inference_time_ms)} ms`}
                    />
                  </div>

                  <p className="research-note">
                    This output is a model-generated segmentation mask, not a
                    clinical finding or diagnosis.
                  </p>
                </>
              ) : (
                <div className="empty-results">
                  <div className="empty-illustration">
                    <Layers3 size={27} />
                  </div>
                  <h4>
                    {loading ? "Generating segmentation…" : "No prediction yet"}
                  </h4>
                  <p>
                    Select a colonoscopy image and run segmentation. The
                    original image, binary mask and overlay will appear here.
                  </p>
                </div>
              )}
            </section>
          </div>
        </section>

        <section className="evaluation-section">
          <div className="section-heading">
            <div>
              <p className="eyebrow">MODEL EVALUATION</p>
              <h2>Research performance</h2>
            </div>
            <button
              className="text-button"
              type="button"
              onClick={openPerformance}
            >
              Open full comparison
              <ChartNoAxesCombined size={15} />
            </button>
          </div>

          <div className="evaluation-grid">
            <EvaluationCard
              title="Attention U-Net"
              value={aboutData?.models?.["Attention U-Net"]?.test_dice}
            />
            <EvaluationCard
              title="Baseline U-Net"
              value={aboutData?.models?.["Standard U-Net"]?.test_dice}
            />
          </div>

          <p className="evaluation-footnote">
            Test metrics are not inferred from a single uploaded image. They
            should come from evaluation on the held-out test dataset.
          </p>
        </section>

        <section className="method-section">
          <div className="method-heading">
            <Info size={18} />
            <h2>About the attention mechanism</h2>
          </div>

          <div className="method-grid">
            <article>
              <span className="method-number">01</span>
              <h3>Gating signal</h3>
              <p>
                Decoder features provide contextual information that helps
                guide the attention gate.
              </p>
            </article>

            <article>
              <span className="method-number">02</span>
              <h3>Attention coefficient</h3>
              <p>
                The gate estimates spatial attention weights from encoder and
                decoder feature maps.
              </p>
            </article>

            <article>
              <span className="method-number">03</span>
              <h3>Feature refinement</h3>
              <p>
                Weighted skip features are passed to the decoder to support
                focused segmentation.
              </p>
            </article>
          </div>
        </section>

        <footer className="site-footer">
          <ShieldAlert size={18} />
          <p>
            <strong>Academic research prototype.</strong> PolypVision is
            intended for educational and research evaluation only. It is not a
            medical device and must not be used for clinical diagnosis or
            treatment decisions.
          </p>
        </footer>
      </main>
    </div>
  );
}

function ResultImage({ title, src }) {
  return (
    <figure className="result-image-card">
      <figcaption>{title}</figcaption>
      <div className="result-image-frame">
        {src ? <img src={src} alt={title} /> : <span>Image unavailable</span>}
      </div>
    </figure>
  );
}

function ResultStat({ label, value }) {
  return (
    <div className="result-stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function EvaluationCard({ title, value }) {
  const hasValue = value !== null && value !== undefined && value !== "";

  return (
    <article className="evaluation-card">
      <div className="evaluation-card-top">
        <span>{title}</span>
        <span className={`evaluation-status ${hasValue ? "available" : ""}`}>
          {hasValue ? <CheckCircle2 size={13} /> : "Pending"}
        </span>
      </div>
      <strong className={hasValue ? "metric-value" : "metric-pending"}>
        {hasValue ? formatPercent(value) : "Not evaluated"}
      </strong>
      <span className="metric-caption">Test Dice coefficient</span>
    </article>
  );
}

export default App;
