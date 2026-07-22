const csvPath = "prophet_chart_data_aed.csv";
const metricsPath = "prophet_best_model.json";
const statusEl = document.getElementById("status");
const ctx = document.getElementById("goldChart");
const dayRangeEl = document.getElementById("dayRange");
const dayRangeValueEl = document.getElementById("dayRangeValue");

let chartRef = null;
let loadedLabels = [];

function formatAed(value) {
  return `AED/g ${Number(value).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function parseCsvRows(rows) {
  return rows
    .filter((r) => r.Date)
    .map((r) => ({
      date: r.Date,
      train: r.Train === "" || r.Train == null ? null : Number(r.Train),
      test: r.Test === "" || r.Test == null ? null : Number(r.Test),
      forecast: r.Forecast === "" || r.Forecast == null ? null : Number(r.Forecast),
    }))
    .filter(
      (r) =>
        (r.train == null || !Number.isNaN(r.train)) &&
        (r.test == null || !Number.isNaN(r.test)) &&
        (r.forecast == null || !Number.isNaN(r.forecast))
    );
}

function createChart(points, bestRmse, selectedModel) {
  const labels = points.map((p) => p.date);
  loadedLabels = labels;
  const trainValues = points.map((p) => p.train);
  const testValues = points.map((p) => p.test);
  const forecastValues = points.map((p) => p.forecast);
  const rmseLabel = Number.isFinite(bestRmse)
    ? `RMSE: ${formatAed(bestRmse)}`
    : "RMSE: N/A";

  const initialVisibleDays = Math.min(365, labels.length);
  dayRangeEl.max = String(labels.length);
  dayRangeEl.value = String(initialVisibleDays);
  dayRangeValueEl.textContent = String(initialVisibleDays);

  const endIndex = labels.length - 1;
  const startIndex = Math.max(0, endIndex - initialVisibleDays + 1);

  chartRef = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Train (80%)",
          data: trainValues,
          borderColor: "#1f77b4",
          backgroundColor: "rgba(31, 119, 180, 0.14)",
          borderWidth: 2,
          fill: false,
          tension: 0.2,
          pointRadius: 0,
          pointHitRadius: 8,
        },
        {
          label: "Test (20%)",
          data: testValues,
          borderColor: "#d62728",
          backgroundColor: "rgba(214, 39, 40, 0.14)",
          borderWidth: 2,
          fill: false,
          tension: 0.2,
          pointRadius: 0,
          pointHitRadius: 8,
        },
        {
          label: "Forecast (Next 1 Year)",
          data: forecastValues,
          borderColor: "#2ca02c",
          backgroundColor: "rgba(44, 160, 44, 0.14)",
          borderWidth: 2,
          fill: false,
          tension: 0.45,
          cubicInterpolationMode: "monotone",
          pointRadius: 0,
          pointHitRadius: 8,
        },
      ],
    },
    options: {
      maintainAspectRatio: false,
      interaction: {
        intersect: false,
        mode: "index",
      },
      plugins: {
        legend: {
          display: true,
        },
        title: {
          display: true,
          text: `${selectedModel || "Forecast"} (AED/gram, ${rmseLabel})`,
          color: "#2a241a",
          font: {
            size: 14,
            weight: "bold",
          },
        },
        tooltip: {
          callbacks: {
            label: (tooltipItem) => {
              const y = tooltipItem.parsed.y;
              if (y == null) {
                return `${tooltipItem.dataset.label}: N/A`;
              }
              return `${tooltipItem.dataset.label}: ${formatAed(y)}`;
            },
          },
        },
      },
      scales: {
        x: {
          min: startIndex,
          max: endIndex,
          ticks: {
            maxTicksLimit: 12,
            color: "#6f6453",
          },
          grid: {
            color: "rgba(42, 36, 26, 0.08)",
          },
        },
        y: {
          ticks: {
            callback: (val) => formatAed(val),
            color: "#6f6453",
          },
          grid: {
            color: "rgba(42, 36, 26, 0.12)",
          },
        },
      },
    },
  });
}

function updateVisibleDays() {
  if (!chartRef || !loadedLabels.length) {
    return;
  }

  const visibleDays = Math.max(1, Number(dayRangeEl.value));
  const endIndex = loadedLabels.length - 1;
  const startIndex = Math.max(0, endIndex - visibleDays + 1);

  chartRef.options.scales.x.min = startIndex;
  chartRef.options.scales.x.max = endIndex;
  dayRangeValueEl.textContent = String(visibleDays);
  chartRef.update("none");
}

dayRangeEl.addEventListener("input", updateVisibleDays);

function loadCsvData() {
  return new Promise((resolve, reject) => {
    Papa.parse(csvPath, {
      download: true,
      header: true,
      dynamicTyping: false,
      complete: ({ data }) => resolve(data),
      error: (err) => reject(err),
    });
  });
}

Promise.all([
  loadCsvData(),
  fetch(metricsPath).then((res) => {
    if (!res.ok) {
      throw new Error("Could not load model metrics JSON.");
    }
    return res.json();
  }),
])
  .then(([csvRows, metrics]) => {
    const points = parseCsvRows(csvRows);
    if (!points.length) {
      statusEl.textContent = "No data rows found in CSV.";
      return;
    }

    const bestRmse = Number(metrics?.selected_model_rmse ?? metrics?.best_rmse);
    const selectedModel = metrics?.selected_model ? String(metrics.selected_model).replaceAll("_", " ").toUpperCase() : "Forecast";
    createChart(points, bestRmse, selectedModel);

    const trainCount = points.filter((p) => p.train != null).length;
    const testCount = points.filter((p) => p.test != null).length;
    const forecastCount = points.filter((p) => p.forecast != null).length;
    const rmseText = Number.isFinite(bestRmse) ? bestRmse.toFixed(2) : "N/A";
    statusEl.textContent = `Loaded ${points.length} rows | Model: ${selectedModel} | Train: ${trainCount}, Test: ${testCount}, Forecast: ${forecastCount} days | RMSE: AED/g ${rmseText}.`;
  })
  .catch((err) => {
    statusEl.textContent = `Failed to load chart data: ${err.message}`;
  });
