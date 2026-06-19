const articleInput = document.getElementById("article-input");
const charCount = document.getElementById("char-count");
const submitBtn = document.getElementById("submit-btn");
const healthStatus = document.getElementById("health-status");

const verdictEmpty = document.getElementById("verdict-empty");
const stampCard = document.getElementById("stamp-card");
const stamp = document.getElementById("stamp");
const stampText = document.getElementById("stamp-text");
const confidenceValue = document.getElementById("confidence-value");
const confidenceFill = document.getElementById("confidence-fill");
const primaryModel = document.getElementById("primary-model");
const loading = document.getElementById("loading");
const errorBox = document.getElementById("error-box");

const comparisonSection = document.getElementById("comparison-section");
const comparisonBody = document.getElementById("comparison-body");

const MODEL_LABELS = {
  logistic_regression: "Logistic Regression",
  naive_bayes: "Naive Bayes",
  svm: "Linear SVM",
};

articleInput.addEventListener("input", () => {
  charCount.textContent = `${articleInput.value.length} characters`;
});

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.status === "ok") {
      healthStatus.innerHTML = `<span class="dot"></span> models ready`;
      healthStatus.classList.add("ok");
    } else {
      healthStatus.innerHTML = `<span class="dot"></span> models not trained — run python -m src.train`;
      healthStatus.classList.add("down");
    }
  } catch (e) {
    healthStatus.innerHTML = `<span class="dot"></span> server unreachable`;
    healthStatus.classList.add("down");
  }
}

function resetVerdictZone() {
  verdictEmpty.hidden = true;
  stampCard.hidden = true;
  loading.hidden = true;
  errorBox.hidden = true;
  comparisonSection.hidden = true;
}

function showLoading() {
  resetVerdictZone();
  loading.hidden = false;
}

function showError(message) {
  resetVerdictZone();
  errorBox.hidden = false;
  errorBox.textContent = message;
}

function showResult(data) {
  resetVerdictZone();
  stampCard.hidden = false;

  const isFake = data.primary.label === "FAKE";
  stamp.classList.toggle("fake", isFake);
  stampText.textContent = data.primary.label;

  const pct = Math.round(data.primary.confidence * 100);
  confidenceValue.textContent = `${pct}%`;
  confidenceFill.style.width = `${pct}%`;
  primaryModel.textContent = MODEL_LABELS[data.primary.model_used] || data.primary.model_used;

  comparisonBody.innerHTML = "";
  Object.entries(data.all_models).forEach(([name, result]) => {
    const tr = document.createElement("tr");
    const pillClass = result.label === "REAL" ? "real" : "fake";
    tr.innerHTML = `
      <td>${MODEL_LABELS[name] || name}</td>
      <td><span class="verdict-pill ${pillClass}">${result.label}</span></td>
      <td>${Math.round(result.confidence * 100)}%</td>
    `;
    comparisonBody.appendChild(tr);
  });
  comparisonSection.hidden = false;
}

async function runCheck() {
  const text = articleInput.value.trim();
  if (!text) {
    showError("Paste some article text before running a check.");
    return;
  }

  submitBtn.disabled = true;
  showLoading();

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();

    if (!res.ok) {
      showError(data.error || "Something went wrong while scoring this article.");
      return;
    }
    showResult(data);
  } catch (e) {
    showError("Could not reach the DeepCheck server. Is app.py running?");
  } finally {
    submitBtn.disabled = false;
  }
}

submitBtn.addEventListener("click", runCheck);
articleInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    runCheck();
  }
});

checkHealth();
