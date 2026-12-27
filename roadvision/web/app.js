const el = id => document.getElementById(id);
const picker = el("file");
const video = el("video");
const preview = el("preview");
const analyze = el("analyze");
const slider = el("confidence");
const filter = el("class-filter");
const status = el("status");
let image = null;
let mediaURL = null;
let annotations = null;
let generation = 0;

function percent(value) {
  return value == null || value < 0 ? "—" : (value * 100).toFixed(value > 0 && value < 0.01 ? 2 : 1) + "%";
}

function matches() {
  if (!annotations) return [];
  return annotations.detections.filter(item =>
    item.score >= Number(slider.value) && (filter.value === "All" || item.label === filter.value)
  );
}

function render() {
  const detections = matches();
  el("threshold-label").value = percent(Number(slider.value));
  el("count").value = detections.length;
  const list = el("detections");
  list.replaceChildren();
  const context = preview.getContext("2d");
  if (image) {
    preview.width = image.width;
    preview.height = image.height;
    context.drawImage(image, 0, 0);
    const font = Math.max(12, Math.round(preview.width / 47));
    context.font = "700 " + font + "px system-ui";
    context.lineWidth = Math.max(2, preview.width / 360);
    for (const detection of detections) {
      const box = detection.box;
      const x = box[0] * preview.width / annotations.width;
      const y = box[1] * preview.height / annotations.height;
      const w = (box[2] - box[0]) * preview.width / annotations.width;
      const h = (box[3] - box[1]) * preview.height / annotations.height;
      const color = detection.label === "Pothole" ? "#8ef5c4" : "#f6d485";
      const label = detection.label + " " + percent(detection.score);
      context.strokeStyle = color;
      context.strokeRect(x, y, w, h);
      context.fillStyle = color;
      const labelY = Math.max(0, y - font - 8);
      context.fillRect(x, labelY, context.measureText(label).width + 12, font + 8);
      context.fillStyle = "#10221e";
      context.fillText(label, x + 6, labelY + font + 1);
    }
  }
  if (!detections.length) {
    const row = document.createElement("li");
    row.className = "empty";
    row.textContent = annotations ? "No detections match these filters." : "Analyze media to see results.";
    list.append(row);
  }
  for (const detection of detections) {
    const row = document.createElement("li");
    const label = document.createElement("strong");
    const score = document.createElement("span");
    label.textContent = detection.label;
    score.textContent = percent(detection.score);
    row.append(label, score);
    list.append(row);
  }
}

async function setPreview(bitmap) {
  if (image) image.close();
  image = bitmap;
  preview.hidden = false;
  el("placeholder").hidden = true;
  render();
}

el("choose").addEventListener("click", () => picker.click());

picker.addEventListener("change", async () => {
  const file = picker.files[0];
  if (!file) return;
  const token = ++generation;
  annotations = null;
  analyze.disabled = true;
  video.pause();
  video.removeAttribute("src");
  video.load();
  video.hidden = true;
  if (mediaURL) URL.revokeObjectURL(mediaURL);
  mediaURL = null;
  if (image) image.close();
  image = null;
  preview.hidden = true;
  el("placeholder").hidden = false;
  status.textContent = "Loading media…";
  render();
  try {
    if (file.type.startsWith("video/")) {
      mediaURL = URL.createObjectURL(file);
      video.src = mediaURL;
      video.hidden = false;
      await new Promise((resolve, reject) => {
        video.addEventListener("loadeddata", resolve, { once: true });
        video.addEventListener("error", reject, { once: true });
      });
    } else {
      const bitmap = await createImageBitmap(file);
      if (token !== generation) {
        bitmap.close();
        return;
      }
      await setPreview(bitmap);
    }
    if (token !== generation) return;
    status.textContent = video.hidden ? "Image loaded" : "Seek to the frame you want to analyze.";
    analyze.disabled = false;
  } catch {
    if (token === generation) status.textContent = "This media format could not be opened.";
  }
});

analyze.addEventListener("click", async () => {
  const token = ++generation;
  analyze.disabled = true;
  annotations = null;
  status.textContent = "Analyzing…";
  try {
    const timestamp = video.hidden ? null : video.currentTime;
    if (!video.hidden) {
      video.pause();
      const frame = await createImageBitmap(video);
      if (token !== generation) {
        frame.close();
        return;
      }
      await setPreview(frame);
    }
    const scale = Math.min(1, 1600 / Math.max(image.width, image.height));
    const upload = document.createElement("canvas");
    upload.width = Math.max(1, Math.round(image.width * scale));
    upload.height = Math.max(1, Math.round(image.height * scale));
    upload.getContext("2d").drawImage(image, 0, 0, upload.width, upload.height);
    const blob = await new Promise(resolve => upload.toBlob(resolve, "image/jpeg", 0.92));
    const response = await fetch("/api/detect", { method: "POST", body: blob });
    const result = await response.json();
    if (token !== generation) return;
    if (!response.ok) throw new Error(result.error);
    annotations = result;
    status.textContent = timestamp === null ? "Image analyzed" : "Frame analyzed at " + timestamp.toFixed(1) + " s";
    render();
  } catch (error) {
    if (token === generation) status.textContent = "Analysis failed. " + error.message;
  } finally {
    if (token === generation) analyze.disabled = false;
  }
});

slider.addEventListener("input", render);
filter.addEventListener("change", render);

function report(container, label, data) {
  const summary = document.createElement("p");
  summary.textContent = label + " · " + data.images + " images · mAP@0.50 " +
    percent(data.metrics.map_50) + " · mAP@0.50:0.95 " + percent(data.metrics.map_50_95);
  const table = document.createElement("table");
  const titles = ["Class", "Precision", "Recall", "F1", "Boxes"];
  const header = table.createTHead().insertRow();
  for (const value of titles) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = value;
    header.append(cell);
  }
  const body = table.createTBody();
  for (const [name, values] of Object.entries(data.per_class)) {
    const row = body.insertRow();
    for (const value of [name, percent(values.precision), percent(values.recall), percent(values.f1), values.support]) {
      row.insertCell().textContent = value;
    }
  }
  container.append(summary, table);
}

async function loadState() {
  const container = el("evaluation");
  try {
    const response = await fetch("/api/state");
    if (!response.ok) throw new Error("Dashboard report could not be loaded.");
    const state = await response.json();
    slider.value = state.confidence;
    slider.disabled = false;
    container.replaceChildren();
    if (state.validation) report(container, "Device-held-out validation", state.validation);
    if (state.external_test) {
      report(container, "Independent test", state.external_test);
    } else {
      const missing = document.createElement("p");
      missing.textContent = "Independent test results pending.";
      container.append(missing);
    }
    render();
  } catch (error) {
    container.textContent = error.message;
  }
}
loadState();
