document.addEventListener("DOMContentLoaded", () => {
    const menuButton = document.querySelector(".menu-button");
    const sidebar = document.querySelector(".sidebar");
    const backdrop = document.querySelector(".sidebar-backdrop");

    const setMenu = (open) => {
        if (!sidebar || !backdrop || !menuButton) return;
        sidebar.classList.toggle("open", open);
        backdrop.classList.toggle("open", open);
        menuButton.setAttribute("aria-expanded", String(open));
        menuButton.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
    };

    menuButton?.addEventListener("click", () => {
        setMenu(menuButton.getAttribute("aria-expanded") !== "true");
    });

    backdrop?.addEventListener("click", () => setMenu(false));

    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") setMenu(false);
    });

    const fileInput = document.getElementById("analysis-file");
    const uploadZone = document.querySelector(".upload-zone");
    const uploadEmpty = document.getElementById("upload-empty");
    const uploadPreview = document.getElementById("upload-preview");
    const previewImage = document.getElementById("preview-image");
    const clearButton = document.getElementById("clear-upload");
    const analyzeButton = document.getElementById("analyze-button");

    const clearUpload = () => {
        if (!fileInput) return;
        fileInput.value = "";
        if (previewImage) previewImage.removeAttribute("src");
        if (uploadEmpty) uploadEmpty.hidden = false;
        if (uploadPreview) uploadPreview.hidden = true;
        if (clearButton) clearButton.disabled = true;
        if (analyzeButton) analyzeButton.disabled = true;
    };

    const previewFile = (file) => {
        if (!file || !previewImage || !uploadEmpty || !uploadPreview) return;

        const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
        if (!allowedTypes.includes(file.type) || file.size > 16 * 1024 * 1024) {
            clearUpload();
            return;
        }

        const reader = new FileReader();
        reader.onload = () => {
            previewImage.src = String(reader.result);
            uploadEmpty.hidden = true;
            uploadPreview.hidden = false;
            if (clearButton) clearButton.disabled = false;
            if (analyzeButton) analyzeButton.disabled = false;
        };
        reader.readAsDataURL(file);
    };

    fileInput?.addEventListener("change", () => previewFile(fileInput.files?.[0]));
    clearButton?.addEventListener("click", clearUpload);

    uploadZone?.addEventListener("dragover", (event) => {
        event.preventDefault();
        uploadZone.classList.add("dragover");
    });

    uploadZone?.addEventListener("dragleave", () => {
        uploadZone.classList.remove("dragover");
    });

    uploadZone?.addEventListener("drop", (event) => {
        event.preventDefault();
        uploadZone.classList.remove("dragover");

        const file = event.dataTransfer?.files?.[0];
        if (file && fileInput) {
            const transfer = new DataTransfer();
            transfer.items.add(file);
            fileInput.files = transfer.files;
            previewFile(file);
        }
    });

    const searchInput = document.getElementById("history-search");
    const filterInput = document.getElementById("history-filter");

    const filterHistory = () => {
        const query = searchInput?.value.trim().toLowerCase() || "";
        const filter = filterInput?.value || "all";
        document.querySelectorAll(".history-table tbody tr").forEach((row) => {
            const matchesQuery = row.textContent.toLowerCase().includes(query);
            const matchesFilter = filter === "all" || row.dataset.result === filter;
            row.hidden = !(matchesQuery && matchesFilter);
        });
    };

    searchInput?.addEventListener("input", filterHistory);
    filterInput?.addEventListener("change", filterHistory);

    let analysisRunning = false;

    analyzeButton?.addEventListener("click", async () => {
        if (!fileInput?.files?.[0] || analysisRunning) return;

        const resultEmpty = document.getElementById("result-empty");
        const resultContent = document.getElementById("result-content");
        const resultStatus = document.getElementById("result-status");
        const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content;

        analysisRunning = true;
        analyzeButton.disabled = true;
        analyzeButton.innerHTML = '<i class="fa-solid fa-spinner fa-spin" aria-hidden="true"></i> Analyzing...';

        if (resultEmpty) resultEmpty.hidden = false;
        if (resultContent) resultContent.hidden = true;

        const formData = new FormData();
        formData.append("image", fileInput.files[0]);

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: csrfToken ? { "X-CSRFToken": csrfToken } : {},
                body: formData,
                credentials: "same-origin",
            });
            const payload = await response.json();

            if (!response.ok) {
                throw new Error(payload.error?.message || "The image could not be analyzed.");
            }

            if (resultEmpty) resultEmpty.hidden = true;
            if (resultContent) resultContent.hidden = false;
            if (resultStatus) {
                resultStatus.textContent = payload.predicted_label;
                resultStatus.className = `result-status status-${payload.predicted_label.toLowerCase()}`;
            }

            const confidence = document.getElementById("result-confidence");
            const liveProbability = document.getElementById("live-probability");
            const spoofProbability = document.getElementById("spoof-probability");
            const timestamp = document.getElementById("result-timestamp");
            const processing = document.getElementById("result-processing");

            if (confidence) confidence.textContent = `${(payload.confidence * 100).toFixed(1)}%`;
            if (liveProbability) liveProbability.textContent = `${(payload.probabilities.Live * 100).toFixed(1)}%`;
            if (spoofProbability) spoofProbability.textContent = `${(payload.probabilities.Spoof * 100).toFixed(1)}%`;
            if (timestamp) timestamp.textContent = payload.timestamp || "—";
            if (processing) processing.textContent = `${payload.processing_time_ms.toFixed(1)} ms`;
        } catch (error) {
            if (resultEmpty) {
                resultEmpty.hidden = false;
                const heading = resultEmpty.querySelector("h3");
                const description = resultEmpty.querySelector("p");
                if (heading) heading.textContent = "Analysis unavailable";
                if (description) description.textContent = error.message;
            }
        } finally {
            analysisRunning = false;
            analyzeButton.disabled = false;
            analyzeButton.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles" aria-hidden="true"></i> Analyze image';
        }
    });

    clearButton?.addEventListener("click", () => {
        const resultEmpty = document.getElementById("result-empty");
        const resultContent = document.getElementById("result-content");
        if (resultEmpty) {
            resultEmpty.hidden = false;
            const heading = resultEmpty.querySelector("h3");
            const description = resultEmpty.querySelector("p");
            if (heading) heading.textContent = "Ready for analysis";
            if (description) description.textContent = "Select an image to view prediction details.";
        }
        if (resultContent) resultContent.hidden = true;
    });

    const historyTableBody = document.getElementById("history-table-body");
    let historyPage = 1;

    const formatTimestamp = (timestamp) => {
        if (!timestamp) return "—";
        const date = new Date(timestamp);
        return Number.isNaN(date.getTime()) ? timestamp : date.toLocaleString();
    };

    const loadHistory = async (page = 1) => {
        if (!historyTableBody) return;

        try {
            const response = await fetch(`/api/history?page=${page}&per_page=20`, {
                credentials: "same-origin",
            });
            const payload = await response.json();
            if (!response.ok) throw new Error(payload.error?.message || "History could not be loaded.");

            historyPage = payload.page;
            historyTableBody.replaceChildren();

            if (!payload.items.length) {
                const row = document.createElement("tr");
                const cell = document.createElement("td");
                cell.colSpan = 6;
                cell.textContent = "No prediction history is available.";
                row.appendChild(cell);
                historyTableBody.appendChild(row);
            } else {
                payload.items.forEach((item) => {
                    const row = document.createElement("tr");
                    row.dataset.result = item.predicted_label;
                    row.innerHTML = `
                        <td><span class="prediction-badge ${item.predicted_label.toLowerCase()}">${item.predicted_label}</span></td>
                        <td>${(item.confidence * 100).toFixed(1)}%</td>
                        <td>${formatTimestamp(item.timestamp)}</td>
                        <td>${item.processing_time_ms.toFixed(1)} ms</td>
                        <td>${item.input_source}</td>
                        <td><button type="button" class="history-detail-button" data-prediction-id="${item.id}">View</button></td>
                    `;
                    historyTableBody.appendChild(row);
                });
            }

            const pageLabel = document.getElementById("history-page-label");
            const previousButton = document.getElementById("history-prev");
            const nextButton = document.getElementById("history-next");
            if (pageLabel) pageLabel.textContent = `Page ${payload.page}`;
            if (previousButton) previousButton.disabled = payload.page <= 1;
            if (nextButton) nextButton.disabled = payload.page >= payload.pages;
        } catch (error) {
            historyTableBody.replaceChildren();
            const row = document.createElement("tr");
            const cell = document.createElement("td");
            cell.colSpan = 6;
            cell.textContent = error.message;
            row.appendChild(cell);
            historyTableBody.appendChild(row);
        }
    };

    document.getElementById("history-prev")?.addEventListener("click", () => loadHistory(historyPage - 1));
    document.getElementById("history-next")?.addEventListener("click", () => loadHistory(historyPage + 1));

    historyTableBody?.addEventListener("click", async (event) => {
        const button = event.target.closest(".history-detail-button");
        if (!button) return;

        const detailPanel = document.getElementById("history-detail-panel");
        try {
            const response = await fetch(`/api/history/${button.dataset.predictionId}`, {
                credentials: "same-origin",
            });
            const payload = await response.json();
            if (!response.ok) throw new Error(payload.error?.message || "Record could not be loaded.");

            if (detailPanel) {
                detailPanel.hidden = false;
                detailPanel.innerHTML = `
                    <strong>${payload.predicted_label}</strong>
                    <span>Confidence: ${(payload.confidence * 100).toFixed(1)}%</span>
                    <span>Processed: ${payload.processing_time_ms.toFixed(1)} ms</span>
                    <span>Date: ${formatTimestamp(payload.timestamp)}</span>
                    <span>Source: ${payload.input_source}</span>
                `;
            }
        } catch (error) {
            if (detailPanel) {
                detailPanel.hidden = false;
                detailPanel.textContent = error.message;
            }
        }
    });

    if (historyTableBody) loadHistory(1);
});
