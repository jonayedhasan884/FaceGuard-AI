
document.addEventListener("DOMContentLoaded", () => {
    const video = document.getElementById("camera-video");
    const canvas = document.getElementById("camera-canvas");
    const startButton = document.getElementById("start-camera");
    const captureButton = document.getElementById("capture-camera");
    const stopButton = document.getElementById("stop-camera");
    const message = document.getElementById("camera-message");

    if (!video || !canvas || !startButton || !captureButton || !stopButton) return;

    let cameraStream = null;
    let cameraBusy = false;

    const setMessage = (text) => {
        message.textContent = text;
    };

    async function showNextStep(predictedLabel) {
        const resultContent = document.getElementById("result-content");

        let actionBox = document.getElementById("analysis-next-step");

        if (!actionBox) {
            actionBox = document.createElement("div");
            actionBox.id = "analysis-next-step";
            actionBox.className = "mt-3";
            resultContent.appendChild(actionBox);
        }

        actionBox.replaceChildren();

        // SPOOF: Reject without enrollment or verification navigation.
        if (predictedLabel === "Spoof") {
            actionBox.className = "alert alert-danger mt-3";
            actionBox.textContent =
                "Access Denied! Spoof detected. Face analysis rejected.";
            return;
        }

        if (predictedLabel !== "Live") return;

        actionBox.className = "alert alert-info mt-3";
        actionBox.textContent = "Checking your face registration status...";

        try {
            const response = await fetch("/api/face/status", {
                method: "GET",
                credentials: "same-origin"
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.message || "Could not check registration status.");
            }

            actionBox.replaceChildren();

            const heading = document.createElement("p");
            heading.className = "fw-bold mb-2";

            const description = document.createElement("p");
            description.className = "mb-3";

            const button = document.createElement("button");
            button.type = "button";
            button.className = "btn-primary primary-button";

            button.addEventListener("click", () => {
                window.location.href = "/face-verification";
            });

            if (data.enrolled === true) {
                actionBox.className = "alert alert-success mt-3";

                heading.textContent = "Live Detected!";
                description.textContent =
                    "Your face is already registered. Please proceed to Face Verification.";

                button.textContent = "Proceed to Face Verification";

            } else if (data.enrolled === false) {
                actionBox.className = "alert alert-success mt-3";

                heading.textContent = "Live Detected!";
                description.textContent =
                    "Your face is not registered yet. Please complete Face Enrollment first.";

                button.textContent = "Proceed to Face Enrollment";

            } else {
                throw new Error("Registration status is unavailable.");
            }

            actionBox.appendChild(heading);
            actionBox.appendChild(description);
            actionBox.appendChild(button);

        } catch (error) {
            actionBox.className = "alert alert-warning mt-3";
            actionBox.textContent =
                error.message || "Could not check face registration status.";
        }
    }

    startButton.addEventListener("click", async () => {
        try {
            if (!navigator.mediaDevices?.getUserMedia) {
                throw new Error(
                    "Camera is unavailable. Open this page using HTTPS or localhost."
                );
            }

            cameraStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: "user",
                    width: { ideal: 640 },
                    height: { ideal: 480 }
                },
                audio: false
            });

            video.srcObject = cameraStream;
            await video.play();

            startButton.disabled = true;
            captureButton.disabled = false;
            stopButton.disabled = false;

            setMessage("Camera is running. Keep one face clearly visible.");

        } catch (error) {
            setMessage(error.message || "Could not access the camera.");
        }
    });

    stopButton.addEventListener("click", () => {
        cameraStream?.getTracks().forEach(track => track.stop());

        cameraStream = null;
        video.srcObject = null;

        startButton.disabled = false;
        captureButton.disabled = true;
        stopButton.disabled = true;

        setMessage("Camera stopped.");
    });

    captureButton.addEventListener("click", async () => {
        if (!cameraStream || cameraBusy) return;

        if (!video.videoWidth || !video.videoHeight) {
            setMessage("Camera is not ready. Please wait.");
            return;
        }

        cameraBusy = true;
        captureButton.disabled = true;

        setMessage("Capturing face and analyzing...");

        try {
            const maxWidth = 640;
            const scale = Math.min(1, maxWidth / video.videoWidth);

            canvas.width = Math.round(video.videoWidth * scale);
            canvas.height = Math.round(video.videoHeight * scale);

            const context = canvas.getContext("2d");
            context.drawImage(video, 0, 0, canvas.width, canvas.height);

            const blob = await new Promise(resolve =>
                canvas.toBlob(resolve, "image/jpeg", 0.85)
            );

            if (!blob) {
                throw new Error("Could not capture camera image.");
            }

            const formData = new FormData();
            formData.append("image", blob, "camera-capture.jpg");

            const csrfToken =
                document.querySelector('meta[name="csrf-token"]')?.content;

            const response = await fetch("/api/predict", {
                method: "POST",
                headers: csrfToken ? { "X-CSRFToken": csrfToken } : {},
                body: formData,
                credentials: "same-origin"
            });

            const payload = await response.json();

            if (!response.ok) {
                throw new Error(
                    payload.error?.message || "Face analysis failed."
                );
            }

            const resultEmpty = document.getElementById("result-empty");
            const resultContent = document.getElementById("result-content");
            const resultStatus = document.getElementById("result-status");

            resultEmpty.hidden = true;
            resultContent.hidden = false;

            resultStatus.textContent = payload.predicted_label;
            resultStatus.className =
                `result-status status-${payload.predicted_label.toLowerCase()}`;

            document.getElementById("result-confidence").textContent =
                `${(payload.confidence * 100).toFixed(1)}%`;

            document.getElementById("live-probability").textContent =
                `${(payload.probabilities.Live * 100).toFixed(1)}%`;

            document.getElementById("spoof-probability").textContent =
                `${(payload.probabilities.Spoof * 100).toFixed(1)}%`;

            document.getElementById("result-timestamp").textContent =
                payload.timestamp || "—";

            document.getElementById("result-processing").textContent =
                `${Number(payload.processing_time_ms).toFixed(1)} ms`;

            setMessage(`Analysis complete: ${payload.predicted_label}`);

            await showNextStep(payload.predicted_label);

        } catch (error) {
            setMessage(error.message || "Analysis unavailable.");

        } finally {
            cameraBusy = false;
            captureButton.disabled = !cameraStream;
        }
    });

    window.addEventListener("beforeunload", () => {
        cameraStream?.getTracks().forEach(track => track.stop());
    });
});
